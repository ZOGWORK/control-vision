"""One video in, one analysis out: the shot pipeline run end to end on a single file.

`analyze_video` decodes the video once and, per frame, runs the ball/robot detector and feeds the shot engine
(`MatchAnalyzer`). Once a second it also runs the CELL detector (shot outcome and alliance from the HIVE CELLs, when
a CELL model is given) and reads the FTC Live score overlay (when the video has one). The report is `build_report`'s,
plus what a results screen needs: the score and how it grew, every shot with its time and flight path, tips and the
per-robot table.

Nothing here needs the score overlay or a match timer: phone and practice videos are analysed over the whole video
or a chosen start/end. With no overlay the score is an estimate from what the video shows (see `estimate_points`).

Qt-free; the app runs it in a worker thread, and a script can call it directly.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

RESULT_VERSION = 1
MADE_POINTS = 2   # an element left in the upward CELL at the end (Manual 10.5, Table 10-2)
TIP_POINTS = 20   # a HIVE TIP
OVERLAY_GIVE_UP_SAMPLES = 20  # no overlay in this many one-second samples: stop looking (phone/practice video)

Progress = Callable[[str, float, str], None]  # (stage, fraction 0..1, detail)

STAGE_MODELS = "Loading models"
STAGE_DETECT = "Finding robots and balls"
STAGE_SCORE = "Scoring shots"


@dataclass
class AnalysisOptions:
    detector: str | Path | None = None    # ball/robot YOLO weights (.pt)
    cell_model: str | Path | None = None  # CELL YOLO weights; None: outcome from learned target zones
    imgsz: int = 960
    conf: float = 0.10
    stride: int = 1                       # analyse every n-th frame
    target_fps: float | None = None       # analyse about this many frames a second instead (overrides `stride`):
                                          # 30 takes every 2nd frame of a 60 fps video and every frame of a 30 fps one
    batch: int | None = None              # frames per detector call; None: 16 on a CUDA GPU, else 8
    device: str | None = None             # None: cuda, then mps, then cpu
    start_s: float = 0.0
    end_s: float | None = None            # None: to the end of the video
    read_overlay: bool = True
    every_s: float = 1.0                  # CELL and overlay sample interval
    extra: dict = field(default_factory=dict)
    # Where the field is, so robot boxes standing off it are dropped (keep these last: callers pass the fields above
    # by position). Saved corners (video pixels: far left, far right, near right, near left), as the user's Field map
    # has them, win; else the field model finds the field in the analysed part; neither: every robot box counts.
    field_corners: list | None = None
    field_model: str | Path | None = None   # field-corner YOLO pose weights


def pick_device(device: str | int | None = None) -> tuple[str | int, bool]:
    """(device, half): CUDA GPU 0 in half precision when torch can use one, else Apple's MPS, else the CPU.
    An explicit `device` is used as given (half only on CUDA)."""
    if device is not None and device != "":
        return device, isinstance(device, int) or str(device).startswith("cuda")
    try:
        import torch
        if torch.cuda.is_available():
            return 0, True
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps", False
    except ImportError:
        pass
    return "cpu", False


def describe_device(device: str | int | None = None) -> str:
    """What the analysis will run on, for the user: "Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU" or
    "Using CPU (slower)"."""
    chosen, _ = pick_device(device)
    if chosen == "cpu":
        return "Using CPU (slower)"
    if chosen == "mps":
        return "Using GPU: Apple silicon"
    try:
        import torch
        index = chosen if isinstance(chosen, int) else int(str(chosen).split(":")[-1] or 0)
        return f"Using GPU: {torch.cuda.get_device_name(index)}"
    except Exception:  # a name is a nicety: the GPU is still used
        return "Using GPU"


def frame_stride(fps: float, options: AnalysisOptions) -> int:
    """Every how many frames the detector looks: `stride`, or the step that gives about `target_fps` frames a second
    (60 fps at 30: 2; 50 fps: 2; 30, 25 or 24 fps: 1)."""
    if options.target_fps:
        return max(1, int(round(float(fps) / float(options.target_fps))))
    return max(1, int(options.stride or 1))


def time_left_text(seconds: float) -> str:
    """"about 40 s left" / "about 3 min left" for the progress line."""
    if seconds < 60:
        return f"about {max(5, int(round(seconds / 5.0)) * 5)} s left"
    return f"about {int(round(seconds / 60.0))} min left"


class Prefetch:
    """Iterate `source` on a background thread, up to `depth` items ahead, so decoding the next frames overlaps the
    detector working on the last ones. OpenCV releases the GIL while it decodes. An exception in the source is
    raised to the consumer at the point it happened; `close()` stops the thread early (cancel, error)."""

    _END = object()

    def __init__(self, source, depth: int):
        import queue
        import threading
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(source,), name="decode", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        import queue
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, source):
        try:
            for item in source:
                if not self._put((True, item)):
                    return
        except BaseException as exc:  # handed to the consumer, raised there
            self._put((False, exc))
            return
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()   # stopped early: a generator's own clean-up runs now (an FFmpeg decoder ends)
        self._put((True, self._END))

    def __iter__(self):
        while True:
            ok, item = self._q.get()
            if not ok:
                raise item
            if item is self._END:
                return
            yield item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def load_yolo(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {path}")
    from ultralytics import YOLO
    return YOLO(str(path))


def probe(video: str | Path) -> dict:
    """fps, frame count, size and duration of a video file, or OSError."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot open video {video}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if w <= 0 or h <= 0:
        raise OSError(f"no video stream in {video}")
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": n / fps if n else None}


def estimate_points(shots: list[dict], tips: list[dict], alliance: str) -> list[tuple[float, int]]:
    """Running points for one alliance from what the video shows: MADE_POINTS per made shot into its CELL and
    TIP_POINTS per HIVE TIP. Made shots stand in for the end-state CELL count (a tip empties the CELL, so this
    over-counts shots made before a tip); LEAVE, PARK, FLOWER, GARDEN and fouls are not seen. An estimate only."""
    steps = [(s["t_end"], MADE_POINTS) for s in shots if s["alliance"] == alliance and s["outcome"] == "made"]
    steps += [(t["t"], TIP_POINTS) for t in tips if t["alliance"] == alliance]
    steps.sort()
    out, total = [], 0
    for t, p in steps:
        total += p
        out.append((round(float(t), 2), total))
    return out


CELL_FULL = 6   # balls in a CELL when it tips (count.balls_to_tip's default): more made shots since a tip than this
                # cannot all still be in the CELL, so the end count is capped here


def video_points(shots: list[dict], tips: list[dict], alliance: str) -> list[tuple[float, int]]:
    """Running points for one alliance with no overlay, by the scoring rules for what the video shows: TIP_POINTS
    per HIVE TIP, and MADE_POINTS per ball in the alliance's CELL, where a made shot puts a ball in and a TIP empties
    the CELL (at most CELL_FULL balls). So the total is 20 x tips + 2 x made shots since the alliance's last tip.
    LEAVE, PARK, FLOWER, GARDEN and fouls are not seen."""
    events = [(s["t_end"], 0) for s in shots if s["alliance"] == alliance and s["outcome"] == "made"]
    events += [(t["t"], 1) for t in tips if t["alliance"] == alliance]
    events.sort()
    out, n_tips, in_cell = [], 0, 0
    for t, is_tip in events:
        if is_tip:
            n_tips, in_cell = n_tips + 1, 0
        else:
            in_cell = min(CELL_FULL, in_cell + 1)
        out.append((round(float(t), 2), TIP_POINTS * n_tips + MADE_POINTS * in_cell))
    return out


def cell_balls_at_end(shots: list[dict], tips: list[dict], alliance: str, end: float | None = None) -> int:
    """Balls left in the alliance's CELL when the match ends: its made shots since its last TIP (at most CELL_FULL).
    The live score overlay counts TIPs as they happen but these balls only after the match (an end-state check), so
    they are added to the overlay's last live score. `end`: the match's end, when known (shots after it are dumps)."""
    last = max((t["t"] for t in tips if t["alliance"] == alliance), default=-1e9)
    n = sum(1 for s in shots if s["alliance"] == alliance and s["outcome"] == "made" and s["t_end"] > last
            and (end is None or s["t_end"] <= end + 3.0))
    return min(CELL_FULL, n)


def add_end_cell(overlay_timeline: list, base: int, shots: list[dict], tips: list[dict], alliance: str,
                 end: float | None) -> tuple[int, list, int]:
    """The overlay's score plus the balls left in the alliance's CELL at the buzzer. Returns (score, timeline, balls).
    The balls go on top of the last live reading at or before the buzzer (+3 s, as overlay.live_steps), not the
    clip's last reading: referee entry after the whistle may already hold them. With no balls the overlay's final
    reading `base` and its timeline are kept as they are, and so they are when `end` is None (no buzzer in the
    analysed video)."""
    timeline = [tuple(p) for p in overlay_timeline]
    # only with a buzzer seen in the analysed video and a live reading before it: without them the last reading
    # may be referee entry that already holds the balls, or the clip stops before the end
    live = [p for p in timeline if end is not None and p[0] <= end + 3.0]
    n = cell_balls_at_end(shots, tips, alliance, end) if live else 0
    if not n:
        return base, timeline, 0
    score = live[-1][1] + MADE_POINTS * n
    return score, live + [(round(float(max(end, live[-1][0])), 2), score)], n


def rescore(result: dict) -> None:
    """After shots were fixed or moved between alliances: the score again from the shots, as analyze_video made it
    (overlay: only the CELL balls added at the buzzer; HIVE-pose tips: video_points; otherwise estimate_points)."""
    if result.get("score_source") == "overlay":
        return rescore_overlay(result)
    points = video_points if result.get("counts") else estimate_points
    for a in ("red", "blue"):
        result.setdefault("timeline", {})[a] = points(result.get("shots", []), result.get("tips", []), a)
        result.setdefault("score", {})[a] = result["timeline"][a][-1][1] if result["timeline"][a] else 0


def rescore_overlay(result: dict) -> None:
    """After shots were fixed or moved between alliances: recompute the CELL balls added to an overlay score."""
    for a, ce in (result.get("cell_end") or {}).items():
        score, timeline, ce["balls"] = add_end_cell(ce["timeline"], ce["base"], result.get("shots", []),
                                                    result.get("tips", []), a, ce.get("end"))
        result.setdefault("score", {})[a] = score
        result.setdefault("timeline", {})[a] = timeline


def video_tips(shots, counts: dict) -> list[dict]:
    """The HIVE TIPs `count.count_match` found from the HIVE pose (no overlay), as the result's tip list: each credited
    to the alliance robot with the most hive shots before it (`report.attribute_tips`, as for overlay tips)."""
    from .report import attribute_tips
    steps = {a: [(float(x["t"]), 1) for x in counts["alliances"][a].get("tips", [])] for a in ("red", "blue")}
    return attribute_tips(shots, steps)


def overlay_points(overlay, alliance: str) -> list[tuple[float, int]]:
    """The overlay's running score, misreads dropped with a running median of 5 readings."""
    t, v = overlay.series(f"{alliance}_score")
    out = []
    for k in range(len(v)):
        med = int(np.median(v[max(0, k - 4):k + 1]))
        if not out or out[-1][1] != med:
            out.append((round(float(t[k]), 2), med))
    return out


def _outcome(s) -> str:
    return {"hive": "made", "miss": "missed"}.get(s.outcome, "unknown")


def _shot_dict(s) -> dict:
    return {"t": round(float(s.t_start), 2), "t_end": round(float(s.t_end), 2), "robot": s.robot,
            "alliance": s.alliance, "ball": s.ball, "outcome": _outcome(s),
            "launch": [round(float(v), 1) for v in s.launch[:2]], "end": [round(float(v), 1) for v in s.end[:2]],
            "apex": [round(float(v), 1) for v in s.apex[:2]] if s.apex else None,
            "path": [[round(float(p[0]), 2), round(float(p[1]), 1), round(float(p[2]), 1)] for p in s.path],
            "speed_fps": round(float(s.speed_fps), 1), "angle_deg": round(float(s.angle_deg), 1)}


def analyze_video(video: str | Path, options: AnalysisOptions | None = None, *, detector=None, cell_model=None,
                  ocr=None, progress: Progress | None = None, cancelled: Callable[[], bool] | None = None,
                  preview: Callable | None = None, field_model=None) -> dict:
    """Analyse one video file. `detector` / `cell_model` are loaded models (anything with an ultralytics-style
    `predict`); when None they are loaded from the paths in `options`. `ocr` is an overlay reader (tests pass a
    stub); `progress(stage, fraction, detail)` is called as work goes on, and `cancelled()` returning True stops the
    run with InterruptedError. `preview(frame, detections, taken, analyzer)` is called after each analysed frame (the
    live tracking picture; `live_view.LivePreview` throttles and draws). Returns the result dict (see `save_result`)."""
    from .decode import iter_frames_ffmpeg, pipe_decoder
    from .detect import detect_batch, iter_frames, shrink_for_model
    from .engine import MatchAnalyzer
    from .hive import cells_in_frame
    from .overlay import OverlayTimeline, content_view, locate_overlay
    from .report import build_report

    o = options or AnalysisOptions()
    video = Path(video)
    report_progress = progress or (lambda stage, frac, detail: None)
    stop = cancelled or (lambda: False)
    started = time.monotonic()
    info = probe(video)
    fps, w, h = info["fps"], info["width"], info["height"]
    duration = info["duration_s"]
    start = max(0.0, float(o.start_s or 0.0))
    end = o.end_s if o.end_s is None else float(o.end_s)
    if duration and end is not None and end > duration:
        end = duration
    if end is not None and end <= start:
        raise ValueError(f"the end ({end:.1f}s) must be after the start ({start:.1f}s)")
    last = end if end is not None else duration
    span = max(1e-6, (last - start)) if last else None
    device, half = pick_device(o.device)

    report_progress(STAGE_MODELS, 0.0, video.name)
    if detector is None:
        if not o.detector:
            raise ValueError("no detector model is set: choose the ball and robot model in Settings")
        detector = load_yolo(o.detector)
    if cell_model is None and o.cell_model:
        cell_model = load_yolo(o.cell_model)
    if stop():
        raise InterruptedError("analysis cancelled")

    # Where the field is: robot boxes standing off it are not the match's robots. The video's saved corners when it
    # has them (the user may have fixed them in Field map); else found once from a few frames of the analysed part. A
    # camera that moves (a hand-held phone) gives a low confidence, and then no field is used rather than a wrong one.
    # `field_model` (tests) is a loaded model with `estimate_video`; else the weights in `options.field_model`.
    field_found, field_error, field_matrix, field_info = None, None, None, None
    if o.field_corners:
        try:
            from control_vision.pipeline.homography import matrix_from_corners
            field_matrix = matrix_from_corners(o.field_corners)
            field_info = {"source": "saved", "corners": [[float(x), float(y)] for x, y in o.field_corners]}
        except (ValueError, TypeError) as exc:
            field_error = f"saved corners: {exc}"
    elif field_model is not None or (o.field_model and Path(str(o.field_model)).is_file()):
        report_progress(STAGE_MODELS, 0.5, "Finding the field")
        try:
            if field_model is None:
                from .field_model import FieldModel
                field_model = FieldModel(o.field_model, device=None if device == "cpu" else str(device))
            field_found = field_model.estimate_video(video, start_s=start, end_s=last if last else None)
        except Exception as exc:  # noqa: BLE001 - the field only filters robots; the analysis goes on without it
            field_found, field_error = None, f"{type(exc).__name__}: {exc}"
        if field_found is not None:
            field_info = dict(field_found.to_json(), model=(Path(str(o.field_model)).name if o.field_model else
                                                            getattr(field_model, "name", "custom")))
            if field_found.accepted:
                field_matrix = field_found.homography
        if stop():
            raise InterruptedError("analysis cancelled")
    an = MatchAnalyzer(fps, field=field_matrix)
    from .detect import ROBOT
    from .snapshots import LOOSE, RobotSnapshots, Seen
    snaps = RobotSnapshots()   # each robot at its largest and sharpest, for the robot cards
    stride = frame_stride(fps, o)
    an.stride = stride   # the report reads a flight's end over the same stretch of time at any stride
    batch = int(o.batch) if o.batch else (16 if half else 8)
    sample = max(1, int(round(o.every_s * fps)))
    cells: list | None = [] if cell_model is not None else None
    from .count import CellSeries, MatchClock, balls_from_reading, cell_reading, count_match, upward_cells
    cell_counts = CellSeries()
    seen_dets: list = []
    overlay = OverlayTimeline(False)
    ov = {"look": bool(o.read_overlay), "seen": 0, "hits": 0, "reader": ocr, "team_reads": 0}
    mark_reads: list = []   # (t, each robot's LEAVE / AUTO PARK marks, team numbers or None) per overlay reading
    buf: list = []
    shrunk: list = []   # each frame in `buf` at the detector's input size (made on the decoding thread)
    n_frames = 0
    last_tick = 0.0

    def flush():
        for (_, _, frame), d in zip(buf, detect_batch(detector, buf, imgsz=o.imgsz, conf=o.conf, device=device,
                                                       half=half, small=shrunk)):
            d = an.robots.without_off_field(d)   # robots off the field are not the match's: dropped for everything
            seen_dets.append(d)         # kept for the LEAVE count (small: boxes only)
            taken = an.step(d, frame)   # the frame: appearance signatures for the identity repair
            if preview is not None:
                preview(frame, d, taken, an)
            # every robot box is a photo candidate, filed under the slot that took it; which robot it really was is
            # decided after the video (identity repair), when the photos are exported
            snaps.offer(d.t, frame, [Seen(taken.get(int(k), LOOSE), d.boxes[k], d.t, (d.index, int(k)))
                                     for k in d.of(ROBOT) if d.scores[k] >= an.robots.conf])
        buf.clear()
        shrunk.clear()

    damaged_after: list[float] = []

    def frames():
        """iter_frames; a file damaged or cut off part-way keeps the analysis of what decoded, and says where."""
        last_t = None
        try:
            ffmpeg = pipe_decoder(video)
            if ffmpeg:  # AV1: FFmpeg decodes it several times faster than OpenCV
                try:
                    for item in iter_frames_ffmpeg(video, ffmpeg, fps, (w, h), info["frames"], stride, start, end):
                        last_t = item[1]
                        yield item
                except OSError:
                    if last_t is not None:
                        raise   # part-way: damaged, handled below like OpenCV's report
                    # FFmpeg could not start or gave nothing: OpenCV, as before
                else:
                    return
            for item in iter_frames(video, stride, start, end):
                last_t = item[1]
                yield item
        except OSError as exc:
            if last_t is None or "decoding stopped" not in str(exc):
                raise
            damaged_after.append(round(float(last_t), 2))

    # The score overlay is read on a worker thread while the detector runs: OCR is CPU work (about 0.2 s a reading).
    # Readings are taken in order, as before: the give-up rule sees them in the same order, and a reading started
    # after it gave up is dropped, so the result is the same as reading them one by one.
    def read_overlay_at(frame, t):
        view = content_view(frame)   # a stream recorded in a window: the overlay is in the picture inside
        loc = locate_overlay(view)
        if loc is None:
            return "none", None
        try:
            if ov["reader"] is None:
                from .overlay import OverlayReader
                ov["reader"] = OverlayReader()
            reading = ov["reader"].sample(view, t, *loc)
        except ImportError:  # no OCR engine installed: video-only, like a phone video
            return "no ocr", None
        # the scorekeeper's LEAVE and AUTO PARK marks for each robot (no OCR), and the team numbers on the first
        # few readings that show the marks (one worker thread reads, so the count needs no lock)
        from .overlay import robot_marks, team_numbers
        marks, teams = robot_marks(view, *loc), None
        if any(marks.values()) and ov["team_reads"] < 3 and hasattr(ov["reader"], "_read"):
            ov["team_reads"] += 1
            teams = team_numbers(ov["reader"], view, *loc)
        return "read", (reading, marks, teams)

    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    pending: deque = deque()
    ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="overlay") if o.read_overlay else None

    def take_overlay(wait_all: bool = False, keep: int = 3):
        """Use finished readings in order; wait for the oldest while more than `keep` are queued (each holds a
        frame), or for all of them."""
        while pending and (pending[0].done() or wait_all or len(pending) > keep):
            kind, reading = pending.popleft().result()
            if not ov["look"]:
                continue
            ov["seen"] += 1
            if kind == "none":
                if ov["hits"] == 0 and ov["seen"] >= OVERLAY_GIVE_UP_SAMPLES:
                    ov["look"] = False
                continue
            ov["hits"] += 1
            if kind == "no ocr":
                ov["look"] = False
            else:
                sample_, marks, teams = reading
                overlay.samples.append(sample_)
                mark_reads.append((sample_.t, marks, teams))

    fmt = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
    # Frames decoded ahead, bounded to about 256 MB (32 frames of 1080p, 10 of 4K).
    depth = max(2, min(2 * batch, int(256e6 // max(1, w * h * 3))))
    def decoded():
        for idx, t, frame in frames():
            yield idx, t, frame, shrink_for_model(frame, o.imgsz)

    source = Prefetch(decoded(), depth)
    t = start
    try:
        report_progress(STAGE_DETECT, 0.0, "")
        detect_started, t_first = None, None
        for idx, t, frame, small in source:
            if stop():
                raise InterruptedError("analysis cancelled")
            n_frames += 1
            buf.append((idx, t, frame))
            shrunk.append(small)
            if idx % sample < stride:  # about once per `every_s`, whatever the stride
                if cell_model is not None:
                    row = cells_in_frame(cell_model, frame, imgsz=o.imgsz, device=device)
                    cells.append((t, row))
                    for colour, box in upward_cells(row).items():   # balls in each upward CELL (COUNT)
                        cell_counts.add(colour, t, balls_from_reading(cell_reading(frame, box, colour)))
                if ov["look"] and ocr_pool is not None:
                    pending.append(ocr_pool.submit(read_overlay_at, frame, t))
                take_overlay()
            if len(buf) >= batch:
                flush()
                now = time.monotonic()
                if detect_started is None:  # the first batch carries the GPU warm-up: time the rest
                    detect_started, t_first = now, t
                if now - last_tick > 0.25:
                    last_tick = now
                    frac = min(1.0, (t - start) / span) if span else 0.0
                    detail = f"{fmt(t)} of {fmt(last)}" if last else fmt(t)
                    done_s, spent = t - t_first, now - detect_started
                    if last and spent > 3.0 and done_s > 0:
                        detail += " · " + time_left_text((last - t) * spent / done_s)
                    report_progress(STAGE_DETECT, frac, detail)
        if buf:
            if stop():
                raise InterruptedError("analysis cancelled")
            flush()
        take_overlay(wait_all=True)
    finally:
        source.close()
        if ocr_pool is not None:
            for f in pending:
                f.cancel()
            ocr_pool.shutdown(wait=True)
    if n_frames == 0:
        raise OSError(f"no frames decoded from {video}")

    report_progress(STAGE_SCORE, 1.0, "")
    an.finish()
    ov_seen, ov_hits = ov["seen"], ov["hits"]
    overlay.present = ov_hits >= max(5, 0.3 * ov_seen) if ov_seen else False
    rep = build_report(an, w, overlay if overlay.present else None, cell_track=cells)
    # COUNT and SCORE from what the video shows; the overlay is used only for the match clock
    from .score import running_score, vision_score
    clock = MatchClock.from_overlay(overlay if overlay.present else None)
    # PARK (experimental, not in the score): where each robot stands after AUTO and at the buzzer, against its
    # loading zone found on the zone's own tape (park.py). Saved corners hold for the whole video; else the field
    # model finds the field at each moment, because streams cut between cameras and zoom.
    from .park import park_from_video
    try:
        park = park_from_video(video, clock, {n: s.path for n, s in an.robots.slots.items()},   # repaired paths
                               field_model=None if o.field_corners else field_model,
                               matrix=field_matrix if o.field_corners else None)
    except Exception as exc:  # noqa: BLE001 - PARK is an extra; the analysis stands without it
        park = {"error": f"{type(exc).__name__}: {exc}"}
    if stop():
        raise InterruptedError("analysis cancelled")
    # each robot's LEAVE and AUTO PARK as the scorekeeper marked them on the overlay (97% of marks right on the
    # labelled clips, docs/PARK.md): the better AUTO PARK where a stream shows it
    from .overlay import summarize_marks
    auto_marks = summarize_marks(mark_reads, clock.auto_end, clock.end) if clock is not None else None
    counts = count_match(cell_counts, clock, seen_dets, rep, last_t=t, cell_track=cells)         if cells is not None else None
    shots = [_shot_dict(s) for s in an.shots]
    if counts is not None:
        from .count import shot_counts
        counts["shots"] = shot_counts(shots, clock)
    tips = rep["tips"]
    video_score = not overlay.present and counts is not None
    if video_score:
        # No overlay (practice and phone video): TIPs from the HIVE turning over (counts, "hive pose"), credited to
        # robots the same way overlay tips are, and the score from the tips and the made shots since each tip.
        tips = video_tips(an.shots, counts)
    score, timeline, cell_end = {}, {}, {}
    for a in ("red", "blue"):
        if overlay.present:
            timeline[a] = overlay_points(overlay, a)
            final = overlay.final(f"{a}_score")
            score[a] = int(final) if final is not None else (timeline[a][-1][1] if timeline[a] else 0)
            # the balls left in the CELL count only after the match: add them to the last live score
            end_t = clock.end if clock is not None and t >= clock.end else None   # the buzzer is in the analysed video
            cell_end[a] = {"base": score[a], "end": end_t, "timeline": timeline[a]}
            score[a], timeline[a], cell_end[a]["balls"] = add_end_cell(timeline[a], score[a], shots, tips, a, end_t)
        elif video_score:
            timeline[a] = video_points(shots, tips, a)
            score[a] = timeline[a][-1][1] if timeline[a] else 0
        else:
            timeline[a] = estimate_points(shots, tips, a)
            score[a] = timeline[a][-1][1] if timeline[a] else 0
    window_end = end if end is not None else (duration if duration else round(t, 2))
    if damaged_after:
        window_end = damaged_after[0]
    robots = {}
    for name, r in rep["robots"].items():
        robots[name] = {k: v for k, v in r.items() if k != "held"}
        robots[name]["max_held"] = r["held"]["max_held"]
        robots[name]["made"] = r["hive_shots"]
        robots[name]["missed"] = sum(1 for s in shots if s["robot"] == name and s["outcome"] == "missed")
        if video_score:
            robots[name]["tips"] = sum(1 for x in tips if x["robot"] == name)
        robots[name]["park"] = ((park or {}).get("robots") or {}).get(name)   # {'auto', 'teleop'}: True / False / None
    return {
        "version": RESULT_VERSION,
        "video": str(video), "video_name": video.name,
        "fps": fps, "size": [w, h], "duration_s": duration,
        "window": [round(start, 2), round(float(window_end), 2)],
        "frames_analysed": n_frames, "stride": stride,
        "models": {"detector": Path(str(o.detector)).name if o.detector else getattr(detector, "name", "custom"),
                   "cell_model": (Path(str(o.cell_model)).name if o.cell_model else
                                  (getattr(cell_model, "name", "custom") if cell_model is not None else None)),
                   "imgsz": o.imgsz, "device": device, "device_label": describe_device(device)},
        "damaged_after_s": damaged_after[0] if damaged_after else None,   # the pictures stop decoding there
        # the field robots were kept on: None when no field model ran; used is False when it was not sure enough
        "field": (dict(field_info, used=an.robots.field is not None, robot_boxes_off_field=an.robots.off_field)
                  if field_info is not None else ({"used": False, "error": field_error} if field_error else None)),
        "not_robots": list(an.not_robots),   # identities dropped as not robots (identity.not_robots)
        # PARK, experimental and not in the score (park.park_counts): per robot and alliance, how each moment's
        # zones were found; None without a field and a match clock
        "park": park,
        # each robot's LEAVE and AUTO PARK from the overlay's marks (overlay.summarize_marks), by station with the
        # team numbers; None without the overlay's marks
        "auto_marks": auto_marks,
        "overlay_present": overlay.present,
        "score_source": "overlay" if overlay.present else "estimate",
        "score": score, "timeline": timeline,
        "cell_end": cell_end or None,   # overlay only: the balls added at the buzzer, to redo after shot fixes
        "shots": shots, "tips": tips, "robots": robots, "robot_snapshots": snaps.export(an.robot_name, an.identity.looks() if an.identity else None),
        # the overlay's tip count at the end: a tip whose time could not be read (too few readings) still counts
        "tips_final": {a: rep["alliances"][a].get("tips_overlay") for a in ("red", "blue")},
        "alliances": rep["alliances"], "target_zones": rep["target_zones"],
        "intakes": len(rep["intakes"]),
        "cells_sampled": len(cells) if cells is not None else None,
        "counts": counts,
        "vision_score": vision_score(counts) if counts else None,
        "running_score": {a: running_score(counts, a) for a in ("red", "blue")} if counts else None,
        "elapsed_s": round(time.monotonic() - started, 1),
        "created": datetime.now().isoformat(timespec="seconds"),
    }


def summary(result: dict) -> dict:
    """Headline numbers: shots made/missed/unknown per alliance and in total."""
    out = {}
    for a in ("red", "blue", None):
        sh = [s for s in result["shots"] if s["alliance"] == a]
        out[a or "unknown"] = {"shots": len(sh), "made": sum(s["outcome"] == "made" for s in sh),
                               "missed": sum(s["outcome"] == "missed" for s in sh),
                               "tips": max(sum(1 for t in result["tips"] if t["alliance"] == a),
                                           (result.get("tips_final") or {}).get(a) or 0 if a else 0)}
    out["total"] = {k: sum(out[a][k] for a in ("red", "blue", "unknown")) for k in ("shots", "made", "missed", "tips")}
    return out


def result_path(project_dir: str | Path, video_id: int) -> Path:
    return Path(project_dir) / "analysis" / f"video-{int(video_id)}.json"


def save_result(result: dict, path: str | Path) -> Path:
    from .io import write_atomic
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, lambda f: json.dump(result, f, indent=1, default=float))
    return path


def load_result(path: str | Path) -> dict | None:
    """A saved result, or None when missing, unreadable or from another version."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != RESULT_VERSION or "shots" not in data:
        return None
    return data


if __name__ == "__main__":  # python -m control_vision.analytics.run VIDEO DETECTOR [CELL_MODEL] [--out FILE]
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video"); ap.add_argument("detector"); ap.add_argument("cell_model", nargs="?")
    ap.add_argument("--imgsz", type=int, default=960); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float)
    ap.add_argument("--target-fps", type=float, help="analyse about this many frames a second (30: the app's default)")
    ap.add_argument("--field-model", help="field-corner weights: robots off the field are dropped")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = analyze_video(a.video, AnalysisOptions(detector=a.detector, cell_model=a.cell_model, imgsz=a.imgsz,
                                                  stride=a.stride, start_s=a.start, end_s=a.end,
                                                  target_fps=a.target_fps, field_model=a.field_model),
                        progress=lambda st, f, d: print(f"{st} {100 * f:.0f}% {d}", flush=True))
    if a.out:
        save_result(res, a.out)
    print(json.dumps({"score": res["score"], "source": res["score_source"], "summary": summary(res),
                      "elapsed_s": res["elapsed_s"]}, indent=1))
