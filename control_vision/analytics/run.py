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
    batch: int = 8
    device: str | None = None             # None: cuda, then mps, then cpu
    start_s: float = 0.0
    end_s: float | None = None            # None: to the end of the video
    read_overlay: bool = True
    every_s: float = 1.0                  # CELL and overlay sample interval
    extra: dict = field(default_factory=dict)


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
                  ocr=None, progress: Progress | None = None, cancelled: Callable[[], bool] | None = None) -> dict:
    """Analyse one video file. `detector` / `cell_model` are loaded models (anything with an ultralytics-style
    `predict`); when None they are loaded from the paths in `options`. `ocr` is an overlay reader (tests pass a
    stub); `progress(stage, fraction, detail)` is called as work goes on, and `cancelled()` returning True stops the
    run with InterruptedError. Returns the result dict (see `save_result`)."""
    from .detect import detect_batch, iter_frames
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

    an = MatchAnalyzer(fps)
    from .detect import ROBOT
    from .snapshots import LOOSE, RobotSnapshots, Seen
    snaps = RobotSnapshots()   # each robot at its largest and sharpest, for the robot cards
    sample = max(1, int(round(o.every_s * fps)))
    cells: list | None = [] if cell_model is not None else None
    overlay = OverlayTimeline(False)
    look_overlay = bool(o.read_overlay)
    ov_seen = ov_hits = 0
    reader = ocr
    buf: list = []
    n_frames = 0
    last_tick = 0.0

    def flush():
        for (_, _, frame), d in zip(buf, detect_batch(detector, buf, imgsz=o.imgsz, conf=o.conf, device=device,
                                                       half=half)):
            taken = an.step(d, frame)   # the frame: appearance signatures for the identity repair
            # every robot box is a photo candidate, filed under the slot that took it; which robot it really was is
            # decided after the video (identity repair), when the photos are exported
            snaps.offer(d.t, frame, [Seen(taken.get(int(k), LOOSE), d.boxes[k], d.t, (d.index, int(k)))
                                     for k in d.of(ROBOT) if d.scores[k] >= an.robots.conf])
        buf.clear()

    damaged_after: list[float] = []

    def frames():
        """iter_frames; a file damaged or cut off part-way keeps the analysis of what decoded, and says where."""
        last_t = None
        try:
            for item in iter_frames(video, o.stride, start, end):
                last_t = item[1]
                yield item
        except OSError as exc:
            if last_t is None or "decoding stopped" not in str(exc):
                raise
            damaged_after.append(round(float(last_t), 2))

    report_progress(STAGE_DETECT, 0.0, "")
    for idx, t, frame in frames():
        if stop():
            raise InterruptedError("analysis cancelled")
        n_frames += 1
        buf.append((idx, t, frame))
        if idx % sample < o.stride:  # about once per `every_s`, whatever the stride
            if cell_model is not None:
                cells.append((t, cells_in_frame(cell_model, frame, imgsz=o.imgsz, device=device)))
            if look_overlay:
                ov_seen += 1
                view = content_view(frame)   # a stream recorded in a window: the overlay is in the picture inside
                loc = locate_overlay(view)
                if loc is not None:
                    ov_hits += 1
                    try:
                        if reader is None:
                            from .overlay import OverlayReader
                            reader = OverlayReader()
                        overlay.samples.append(reader.sample(view, t, *loc))
                    except ImportError:  # no OCR engine installed: video-only, like a phone video
                        look_overlay = False
                elif ov_hits == 0 and ov_seen >= OVERLAY_GIVE_UP_SAMPLES:
                    look_overlay = False
        if len(buf) >= o.batch:
            flush()
            now = time.monotonic()
            if now - last_tick > 0.25:
                last_tick = now
                frac = min(1.0, (t - start) / span) if span else 0.0
                fmt = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"
                report_progress(STAGE_DETECT, frac, f"{fmt(t)} of {fmt(last)}" if last else fmt(t))
    if buf:
        if stop():
            raise InterruptedError("analysis cancelled")
        flush()
    if n_frames == 0:
        raise OSError(f"no frames decoded from {video}")

    report_progress(STAGE_SCORE, 1.0, "")
    an.finish()
    overlay.present = ov_hits >= max(5, 0.3 * ov_seen) if ov_seen else False
    rep = build_report(an, w, overlay if overlay.present else None, cell_track=cells)
    shots = [_shot_dict(s) for s in an.shots]
    tips = rep["tips"]
    score, timeline = {}, {}
    for a in ("red", "blue"):
        if overlay.present:
            timeline[a] = overlay_points(overlay, a)
            final = overlay.final(f"{a}_score")
            score[a] = int(final) if final is not None else (timeline[a][-1][1] if timeline[a] else 0)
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
    return {
        "version": RESULT_VERSION,
        "video": str(video), "video_name": video.name,
        "fps": fps, "size": [w, h], "duration_s": duration,
        "window": [round(start, 2), round(float(window_end), 2)],
        "frames_analysed": n_frames, "stride": o.stride,
        "models": {"detector": Path(str(o.detector)).name if o.detector else getattr(detector, "name", "custom"),
                   "cell_model": (Path(str(o.cell_model)).name if o.cell_model else
                                  (getattr(cell_model, "name", "custom") if cell_model is not None else None)),
                   "imgsz": o.imgsz, "device": device, "device_label": describe_device(device)},
        "damaged_after_s": damaged_after[0] if damaged_after else None,   # the pictures stop decoding there
        "overlay_present": overlay.present,
        "score_source": "overlay" if overlay.present else "estimate",
        "score": score, "timeline": timeline,
        "shots": shots, "tips": tips, "robots": robots, "robot_snapshots": snaps.export(an.robot_name, an.identity.looks() if an.identity else None),
        # the overlay's tip count at the end: a tip whose time could not be read (too few readings) still counts
        "tips_final": {a: rep["alliances"][a].get("tips_overlay") for a in ("red", "blue")},
        "alliances": rep["alliances"], "target_zones": rep["target_zones"],
        "intakes": len(rep["intakes"]),
        "cells_sampled": len(cells) if cells is not None else None,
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
    ap.add_argument("--out")
    a = ap.parse_args()
    res = analyze_video(a.video, AnalysisOptions(a.detector, a.cell_model, a.imgsz, stride=a.stride, start_s=a.start,
                                                  end_s=a.end),
                        progress=lambda st, f, d: print(f"{st} {100 * f:.0f}% {d}", flush=True))
    if a.out:
        save_result(res, a.out)
    print(json.dumps({"score": res["score"], "source": res["score_source"], "summary": summary(res),
                      "elapsed_s": res["elapsed_s"]}, indent=1))
