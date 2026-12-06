"""Frame-by-frame detection for match analytics.

The detector is a YOLO model with classes robot / yellow_pollen / red_nectar / blue_nectar. Detection is the only
model-dependent stage; everything downstream (ball tracking, shot/intake events, per-robot stats) works on the
arrays produced here, so a streaming source (live camera) and a file use the same code path.

`iter_detections` yields one `FrameDetections` per frame, in order, which keeps the engine online: every later
stage only needs the past, so the same pipeline runs on a recording or on a live feed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

CLASS_NAMES = ("robot", "yellow_pollen", "red_nectar", "blue_nectar")
DISPLAY_NAMES = ("robot", "pollen", "red nectar", "blue nectar")   # short names drawn on screen
ROBOT, POLLEN, RED_NECTAR, BLUE_NECTAR = range(4)
BALL_CLASSES = (POLLEN, RED_NECTAR, BLUE_NECTAR)


@dataclass
class FrameDetections:
    index: int          # frame index in the source
    t: float            # seconds from the start of the source
    boxes: np.ndarray   # (N, 4) float32 xyxy pixels
    scores: np.ndarray  # (N,) float32
    classes: np.ndarray  # (N,) int16
    colour: np.ndarray | None = None  # (N,) int8: robot alliance from bumper colour, 0 unknown / 1 red / 2 blue

    def of(self, cls: int | tuple[int, ...]) -> np.ndarray:
        """Indices of detections of the given class (or classes)."""
        cls = (cls,) if isinstance(cls, int) else cls
        return np.flatnonzero(np.isin(self.classes, cls))


def iter_frames(video: str | Path, stride: int = 1, start_s: float = 0.0, end_s: float | None = None):
    """Yield (index, t, bgr) from a file or a camera index/URL."""
    import cv2
    camera = str(video).isdigit()
    cap = cv2.VideoCapture(int(video) if camera else str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(round(start_s * fps))  # index of the first frame to yield
    idx, phase = 0, 0  # sequential decoding yields frames with idx % stride == phase

    def restart():  # a seek the container refused: decode from the first frame and count up honestly
        nonlocal cap, idx
        cap.release()
        cap = cv2.VideoCapture(str(video))
        idx = 0

    if start_s:
        if not camera and cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000):
            idx = first
        elif not camera:
            restart()  # decode from frame 0 up to `first`
        phase = first % stride  # either way sample first, first + stride, ...
    if stride >= 300 and not camera and int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0:
        # sparse sampling: seeking beats decoding every frame
        n, got, i, refused, broke = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), 0, first, False, False
        while i < n:
            t = i / fps
            if end_s is not None and t > end_s:
                break
            # a seek that is refused, or lands elsewhere (a keyframe), would label the frame with the wrong time. Some
            # backends report the requested position before reading, so the frame actually read is checked too: its
            # index (POS_FRAMES - 1) and its own timestamp must both be frame i.
            ok = bool(cap.set(cv2.CAP_PROP_POS_FRAMES, i))
            frame = None
            if ok:
                ok, frame = cap.read()
                if not ok:
                    broke = True
                    break
                landed = (int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1 == i
                          and abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - t) <= 1.5 / fps)
                ok = landed
            if not ok:
                refused = True  # continue below by decoding sequentially from the start, yielding from frame i on
                restart()
                first, phase = i, i % stride  # same sampling grid as the sparse seeks: i, i + stride, ...
                break
            got += 1
            yield i, t, frame
            i += stride
        if not refused:
            cap.release()
            if got == 0 and first < n:
                raise OSError(f"no frames decoded from {video}")
            limit = n if end_s is None else min(n, int(end_s * fps))  # last frame wanted
            if broke and i < first + 0.9 * (limit - first):  # same truncation rule as the sequential path
                raise OSError(f"decoding stopped at frame {i} of {limit} in {video}")
            return
    n, reached_end = 0, False
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = idx / fps
        if end_s is not None and t > end_s:
            reached_end = True
            break
        if idx >= first and (idx % stride) == phase:
            ok, frame = cap.retrieve()
            if not ok:
                break
            n += 1
            yield idx, t, frame
        idx += 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not camera else 0
    cap.release()
    # opened but nothing decodes (codec missing, broken file), or nothing from a start inside the clip
    if n == 0 and not camera and (not start_s or not total or first < total):
        raise OSError(f"no frames decoded from {video}" + (f" from {start_s}s" if start_s else ""))
    # a read that stops well short of the frames wanted (the container's count, or end_s inside it) is a
    # truncated/corrupt file; complete clips decode 97.8-100% of the reported count (54 local clips)
    limit = total if end_s is None else min(total, int(end_s * fps))
    if total and not camera and not reached_end and limit > first and idx < first + 0.9 * (limit - first):
        raise OSError(f"decoding stopped at frame {idx} of {limit} in {video}")


def video_fps(video: str | Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():  # a missing or unreadable clip is an error, not a 30 fps clip
            raise OSError(f"cannot open {video}")
        return float(cap.get(cv2.CAP_PROP_FPS) or 30.0)  # opened but no rate in the container: assume 30
    finally:
        cap.release()


def iter_detections(model, video: str | Path, *, imgsz: int = 960, conf: float = 0.15, stride: int = 1,
                    batch: int = 8, device=None, half: bool = True, start_s: float = 0.0,
                    end_s: float | None = None) -> Iterator[FrameDetections]:
    """Run `model` (an ultralytics YOLO) over the video and yield detections per processed frame.

    A low confidence threshold is used on purpose: balls in flight are blurred and small, and the trackers
    downstream filter by track consistency rather than by a single-frame score.
    """
    buf: list[tuple[int, float, np.ndarray]] = []

    def flush():
        yield from detect_batch(model, buf, imgsz=imgsz, conf=conf, device=device, half=half)
        buf.clear()

    for i, t, frame in iter_frames(video, stride, start_s, end_s):
        buf.append((i, t, frame))
        if len(buf) >= batch:
            yield from flush()
    if buf:
        yield from flush()


def precision_args(half: bool) -> dict:
    """predict() keywords for FP16 (`half`) or the default FP32. Ultralytics 8.4 renamed `half` to `quantize=16`
    and logs a deprecation warning on every call that still passes `half`; older releases only know `half`."""
    if not half:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:  # a stub model in tests, or no ultralytics: the old keyword
        return {"half": True}
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def model_input_size(width: int, height: int, imgsz: int) -> tuple[int, int] | None:
    """(w, h) a frame is shrunk to before the detector pads it to `imgsz` (as ultralytics' letterbox does), or None
    when it is not shrunk."""
    r = min(imgsz / height, imgsz / width)
    if r >= 1.0:
        return None
    return int(round(width * r)), int(round(height * r))


def shrink_for_model(frame: np.ndarray, imgsz: int) -> np.ndarray | None:
    """The frame at the detector's input size, resized the way ultralytics does it (bilinear), or None when the
    frame is small enough already. Done on the decoding thread, the detector then has no resize left to do: the same
    boxes, about 2 ms a frame less on the thread that feeds the GPU."""
    size = model_input_size(frame.shape[1], frame.shape[0], imgsz)
    if size is None:
        return None
    import cv2
    return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)


def detect_batch(model, frames: list[tuple[int, float, np.ndarray]], *, imgsz: int = 960, conf: float = 0.15,
                 device=None, half: bool = True, small: list | None = None) -> list[FrameDetections]:
    """Run `model` on a batch of (index, t, bgr) frames -> one FrameDetections per frame, robots coloured by bumper.
    `small`: the same frames already shrunk to the model's input size (`shrink_for_model`; None items: the frame
    itself); boxes come back in the full frame's pixels either way."""
    if not frames:
        return []
    inputs = [s if s is not None else b[2] for b, s in zip(frames, small)] if small else [b[2] for b in frames]
    res = model.predict(inputs, imgsz=imgsz, conf=conf, iou=0.5, verbose=False, device=device,
                        max_det=300, **precision_args(half))
    from .engine import alliance_of
    out = []
    for (i, t, frame), x, r in zip(frames, inputs, res):
        b = r.boxes
        boxes, cls = b.xyxy.cpu().numpy().astype(np.float32), b.cls.cpu().numpy().astype(np.int16)
        if x is not frame and len(boxes):
            boxes *= np.array([frame.shape[1] / x.shape[1], frame.shape[0] / x.shape[0]] * 2, np.float32)
        col = np.zeros(len(cls), np.int8)
        for k in np.flatnonzero(cls == ROBOT):
            a = alliance_of(frame, boxes[k])
            col[k] = 1 if a == "red" else 2 if a == "blue" else 0
        out.append(FrameDetections(i, t, boxes, b.conf.cpu().numpy().astype(np.float32), cls, col))
    return out


def save_detections(dets: list[FrameDetections], path: str | Path, fps: float, size: tuple[int, int]) -> str:
    """Store detections compactly: one row per box with its frame index."""
    # all frames coloured, else omit the column: colour then stays "not computed" on load and is recomputed
    coloured = bool(dets) and all(d.colour is not None for d in dets)
    rows = [np.column_stack([np.full(len(d.scores), d.index), d.boxes, d.scores, d.classes]
                            + ([d.colour if d.colour is not None else np.zeros(len(d.scores))] if coloured else []))
            for d in dets if len(d.scores)]
    arr = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 8 if coloured else 7), np.float32)
    frames = np.array([[d.index, d.t] for d in dets], np.float64).reshape(-1, 2)  # (0, 2) when empty: reloadable
    from .io import write_atomic
    return write_atomic(path, lambda f: np.savez_compressed(f, boxes=arr, frames=frames, fps=fps, size=np.array(size)),
                        "wb")


def load_detections(path: str | Path, window: tuple[float, float] | None = None
                    ) -> tuple[list[FrameDetections], float, tuple[int, int]]:
    """Detections saved by `save_detections`; with `window` (t0, t1) only the frames in that time span."""
    z = np.load(path)
    arr, frames, fps = z["boxes"], z["frames"], float(z["fps"])
    frames = frames[np.argsort(frames[:, 0], kind="stable")] if len(frames) else frames  # in time order, as saved or not
    if window is not None and len(frames):
        frames = frames[(frames[:, 1] >= window[0]) & (frames[:, 1] <= window[1])]
        keep = np.isin(arr[:, 0], frames[:, 0])
        arr = arr[keep]
    out = []
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    idx = arr[:, 0].astype(np.int64)
    for fi, t in frames:
        lo, hi = np.searchsorted(idx, fi), np.searchsorted(idx, fi, side="right")
        a = arr[lo:hi]
        col = a[:, 7].astype(np.int8) if a.shape[1] > 7 else None
        out.append(FrameDetections(int(fi), float(t), a[:, 1:5].copy(), a[:, 5].copy(), a[:, 6].astype(np.int16), col))
    return out, fps, tuple(int(v) for v in z["size"])
