"""Frame generator: turn a time window of match video into images a person (or a model) can label shots from.

Shots are 0.3-1 s ball flights, a few pixels wide, so single sampled frames miss most of them. Two views help:

- trail image: everything that moved and is ball-coloured in the window, painted on a dimmed background with a
  colour per time (early = blue, late = red). A shot shows as a thin arc from a robot to the HIVE; robots show as
  wide smears. It is computed from pixels only, not from the detector, so it can catch flights the detector missed.
- contact sheet: evenly spaced raw frames with timestamps, for checking who fired and whether a ball went in.

Both work on a window in memory (12 s of 1080p at 30 fps = 360 frames, about 2 GB as uint8, so frames are
downscaled on read).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_window(video: str | Path, t0: float, t1: float, scale: float = 0.5, step: int = 1):
    """[(t, bgr)] for t0 <= t < t1, every `step`-th frame, resized by `scale`."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t0) * 1000)
    out, i = [], int(round(max(0.0, t0) * fps))
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = i / fps
        if t >= t1:
            break
        if (i % step) == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            if scale != 1.0:
                f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            out.append((t, f))
        i += 1
    cap.release()
    return out, fps


def ball_colour_mask(bgr: np.ndarray) -> np.ndarray:
    """Saturated yellow (POLLEN), red or blue (NECTAR) pixels."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = (s > 110) & (v > 90)
    yellow = (h >= 18) & (h <= 38)
    red = (h <= 8) | (h >= 170)
    blue = (h >= 100) & (h <= 128)
    return sat & (yellow | red | blue)


def trail_image(frames, field: tuple[int, int, int, int] | None = None, diff_thr: int = 28,
                max_blob_frac: float = 0.0009) -> np.ndarray:
    """Time-coloured trails of small moving ball-coloured blobs over a dimmed median background."""
    import cv2
    if not frames:
        return np.zeros((1, 1, 3), np.uint8)
    stack = np.stack([f for _, f in frames])
    bg = np.median(stack[:: max(1, len(stack) // 40)], axis=0).astype(np.uint8)
    H, W = bg.shape[:2]
    canvas = (bg * 0.35).astype(np.uint8)
    n = len(frames)
    max_area = max_blob_frac * H * W
    for k, (_, f) in enumerate(frames):
        moving = cv2.absdiff(f, bg).max(axis=2) > diff_thr
        m = (moving & ball_colour_mask(f)).astype(np.uint8)
        if field is not None:
            x0, y0, x1, y1 = field
            keep = np.zeros_like(m)
            keep[y0:y1, x0:x1] = 1
            m &= keep
        num, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        small = np.zeros(num, bool)
        small[1:] = (stats[1:, cv2.CC_STAT_AREA] >= 2) & (stats[1:, cv2.CC_STAT_AREA] <= max_area)
        sel = small[lab]
        colour = cv2.applyColorMap(np.array([[int(255 * k / max(1, n - 1))]], np.uint8), cv2.COLORMAP_JET)[0, 0]
        canvas[sel] = colour
    return canvas


def contact_sheet(frames, every_s: float = 0.5, cols: int = 4, width: int = 480,
                  crop: tuple[int, int, int, int] | None = None) -> np.ndarray:
    import cv2
    tiles = []
    if not frames:
        return np.zeros((10, 10, 3), np.uint8)
    ts = np.array([t for t, _ in frames])
    want = np.arange(ts[0], ts[-1] + 1e-3, every_s)  # tile k shows the frame nearest t0 + k*every_s
    picks = sorted({int(np.argmin(np.abs(ts - w))) for w in want})
    for k in picks:
        t, f = frames[k]
        g = f[crop[1]:crop[3], crop[0]:crop[2]] if crop else f
        g = cv2.resize(g, (width, int(width * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(g, f"{t:.1f}", (6, 22), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(g, f"{t:.1f}", (6, 22), 0, 0.7, (255, 255, 255), 2)
        tiles.append(g)
    if not tiles:
        return np.zeros((10, 10, 3), np.uint8)
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, g in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = g
    return sheet


def draw_shots(img: np.ndarray, shots, scale: float, t0: float, t1: float) -> np.ndarray:
    """Overlay the engine's shots (dicts from report['shots']) that overlap [t0, t1], numbered."""
    import cv2
    out = img.copy()
    k = 0
    for s in shots:
        if s["t_end"] < t0 or s["t_start"] > t1:
            continue
        k += 1
        pts = [(int(p[1] * scale), int(p[2] * scale)) for p in s["path"]]
        c = (60, 60, 255) if s["alliance"] == "red" else (255, 120, 60)
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, (255, 255, 255), 1)
        cv2.circle(out, pts[0], 4, c, -1)
        cv2.putText(out, f"E{k}", (pts[-1][0] + 3, pts[-1][1] - 3), 0, 0.45, (255, 255, 255), 1)
    return out
