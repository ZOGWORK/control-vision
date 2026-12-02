"""HIVE cell fill reader: made shots counted from the balls collecting in each CELL.

Each CELL is a see-through house frame, red or blue. Scored balls settle in a row along its bottom, and the row
empties when the CELL tips. So the fraction of ball-coloured pixels in the bottom band of a CELL is a step
function:
- a step up is a made shot (about one ball's area per ball);
- a drop to near zero is a tip.

This is measured without tracking any flight, so it gives made-shot counts and times per CELL even when the
flights themselves are missed. The flight tracker then only has to say *which robot* fired each made shot.

Locating the CELLs: on a median background frame, the CELL frames are the compact, hollow components of saturated
red and of saturated blue pixels. The two CELLs sit side by side at about the same height and size. Floor tape is
long and thin, and the score overlay is a solid band, so both are rejected by shape.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _masks(bgr):
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    sat = (s > 110) & (v > 70)
    red = sat & ((h <= 8) | (h >= 168))
    blue = sat & (h >= 100) & (h <= 128)
    yellow = (s > 100) & (v > 120) & (h >= 18) & (h <= 38)
    return red, blue, yellow


def _components(mask, H):
    import cv2
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for k in range(1, num):
        x, y, w, h, a = st[k]
        if not (0.04 * H <= w <= 0.35 * H and 0.04 * H <= h <= 0.35 * H):
            continue
        if not (0.45 <= w / h <= 2.2):
            continue
        fill = a / float(w * h)
        if fill > 0.45:  # solid blobs (overlay panels, bumpers, shirts) are not wire frames
            continue
        out.append((int(x), int(y), int(x + w), int(y + h), fill))
    return out


def locate_cells(bg: np.ndarray, exclude_rows: tuple[int, int] | None = None) -> dict | None:
    """{'red': (x0,y0,x1,y1), 'blue': (...)} in pixels of `bg`, or None."""
    H = bg.shape[0]
    red, blue, _ = _masks(bg)
    if exclude_rows:
        red[exclude_rows[0]:exclude_rows[1]] = False
        blue[exclude_rows[0]:exclude_rows[1]] = False
    R, B = _components(red, H), _components(blue, H)
    best, bs = None, 1e9
    for r in R:
        for b in B:
            rw, rh, bw, bh = r[2] - r[0], r[3] - r[1], b[2] - b[0], b[3] - b[1]
            size = abs(np.log(rw * rh / float(bw * bh)))
            dy = abs((r[1] + r[3]) - (b[1] + b[3])) / 2 / max(rh, bh)
            gap = (max(r[0], b[0]) - min(r[2], b[2])) / max(rw, bw)  # side by side: small positive gap
            if size > 0.9 or dy > 0.6 or gap > 0.8 or gap < -0.5:
                continue
            score = size + dy + abs(gap)
            if score < bs:
                bs, best = score, {"red": r[:4], "blue": b[:4]}
    return best


@dataclass
class CellSeries:
    t: list = field(default_factory=list)
    frac: dict = field(default_factory=lambda: {"red": [], "blue": []})  # ball-coloured fraction, bottom band


def ball_band(box, band: float = 0.42):
    x0, y0, x1, y1 = box
    return x0, int(y1 - band * (y1 - y0)), x1, y1


def fill_fraction(frame, box, colour: str | None = None) -> float:
    """Fraction of the CELL's bottom band covered by balls: yellow POLLEN, plus the off-colour NECTAR when the
    CELL's colour is given (blue NECTAR in the red CELL and the reverse). NECTAR of the CELL's own colour has the
    frame's colour and is not counted."""
    x0, y0, x1, y1 = ball_band(box)
    g = frame[y0:y1, x0:x1]
    if g.size == 0:
        return 0.0
    red, blue, yellow = _masks(g)
    balls = yellow | (blue if colour == "red" else red if colour == "blue" else False)
    return float(balls.mean())


def read_cells(video, cells: dict, every_s: float = 0.5, scale: float = 1.0) -> CellSeries:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(every_s * fps)))
    cs, i = CellSeries(), 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            cs.t.append(i / fps)
            for a in ("red", "blue"):
                box = tuple(int(v * scale) for v in cells[a])
                cs.frac[a].append(fill_fraction(f, box, a))
        i += 1
    cap.release()
    if not cs.t:
        raise OSError(f"no frames decoded from {video}")
    return cs


def zone_colours(frame: np.ndarray, zones, min_frac: float = 0.004) -> list[str | None]:
    """Colour of each target zone (x, y, r) from the CELL frame pixels around it: 'red', 'blue' or None.

    When two zones are found and both lean the same way, the redder one is red and the other blue (the two CELLs
    stand side by side, one of each colour)."""
    H, W = frame.shape[:2]
    red, blue, _ = _masks(frame)
    fr = []
    for x, y, r in zones:
        x0, x1 = int(max(0, x - r)), int(min(W, x + r))
        y0, y1 = int(max(0, y - 1.3 * r)), int(min(H, y + 0.7 * r))  # CELL frames rise above the ball row
        if x1 <= x0 or y1 <= y0:
            fr.append((0.0, 0.0))
            continue
        fr.append((float(red[y0:y1, x0:x1].mean()), float(blue[y0:y1, x0:x1].mean())))
    out = []
    for rf, bf in fr:
        if max(rf, bf) < min_frac:
            out.append(None)
        else:
            out.append("red" if rf > bf else "blue")
    if len(fr) == 2 and out[0] is not None and out[0] == out[1]:
        lean = [rf - bf for rf, bf in fr]
        out = ["red", "blue"] if lean[0] > lean[1] else ["blue", "red"]
    return out


# ------------------------------------------------------------------------------------------ learned CELL detector
CELL_NAMES = {0: "red", 1: "blue"}


def detect_cells(model, video, every_s: float = 1.0, imgsz: int = 960, conf: float = 0.3, device=None):
    """Run the CELL detector every `every_s` seconds -> [(t, [(colour, (x0, y0, x1, y1), score), ...])]."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(every_s * fps)))
    out, i = [], 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            out.append((i / fps, cells_in_frame(model, f, imgsz=imgsz, conf=conf, device=device)))
        i += 1
    cap.release()
    if not out:
        raise OSError(f"no frames decoded from {video}")
    return out


def cells_in_frame(model, frame, imgsz: int = 960, conf: float = 0.3, device=None) -> list:
    """CELLs the learned detector finds in one frame -> [(colour, (x0, y0, x1, y1), score), ...]."""
    r = model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=device)[0]
    return [(CELL_NAMES.get(int(c), "?"), tuple(float(v) for v in b), float(s))
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def parse_cell_track(raw) -> list:
    """A CELL track loaded from JSON -> [(t, [(colour, (x0, y0, x1, y1), score), ...])]. Raises on a wrong shape, so a
    damaged cache can be detected and rebuilt."""
    if not isinstance(raw, list):
        raise TypeError(f"CELL track must be a list, got {type(raw).__name__}")
    out = []
    for t, cells in raw:
        row = []
        for c, b, sc in cells:
            box = tuple(float(v) for v in b)
            if len(box) != 4:
                raise ValueError(f"CELL box needs 4 values, got {len(box)}")
            if not (box[2] > box[0] and box[3] > box[1]):
                continue  # zero or negative size: no CELL there (and it would break size-relative distances)
            row.append((str(c), box, float(sc)))
        out.append((float(t), row))
    return out


def cells_near(track, t: float, max_dt: float = 2.5, fill_dt: float = 1.1):
    """CELLs from the nearest sample (within max_dt), with a colour that sample lacks taken from the nearest sample
    within fill_dt (the neighbouring second at 1 fps). A CELL the detector missed once (recall is about 0.95) is then
    still there, but a CELL seen only further away (it may have moved or tipped since) is not borrowed."""
    out = [c for c in cells_at(track, t, max_dt) if c[0] in ("red", "blue")]
    for colour in {"red", "blue"} - {c[0] for c in out}:
        best = None
        for ts, cells in track or []:
            have = [c for c in cells if c[0] == colour]
            if have and abs(ts - t) <= fill_dt and (best is None or abs(ts - t) < best[0]):
                best = (abs(ts - t), have)
        if best:
            out += best[1]
    return out


def cells_at(track, t: float, max_dt: float = 2.5):
    """CELLs from the sample nearest t (within max_dt), else []."""
    if not track:
        return []
    k = min(range(len(track)), key=lambda j: abs(track[j][0] - t))
    return track[k][1] if abs(track[k][0] - t) <= max_dt else []
