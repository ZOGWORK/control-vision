"""Snapshots of each robot during an analysis: the frames where it is largest and sharpest, cropped around it.

Match results shows them on the robot cards so the user can recognise each robot (and, if they like, type its team
number). Crops are small JPEGs kept in the result as base64, a few per robot, at least ``MIN_GAP_S`` apart.

While the video runs, candidates are kept per online tracker slot and per ``BUCKET_S`` stretch of time, together
with the detection they came from and its bumper colour. Which robot a slot carried is only final after the
identity repair (identity.py), so ``export`` takes a ``rename`` function and picks each robot's photos from all the
candidates that turned out to be that robot: a photo never shows the robot another identity was confused with.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Callable

import numpy as np

KEEP = 4             # crops kept per robot: the best, then alternates
MIN_GAP_S = 1.5      # alternates come from different moments
CHECK_EVERY_S = 0.4  # a robot is looked at no more often than this
CROP_MAX = 240       # longest side of a stored crop, px
BUCKET_S = 10.0      # candidates are kept per slot and per this many seconds ...
PER_BUCKET = 8       # ... this many each (JPEGs, ~15 kB), so every stretch of the match and every robot keeps some
PAD = 0.12           # room around the box, as a share of its size (bumpers stay in)
UNREAD_TRUST = 0.35  # a crop whose bumper colour cannot be read counts for this share (bumpers showing win)
TOUCH_TRUST = 0.3    # a crop whose box overlaps another robot's counts for this share (two robots in the picture)
LOOK_MAX = 0.45      # a crop at least this unlike its robot's whole-match look (identity.appearance) is not it
SIZE_MAX = 1.8       # a box this many times the robot's usual box area holds two robots: no picture
LOOSE = "-"        # the slot name of robot boxes no tracker slot took


@dataclass
class Seen:
    """A robot box offered for a photo: the tracker slot that took it (or LOOSE), its box, the time, and the
    detection it came from ((frame index, detection index), for the identity repair)."""
    name: str
    box: np.ndarray
    last_t: float
    key: tuple | None = None


def sharpness(gray: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _look_distance(jpg: bytes, look: np.ndarray) -> float:
    """Appearance distance between a stored crop (the box plus PAD around it) and a robot's signature."""
    import cv2
    from .identity import appearance, appearance_distance
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return 1.0
    h, w = img.shape[:2]
    m = PAD / (1 + 2 * PAD)   # the box inside the padded crop
    inner = img[int(m * h):max(int(m * h) + 1, int((1 - m) * h)), int(m * w):max(int(m * w) + 1, int((1 - m) * w))]
    return appearance_distance(appearance(inner), look)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class RobotSnapshots:
    def __init__(self, keep: int = KEEP):
        self.keep = keep
        # (slot, bucket) -> [(score, t, jpg bytes, box, colour, key)], score without the colour trust (see export)
        self.pool: dict[tuple[str, int], list[tuple]] = {}
        self._checked: dict[str, float] = {}
        self._areas: dict[str, list[float]] = {}   # every box area seen per slot: its usual size

    def offer(self, t: float, frame: np.ndarray | None, slots) -> None:
        """Look at the robots seen in this frame (``slots``: Seen or RobotSlot-likes with name, box and last_t)."""
        if frame is None:
            return
        import cv2
        from .engine import alliance_of
        h, w = frame.shape[:2]
        here = [s for s in slots if s.box is not None and abs(s.last_t - t) <= 1e-6]
        # each slot is looked at no more often than CHECK_EVERY_S; LOOSE boxes (several robots may share that name in
        # one frame) are all looked at in a frame whose turn it is
        due = {s.name for s in here if t - self._checked.get(s.name, -1e9) >= CHECK_EVERY_S}
        for name in due:
            self._checked[name] = t
        for slot in here:
            if slot.name not in due:
                continue
            x0, y0, x1, y1 = [float(v) for v in slot.box]
            bw, bh = x1 - x0, y1 - y0
            if bw < 8 or bh < 8:
                continue
            area = bw * bh
            if slot.name != LOOSE:   # loose boxes are different robots: no usual size (export checks per robot)
                areas = self._areas.setdefault(slot.name, [])
                areas.append(area)
                usual = float(np.median(areas[-30:]))   # the last dozen seconds or so
                # A box far bigger than the robot usually is has two robots in it (they touch or overlap): no picture.
                if len(areas) >= 5 and area > 2.0 * usual:
                    continue
            kept = self.pool.setdefault((slot.name, int(t // BUCKET_S)), [])
            if len(kept) >= PER_BUCKET and area < 0.5 * min(k[0] for k in kept):
                continue  # far smaller than anything kept: not worth a look
            px, py = PAD * bw, PAD * bh
            cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
            cx1, cy1 = min(w, int(x1 + px)), min(h, int(y1 + py))
            crop = frame[cy0:cy1, cx0:cx1]
            if crop.size == 0:
                continue
            scale = CROP_MAX / max(crop.shape[:2])
            if scale < 1:
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                                  interpolation=cv2.INTER_AREA)
            sharp = sharpness(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            score = area * min(1.0, sharp / 150.0)   # big and in focus; a blurred frame counts for less
            if any(o is not slot and _iou(slot.box, o.box) > 0.05 for o in here):
                score *= TOUCH_TRUST
            if len(kept) >= PER_BUCKET and score <= min(k[0] for k in kept):
                continue
            ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            colour = alliance_of(frame, slot.box)
            box = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
            kept.append((score, t, data.tobytes(), box, colour, getattr(slot, "key", None)))
            kept.sort(key=lambda k: k[0], reverse=True)
            del kept[PER_BUCKET:]

    def candidates(self, rename: Callable | None = None, looks: dict | None = None) -> dict[str, list[tuple]]:
        """{robot: [(score, t, jpg, box)], best first}: every kept candidate under the robot it turned out to be
        (``rename(slot, t, key)`` -> name or None; None drops it), scored with the bumper colour against that robot's
        alliance (the other alliance's colour: not this robot, dropped; unreadable: counts for UNREAD_TRUST).
        With ``looks`` ({robot: identity.appearance signature over the match}), a crop that looks unlike its robot
        (LOOK_MAX or more) is dropped and the rest count less the less alike they are; a box much bigger than the
        robot's usual box (two robots in one box) is dropped."""
        out: dict[str, list[tuple]] = {}
        for (slot, _), kept in self.pool.items():
            for score, t, jpg, box, colour, key in kept:
                name = rename(slot, t, key) if rename is not None else (None if slot == LOOSE else slot)
                if name is None:
                    continue
                side = {"R": "red", "B": "blue"}.get(name[:1])
                if side and colour is not None and colour != side:
                    continue
                trust = 1.0 if colour is not None or side is None else UNREAD_TRUST
                if looks and looks.get(name) is not None:
                    d = _look_distance(jpg, looks[name])
                    if d >= LOOK_MAX:
                        continue
                    trust *= 1.0 - d / LOOK_MAX   # half as alike as the limit: counts half
                out.setdefault(name, []).append((score * trust, t, jpg, box))
        for name, items in out.items():
            areas = [(b[2] - b[0]) * (b[3] - b[1]) for _, _, _, b in items]
            usual = float(np.median(areas))
            out[name] = sorted((it for it, a in zip(items, areas) if a <= SIZE_MAX * usual),
                               key=lambda k: k[0], reverse=True)
        return out

    def picks(self, items: list[tuple]) -> list[tuple]:
        """The best moment, then the best ones at least MIN_GAP_S from every one already picked."""
        chosen = []
        for item in items:
            if all(abs(item[1] - other[1]) >= MIN_GAP_S for other in chosen):
                chosen.append(item)
                if len(chosen) == self.keep:
                    break
        return chosen

    def export(self, rename: Callable | None = None, looks: dict | None = None) -> dict[str, list[dict]]:
        """{robot: [{"t", "box", "jpg" (base64)}, ...]}, best first (``rename``, ``looks``: see ``candidates``)."""
        out = {}
        for name, items in self.candidates(rename, looks).items():
            shots = [{"t": round(float(t), 2), "box": box, "jpg": base64.b64encode(jpg).decode("ascii")}
                     for _, t, jpg, box in self.picks(items)]
            if shots:
                out[name] = shots
        return out
