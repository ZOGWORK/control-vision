"""Snapshots of each robot during an analysis: the frames where it is largest and sharpest, cropped around it.

Match results shows them on the robot cards so the user can recognise each robot (and, if they like, type its team
number). Crops are small JPEGs kept in the result as base64, a few per robot, at least ``MIN_GAP_S`` apart."""
from __future__ import annotations

import base64

import numpy as np

KEEP = 4             # crops kept per robot: the best, then alternates
MIN_GAP_S = 1.5      # alternates come from different moments
CHECK_EVERY_S = 0.4  # a robot is looked at no more often than this
CROP_MAX = 240       # longest side of a stored crop, px
POOL = 24            # candidates kept per robot while the video runs; the crops are picked from these at the end
PAD = 0.12           # room around the box, as a share of its size (bumpers stay in)


def sharpness(gray: np.ndarray) -> float:
    import cv2
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class RobotSnapshots:
    def __init__(self, keep: int = KEEP):
        self.keep = keep
        self.best: dict[str, list[tuple[float, float, np.ndarray, list]]] = {}   # name -> [(score, t, crop, box)]
        self._checked: dict[str, float] = {}
        self._areas: dict[str, list[float]] = {}   # every box area seen per robot: its usual size

    def offer(self, t: float, frame: np.ndarray | None, slots) -> None:
        """Look at the robots seen in this frame (``slots``: RobotSlot-likes with name, box and last_t)."""
        if frame is None:
            return
        import cv2
        h, w = frame.shape[:2]
        for slot in slots:
            if slot.box is None or abs(slot.last_t - t) > 1e-6:
                continue
            if t - self._checked.get(slot.name, -1e9) < CHECK_EVERY_S:
                continue
            self._checked[slot.name] = t
            x0, y0, x1, y1 = [float(v) for v in slot.box]
            bw, bh = x1 - x0, y1 - y0
            if bw < 8 or bh < 8:
                continue
            kept = self.best.setdefault(slot.name, [])
            area = bw * bh
            areas = self._areas.setdefault(slot.name, [])
            areas.append(area)
            usual = float(np.median(areas[-30:]))   # the last dozen seconds or so
            # A box far bigger than the robot usually is has two robots in it (they touch or overlap): no picture.
            if len(areas) >= 5 and area > 2.0 * usual:
                continue
            if len(kept) >= POOL and area < 0.5 * min(k[0] for k in kept):
                continue  # far smaller than anything kept: not worth a look
            # The bumpers should show the slot's own alliance in this box: the other colour is not this robot (or
            # not only it); no readable colour counts for a third, so a picture with the bumpers showing wins.
            from .engine import alliance_of
            colour = alliance_of(frame, slot.box) if getattr(slot, "alliance", None) else None
            if colour is not None and colour != slot.alliance:
                continue
            trust = 1.0 if colour is not None or not getattr(slot, "alliance", None) else 0.35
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
            score = area * min(1.0, sharp / 150.0) * trust   # big and in focus; a blurred frame counts for less
            self._add(kept, (score, t, crop.copy(), [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]))

    @staticmethod
    def _add(kept: list, item) -> None:
        kept.append(item)
        kept.sort(key=lambda k: k[0], reverse=True)
        del kept[POOL:]

    def picks(self, name: str) -> list:
        """The best moment, then the best ones at least MIN_GAP_S from every one already picked."""
        chosen = []
        for item in self.best.get(name, []):
            if all(abs(item[1] - other[1]) >= MIN_GAP_S for other in chosen):
                chosen.append(item)
                if len(chosen) == self.keep:
                    break
        return chosen

    def export(self) -> dict[str, list[dict]]:
        """{robot: [{"t", "box", "jpg" (base64)}, ...]}, best first."""
        import cv2
        out = {}
        for name in self.best:
            shots = []
            for score, t, crop, box in self.picks(name):
                ok, data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    shots.append({"t": round(float(t), 2), "box": box,
                                  "jpg": base64.b64encode(data.tobytes()).decode("ascii")})
            if shots:
                out[name] = shots
        return out
