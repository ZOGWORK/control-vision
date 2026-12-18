"""Read the FTC Live "CANOPY" scoreboard overlay (2026-27 streams) as a timeline.

The overlay shows, per alliance: HIVE TIPS ("N /4"), live score, and the match timer. Reading it over time gives
timestamped truth for when each alliance tipped the HIVE and when its score changed, which the engine uses to
attribute tips to robots. Layout coordinates are for a 1920x1080 frame and scale with the frame width.
Streams without this overlay return `present=False` and the engine falls back to video-only events.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np

# x0, y0, x1, y1 at 1920x1080, y relative to the top of the score band. "L"/"R" = left/right side of the overlay;
# which alliance is on which side differs per event, and the band sits at the top or bottom of the frame.
ROI = {
    "L_tips": (118, 73, 192, 131),
    "R_tips": (1708, 73, 1782, 131),
    "L_score": (650, 60, 845, 170),
    "R_score": (1075, 60, 1270, 170),
    "timer": (862, 45, 1060, 140),
}
BAND_TOPS = (75, 900)


def _colour(px) -> str | None:
    b, g, r = (int(v) for v in px)
    if r > 80 and r > 2 * g + 10 and r > 2 * b + 10:
        return "red"
    if b > 70 and b > 1.4 * g and b > 3 * r + 10:
        return "blue"
    return None


def content_view(frame: np.ndarray, flat: float = 16.0) -> np.ndarray:
    """The picture inside a frame, without flat borders: a screen recording of a stream in a window (title bar,
    side panels, letterbox bars) or a landscape stream inside a vertical phone video. Rows and columns whose pixels
    barely vary are border; what is left is the video. The whole frame when nothing is cut or what is left is too
    small to be the video."""
    import cv2
    # the mean of B, G and R per pixel, and the spread of each row and column (std = sqrt(E[x^2] - E[x]^2)); OpenCV
    # does this about 3x faster than numpy's float64 mean/std and lets other threads run meanwhile
    grey = cv2.transform(frame.astype(np.float32), np.full((1, 3), 1.0 / 3.0, np.float32))
    sq = grey * grey

    def spread(axis: int) -> np.ndarray:
        m, m2 = cv2.reduce(grey, axis, cv2.REDUCE_AVG), cv2.reduce(sq, axis, cv2.REDUCE_AVG)
        return np.sqrt(np.maximum(m2 - m * m, 0.0)).ravel()

    rows = np.flatnonzero(spread(1) > flat)
    cols = np.flatnonzero(spread(0) > flat)
    if rows.size == 0 or cols.size == 0:
        return frame
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    h, w = frame.shape[:2]
    if (y1 - y0) * (x1 - x0) >= 0.97 * h * w or x1 - x0 < 320 or (y1 - y0) * (x1 - x0) < 0.2 * h * w:
        return frame
    return frame[y0:y1, x0:x1]


def locate_overlay(frame: np.ndarray) -> tuple[int, str] | None:
    """(band top in 1080p units, alliance on the left) or None when no CANOPY overlay is visible.

    The score band is the run of rows whose far-left and far-right edge pixels are saturated red and blue
    (opposite colours). It is about 180 px tall at 1920 wide, at the top or bottom of the frame.
    """
    h, w = frame.shape[:2]
    s = w / 1920.0
    left = [_colour(frame[y, int(6 * s)]) for y in range(h)]
    right = [_colour(frame[y, w - 1 - int(6 * s)]) for y in range(h)]
    best, start, run_len = None, None, 0
    for y in range(h + 1):
        ok = y < h and left[y] and right[y] and left[y] != right[y]
        if ok and start is None:
            start = y
        if not ok and start is not None:
            if y - start > run_len:
                best, run_len = (start, left[start]), y - start
            start = None
    # The live band is about 180 px tall; the results screen after the match is red and blue edge to edge for ~650 px
    # and its HIVE row (30 / 20) was read as the final score instead of the live 36 / 28.
    if best is None or run_len < 120 * s or run_len > 300 * s:
        return None
    top = best[0] / s
    box = frame[int((top + 15) * s):int((top + 165) * s), int(880 * s):int(1040 * s)]
    if box.size == 0 or float(box.mean()) < 140:  # white timer box in the middle
        return None
    return int(round(top)), best[1]


def overlay_present(frame: np.ndarray) -> bool:
    return locate_overlay(frame) is not None


def canon_timer(tm: str | None) -> str | None:
    """OCR timer text as m:ss: "230", "02:30" and "2:30" are one reading; anything else unreadable (None)."""
    if not tm:
        return None
    if ":" in tm and not re.fullmatch(r"\d{1,2}:\d{2}", tm):
        return None  # "2:300" or "10:5" is a misread, not another time
    digits = tm.replace(":", "")
    if not digits.isdigit() or not 3 <= len(digits) <= 4:
        return None
    m, ss = int(digits[:-2]), digits[-2:]
    return f"{m}:{ss}" if int(ss) < 60 else None


@dataclass
class OverlaySample:
    t: float
    red_tips: int | None
    blue_tips: int | None
    red_score: int | None
    blue_score: int | None
    timer: str | None


FINAL_PERSIST = 2  # readings a tip at the buzzer must hold at the clip's end (final() and steps() agree on it)


@dataclass
class OverlayTimeline:
    present: bool
    samples: list[OverlaySample] = field(default_factory=list)

    def series(self, key: str) -> tuple[np.ndarray, np.ndarray]:
        pts = [(s.t, getattr(s, key)) for s in self.samples if getattr(s, key) is not None]
        if not pts:
            return np.zeros(0), np.zeros(0)
        a = np.array(pts, float)
        return a[:, 0], a[:, 1]

    def steps(self, key: str) -> list[tuple[float, int]]:
        """Times at which a counter rose, one step per level up to final(key). OCR misreads are removed with a
        running mode over 5 samples, a level counts from the first sample after which the mode stays at or above it
        for 80% of the rest of the match, and the counter never goes down (tips are not taken back live)."""
        t, v = self.series(key)
        if len(v) < 4:  # too few readings to tell a level from a misread
            return []
        vi = v.astype(int)
        mode = []
        for i in range(len(vi)):
            w = vi[max(0, i - 2): i + 3]
            vals, cnt = np.unique(w, return_counts=True)
            mode.append(int(vals[np.argmax(cnt)]))
        final = self.final(key)
        if final is None:
            return []
        mode = np.array(mode)
        out = []
        for level in range(1, final + 1):
            # first sample from which the counter is at least `level` for most of the rest of the match. A level
            # already showing at the first readable sample still counts from that sample: the CANOPY "0" often does
            # not OCR (no 0 reading in 50 of 92 counter series checked), so the first reading is usually the first
            # tip itself. Counters left up from the previous match read before the timer starts, and live_steps
            # drops those.
            for i in range(len(mode)):
                rest = mode[i:]
                if mode[i] >= level and np.mean(rest >= level) >= 0.8:
                    out.append((float(t[i]), 1))
                    break
            else:
                # a level read only in the clip's last readings (a tip at the buzzer) is too short for the running
                # mode; final() accepts it when held for the last FINAL_PERSIST readings, so the step is the first
                k = len(vi) - FINAL_PERSIST
                if k >= 0 and np.all(vi[k:] >= level):
                    out.append((float(t[k]), 1))
        return out

    def match_end(self) -> float | None:
        """Clip time when the on-screen timer reads 0:00 after counting down (end of teleop). The next readable timer
        sample must read 0:00 too (or there is none), so one misread digit mid-match does not end the match."""
        timed = [(x.t, canon_timer(x.timer)) for x in self.samples]
        timed = [(t, tm) for t, tm in timed if tm]
        seen_running = False
        for i, (t, tm) in enumerate(timed):
            if tm != "0:00":
                seen_running = True
            elif seen_running and (i + 1 == len(timed) or timed[i + 1][1] == "0:00"):
                return t
        return None

    def match_start(self) -> float | None:
        """Clip time when the timer first changes from its pre-match value (e.g. 2:30 -> 2:29). The next readable
        timer sample must differ from the pre-match value too (or there is none), so one misread during a long
        pre-match does not start the match early."""
        timed = [(x.t, canon_timer(x.timer)) for x in self.samples]
        timed = [(t, tm) for t, tm in timed if tm]
        if not timed:
            return None
        # the pre-match value is the first reading, unless that one disagrees with the next two, which agree (a misread
        # first sample). Not "the first value read twice": a clip that starts with the clock already running never
        # reads one value twice, and waiting for one dropped real tips (live tips 728 -> 716 of 786)
        i0 = 1 if len(timed) >= 3 and timed[0][1] != timed[1][1] == timed[2][1] else 0
        first = timed[i0][1]
        for i in range(i0 + 1, len(timed)):
            t, tm = timed[i]
            if tm != first and (i + 1 == len(timed) or timed[i + 1][1] != first):
                return t
        return None

    def live_steps(self, key: str, grace_s: float = 3.0) -> list[tuple[float, int]]:
        """Counter rises during play. Rises after the final whistle are referee score entry (no shot time), and
        rises before the timer starts are leftovers from the previous match or a scoreboard reset."""
        start, end = self.match_start(), self.match_end()
        return [s for s in self.steps(key)
                if (end is None or s[0] <= end + grace_s) and (start is None or s[0] >= start - grace_s)]

    def final(self, key: str, persist: int | None = None) -> int | None:
        """Last value of a counter. Tips: the mode of the last 8 readings, or a higher value held for the last
        `persist` readings (a tip at the buzzer is only on screen for the clip's last seconds; 2 and 3 give the same
        result on all 786 alliance series checked). Scores: median of the last 3 readings."""
        t, v = self.series(key)
        if len(v) == 0:
            return None
        if key.endswith("_score"):  # median of the last 3 readings: follows late scoring, drops one misread
            return int(np.median(v[-3:])) if len(v) >= 3 else int(v[-1])
        persist = persist or FINAL_PERSIST
        tail = v[-min(len(v), 8):]
        vals, counts = np.unique(tail, return_counts=True)
        mode = int(vals[np.argmax(counts)])
        last = v[-persist:]
        if len(v) >= persist and np.all(last == last[0]) and int(last[0]) > mode:
            return int(last[0])  # a tip in the final seconds, held to the end of the clip (same rule as steps())
        return mode


class OverlayReader:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.ocr = RapidOCR()

    def _read(self, frame: np.ndarray, key: str, top: int, digits_only: bool = True, roi=None) -> str | None:
        import cv2
        h, w = frame.shape[:2]
        s = w / 1920.0
        x0, y0, x1, y1 = (roi or ROI)[key]
        x0, y0, x1, y1 = int(x0 * s), int((y0 + top) * s), int(x1 * s), int((y1 + top) * s)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        crop = cv2.resize(crop, None, fx=2.0 / max(s, 0.5), fy=2.0 / max(s, 0.5), interpolation=cv2.INTER_CUBIC)
        crop = cv2.copyMakeBorder(crop, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
        res, _ = self.ocr(crop, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return None
        text, conf = res[0][0], float(res[0][1])
        if conf < 0.6:
            return None
        if digits_only:
            text = re.sub(r"\D", "", text)
        return text or None

    def _tip_boxes(self, frame: np.ndarray, top: int) -> dict[str, tuple[int, int, int, int]]:
        """The tip counter is a small white square (one digit) beside the HIVE icon; its x position changes
        with the panel state (endgame adds counters), so find it as a white blob of the right size."""
        import cv2
        h, w = frame.shape[:2]
        s = w / 1920.0
        y0, y1 = int((top + 55) * s), int((top + 150) * s)
        band = frame[y0:y1]
        white = (band.min(axis=2) > 190).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(white, 8)
        out = {}
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (28 * s <= bw <= 66 * s and 38 * s <= bh <= 75 * s and area > 0.45 * bw * bh):
                continue
            side = "L" if x + bw / 2 < w * 0.35 else "R" if x + bw / 2 > w * 0.65 else None
            if side and side not in out:
                out[side] = (int(x / s), int((y + y0) / s) - top, int((x + bw) / s), int((y + bh + y0) / s) - top)
        return out

    def sample(self, frame: np.ndarray, t: float, top: int, left: str) -> OverlaySample:
        boxes = self._tip_boxes(frame, top)
        # this frame's tip boxes in a local copy: readers sampling concurrently must not see each other's boxes
        roi = {**ROI, **{f"{side}_tips_dyn": boxes.get(side, (0, 0, 0, 0)) for side in ("L", "R")}}

        def num(key, maxlen):
            if key.endswith("_tips"):
                key = key + "_dyn"
                if roi[key][2] == 0:
                    return None
            v = self._read(frame, key, top, roi=roi)
            if v is None or len(v) > maxlen:
                return None
            return int(v)
        tm = self._read(frame, "timer", top, digits_only=False, roi=roi)
        tm = canon_timer(re.sub(r"[^0-9:]", "", tm or ""))
        lt, rt, ls, rs = num("L_tips", 2), num("R_tips", 2), num("L_score", 3), num("R_score", 3)
        if left == "red":
            return OverlaySample(t, lt, rt, ls, rs, tm)
        return OverlaySample(t, rt, lt, rs, ls, tm)


def read_overlay(video, every_s: float = 1.0, start_s: float = 0.0, end_s: float | None = None) -> OverlayTimeline:
    from .detect import iter_frames, video_fps
    fps = video_fps(video)
    stride = max(1, int(round(every_s * fps)))
    reader = None
    tl = OverlayTimeline(False)
    seen = hits = 0
    for _, t, frame in iter_frames(video, stride, start_s, end_s):
        seen += 1
        loc = locate_overlay(frame)
        if loc is None:
            continue
        hits += 1
        if reader is None:
            reader = OverlayReader()
        tl.samples.append(reader.sample(frame, t, *loc))
    tl.present = hits >= max(5, 0.3 * seen)
    return tl


# ------------------------------------------------------------------------- each robot's LEAVE and AUTO PARK
# After AUTO the scorekeeper marks, for each robot, LEAVE (the robot icon row) and AUTO PARK (the "P" row) with a
# tick or a cross in a white box at each end of the band; the first column is the alliance's first team (station 1),
# whose number is the upper of the two in the team list. 1920-wide band coordinates, y from the band top.
MARK_BOX = {"L": (65, 50, 165, 150), "R": (1805, 50, 1905, 150)}
MARK_COLS = {"L": (95, 137), "R": (1833, 1877)}
MARK_ROWS = {"leave": 73, "park": 126}
MARK_HALF = 18
TEAM_ROI = {"L_team1": (505, 28, 650, 92), "L_team2": (505, 106, 650, 170),
            "R_team1": (1275, 28, 1420, 92), "R_team2": (1275, 106, 1420, 170)}


def _mark(cell: np.ndarray) -> bool | None:
    """A tick (True), a cross (False) or nothing (None) in a grey cell of the white box: dark strokes on white. A
    tick leaves the top-left and bottom-right corners empty; a cross reaches all four."""
    dark = cell < 110
    if dark.size == 0 or dark.mean() < 0.04:
        return None
    h, w = dark.shape
    tl, br = dark[: h // 3, : w // 3].mean(), dark[2 * h // 3:, 2 * w // 3:].mean()
    if tl < 0.05 and br < 0.05:
        return True
    if tl >= 0.05 and br >= 0.05:
        return False
    return None


def robot_marks(frame: np.ndarray, top: int, left: str) -> dict:
    """{'red' | 'blue': {'leave': [robot 1, robot 2], 'park': [...]} with True / False / None per mark, or None when
    that alliance's box is not shown (before the scorekeeper enters AUTO)}. `top` and `left` from locate_overlay."""
    import cv2
    s = frame.shape[1] / 1920.0
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    out = {}
    for side, colour in (("L", left), ("R", "blue" if left == "red" else "red")):
        x0, y0, x1, y1 = MARK_BOX[side]
        box = g[int((top + y0) * s):int((top + y1) * s), int(x0 * s):int(x1 * s)]
        if box.size == 0 or (box > 170).mean() < 0.55:
            out[colour] = None
            continue
        out[colour] = {row: [_mark(g[int((top + ry - MARK_HALF) * s):int((top + ry + MARK_HALF) * s),
                                     int((cx - MARK_HALF) * s):int((cx + MARK_HALF) * s)]) for cx in MARK_COLS[side]]
                       for row, ry in MARK_ROWS.items()}
    return out


def _majority(values: list) -> bool | None:
    seen = [v for v in values if v is not None]
    if not seen:
        return None
    yes = sum(seen)
    return None if yes * 2 == len(seen) else yes * 2 > len(seen)


def _plurality(values: list):
    """The value read most often, or None when nothing was read or the top count is tied (a guess otherwise)."""
    if not values:
        return None
    counts = sorted(((values.count(v), v) for v in set(values)), reverse=True)
    return None if len(counts) > 1 and counts[0][0] == counts[1][0] else counts[0][1]


def team_numbers(reader, frame: np.ndarray, top: int, left: str) -> dict:
    """The overlay's team numbers {'red' | 'blue': [station 1, station 2]} (None where unreadable), read with an
    OverlayReader."""
    roi = {**ROI, **TEAM_ROI}
    out = {}
    for side, colour in (("L", left), ("R", "blue" if left == "red" else "red")):
        nums = []
        for i in (1, 2):
            v = reader._read(frame, f"{side}_team{i}", top, roi=roi)
            nums.append(int(v) if v and v.isdigit() and len(v) <= 6 else None)
        out[colour] = nums
    return out


def summarize_marks(reads: list, auto_end: float, end: float) -> dict | None:
    """Each robot's LEAVE and AUTO PARK from overlay readings [(t, robot_marks(...), team_numbers(...) or None)]:
    the majority per mark over the readings from the last 30 s of the match (by then AUTO has been entered; a
    reading after the buzzer counts up to 5 s), team numbers by majority over every reading that has them. None when no reading there shows marks.

    -> {'source': 'overlay', 'frames': n, 'red': {'teams': [n | None, n | None], 'leave': [bool | None, ...],
        'park': [...], 'leave_count': n, 'park_count': n} | None, 'blue': {...}}"""
    t0 = max(auto_end + 15.0, end - 30.0)
    use = [(m, tm) for t, m, tm in reads if t0 <= t <= end + 5.0 and m and any(m.values())]
    if not use:
        return None
    out = {"source": "overlay", "frames": len(use)}
    for a in ("red", "blue"):
        shown = [m[a] for m, _ in use if m.get(a)]
        if not shown:
            out[a] = None
            continue
        res = {row: [_majority([m[row][i] for m in shown]) for i in (0, 1)] for row in MARK_ROWS}
        # team numbers do not change in a match: from every reading that has them, not only the last 30 s
        nums = [[tm[a][i] for _, _, tm in reads if tm and tm.get(a) and tm[a][i] is not None] for i in (0, 1)]
        res["teams"] = [_plurality(v) for v in nums]
        res["leave_count"] = sum(1 for v in res["leave"] if v)
        res["park_count"] = sum(1 for v in res["park"] if v)
        out[a] = res
    return out


def read_auto_marks(video, auto_end: float, end: float, reader=None, count: int = 7) -> dict | None:
    """`summarize_marks` from `count` frames read over the last 30 s of the match (the analysis reads the marks
    on its own overlay samples instead; this is for a video on its own). Team numbers when `reader` is given."""
    import cv2
    t0 = max(auto_end + 15.0, end - 30.0)
    times = np.linspace(t0, end - 1.0, count) if end - 1.0 > t0 else [end - 1.0]
    cap = cv2.VideoCapture(str(video))
    reads = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
            ok, frame = cap.read()
            if not ok:
                continue
            loc = locate_overlay(frame)
            if loc is None:
                continue
            marks = robot_marks(frame, *loc)
            shown = any(marks.values())   # like the analysis: team numbers only once the marks are shown
            teams = (team_numbers(reader, frame, *loc)
                     if reader is not None and shown and sum(1 for r in reads if r[2] is not None) < 3 else None)
            reads.append((float(t), marks, teams))
    finally:
        cap.release()
    return summarize_marks(reads, auto_end, end)
