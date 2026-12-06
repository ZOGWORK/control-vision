"""COUNT: what happened in a BIOBUZZ match, per alliance, from the detector's boxes over time.

Inputs are the outputs the analysis already makes for one match video:
- detections per frame (robots and balls, `detect.FrameDetections`),
- the CELL track (red and blue CELL boxes, about one sample a second, `hive.detect_cells`),
- CELL readings: for each CELL sample, how much of the upward CELL's ball band is ball-coloured
  (`cell_reading`, measured on the frame or on a saved CELL crop),
- optionally the score overlay timeline, used only for the match clock (start and end), never for counts.

Counts produced (per alliance unless said):
- balls in the upward CELL over time, and at the end of the match (scored 2 each);
- HIVE TIPs, from the upward CELL emptying (a tip dumps it), split into AUTO and TELEOP by the match clock;
- balls to tip: the CELL's level before each tip, and how far below that level it is now;
- LEAVE: robots that moved more than one robot length during AUTO.
Shots, intakes, balls held per robot and tips per robot come from the existing engine and report
(`report.build_report`) and are passed through by `count_match`.

PARK needs the loading zones, which need a calibrated field; it is reported as not counted here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

AUTO_S = 30.0         # Manual: 30 s AUTO
TRANSITION_S = 8.0    # 8 s AUTO-to-TELEOP transition
TELEOP_S = 120.0      # 120 s TELEOP
MATCH_S = AUTO_S + TRANSITION_S + TELEOP_S   # 158 s on a continuous video timeline

# CELL reading -> balls. `area` is the ball-coloured area in the CELL's ball band divided by the CELL box width
# squared (so it does not depend on how big the CELL is on screen). One ball covers about BALL_AREA of that; fitted
# on training competitions against the official end-of-match counts (see docs/COUNT_SCORE.md).
BALL_AREA = 0.010
BAND = 0.55           # the lower part of the CELL box where settled balls sit


@dataclass
class MatchClock:
    """Video times of the match start and end. AUTO ends at start + 30 s, TELEOP starts at start + 38 s."""
    start: float
    end: float

    @property
    def auto_end(self) -> float:
        return self.start + AUTO_S

    @property
    def teleop_start(self) -> float:
        return self.start + AUTO_S + TRANSITION_S

    def period(self, t: float, grace: float = 2.0) -> str:
        """'pre', 'auto', 'transition', 'teleop' or 'post' for video time t (grace for events judged at rest)."""
        if t < self.start - grace:
            return "pre"
        if t <= self.auto_end + grace:
            return "auto"
        if t < self.teleop_start:
            return "transition"
        if t <= self.end + grace:
            return "teleop"
        return "post"

    @classmethod
    def from_overlay(cls, overlay, duration: float | None = None) -> "MatchClock | None":
        """From the overlay's timer: the start and end it reads, or one of them plus the fixed match length."""
        if overlay is None:
            return None
        start, end = overlay.match_start(), overlay.match_end()
        if start is not None and end is not None and 140 <= end - start <= 175:
            return cls(start, end)
        if end is not None:
            return cls(max(0.0, end - MATCH_S), end)
        if start is not None:
            return cls(start, start + MATCH_S)
        return None


# ------------------------------------------------------------------------------------------------- CELL readings
def upward_cells(row) -> dict:
    """{'red': box, 'blue': box}: the upward CELL of each colour in one CELL sample. The HIVE holds two CELLs per
    alliance, one above the other; the upward (scoring) one is the higher, so the box with the smallest centre y."""
    out = {}
    for colour, box, _score in row:
        if colour not in ("red", "blue"):
            continue
        cy = (box[1] + box[3]) / 2
        if colour not in out or cy < (out[colour][1] + out[colour][3]) / 2:
            out[colour] = tuple(float(v) for v in box)
    return out


def ball_masks(bgr: np.ndarray) -> dict:
    """Pixel masks of ball colours: yellow POLLEN, red and blue NECTAR (HSV thresholds shared with hive.py)."""
    from .hive import _masks
    red, blue, yellow = _masks(bgr)
    return {"yellow": yellow, "red": red, "blue": blue}


def cell_reading(image: np.ndarray, box, colour: str, origin=(0.0, 0.0), band: float = BAND) -> float | None:
    """Ball-coloured area in the CELL's ball band / box width squared. `image` is the frame (origin 0, 0) or a crop
    whose top-left is at `origin` in frame pixels. POLLEN counts in either CELL; the other alliance's NECTAR counts
    too. NECTAR of the CELL's own colour looks like the CELL frame and is not seen (a known undercount).
    None when the band is not in the image (CELL cut off by the frame edge)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w = x1 - x0
    if w <= 4 or y1 <= y0:
        return None
    by0 = y1 - band * (y1 - y0)
    ox, oy = origin
    X0, X1 = int(round(x0 - ox)), int(round(x1 - ox))
    Y0, Y1 = int(round(by0 - oy)), int(round(y1 - oy))
    H, W = image.shape[:2]
    if X0 < 0 or Y0 < 0 or X1 > W or Y1 > H or X1 - X0 < 4 or Y1 - Y0 < 4:
        return None
    m = ball_masks(image[Y0:Y1, X0:X1])
    balls = m["yellow"] | (m["blue"] if colour == "red" else m["red"])
    return float(balls.sum()) / (w * w)


def balls_from_reading(reading: float | None, ball_area: float = BALL_AREA) -> float | None:
    return None if reading is None else reading / ball_area


def balls_in_box(boxes: np.ndarray, classes: np.ndarray, scores: np.ndarray, box, conf: float = 0.25) -> int:
    """Ball detections whose centre is inside the CELL box (the detector's own count of balls in the CELL)."""
    from .detect import BALL_CLASSES
    if len(boxes) == 0:
        return 0
    x0, y0, x1, y1 = box
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    keep = np.isin(classes, BALL_CLASSES) & (scores >= conf) & (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    return int(keep.sum())


def det_cell_series(npz_path, cell_track, conf: float = 0.25, half_window: float = 0.5) -> "CellSeries":
    """Balls in each upward CELL counted from saved detections (`detect.save_detections` .npz): at each CELL sample,
    the median over the frames within `half_window` seconds of the ball boxes inside the upward CELL box. Works on
    the batch caches without the video."""
    z = np.load(npz_path)
    arr, frames = z["boxes"], z["frames"]
    order = np.argsort(arr[:, 0], kind="stable")
    arr = arr[order]
    idx = arr[:, 0].astype(np.int64)
    s = CellSeries()
    if len(frames) == 0:
        return s
    ft = frames[:, 1]
    for t, row in cell_track or []:
        up = upward_cells(row)
        if not up:
            continue
        near = frames[(ft >= t - half_window) & (ft <= t + half_window), 0]
        if len(near) == 0:
            continue
        per = {c: [] for c in up}
        for fi in near:
            lo, hi = np.searchsorted(idx, fi), np.searchsorted(idx, fi, side="right")
            a = arr[lo:hi]
            for colour, box in up.items():
                per[colour].append(balls_in_box(a[:, 1:5], a[:, 6].astype(int), a[:, 5], box, conf))
        for colour, v in per.items():
            s.add(colour, t, float(np.median(v)))
    return s


@dataclass
class CellSeries:
    """Balls in each upward CELL over time: {'red': [(t, balls)], 'blue': [...]} (balls is a float estimate)."""
    points: dict = field(default_factory=lambda: {"red": [], "blue": []})

    def add(self, colour: str, t: float, balls: float | None) -> None:
        if balls is not None:
            self.points[colour].append((float(t), float(balls)))

    def smoothed(self, colour: str, k: int = 3) -> list[tuple[float, float]]:
        """Running median over k samples (one CELL sample a second): one-off occlusions and misreads drop out."""
        pts = sorted(self.points.get(colour, []))
        if not pts:
            return []
        v = np.array([p[1] for p in pts])
        h = k // 2
        return [(pts[i][0], float(np.median(v[max(0, i - h):i + h + 1]))) for i in range(len(pts))]

    def at(self, colour: str, t0: float, t1: float) -> float | None:
        """Median count over the samples in [t0, t1]."""
        v = [b for t, b in self.points.get(colour, []) if t0 <= t <= t1]
        return float(np.median(v)) if v else None


def end_count(series: CellSeries, colour: str, clock: MatchClock | None, last_t: float | None = None,
              before: float = 1.0, after: float = 6.0) -> int | None:
    """Balls left in the upward CELL at the end: median over [end - before, end + after] (the CELL is judged once
    things come to rest; broadcasts often cut away a few seconds after the buzzer, so the window is short). Without a
    clock, the last `after + before` seconds of CELL samples."""
    if clock is not None:
        n = series.at(colour, clock.end - before, clock.end + after)
    else:
        pts = series.points.get(colour, [])
        if not pts:
            return None
        t_last = last_t if last_t is not None else max(t for t, _ in pts)
        n = series.at(colour, t_last - before - after, t_last)
    return None if n is None else int(round(n))


def detect_tips(series: CellSeries, colour: str, clock: MatchClock | None = None, min_before: float = 2.5,
                max_after: float = 1.0, window: float = 3.0, gap: float = 4.0) -> list[dict]:
    """HIVE TIPs of one alliance from its upward CELL emptying: the count over the `window` seconds before is at
    least `min_before` and over the `window` seconds after at most `max_after`. One tip per `gap` seconds at most.
    Each tip: {'t', 'level' (balls before), 'period'}; only tips during the match (with a clock) are kept."""
    pts = sorted(series.points.get(colour, []))
    if len(pts) < 4:
        return []
    t = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    tips, last = [], -1e9
    for i in range(1, len(t)):
        b = v[(t >= t[i] - window) & (t < t[i])]
        a = v[(t >= t[i]) & (t <= t[i] + window)]
        if len(b) < 2 or len(a) < 2:
            continue
        before, after = float(np.median(b)), float(np.median(a))
        if before >= min_before and after <= max_after and v[i] <= max_after and t[i] - last >= gap:
            period = clock.period(t[i]) if clock else "unknown"
            if clock and period in ("pre", "post"):
                continue
            tips.append({"t": round(float(t[i]), 2), "level": round(before, 1), "period": period})
            last = t[i]
    return tips


# ---------------------------------------------------------------------------------------- TIPs from HIVE pose
def pose(row, colour: str) -> tuple[float, float, float] | None:
    """One alliance's HIVE pose in one CELL sample: (number of CELL boxes of its colour, capped at 2; upward box
    centre y / its width; upward box height / width). A HIVE TIP turns the two-CELL assembly over, so the pose jumps
    between two stable values: on a side camera one state shows both CELLs stacked and the other one merged box; on
    a camera that crops the top of the HIVE, the upward CELL's box shrinks to its visible bottom."""
    boxes = [b for c, b, _ in row if c == colour]
    if not boxes:
        return None
    up = min(boxes, key=lambda b: (b[1] + b[3]) / 2)
    w = max(1.0, up[2] - up[0])
    return (float(min(2, len(boxes))), (up[1] + up[3]) / 2 / w, (up[3] - up[1]) / w)


# One unit of pose change: 0.15 CELL widths in the upward box's centre height or in its height. The box count is
# left out (infinite scale): on far cameras the lower CELL's box flickers in and out of detection, which faked tips.
# Chosen on the "dev" third of 126 competitions (tip_eval.py; see docs/COUNT_SCORE.md).
POSE_SCALE = (float("inf"), 0.15, 0.15)


def pose_changes(cell_track, colour: str, window: int = 3, threshold: float = 1.0, gap: float = 4.0) -> list[dict]:
    """Times the alliance's HIVE pose changes and stays changed: at each CELL sample, the median pose of the
    `window` samples before against the `window` samples after (from this one), in POSE_SCALE units; local maxima at
    or above `threshold`, at least `gap` seconds apart. -> [{'t', 'score'}]."""
    pts = [(t, pose(row, colour)) for t, row in cell_track or []]
    pts = [(t, p) for t, p in pts if p is not None]
    if len(pts) < 2 * window:
        return []
    t = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts]) / np.array(POSE_SCALE)
    score = np.zeros(len(t))
    for i in range(window, len(t) - window + 1):
        before = np.median(v[i - window:i], axis=0)
        after = np.median(v[i:i + window], axis=0)
        score[i] = float(np.abs(after - before).sum())
    out = []
    for i in np.argsort(-score):
        if score[i] < threshold:
            break
        if all(abs(t[i] - o["t"]) >= gap for o in out):
            out.append({"t": round(float(t[i]), 2), "score": round(float(score[i]), 2)})
    return sorted(out, key=lambda o: o["t"])


def detect_tips_pose(cell_track, colour: str, clock: MatchClock | None = None, other: list[dict] | None = None,
                     same_time: float = 1.5, **kw) -> list[dict]:
    """HIVE TIPs of one alliance from pose changes during the match. A change that the other alliance's HIVE shows
    within `same_time` seconds is taken as the camera moving or cutting (both poses change together) and dropped.
    Each tip: {'t', 'score', 'period'}."""
    mine = pose_changes(cell_track, colour, **kw)
    theirs = other if other is not None else pose_changes(cell_track, "blue" if colour == "red" else "red", **kw)
    tips = []
    for c in mine:
        if any(abs(c["t"] - o["t"]) <= same_time for o in theirs):
            continue
        period = clock.period(c["t"]) if clock else "unknown"
        if clock and period in ("pre", "post"):
            continue
        tips.append({**c, "period": period})
    return tips


def stable_poses(cell_track, colour: str, hold: float = 5.0, tol: float = 0.6, smooth: int = 5) -> list[dict]:
    """The alliance's HIVE pose as a list of stable stretches: samples are smoothed (running median of `smooth`),
    grouped while they stay within `tol` (POSE_SCALE units) of the stretch's first sample, and stretches shorter than
    `hold` seconds (robots passing in front, the CELL moving mid-tip, a camera cut) are dropped.
    -> [{'t0', 't1', 'pose'}] in time order."""
    pts = [(t, pose(row, colour)) for t, row in cell_track or []]
    pts = [(t, p) for t, p in pts if p is not None]
    if not pts:
        return []
    t = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts]) / np.array(POSE_SCALE)
    h = smooth // 2
    sm = np.array([np.median(v[max(0, i - h):i + h + 1], axis=0) for i in range(len(v))])
    runs, start = [], 0
    for i in range(1, len(sm) + 1):
        if i == len(sm) or np.abs(sm[i] - sm[start]).sum() > tol:
            runs.append((start, i))
            start = i
    out = []
    for a, b in runs:
        if t[b - 1] - t[a] >= hold:
            out.append({"t0": float(t[a]), "t1": float(t[b - 1]), "pose": np.median(sm[a:b], axis=0)})
    return out


def detect_tips_stable(cell_track, colour: str, clock: MatchClock | None = None, threshold: float = 0.8,
                       same_time: float = 2.0, **kw) -> list[dict]:
    """HIVE TIPs as changes between consecutive stable poses (`stable_poses`) of at least `threshold`, timed between
    the end of the old pose and the start of the new one. A change the other alliance's HIVE makes at the same time (within `same_time` s) is the
    camera, not a tip. Each tip: {'t', 'score', 'period'}."""
    def changes(c):
        st = stable_poses(cell_track, c, **kw)
        return [{"t": round((st[k - 1]["t1"] + st[k]["t0"]) / 2, 2), "score": round(float(np.abs(st[k]["pose"] - st[k - 1]["pose"]).sum()), 2)}
                for k in range(1, len(st)) if np.abs(st[k]["pose"] - st[k - 1]["pose"]).sum() >= threshold]
    mine, theirs = changes(colour), changes("blue" if colour == "red" else "red")
    tips = []
    for c in mine:
        if any(abs(c["t"] - o["t"]) <= same_time for o in theirs):
            continue
        period = clock.period(c["t"]) if clock else "unknown"
        if clock and period in ("pre", "post"):
            continue
        tips.append({**c, "period": period})
    return tips


def balls_to_tip(levels: list[float], now: float | None, default: float = 6.0) -> dict:
    """How many more balls until the CELL tips: the median level seen before this match's tips (the measured tip
    level; `default` until a tip has been seen), minus the balls in the CELL now."""
    level = float(np.median(levels)) if levels else default
    return {"tip_level": round(level, 1), "measured": bool(levels),
            "to_tip": None if now is None else max(0, int(round(level - now)))}


# ----------------------------------------------------------------------------------------------------- LEAVE
def leave_counts(dets, clock: MatchClock, conf: float = 0.4, near: float = 1.0) -> dict:
    """Robots that left their start: each robot box seen in the first second of AUTO with no robot box within `near`
    robot sizes of it in the last two seconds of AUTO. Alliance from the box's bumper colour where it was read
    (`colour` 1 red, 2 blue), else 'unknown'. -> {'red': n, 'blue': n, 'unknown': n, 'robots_at_start': n}."""
    from .detect import ROBOT

    def boxes(t0, t1):
        out = []
        for d in dets:
            if t0 <= d.t <= t1:
                out.append([(d.boxes[k], int(d.colour[k]) if d.colour is not None else 0)
                            for k in d.of(ROBOT) if d.scores[k] >= conf])
        return out

    start = boxes(clock.start, clock.start + 1.0)
    end = boxes(clock.auto_end - 2.0, clock.auto_end)
    res = {"red": 0, "blue": 0, "unknown": 0, "robots_at_start": 0}
    if not start or not end:
        return res
    first = max(start, key=len)   # the start frame that sees most robots
    late = [b for frame in end for b, _ in frame]
    res["robots_at_start"] = len(first)
    for box, colour in first:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = max(box[2] - box[0], box[3] - box[1])
        stayed = any(np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) < near * size for b in late)
        if not stayed:
            res[{1: "red", 2: "blue"}.get(colour, "unknown")] += 1
    return res


# ------------------------------------------------------------------------------------------ ball trajectories
def shot_counts(shots: list[dict], clock: MatchClock | None = None) -> dict:
    """Per alliance: shots, made and missed (all and per period), the share of shots with a launching robot, the
    release points [x, y] and the median launch speed (ft/s) and angle. `shots` are the result's shot dicts (path,
    launch, outcome 'made' / 'missed' / 'unknown'). Checked against official HIVE points in scripts/analytics/
    shot_eval.py (made shots per alliance: correlation 0.72 on 94 test competitions)."""
    out = {}
    for colour in ("red", "blue"):
        mine = [s for s in shots if s.get("alliance") == colour]
        by_period: dict[str, dict] = {}
        for s in mine:
            p = clock.period(s["t"]) if clock is not None else "match"
            d = by_period.setdefault(p, {"shots": 0, "made": 0, "missed": 0})
            d["shots"] += 1
            if s.get("outcome") in ("made", "missed"):
                d[s["outcome"]] += 1
        speeds = [s["speed_fps"] for s in mine if s.get("speed_fps")]
        angles = [s["angle_deg"] for s in mine if s.get("angle_deg") is not None]
        out[colour] = {"shots": len(mine), "made": sum(s.get("outcome") == "made" for s in mine),
                       "missed": sum(s.get("outcome") == "missed" for s in mine),
                       "with_robot": sum(s.get("robot") is not None for s in mine),
                       "by_period": by_period,
                       "release_points": [list(s["launch"][:2]) for s in mine if s.get("launch")],
                       "median_speed_fps": round(float(np.median(speeds)), 1) if speeds else None,
                       "median_angle_deg": round(float(np.median(angles)), 1) if angles else None}
    return out


# ------------------------------------------------------------------------------------------------ whole match
TIP_PARAMS = {"hold": 5.0, "tol": 0.6, "threshold": 0.8, "same_time": 2.0}


def count_match(cell_series: CellSeries, clock: MatchClock | None, dets=None, report: dict | None = None,
                last_t: float | None = None, cell_track=None, tip_params: dict | None = None) -> dict:
    """Every count for one match. With the CELL track, TIPs come from HIVE pose changes (`detect_tips_stable`),
    else from the upward CELL emptying (`detect_tips`). `report` is `report.build_report` output (or a saved
    report): its per-robot shots, intakes, balls held and tips are passed through."""
    out = {"clock": None if clock is None else {"start": round(clock.start, 2), "end": round(clock.end, 2)},
           "alliances": {}, "robots": {}, "tip_source": "hive pose" if cell_track else "cell emptying"}
    tp = {**TIP_PARAMS, **(tip_params or {})}
    for colour in ("red", "blue"):
        if cell_track:
            tips = detect_tips_stable(cell_track, colour, clock, **tp)
            sm = cell_series.smoothed(colour)
            for x in tips:   # the CELL's level just before the tip (for balls to tip)
                before = [b for t, b in sm if x["t"] - 4 <= t < x["t"] - 1]
                x["level"] = round(max(before), 1) if before else None
        else:
            tips = detect_tips(cell_series, colour, clock)
        end_n = end_count(cell_series, colour, clock, last_t)
        sm = cell_series.smoothed(colour)
        now = sm[-1][1] if sm else None
        out["alliances"][colour] = {
            "cell_end": end_n,
            "cell_series": [(round(t, 2), round(b, 1)) for t, b in sm],
            "tips": tips,
            "auto_tips": sum(1 for x in tips if x["period"] == "auto"),
            "teleop_tips": sum(1 for x in tips if x["period"] not in ("auto",)),
            "balls_to_tip": balls_to_tip([x["level"] for x in tips if x.get("level")], now),
            "park": None,   # needs the loading zones (a calibrated field)
        }
    if dets is not None and clock is not None:
        lv = leave_counts(dets, clock)
        out["leave"] = lv
        for colour in ("red", "blue"):
            out["alliances"][colour]["leave"] = lv[colour]
    if report:
        for name, r in (report.get("robots") or {}).items():
            out["robots"][name] = {k: r.get(k) for k in ("alliance", "shots", "hive_shots", "intakes",
                                                         "pollen_collected", "nectar_collected", "tips")}
            held = r.get("held") or {}
            out["robots"][name]["held_end"] = held.get("end_held")
            out["robots"][name]["held_max"] = held.get("max_held")
    return out
