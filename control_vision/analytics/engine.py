"""Online match-analytics engine: robots, balls, shots, intakes, held counts.

Input is a stream of `FrameDetections` (see detect.py). Every stage only looks at the past, so the same engine runs
on a recorded clip or on a live feed; `finish()` closes open tracks at the end of a recording.

Model of the game used here (BIOBUZZ 2026-27):
- POLLEN (yellow, 2.8 in) and NECTAR (red/blue, 3.6 in) are balls. A robot may control at most 4 elements.
- A *shot* is a ball that leaves a robot and flies freely (fast, not inside any robot box) for several frames.
- An *intake* is a resting ball that disappears while a robot box covers it and does not reappear nearby.
- *Held* = inferred preload + intakes - shots, clamped to [0, 4].
- Shot *outcome* is decided by where the flight ends relative to the target zones learned for the clip
  (the HIVE cells are where most flights end). Hive tips come from the scoreboard overlay (overlay.py) and are
  attributed to the robot(s) of that alliance whose shots reached the hive before the tip.

Speeds use each ball's own apparent diameter as the local scale (known 2.8 / 3.6 in), so they are "apparent"
speeds: correct for motion across the image, an underestimate for motion along the camera axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import bisect
import math

import numpy as np

from .detect import BALL_CLASSES, BLUE_NECTAR, POLLEN, RED_NECTAR, ROBOT, FrameDetections

BALL_DIAMETER_IN = {POLLEN: 2.8, RED_NECTAR: 3.6, BLUE_NECTAR: 3.6}
BALL_NAME = {POLLEN: "pollen", RED_NECTAR: "red_nectar", BLUE_NECTAR: "blue_nectar"}
MAX_HELD = 4
GRAVITY_IN_S2 = 386.1  # 9.81 m/s^2; in pixels at a ball's own scale: GRAVITY_IN_S2 * diameter_px / diameter_in

# Ideas adapted from Parallax (github.com/Paradox2102/frc-vision-scorer, web/field/airborne_ball_tracker.py),
# Copyright (C) 2026 Nick Foote, FRC Team 2102, AGPL-3.0.
GRAVITY_PREDICT = 0.0   # > 0: an airborne ball's next position follows a parabola with this fraction of g
AIRBORNE_VY_DIAM = 4.0  # ... airborne: away from robots and moving up or down at least this many diameters a second
BACKTRACE = 0           # launcher from the flight traced back to a robot's top edge: 0 off, 1 only when no robot
                        # held the ball just before, 2 always (the held-ball owner is kept when the trace finds none)
BACKTRACE_TAUS = (0.0, 0.03, 0.06, 0.10, 0.14, 0.18, 0.24, 0.32, 0.42)  # seconds traced back
BACKTRACE_MAX_D = 1.85  # closest pass to a robot's top edge, in robot sizes (Parallax origin_max_d_norm)
BACKTRACE_AMBIG = 0.45  # a teammate this close to the best trace makes the shot ambiguous (origin_ambig_margin)


def _greedy_match(cost: np.ndarray, max_cost: float) -> list[tuple[int, int]]:
    """Greedy min-cost assignment (small N; avoids a scipy dependency)."""
    pairs = []
    if cost.size == 0:
        return pairs
    c = cost.copy()
    while True:
        i, j = np.unravel_index(np.argmin(c), c.shape)
        if c[i, j] > max_cost:
            break
        pairs.append((int(i), int(j)))
        c[i, :] = np.inf
        c[:, j] = np.inf
        if not np.isfinite(c).any():
            break
    return pairs


# --------------------------------------------------------------------------------------------- robots
@dataclass
class RobotSlot:
    """One of the four robots (R1, R2, B1, B2). Identity is kept by motion continuity within the alliance."""
    name: str
    alliance: str
    box: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_t: float = -1e9
    path: list = field(default_factory=list)  # (t, cx, cy_bottom)

    @property
    def center(self) -> np.ndarray:
        b = self.box
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def alliance_of(frame: np.ndarray | None, box: np.ndarray) -> str | None:
    """Red/blue vote from saturated pixels inside the robot box (bumpers carry the alliance colour)."""
    if frame is None:
        return None
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = frame.shape[:2]
    crop = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = (s > 110) & (v > 70)
    red = np.count_nonzero(sat & ((hh < 8) | (hh > 165)))
    blue = np.count_nonzero(sat & (hh > 98) & (hh < 128))
    n = crop.shape[0] * crop.shape[1]
    if max(red, blue) < 0.015 * n:
        return None
    if red > 1.6 * blue:
        return "red"
    if blue > 1.6 * red:
        return "blue"
    return None


class RobotTracker:
    def __init__(self, conf: float = 0.35, max_gap_s: float = 3.0):
        self.conf = conf
        self.max_gap = max_gap_s
        self.slots = {n: RobotSlot(n, "red" if n[0] == "R" else "blue") for n in ("R1", "R2", "B1", "B2")}
        self._colour_cache: dict = {}
        # every assignment, for the identity repair after the video (identity.py): (frame index, detection index,
        # t, slot or None, box, bumper colour 0/1/2, kind "c" coloured / "u" uncoloured continuation / "n" no slot)
        self.log: list[tuple] = []
        self.features: dict[tuple[int, int], np.ndarray] = {}  # appearance signatures, every FEATURE_EVERY frames
        self._n = 0

    def update(self, d: FrameDetections, frame: np.ndarray | None) -> dict[int, str]:
        """Assign this frame's robot detections to slots; returns {detection index: slot name}."""
        idx = [i for i in d.of(ROBOT) if d.scores[i] >= self.conf]
        out: dict[int, str] = {}
        # each detection's bumper colour once (an HSV scan per robot when the detections carry no colour)
        if d.colour is not None:
            ally = {i: {1: "red", 2: "blue"}.get(int(d.colour[i])) for i in idx}
        else:
            ally = {i: alliance_of(frame, d.boxes[i]) if frame is not None else None for i in idx}
        for alliance in ("red", "blue"):
            cand = [i for i in idx if ally[i] == alliance]
            slots = [s for s in self.slots.values() if s.alliance == alliance]
            if not cand:
                continue
            cost = np.full((len(slots), len(cand)), np.inf)
            for si, s in enumerate(slots):
                for ci, i in enumerate(cand):
                    b = d.boxes[i]
                    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                    if s.box is None or d.t - s.last_t > self.max_gap:
                        # free slot: take anything. x * 1e-3 only breaks ties (left to right) and adds at most a few
                        # units (x = 1920 -> 5001.9), far below the 6000 cap, so a robot anywhere in frame can seed it
                        cost[si, ci] = FREE_SLOT_COST + c[0] * 1e-3
                    else:
                        dt = max(1e-3, d.t - s.last_t)
                        pred = s.center + s.vel * min(dt, 0.5)
                        size = max(20.0, (s.box[2] - s.box[0] + s.box[3] - s.box[1]) / 2)
                        move = np.linalg.norm(c - pred) / size * 100.0
                        # an active slot follows its robot, it does not jump across the field to a stray detection:
                        # within a few robot sizes, plus what a robot can cover in the time it was unseen
                        if move <= ACTIVE_SLOT_REACH + ACTIVE_SLOT_REACH_PER_S * dt:
                            cost[si, ci] = move
            for si, ci in _greedy_match(cost, FREE_SLOT_COST + 1000.0):
                s, i = slots[si], cand[ci]
                b = d.boxes[i].astype(np.float64)
                if s.box is not None and d.t - s.last_t < 1.0:
                    dt = max(1e-3, d.t - s.last_t)
                    c_new = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                    s.vel = 0.7 * s.vel + 0.3 * (c_new - s.center) / dt
                s.box, s.last_t = b, d.t
                s.path.append((d.t, float((b[0] + b[2]) / 2), float(b[3]), float(b[2] - b[0]), float(b[3] - b[1])))
                out[i] = s.name
                self.log.append((d.index, int(i), d.t, s.name, b, 1 if alliance == "red" else 2, "c"))
        # Robots whose bumper colour is unreadable this frame (turned away, occluded, dark bumpers) continue the
        # nearest recently seen slot of either alliance by motion; they never start a slot.
        rest = [i for i in idx if i not in out and ally[i] is None]  # a known colour never takes the other side's slot
        free = [s for s in self.slots.values() if s.name not in out.values() and s.box is not None
                and d.t - s.last_t <= UNCOLOURED_MAX_GAP_S]
        if rest and free:
            cost = np.full((len(free), len(rest)), np.inf)
            for si, s in enumerate(free):
                size = max(20.0, (s.box[2] - s.box[0] + s.box[3] - s.box[1]) / 2)
                pred = s.center + s.vel * min(max(1e-3, d.t - s.last_t), 0.5)
                for ci, i in enumerate(rest):
                    b = d.boxes[i]
                    c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                    cost[si, ci] = np.linalg.norm(c - pred) / size * 100.0
            for si, ci in _greedy_match(cost, 120.0):
                s, i = free[si], rest[ci]
                b = d.boxes[i].astype(np.float64)
                if d.t - s.last_t < 1.0:  # same velocity update as a coloured match
                    dt = max(1e-3, d.t - s.last_t)
                    c_new = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                    s.vel = 0.7 * s.vel + 0.3 * (c_new - s.center) / dt
                s.box, s.last_t = b, d.t
                s.path.append((d.t, float((b[0] + b[2]) / 2), float(b[3]), float(b[2] - b[0]), float(b[3] - b[1])))
                out[i] = s.name
                self.log.append((d.index, int(i), d.t, s.name, b, 0, "u"))
        # Robot boxes no slot took (a third robot of one colour, a robot seen while its slot follows another) are
        # logged too: the identity repair may give them a robot.
        for i in idx:
            if i not in out:
                self.log.append((d.index, int(i), d.t, None, d.boxes[i].astype(np.float64),
                                 {"red": 1, "blue": 2}.get(ally[i], 0), "n"))
        if frame is not None and self._n % FEATURE_EVERY == 0:
            from .identity import appearance
            h, w = frame.shape[:2]
            for i in idx:
                x0, y0, x1, y1 = (int(v) for v in d.boxes[i])
                crop = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
                if crop.size and crop.shape[0] >= 4 and crop.shape[1] >= 4:
                    self.features[(d.index, int(i))] = appearance(crop)
        self._n += 1
        return out

    def active(self, t: float, max_age: float = 0.4) -> list[RobotSlot]:
        return [s for s in self.slots.values() if s.box is not None and t - s.last_t <= max_age]


# bump when RobotTracker / BallTracker (not just shot thresholds) change: pickled track caches are keyed by it
TRACKER_VERSION = "v7"
# bump on any change to what a report says for the same detections (tracking, shot rules, outcome, tips): workers
# then re-score matches whose reports were made by older code
ANALYSIS_VERSION = "a1"
FEATURE_EVERY = 3  # appearance signatures for the identity repair on every 3rd frame (cheap: a 64x64 histogram)
ACTIVE_SLOT_REACH = 300.0  # an active slot's match cost limit (100 = one robot size from where it should be) ...
ACTIVE_SLOT_REACH_PER_S = 600.0  # ... plus this per second unseen
FREE_SLOT_COST = 5000.0  # cost of seeding an empty/stale robot slot; matched within FREE_SLOT_COST + 1000


# --------------------------------------------------------------------------------------------- balls
@dataclass
class BallTrack:
    id: int
    pts: list = field(default_factory=list)  # (t, cx, cy, size, conf, cls)
    missed: int = 0
    near_robot: list = field(default_factory=list)  # per point: slot name or None
    cls_votes: dict = field(default_factory=dict)
    ended_live: bool = False  # still tracked on the last frame (the clip ended, the ball did not vanish)

    @property
    def cls(self) -> int:
        return max(self.cls_votes, key=self.cls_votes.get) if self.cls_votes else POLLEN

    def last(self):
        return self.pts[-1]

    def velocity(self, n: int = 3) -> np.ndarray:
        if len(self.pts) < 2:
            return np.zeros(2)
        a, b = self.pts[max(0, len(self.pts) - 1 - n)], self.pts[-1]
        dt = max(1e-3, b[0] - a[0])
        return np.array([(b[1] - a[1]) / dt, (b[2] - a[2]) / dt])


@dataclass
class Shot:
    robot: str | None
    alliance: str | None
    t_start: float
    t_end: float
    ball: str
    launch: tuple
    end: tuple
    speed_fps: float          # apparent launch speed, ft/s
    angle_deg: float          # launch elevation in the image plane (up = +)
    apex: tuple
    path: list
    outcome: str = "unknown"  # hive / miss / unknown
    track_id: int = -1
    ambiguous: bool = False   # two teammates on the traced launch line: robot is None, alliance is known
    candidates: tuple = ()    # ... and these are the robots it could be


@dataclass
class Intake:
    robot: str
    alliance: str
    t: float
    ball: str
    at: tuple


class BallTracker:
    def __init__(self, conf: float = 0.18, max_missed: int = 6):
        self.conf = conf
        self.max_missed = max_missed
        self.tracks: list[BallTrack] = []
        self.done: list[BallTrack] = []
        self._next = 0

    def update(self, d: FrameDetections, robots: RobotTracker) -> None:
        idx = [i for i in d.of(BALL_CLASSES) if d.scores[i] >= self.conf]
        det = []
        for i in idx:
            b = d.boxes[i]
            w, h = b[2] - b[0], b[3] - b[1]
            if w < 3 or h < 3 or max(w, h) > 4 * min(w, h) + 4:
                continue
            det.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (w + h) / 2, float(d.scores[i]), int(d.classes[i])))
        live = self.tracks
        cost = np.full((len(live), len(det)), np.inf)
        for ti, tr in enumerate(live):
            t0, x0, y0, s0, _, _ = tr.last()
            dt = max(1e-3, d.t - t0)
            nf = min(4.0, dt * 30.0)  # frames elapsed (30 fps reference)
            hyps = []
            if len(tr.pts) >= 3 or (len(tr.pts) == 2 and tr.missed == 0):
                v = tr.velocity(2)
                speed = math.hypot(*v)
                py = y0 + v[1] * dt
                if GRAVITY_PREDICT and tr.near_robot[-1] is None and abs(v[1]) >= AIRBORNE_VY_DIAM * s0:
                    # u' = u + vu*dt, v' = v + vv*dt + g*dt^2/2 (Parallax), g from the ball's apparent diameter.
                    # The finite difference is the velocity at the middle of its span: bring it to the last point.
                    g = GRAVITY_PREDICT * GRAVITY_IN_S2 * s0 / BALL_DIAMETER_IN[tr.cls]
                    span = t0 - tr.pts[max(0, len(tr.pts) - 3)][0]
                    py = y0 + (v[1] + 0.5 * g * span) * dt + 0.5 * g * dt * dt
                hyps.append((x0 + v[0] * dt, py, max(2.5 * s0, 18.0) + 0.25 * speed * dt))
            else:
                # young track: it is either resting / rolling, or a just-launched ball rising toward the HIVE
                hyps.append((x0, y0, max(3.0 * s0, 22.0)))
                hyps.append((x0, y0 - 2.5 * s0 * nf, max(2.5 * s0, 18.0) * (1 + 0.3 * nf)))
            for di, (x, y, sz, c, k) in enumerate(det):
                best = np.inf
                for px, py, gate in hyps:
                    dist = math.hypot(x - px, y - py)
                    if dist > gate:
                        continue
                    if (k == POLLEN) != (tr.cls == POLLEN) and len(tr.pts) > 3:
                        dist += gate * 0.8
                    best = min(best, dist / gate)
                cost[ti, di] = best
        pairs = _greedy_match(cost, 1.0)
        used_t, used_d = set(), set()
        for ti, di in pairs:
            tr = live[ti]
            x, y, s, c, k = det[di]
            tr.pts.append((d.t, x, y, s, c, k))
            tr.cls_votes[k] = tr.cls_votes.get(k, 0) + c
            tr.near_robot.append(self._robot_at(x, y, s, robots, d.t))
            tr.missed = 0
            used_t.add(ti)
            used_d.add(di)
        keep = []
        for ti, tr in enumerate(live):
            if ti not in used_t:
                tr.missed += 1
            if tr.missed > self.max_missed:
                self.done.append(tr)
            else:
                keep.append(tr)
        self.tracks = keep
        for di, (x, y, s, c, k) in enumerate(det):
            if di in used_d:
                continue
            tr = BallTrack(self._next, [(d.t, x, y, s, c, k)], cls_votes={k: c})
            tr.near_robot.append(self._robot_at(x, y, s, robots, d.t))
            self._next += 1
            self.tracks.append(tr)

    @staticmethod
    def _robot_at(x: float, y: float, s: float, robots: RobotTracker, t: float) -> str | None:
        best, bd = None, 1e9
        for r in robots.active(t):
            b = r.box
            pad = 0.15 * (b[2] - b[0]) + s
            if b[0] - pad <= x <= b[2] + pad and b[1] - pad <= y <= b[3] + pad:
                dd = math.hypot(x - (b[0] + b[2]) / 2, y - (b[1] + b[3]) / 2)
                if dd < bd:
                    best, bd = r.name, dd
        return best

    def pop_finished(self) -> list[BallTrack]:
        out, self.done = self.done, []
        return out

    def finish(self) -> list[BallTrack]:
        for tr in self.tracks:
            tr.ended_live = True
        out = self.done + self.tracks
        self.done, self.tracks = [], []
        return out


# --------------------------------------------------------------------------------------------- events
SPEED_SPAN_S = 0.06  # >= 2 frames at 30 fps, 4 at 60 fps


def _speed_series(pts) -> np.ndarray:
    """Per-point speed in ball diameters per second (scale-free)."""
    if len(pts) < 2:
        return np.zeros(len(pts))
    a = np.array([(p[0], p[1], p[2], p[3]) for p in pts])
    # Measure over >= SPEED_SPAN_S, not frame to frame: many 60 fps streams repeat frames (30 or 20 fps
    # content), so consecutive detections sit at the same spot and per-frame speed reads 0, 0, 30, 0, 0, 30...
    t = a[:, 0]
    j = np.searchsorted(t, t - SPEED_SPAN_S, side="right") - 1  # last point at least SPAN earlier (-1: none)
    back = j >= 0  # early points of a young track have no full span behind them: measure forward instead
    j = np.clip(j, 0, len(t) - 1)
    k = np.searchsorted(t, t + SPEED_SPAN_S, side="left")       # first point at least SPAN later
    k = np.clip(k, 0, len(t) - 1)
    lo = np.where(back, j, np.arange(len(t)))
    hi = np.where(back, np.arange(len(t)), k)
    dt = np.maximum(t[hi] - t[lo], 1e-3)
    sp = np.hypot(a[hi, 1] - a[lo, 1], a[hi, 2] - a[lo, 2]) / dt / np.maximum(a[:, 3], 2.0)
    sp[hi == lo] = 0.0
    return sp


MIN_SHOT_SPEED_FPS = 2.0   # apparent (image-plane) ft/s; tuned on 20 hand-labelled matches (labels/)
MIN_RISE_DIAM = 2.0        # a shot climbs at least this many ball diameters above its launch point
MAX_SHOT_SPEED_FPS = 60.0  # faster "motion" is a tracker jump between two different balls
MIN_FLIGHT_PTS = 3
UNCOLOURED_MAX_GAP_S = 2.0
REQUIRE_OWNER = False  # keep flights with no identified launcher (hidden launches under the HIVE); alliance comes from the target CELL
MIN_LAUNCH_ANGLE_DEG = 30.0  # image-plane launch elevation; falling balls (CELL dumps, drops) start downward


def find_flights(tr: BallTrack, min_pts: int | None = None) -> list[tuple[int, int]]:
    """Index ranges [a, b) where the ball flies freely: fast, rising, and not inside a robot box."""
    sp = _speed_series(tr.pts) * BALL_DIAMETER_IN[tr.cls] / 12.0
    min_pts = MIN_FLIGHT_PTS if min_pts is None else min_pts
    fast = (sp >= MIN_SHOT_SPEED_FPS) & (sp <= MAX_SHOT_SPEED_FPS) & np.array([r is None for r in tr.near_robot])
    out, i, n = [], 0, len(fast)
    while i < n:
        if fast[i]:
            j = i
            gaps = 0
            while j + 1 < n and (fast[j + 1] or (gaps < 1 and j + 2 < n and fast[j + 2])):
                gaps += 0 if fast[j + 1] else 1
                j += 1
            if j + 1 - i >= min_pts:
                seg = tr.pts[i:j + 1]
                y0, size = seg[0][2], float(np.median([p[3] for p in seg]))
                if y0 - min(p[2] for p in seg) >= MIN_RISE_DIAM * size:
                    out.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return out


def track_to_shots(tr: BallTrack, robots: RobotTracker, fps: float) -> list[Shot]:
    shots = []
    for a, b in find_flights(tr):
        pts = tr.pts[a:b]
        # launcher: the robot the ball was with just before the flight (or the nearest robot at the launch point)
        owner = None
        for k in range(a - 1, max(-1, a - 8), -1):
            if tr.near_robot[k]:
                owner = tr.near_robot[k]
                break
        launch = pts[0]
        ambiguous, cands, alliance = False, (), None
        if BACKTRACE == 2 or (BACKTRACE == 1 and owner is None):
            traced, ambiguous, cands = _backtrace_shooter(robots, pts, tr.cls)
            if ambiguous:
                owner, alliance = None, _alliance(traced)
            elif traced is not None:
                owner = traced
        if owner is None and not ambiguous:
            owner = _nearest_robot_at(robots, launch[0], launch[1], launch[2], launch[3])
        if owner is None and REQUIRE_OWNER:
            continue  # a ball knocked around without a launcher is not a shot
        k = min(len(pts) - 1, 4)
        dt = max(1e-3, pts[k][0] - pts[0][0])
        dx, dy = pts[k][1] - pts[0][1], pts[k][2] - pts[0][2]
        diam_px = float(np.median([p[3] for p in pts[: k + 1]]))
        inch_per_px = BALL_DIAMETER_IN[tr.cls] / max(diam_px, 2.0)
        speed_fps = math.hypot(dx, dy) / dt * inch_per_px / 12.0
        angle = math.degrees(math.atan2(-dy, abs(dx) + 1e-6))
        if angle < MIN_LAUNCH_ANGLE_DEG:
            continue
        apex = min(pts, key=lambda p: p[2])
        shots.append(Shot(owner, _alliance(owner) or alliance, pts[0][0], pts[-1][0], BALL_NAME[tr.cls],
                          (pts[0][1], pts[0][2]), (pts[-1][1], pts[-1][2]), round(speed_fps, 1), round(angle, 1),
                          (apex[1], apex[2]), [(round(p[0], 3), round(p[1], 1), round(p[2], 1)) for p in pts],
                          track_id=tr.id, ambiguous=ambiguous, candidates=cands))
    return shots


def _alliance(name: str | None) -> str | None:
    return None if name is None else ("red" if name[0] == "R" else "blue")


def _robot_pose(r: RobotSlot, t: float, within: float = 0.5):
    """(t, cx, bottom, w, h) of robot slot `r` nearest time `t` (within `within` s), or None."""
    k = bisect.bisect_left(r.path, t - within, key=lambda q: q[0])
    pp = [p for p in r.path[k:k + 120] if abs(p[0] - t) < within and len(p) >= 5]
    return min(pp, key=lambda q: abs(q[0] - t)) if pp else None


def _backtrace_shooter(robots: RobotTracker, pts: list, cls: int) -> tuple[str | None, bool, tuple]:
    """Trace a flight's start backwards along its parabola to the robot whose top edge it passes closest to.

    Adapted from Parallax `_attribute_track_origin` (web/field/airborne_ball_tracker.py), Copyright (C) 2026
    Nick Foote, FRC Team 2102, AGPL-3.0: the same tau grid, normalised distance and teammate ambiguity margin;
    gravity in pixels comes from the ball's own apparent diameter, and each robot is taken where it was at the traced
    time. Returns (robot, ambiguous, candidates): when a teammate of the best robot is within BACKTRACE_AMBIG of it,
    the shot is ambiguous and both are candidates (best first)."""
    if len(pts) < 2:
        return None, False, ()
    k = min(2, len(pts) - 1)
    (t0, u0, v0), (t1, u1, v1) = pts[0][:3], pts[k][:3]
    dt0 = max(1e-3, t1 - t0)
    size = float(np.median([p[3] for p in pts[:k + 1]]))
    g = GRAVITY_IN_S2 * size / BALL_DIAMETER_IN[cls]
    vu0 = (u1 - u0) / dt0
    vv0 = (v1 - v0) / dt0 - 0.5 * g * dt0   # the start velocity, not the mean over the first points
    cands = []
    for r in robots.slots.values():
        if not r.path:
            continue
        best = math.inf
        for tau in BACKTRACE_TAUS:
            p = _robot_pose(r, t0 - tau)
            if p is None:
                continue
            _, cx, bottom, w, h = p[:5]
            w, h = max(16.0, w), max(16.0, h)
            ub, vb = u0 - vu0 * tau, v0 - vv0 * tau + 0.5 * g * tau * tau
            if vb > bottom + 0.25 * h:   # a ball is not launched from below the robot
                continue
            best = min(best, math.hypot(abs(ub - cx) / w, 0.65 * abs(vb - (bottom - h)) / h))
        if best <= BACKTRACE_MAX_D:
            cands.append((best, r.name))
    if not cands:
        return None, False, ()
    cands.sort()
    d0, who = cands[0]
    mate = next((c for c in cands[1:] if _alliance(c[1]) == _alliance(who)), None)
    if mate is not None and mate[0] - d0 < BACKTRACE_AMBIG:
        return who, True, (who, mate[1])
    return who, False, ()


def _nearest_robot_at(robots: RobotTracker, t: float, x: float, y: float, s: float,
                      alliance: str | None = None, loose: bool = False) -> str | None:
    best, bd = None, 1e9
    for r in robots.slots.values():
        if not r.path or (alliance is not None and r.alliance != alliance):
            continue
        # robot position near time t; the path is in time order, so search it by time (live calls are near its end,
        # report-time re-crediting can be anywhere in the match)
        k = bisect.bisect_left(r.path, t - 0.5, key=lambda q: q[0])
        pp = [p for p in r.path[k:k + 120] if abs(p[0] - t) < 0.5]
        if not pp:
            continue
        p = min(pp, key=lambda q: abs(q[0] - t))
        if len(p) >= 5:  # (t, cx, bottom, w, h): the robot's size at that time
            w, h = p[3], p[4]
        elif r.box is not None:  # older caches kept no size: last-seen box
            w, h = r.box[2] - r.box[0], r.box[3] - r.box[1]
        else:
            continue
        dd = math.hypot(x - p[1], y - (p[2] - 0.5 * h))
        if (loose or dd < max(1.2 * w, 6 * s)) and dd < bd:
            best, bd = r.name, dd
    return best


def track_to_intake(tr: BallTrack, robots: RobotTracker) -> Intake | None:
    """A resting ball that vanishes under a robot is an intake by that robot."""
    if len(tr.pts) < 3:
        return None
    if getattr(tr, "ended_live", False):  # visible to the end: nothing was picked up
        return None
    sp = _speed_series(tr.pts)
    tail = tr.near_robot[-3:]
    who = [r for r in tail if r]
    if not who:
        return None
    # it must have been resting (or rolling slowly) away from robots at some point first
    rest = (sp < 4.0) & np.array([r is None for r in tr.near_robot])
    if rest.sum() < 3:
        return None
    top = max(who.count(x) for x in who)
    r = next(x for x in reversed(who) if who.count(x) == top)  # ties: the robot nearest the ball's last sighting
    t, x, y = tr.pts[-1][0], tr.pts[-1][1], tr.pts[-1][2]
    return Intake(r, "red" if r[0] == "R" else "blue", t, BALL_NAME[tr.cls], (round(x, 1), round(y, 1)))


def merge_split_flights(shots: list[Shot], max_gap_s: float = 0.5, tol_px: float = 40.0,
                        min_launch_sep_px: float = 60.0) -> list[Shot]:
    """A ball lost for a few frames mid-flight (behind the HIVE, a robot, motion blur) closes its track and comes
    back as a new one; if that one also passes the shot tests the flight would count twice. A shot of the same ball
    type starting within `max_gap_s` after another (from another track) ended, where the first one's last velocity
    puts the ball, continues it instead. A second shot launched near the first one's launch point is the same robot
    firing again (rapid fire), not a continuation, and is kept."""
    out: list[Shot] = []
    for s in sorted(shots, key=lambda s: s.t_start):
        prev = None
        for p in reversed(out):  # every kept shot: a volley can put many others between a flight's two parts
            gap = s.t_start - p.t_end
            if p.track_id == s.track_id or p.ball != s.ball or not 0 <= gap <= max_gap_s or len(p.path) < 2:
                continue
            if s.robot is not None and p.robot is not None and s.robot != p.robot:
                continue  # another robot's launch, not this flight coming back (unknown launchers are compatible)
            (t0, x0, y0), (t1, x1, y1) = p.path[-2], p.path[-1]
            dt = max(1e-3, t1 - t0)
            px, py = x1 + (x1 - x0) / dt * gap, y1 + (y1 - y0) / dt * gap
            if (math.hypot(s.launch[0] - px, s.launch[1] - py) < tol_px
                    and math.hypot(s.launch[0] - p.launch[0], s.launch[1] - p.launch[1]) >= min_launch_sep_px):
                prev = p
                break
        if prev is None:
            out.append(s)
            continue
        if prev.robot is None and not prev.ambiguous:  # the hidden first part had no launcher; the reappearing part may
            prev.robot, prev.alliance = s.robot, s.alliance
        prev.t_end, prev.end = s.t_end, s.end
        prev.path = prev.path + s.path
        if s.apex[1] < prev.apex[1]:
            prev.apex = s.apex
    return out


class MatchAnalyzer:
    """Feed frames with `step`; call `finish` to get the full report."""

    def __init__(self, fps: float):
        self.fps = fps
        self.robots = RobotTracker()
        self.balls = BallTracker()
        self.shots: list[Shot] = []
        self.intakes: list[Intake] = []
        self.n_frames = 0
        self.keep_tracks = False
        self.tracks: list[BallTrack] = []
        self.repair_identities = True   # identity.py after the video: each robot keeps one name all match
        self.identity = None            # identity.IdentityMap once repaired
        self._online_paths: dict | None = None

    def step(self, d: FrameDetections, frame: np.ndarray | None) -> dict[int, str]:
        """Feed one frame; returns the robot tracker's {detection index: slot name} for it."""
        taken = self.robots.update(d, frame)
        self.balls.update(d, self.robots)
        self._consume(self.balls.pop_finished())
        self.n_frames += 1
        return taken

    def robot_name(self, slot: str | None, t: float, key: tuple | None = None) -> str | None:
        """A robot as finally named: the repaired identity of detection `key` (or of `slot` at time `t`); the slot
        itself when no repair ran."""
        if self.identity is None:
            return None if slot in (None, "-") else slot
        if key is not None:
            return self.identity.of_detection(*key)
        return self.identity.name_at(slot, t)

    def _consume(self, tracks: list[BallTrack]) -> None:
        if self.keep_tracks:
            self.tracks += tracks
        for tr in tracks:
            self.shots += track_to_shots(tr, self.robots, self.fps)
            it = track_to_intake(tr, self.robots)
            if it:
                self.intakes.append(it)

    def rescore(self) -> None:
        """Re-derive shots/intakes from kept tracks (used when tuning thresholds)."""
        self.shots, self.intakes = [], []
        keep, self.keep_tracks = self.keep_tracks, False
        tracks, self.tracks = self.tracks, []
        repaired = self._swap_paths(getattr(self, "_online_paths", None))  # events come with online slot names
        self._consume(tracks)
        self._swap_paths(repaired)
        self.tracks, self.keep_tracks = tracks, keep
        self._post()

    def finish(self) -> None:
        self._consume(self.balls.finish())
        if getattr(self, "repair_identities", False) and self.robots.log:
            from .identity import repair
            self.identity = repair(self.robots.log, self.robots.features)
            self._online_paths = self._swap_paths(self.identity.paths())
        self._post()

    def _swap_paths(self, paths: dict | None) -> dict | None:
        """Put `paths` ({name: path}) on the robot slots; returns the paths they had. None: no change."""
        if paths is None:
            return None
        old = {}
        for name, slot in self.robots.slots.items():
            old[name] = slot.path
            slot.path = list(paths.get(name, []))
            if slot.path:
                t, cx, bottom, w, h = slot.path[-1][:5]
                slot.box, slot.last_t = np.array([cx - w / 2, bottom - h, cx + w / 2, bottom]), t
            else:
                slot.box, slot.last_t = None, -1e9
        return old

    def _rename_events(self) -> None:
        """Shots and intakes named by the online slot get the repaired identity at their time. Events of a box the
        repair left out (not a robot) go to the nearest robot at that moment, or to none."""
        ident = self.identity
        for s in self.shots:
            if s.ambiguous:   # stays unnamed unless both candidates turn out to be one robot
                names = list(dict.fromkeys(n for n in (ident.name_at(c, s.t_start) for c in s.candidates) if n))
                if len(names) == 1:
                    s.robot, s.alliance, s.ambiguous, s.candidates = names[0], _alliance(names[0]), False, ()
                elif names:
                    s.candidates = tuple(names)
                continue
            name = ident.name_at(s.robot, s.t_start)
            if name is None and s.robot is not None:
                p0 = s.path[0] if s.path else (s.t_start, *s.launch[:2])
                name = _nearest_robot_at(self.robots, p0[0], p0[1], p0[2], 10.0)
            if name != s.robot:
                s.robot = name
                s.alliance = None if name is None else ("red" if name[0] == "R" else "blue")
        kept = []
        for it in self.intakes:
            name = ident.name_at(it.robot, it.t)
            if name is None:
                name = _nearest_robot_at(self.robots, it.t, it.at[0], it.at[1], 10.0)
            if name is None:
                continue
            it.robot, it.alliance = name, "red" if name[0] == "R" else "blue"
            kept.append(it)
        self.intakes = kept

    def _post(self) -> None:
        if getattr(self, "identity", None) is not None:
            self._rename_events()
        self.shots.sort(key=lambda s: s.t_start)
        self.shots = merge_split_flights(self.shots)
        self.intakes.sort(key=lambda s: s.t)
        # suppress intakes that are really the robot re-grabbing within 0.3 s of the same spot
        dedup, last = [], {}
        for it in self.intakes:
            prev = last.get(it.robot)  # another robot's intake may sort in between
            last[it.robot] = it  # a chain of re-grabs 0.2 s apart is one intake, however long
            if prev is not None and it.t - prev.t < 0.3 and math.dist(prev.at, it.at) < 25:
                continue
            dedup.append(it)
        self.intakes = dedup
