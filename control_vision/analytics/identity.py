"""Robot identity repair: after the video, give every robot detection one of four stable identities.

The online tracker (engine.RobotTracker) names robots R1, R2, B1, B2 frame by frame from motion and bumper colour. It
cannot look ahead, so when two robots cross, or a robot whose bumpers cannot be read is continued by the nearest
slot, a slot can carry another robot for a while (a red robot under Blue 2; Red 1 and Red 2 trading places). Per-robot
numbers and photos then mix two robots.

This pass re-decides identities once the whole video is known:

1. **Pieces.** Each slot's detections (and robot boxes no slot took, chained by overlap) are cut into short pieces
   wherever a swap could have happened: a gap in time, a jump, a frame where the box touches another robot's box, or
   a box that suddenly looks unlike the piece so far. Inside a piece the robot is almost surely the same.
2. **Evidence per piece.** Bumper colour reads (red / blue votes) and an appearance signature (hue/saturation and
   grey-level histograms of the top and bottom half of the box: robots differ in colour and build).
3. **Global assignment.** Pieces are given, in time order, to at most four identities with a beam search. Hard rule:
   two pieces seen at the same time are different robots. Costs, per detection: colour reads unlike the identity's
   own reads, looking unlike the identity's robot, and a jump the robot could not have made in the gap. Leaving a
   piece out also costs, so only boxes that fit no robot (the HIVE or a person detected as a robot, a duplicate box)
   go without a name. A second search compares every piece with each identity's whole-match model.
4. **Alliance names.** Each identity's alliance is the majority of its colour reads, at most two per alliance (with
   three "red" identities, the least convinced becomes blue); R1/R2 and B1/B2 by first appearance.

Everything downstream (shots, intakes, held balls, paths for re-crediting, photos) then uses the repaired names via
``IdentityMap.name_at(slot, t)`` / ``of_detection``. Pure numpy and OpenCV; no model, no GPU. Measured on six
labelled matches: docs/ROBOT_TRACKING.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NAMES = {"red": ("R1", "R2"), "blue": ("B1", "B2")}
GAP_S = 0.4            # a slot unseen this long starts a new piece
JUMP = 1.2             # a box centre moving more than this many robot sizes in one step starts a new piece
APPEAR_CUT = 0.5       # a box this unlike its piece so far (appearance distance) starts a new piece
TOUCH_IOU = 0.02      # boxes overlapping this much are "touching": a swap may happen there
BEAM = 48
REFINE_PASSES = 1      # searches repeated against whole-match models of the identities
# Weights: tuned on five labelled matches (docs/ROBOT_TRACKING.md); results are flat within about +-0.01 around them.
W_COLOUR = 3.0         # per colour read unlike the identity's own reads
COLOUR_PRIOR = 10.0    # reads an identity needs before its colour counts half
W_APPEAR = 1.5         # per detection, times the appearance distance to the identity's robot
APPEAR_UNKNOWN = 0.3   # the distance assumed when either side has no signature yet
W_MOTION = 2.0         # per robot size of impossible jump
DROP_PER_DET = 1.2     # leaving a detection without a robot
SPEED_SIZES_PER_S = 2.5  # how far a robot can go while unseen, in robot sizes per second (plus one size)
MAX_APPEAR_WEIGHT = 30.0  # one piece adds at most this many signatures to its identity's running mean
NEW_IDENTITY_COST = 25.0  # starting another identity. At 0 a solo robot was split over all four names (joining
                          # an identity always costs a little, an empty one almost nothing). At 25, on 4 labelled
                          # matches no detection changed name; solo videos went from 4 robots to 1-2 (docs/ROBOT_TRACKING.md)


def appearance(crop: np.ndarray) -> np.ndarray:
    """Colour signature of a robot crop (BGR, any size): for the top and bottom half, a 12-hue x 2-saturation
    histogram of coloured pixels plus 4 brightness bins of grey pixels, each half normalised to sum 1 (56 values)."""
    import cv2
    if crop.shape[0] != 64 or crop.shape[1] != 64:
        crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    out = []
    for half in (hsv[:32], hsv[32:]):
        h, s, v = (half[..., i].ravel().astype(np.int32) for i in range(3))
        coloured = (s >= 60) & (v >= 50)
        hb = np.minimum(h[coloured] * 12 // 180, 11) * 2 + (s[coloured] >= 150)
        hist = np.bincount(hb, minlength=24).astype(np.float64)
        grey = np.bincount(np.minimum(v[~coloured] // 64, 3), minlength=4).astype(np.float64)
        part = np.concatenate([hist, grey])
        out.append(part / max(1.0, part.sum()))
    return np.concatenate(out).astype(np.float32)


def appearance_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Hellinger distance between two signatures (0 same, 1 nothing in common)."""
    bc = float(np.sum(np.sqrt(np.maximum(a, 0) * np.maximum(b, 0)))) / 2.0  # two halves, each sums to 1
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


@dataclass
class Piece:
    slot: str | None   # the online slot, None for boxes no slot took
    rows: list = field(default_factory=list)   # log rows: (frame, det, t, slot, box, colour, kind)
    red: int = 0
    blue: int = 0
    feat: np.ndarray | None = None
    n_feat: int = 0
    identity: str | None = None

    @property
    def t0(self) -> float:
        return self.rows[0][2]

    @property
    def t1(self) -> float:
        return self.rows[-1][2]

    def box(self, end: bool) -> np.ndarray:
        return np.asarray(self.rows[-1 if end else 0][4], float)


def _size(b) -> float:
    return max(20.0, ((b[2] - b[0]) + (b[3] - b[1])) / 2.0)


def _centre(b) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cut_pieces(log: list[tuple], features: dict | None = None) -> list[Piece]:
    """Cut each slot's log rows into pieces at gaps, jumps and touches (see the module notes)."""
    features = features or {}
    by_frame: dict[int, list[tuple]] = {}
    for row in log:
        by_frame.setdefault(row[0], []).append(row)
    touching = set()
    for rows in by_frame.values():
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if _iou(a[4], b[4]) > TOUCH_IOU:
                    touching.add((a[0], a[1]))
                    touching.add((b[0], b[1]))
    pieces: list[Piece] = []
    open_: dict[str, Piece] = {}
    loose: list[Piece] = []   # pieces of boxes no slot took, chained by overlap from frame to frame
    for row in sorted(log, key=lambda r: (r[2], r[3] or "~")):
        fi, k, t, slot, box, colour, _ = row
        touch = (fi, k) in touching
        if slot is None:
            loose[:] = [p for p in loose if t - p.rows[-1][2] <= GAP_S]
            cur, best = None, 0.3
            for p in loose:
                prev = p.rows[-1]
                if prev[0] != fi and t - prev[2] <= GAP_S and ((prev[0], prev[1]) in touching) == touch:
                    o = _iou(prev[4], box)
                    if o > best:
                        cur, best = p, o
            if cur is None:
                cur = Piece(None)
                pieces.append(cur)
                loose.append(cur)
        else:
            cur = open_.get(slot)
            if cur is not None:
                prev = cur.rows[-1]
                jump = np.linalg.norm(_centre(box) - _centre(prev[4])) / _size(prev[4])
                prev_touch = (prev[0], prev[1]) in touching
                if t - prev[2] > GAP_S or jump > JUMP or touch != prev_touch:
                    cur = None
            if cur is None:
                cur = Piece(slot)
                pieces.append(cur)
                open_[slot] = cur
        f = features.get((fi, k))
        if f is not None and cur.n_feat >= 2 and appearance_distance(f, cur.feat / cur.n_feat) > APPEAR_CUT:
            # the box suddenly looks like another robot: the slot (or the overlap chain) changed robots here
            cur = Piece(slot)
            pieces.append(cur)
            if slot is None:
                loose.append(cur)
            else:
                open_[slot] = cur
        cur.rows.append(row)
        cur.red += colour == 1
        cur.blue += colour == 2
        if f is not None:
            cur.feat = f.astype(np.float64) if cur.feat is None else cur.feat + f
            cur.n_feat += 1
    for p in pieces:
        if p.feat is not None:
            p.feat = p.feat / p.n_feat
    return pieces


@dataclass
class _Track:
    last: Piece | None = None
    feat: np.ndarray | None = None
    w: float = 0.0
    red: float = 0
    blue: float = 0
    fixed: bool = False   # a model from a previous pass: appearance and colour do not change as pieces are added


def _cost_to(track: _Track, p: Piece) -> float | None:
    """Cost of giving piece `p` to this identity next (None: impossible). Every term counts per detection, like the
    cost of leaving the piece out, so long pieces weigh more than flickers."""
    if track.last is not None and track.last.t1 >= p.t0:
        return None  # seen at the same time as this identity's robot: another robot
    n = len(p.rows)
    # colour reads that disagree with the identity's reads so far, weighed by how sure the identity is of its colour
    # (an identity with few reads constrains little). Reads are compared with the robot's own, not with a fixed
    # alliance, so at a venue where a robot's body reads red that robot still stays apart from the others.
    seen = track.red + track.blue + COLOUR_PRIOR
    c = W_COLOUR * (p.red * track.blue + p.blue * track.red) / seen
    if track.last is not None:
        a, b = track.last.box(True), p.box(False)
        dt = p.t0 - track.last.t1
        dist = np.linalg.norm(_centre(a) - _centre(b)) / _size(a)
        c += W_MOTION * max(0.0, dist - (1.0 + SPEED_SIZES_PER_S * dt))
    if p.feat is not None and track.feat is not None:
        c += W_APPEAR * n * appearance_distance(p.feat, track.feat / track.w)
    else:
        c += W_APPEAR * n * APPEAR_UNKNOWN
    return c


def _search(pieces: list[Piece], order: list[int], models: list[_Track] | None) -> tuple[list, list[_Track]]:
    """One beam search over the pieces in time order -> (identity index or None per piece in `order`, the
    identities). With `models`, each identity is compared with its fixed whole-match model; without, with what it
    has collected so far."""
    start = (0.0, tuple(models) if models else tuple(_Track() for _ in range(4)), ())
    beam = [start]
    for i in order:
        p = pieces[i]
        nxt = []
        for cost, tracks, choice in beam:
            nxt.append((cost + DROP_PER_DET * len(p.rows), tracks, choice + (None,)))
            empty_tried = False
            for j, tr in enumerate(tracks):
                opening = tr.last is None and not tr.fixed
                if opening:  # empty identities are all the same choice
                    if empty_tried:
                        continue
                    empty_tried = True
                c = _cost_to(tr, p)
                if c is None:
                    continue
                if opening:
                    c += NEW_IDENTITY_COST
                if tr.fixed:
                    new = _Track(p, tr.feat, tr.w, tr.red, tr.blue, True)
                else:
                    new = _Track(p, tr.feat, tr.w, tr.red + p.red, tr.blue + p.blue)
                    if p.feat is not None:
                        w = min(MAX_APPEAR_WEIGHT, p.n_feat)
                        new.feat = p.feat * w if tr.feat is None else tr.feat + p.feat * w
                        new.w = tr.w + w
                nxt.append((cost + c, tracks[:j] + (new,) + tracks[j + 1:], choice + (j,)))
        nxt.sort(key=lambda s: s[0])
        beam = nxt[:BEAM]
    _, tracks, choice = beam[0]
    return list(choice), list(tracks)


def _models(pieces: list[Piece], order: list[int], choice: list) -> list[_Track] | None:
    """Each identity's whole-match model from an assignment: mean appearance and colour reads of its pieces."""
    models = []
    for j in range(4):
        mine = [pieces[i] for i, c in zip(order, choice) if c == j]
        if not mine:
            return None   # fewer than four robots: nothing to refine against
        with_feat = [p for p in mine if p.feat is not None]
        feat = sum(p.feat * p.n_feat for p in with_feat) if with_feat else None
        w = float(sum(p.n_feat for p in with_feat))
        models.append(_Track(None, feat, w, sum(p.red for p in mine), sum(p.blue for p in mine), True))
    return models


def assign(pieces: list[Piece]) -> None:
    """Give each piece an identity (R1, R2, B1, B2) or None: a beam search over pieces in time order, then
    REFINE_PASSES more searches against each identity's whole-match model (early decisions made when an identity
    had seen little are revisited with everything it turned out to look like)."""
    order = sorted(range(len(pieces)), key=lambda i: (pieces[i].t0, pieces[i].slot or "~"))
    choice, tracks = _search(pieces, order, None)
    for _ in range(REFINE_PASSES):
        models = _models(pieces, order, choice)
        if models is None:
            break
        choice, _ = _search(pieces, order, models)
        tracks = _models(pieces, order, choice) or tracks
    for i, j in zip(order, choice):
        pieces[i].identity = j  # index for now, named below
    names = name_identities([(t.red, t.blue) for t in tracks],
                            [min((p for p in pieces if p.identity == j), key=lambda p: p.t0, default=None)
                             for j in range(len(tracks))])
    for p in pieces:
        p.identity = names[p.identity] if p.identity is not None else None


def alliances_of(votes: list[tuple[int, int]]) -> list[str | None]:
    """Each identity's alliance from its (red, blue) colour reads: the majority, at most two per alliance (the one
    whose reads favour its colour least moves to the other side); None for an identity that was never used."""
    out: list[str | None] = []
    for r, b in votes:
        out.append(None if r == b == -1 else ("red" if r >= b else "blue"))
    share = [(r + 1.0) / (r + b + 2.0) if r >= 0 else 0.5 for r, b in votes]  # smoothed red share
    for side in ("red", "blue"):
        mine = [j for j, a in enumerate(out) if a == side]
        if len(mine) > 2 and sum(1 for a in out if a not in (None, side)) < 2:
            # the least convinced moves (as many as needed) while the other side has room
            mine.sort(key=lambda j: share[j] if side == "red" else 1.0 - share[j])
            for j in mine[:len(mine) - 2]:
                out[j] = "blue" if side == "red" else "red"
    return out


def name_identities(votes: list[tuple[int, int]], firsts: list) -> list[str | None]:
    """R1, R2, B1, B2 for the identities (None for unused ones): the alliance from colour reads (alliances_of), and
    within an alliance the one seen first is 1 (the left one when both appear together, as the tracker does)."""
    used = [(r, b) if f is not None else (-1, -1) for (r, b), f in zip(votes, firsts)]
    sides = alliances_of(used)
    names: list[str | None] = [None] * len(votes)
    for side in ("red", "blue"):
        mine = sorted((j for j, a in enumerate(sides) if a == side),
                      key=lambda j: (round(firsts[j].t0, 1), float(_centre(firsts[j].box(False))[0])))
        for name, j in zip(NAMES[side], mine):
            names[j] = name
    return names


class IdentityMap:
    """Online slot name at a time -> repaired identity (or None: not a robot / left out)."""

    def __init__(self, pieces: list[Piece]):
        self.pieces = pieces
        self._by_slot: dict[str, list[Piece]] = {}
        for p in pieces:
            self._by_slot.setdefault(p.slot, []).append(p)
        for v in self._by_slot.values():
            v.sort(key=lambda p: p.t0)
        self._by_det = {(r[0], r[1]): p.identity for p in pieces for r in p.rows}

    def name_at(self, slot: str | None, t: float, within: float = 0.5) -> str | None:
        """The identity of `slot` around time `t`: the piece covering t, else the nearest one within `within` s;
        unknown slots and times map to themselves (nothing was repaired there)."""
        if slot is None or slot not in self._by_slot:
            return slot
        best, bd = None, within
        for p in self._by_slot[slot]:
            if p.t0 <= t <= p.t1:
                return p.identity
            d = min(abs(t - p.t0), abs(t - p.t1))
            if d <= bd:
                best, bd = p, d
        return best.identity if best is not None else slot

    def drop(self, names) -> None:
        """Identities that turned out not to be robots (not_robots) lose their pieces: like boxes the repair left out,
        their events go to the nearest robot or to none."""
        names = set(names)
        if not names:
            return
        for p in self.pieces:
            if p.identity in names:
                p.identity = None
        self._by_det = {(r[0], r[1]): p.identity for p in self.pieces for r in p.rows}

    def of_detection(self, frame: int, det: int) -> str | None:
        return self._by_det.get((frame, det))

    def paths(self) -> dict[str, list[tuple]]:
        """Each identity's path (t, cx, bottom, w, h) in time order."""
        out = {n: [] for names in NAMES.values() for n in names}
        for p in self.pieces:
            if p.identity is None:
                continue
            for row in p.rows:
                b = row[4]
                out[p.identity].append((row[2], float((b[0] + b[2]) / 2), float(b[3]), float(b[2] - b[0]),
                                        float(b[3] - b[1])))
        for v in out.values():
            v.sort(key=lambda q: q[0])
        return out

    def looks(self) -> dict[str, np.ndarray]:
        """Each identity's appearance over the whole match (mean signature of its pieces)."""
        out = {}
        for name in (n for names in NAMES.values() for n in names):
            mine = [p for p in self.pieces if p.identity == name and p.feat is not None]
            if mine:
                out[name] = (sum(p.feat * p.n_feat for p in mine) / sum(p.n_feat for p in mine)).astype(np.float32)
        return out

    def switches(self) -> int:
        """How many pieces changed name (a measure of how much was repaired)."""
        return sum(1 for p in self.pieces if p.identity != p.slot)


MIN_SEEN_S = 2.0         # an identity seen less than this (a quarter of a shorter video) is a box that came and went
STILL_MOVED = 0.3        # an identity whose ground point spread less than this many of its widths all video...
STILL_AFTER_S = 20.0     # ...over at least this long, is something that never moves...
MOVING = 1.0             # ...and, when it stands outside where the moving robots (spread >= this) drove, not a robot


def moved_sizes(path) -> float | None:
    """How far a robot went over the video, in its own widths: the spread (10th to 90th percentile) of its ground
    point. Real robots on the labelled and practice videos: 1.5 or more; a poster on the wall, a tray of balls: under
    0.1. ``path`` rows start (t, centre x, bottom, width). None: no path."""
    if not path:
        return None
    a = np.asarray([q[:4] for q in path], dtype=float)
    w = max(float(np.median(a[:, 3])), 1.0)
    dx = np.percentile(a[:, 1], 90) - np.percentile(a[:, 1], 10)
    dy = np.percentile(a[:, 2], 90) - np.percentile(a[:, 2], 10)
    return round(float(np.hypot(dx, dy)) / w, 2)


def not_robots(paths: dict[str, list], step_s: float) -> set[str]:
    """Identities that are not robots, from their whole-video paths ({name: [(t, cx, bottom, w, h)]}, one row per
    analysed frame, ``step_s`` apart):

    - seen under MIN_SEEN_S (a quarter of the video when shorter): something taken for a robot for a moment;
    - never moving (STILL_MOVED, once seen STILL_AFTER_S) and standing outside the area the moving robots drove over
      (their ground points' convex hull, one robot width wider): a poster on the wall, a tray of balls, a robot parked
      by the field. A robot that stops on the field stays inside that area, so it stays a robot; with no moving robot
      to compare with (a solo robot that only turns and shoots) nothing is dropped this way."""
    import cv2
    used = {n: p for n, p in paths.items() if p}
    if not used:
        return set()
    times = [q[0] for p in used.values() for q in p]
    span = max(times) - min(times) + step_s
    seen = {n: len(p) * step_s for n, p in used.items()}
    out = {n for n, s in seen.items() if s < min(MIN_SEEN_S, 0.25 * span)}
    moved = {n: moved_sizes(p) for n, p in used.items()}
    movers = [n for n in used if n not in out and moved[n] is not None and moved[n] >= MOVING]
    if not movers:
        return out
    pts = np.array([(q[1], q[2]) for n in movers for q in used[n]], dtype=np.float32)
    hull = cv2.convexHull(pts)
    width = float(np.median([q[3] for n in movers for q in used[n]]))
    for n, p in used.items():
        if n in out or n in movers or moved[n] is None or moved[n] >= STILL_MOVED or seen[n] < STILL_AFTER_S:
            continue
        foot = (float(np.median([q[1] for q in p])), float(np.median([q[2] for q in p])))
        if cv2.pointPolygonTest(hull, foot, True) < -width:   # more than a robot width outside the driven area
            out.add(n)
    return out

def repair(log: list[tuple], features: dict | None = None) -> IdentityMap:
    pieces = cut_pieces(log, features)
    assign(pieces)
    return IdentityMap(pieces)
