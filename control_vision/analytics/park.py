"""PARK: which robots end AUTO and the match at least partly inside their alliance's LOADING ZONE.

Rules (Competition Manual TU12, 9.3, 9.5 and 10.5.4): a ROBOT earns PARK (5 points, in AUTO and again in TELEOP) when
it is at least partially in its LOADING ZONE, assessed at the end of AUTO and at the end of the match. A LOADING ZONE
is about 23 in wide (one TILE, set by the TILE seams) and 11 in deep, bounded by tape and the perimeter wall. Seen
from the audience the red ALLIANCE AREA is on the left: the red LOADING ZONE is on the left wall in the fifth TILE
row from the audience, the blue one on the right wall in the second row (Figures 9-2, 9-3 and 9-5; the layout turns
into itself by half a turn). Robots start outside the LOADING ZONE (G304), so before the match its tape is clear.

Field coordinates are those of `pipeline.homography`: feet, (0, 0) at the corner the field corners call top-left, x
along the top edge, y down the image. For a camera on the audience side that is the far-left corner, so ``ZONES`` are
drawn for that view; a camera elsewhere turns the field by a quarter or half turn.

**The zones are found on their tape, not only from the field fit.** The field model's fit is typically 9-11 in off
on venues it never saw (docs/FIELD_CALIBRATION.md), as much as the zone is deep. So before the match, where the fit
puts each zone, the tape of the zone's colour is looked for within ``SEARCH_FT``, for each of the four turns
(``locate_zones``): the turn and each zone's position come from the tape itself. Streams zoom, pan and cut between
cameras, so at the end of AUTO and at the buzzer the picture is matched to the one before the match
(``register``): the same view, or the same one panned or zoomed, keeps the zones found on the tape. After a cut to
another camera the zones are looked for again on that view's own field fit; if their tape cannot be found there
the moment is not judged.

A robot is a footprint on the floor: the bottom edge of its box projected onto the field (its near side), carried one
robot width away from the camera. It is parked when that footprint overlaps its alliance's zone grown by
``MARGIN_FT``. It is judged over a few still seconds after each period ends (robots may not move in the
AUTO-to-TELEOP transition or after the buzzer): the majority of its samples there.
"""
from __future__ import annotations

import cv2
import numpy as np

from control_vision.pipeline.homography import FIELD_FEET

ZONE_DEPTH_FT = 11.0 / 12.0
TILE_FT = 2.0
# (x0, y0, x1, y1) in field feet for a camera on the audience side (y grows towards the audience)
ZONES = {
    "red": (0.0, 1 * TILE_FT, ZONE_DEPTH_FT, 2 * TILE_FT),                                   # left wall, row 5
    "blue": (FIELD_FEET - ZONE_DEPTH_FT, 4 * TILE_FT, FIELD_FEET, 5 * TILE_FT),             # right wall, row 2
}
ALLIANCES = ("red", "blue")
MARGIN_FT = 0.25           # zone grown by this much (what is left of the fit's error near the tape)
ROBOT_MIN_FT, ROBOT_MAX_FT = 1.0, 2.0   # robot footprint side (18 in start size; mechanisms reach further)
PRE_WINDOW = (-2.5, -0.5)  # seconds before the start: robots staged outside the zones, the tape clear
AUTO_WINDOW = (0.0, 4.0)   # seconds after the end of AUTO (robots still in the transition)
END_WINDOW = (-0.5, 3.0)   # seconds around the buzzer
SEARCH_FT = 2.0            # how far from the fit a zone's tape is looked for
STEP_FT = 0.125
TAPE_FOUND = 0.5           # share of the tape's points that must show its colour, on every edge's average
EDGE_FOUND = 0.3           # ... and on each of its three edges
INSIDE_MAX = 0.3           # ... while inside the bracket is floor, not a block of that colour (a banner, a CELL)
EDGE_SLACK_FT = 0.375      # along the wall each edge may sit this far from the others (the fit stretches the zone)
MOMENTS = ("start", "auto", "teleop")


# ------------------------------------------------------------------------------------------------- geometry
def _project(matrix: np.ndarray, pts) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(pts, dtype=np.float64).reshape(1, -1, 2), matrix)[0]


def _turn(xy: np.ndarray, k: int) -> np.ndarray:
    """Points turned by k quarter turns about the field centre (k = 0 leaves them)."""
    c = FIELD_FEET / 2.0
    xy = np.asarray(xy, dtype=np.float64)
    x, y = xy[..., 0] - c, xy[..., 1] - c
    for _ in range(k % 4):
        x, y = -y, x
    return np.stack([x + c, y + c], axis=-1)


def zone_rect(alliance: str, turn: int = 0, shift=(0.0, 0.0)) -> tuple:
    """An alliance's zone in field feet (x0, y0, x1, y1) for a field turned by `turn`, moved by `shift`."""
    x0, y0, x1, y1 = ZONES[alliance]
    c = _turn(np.array([[x0, y0], [x1, y1]]), -turn % 4)
    (a, b), (cc, d) = c.min(axis=0), c.max(axis=0)
    return (a + shift[0], b + shift[1], cc + shift[0], d + shift[1])


def footprint(matrix: np.ndarray, cx: float, bottom: float, w: float, h: float) -> np.ndarray | None:
    """The robot's footprint on the field (4 x 2 feet) from its box: bottom middle (cx, bottom), width w, height h
    in pixels. None when the box does not land on the floor in front of the camera."""
    if not (w > 0 and h > 0):
        return None
    try:
        left, right, up = _project(matrix, [(cx - w / 2, bottom), (cx + w / 2, bottom), (cx, bottom - 0.3 * h)])
    except cv2.error:
        return None
    if not np.all(np.isfinite([left, right, up])):
        return None
    mid = (left + right) / 2
    away = up - mid                       # a point higher in the picture is further from the camera on the floor
    n = float(np.hypot(*away))
    if n < 1e-6:
        return None
    away /= n
    side = float(np.clip(np.hypot(*(right - left)), ROBOT_MIN_FT, ROBOT_MAX_FT))
    across = np.array([-away[1], away[0]])
    half = across * side / 2
    return np.array([mid - half, mid + half, mid + half + away * side, mid - half + away * side])


def _overlaps(quad: np.ndarray, rect) -> bool:
    x0, y0, x1, y1 = rect
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    q = quad.astype(np.float32)
    if cv2.contourArea(q, oriented=True) < 0:
        q = q[::-1].copy()
    area, _ = cv2.intersectConvexConvex(q, box)
    return area > 1e-4


def grown(rect, margin: float = MARGIN_FT):
    x0, y0, x1, y1 = rect
    return (x0 - margin, y0 - margin, x1 + margin, y1 + margin)


def _alliance(name: str) -> str | None:
    return {"R": "red", "B": "blue"}.get(name[:1].upper()) if name else None


def _samples(path, t0: float, t1: float):
    return [p for p in path if t0 <= p[0] <= t1]


# ----------------------------------------------------------------------------------------- the zones' tape
def _tape_edges(alliance: str, per_edge: int = 12) -> np.ndarray:
    """Points along a zone's tape, its three edges off the wall: (3, per_edge, 2) field feet, audience view."""
    x0, y0, x1, y1 = ZONES[alliance]
    wall_x, inner_x = (x0, x1) if x0 <= 0 else (x1, x0)
    edges = [((wall_x, y0), (inner_x, y0)), ((inner_x, y0), (inner_x, y1)), ((wall_x, y1), (inner_x, y1))]
    s = np.linspace(0.1, 0.9, per_edge)[:, None]
    return np.stack([np.array(a) + s * (np.array(b) - np.array(a)) for a, b in edges])


def tape_mask(frame: np.ndarray, alliance: str, near_px: int = 3) -> np.ndarray:
    """Where the picture shows tape of the alliance's colour, spread by `near_px` (the share of tape-coloured
    pixels within it, 0-1)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    if alliance == "red":       # red to pinkish red gaffer tape
        m = ((h <= 10) | (h >= 160)) & (s >= 80) & (v >= 80)
    else:                       # "electric blue", from cyan to deep blue on camera
        m = (h >= 88) & (h <= 128) & (s >= 90) & (v >= 50)
    k = 2 * near_px + 1
    return cv2.blur(m.astype(np.float32), (k, k))


def _hits(mask: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = mask.shape
    u, v = np.rint(uv[..., 0]), np.rint(uv[..., 1])
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    out = np.zeros(u.shape, dtype=bool)
    out[ok] = mask[v[ok].astype(int), u[ok].astype(int)] >= 0.2
    return out


def _inside(alliance: str) -> np.ndarray:
    """Points inside a zone's bracket, off its tape (audience view)."""
    x0, y0, x1, y1 = ZONES[alliance]
    xs = np.linspace(x0 + 0.3, x1 - 0.3, 2)
    ys = np.linspace(y0 + 0.4, y1 - 0.4, 4)
    return np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)


def _locate(frame: np.ndarray, inv: np.ndarray, k: int, shifts: np.ndarray) -> dict:
    out = {}
    prefer_near = 0.01 * np.hypot(shifts[:, 0], shifts[:, 1])               # ties go to the smaller move
    for a in ALLIANCES:
        mask = tape_mask(frame, a)
        edges = _turn(_tape_edges(a), -k % 4)                                # (3, P, 2)
        rect = np.array(zone_rect(a, k))
        lo, hi = rect[:2] + shifts, rect[2:] + shifts                       # the zone stays on the field
        on_field = np.all(lo >= -0.5, axis=1) & np.all(hi <= FIELD_FEET + 0.5, axis=1)
        allp = edges.reshape(1, -1, 2) + shifts[:, None, :]
        per_edge = _hits(mask, _project(inv, allp.reshape(-1, 2)).reshape(len(shifts), 3, -1, 2)).mean(axis=-1)
        # each edge's best within EDGE_SLACK_FT of the shift along the wall (a max filter over the grid of shifts,
        # whose rows are y and columns x): the fit's stretch shows along the wall; across it, the inner edge decides
        n = int(round(np.sqrt(len(shifts))))
        r = max(1, int(round(EDGE_SLACK_FT / STEP_FT)))
        kernel = np.ones((2 * r + 1, 1) if k % 2 == 0 else (1, 2 * r + 1), np.uint8)
        per_edge = np.stack([cv2.dilate(per_edge[:, e].reshape(n, n).astype(np.float32), kernel).reshape(-1)
                             for e in range(3)], axis=1)
        ins = _turn(_inside(a), -k % 4)[None, :, :] + shifts[:, None, :]
        inside = _hits(mask, _project(inv, ins.reshape(-1, 2)).reshape(len(shifts), -1, 2)).mean(axis=-1)
        score = per_edge.mean(axis=1)
        ok = on_field & (inside <= INSIDE_MAX)
        rank = np.where(ok, score - inside - prefer_near, -np.inf)
        i = int(np.argmax(rank))
        found = bool(ok[i] and score[i] >= TAPE_FOUND and per_edge[i].min() >= EDGE_FOUND)
        out[a] = {"shift": (round(float(shifts[i, 0]), 3), round(float(shifts[i, 1]), 3)),
                  "score": round(float(score[i]) if ok[i] else 0.0, 3), "found": found}
    return out


def locate_zones(frames: list, matrix: np.ndarray, turns=(0, 2)) -> dict | None:
    """Each zone found on its tape near where the field fit puts it. `frames` show the field with the zones clear
    (before the match); the frame where the tape shows best is used. Streams film from the audience, so the field
    is taken as seen from there (turn 0) unless the tape is found only half a turn round (a camera behind the
    field). -> {'turn': k, 'red': {'shift': (dx, dy) feet, 'score': share of tape points seen, 'found': bool},
    'blue': {...}}; None without frames or field."""
    frames = [f for f in frames if f is not None]
    if not frames or matrix is None:
        return None
    try:
        inv = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None
    g = np.arange(-SEARCH_FT, SEARCH_FT + 1e-9, STEP_FT)
    shifts = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)            # (G, 2)
    by_turn = {}
    for k in turns:
        tries = [_locate(f, inv, k, shifts) for f in frames]
        by_turn[k] = max(tries, key=lambda r: (sum(r[a]["found"] for a in ALLIANCES),
                                               sum(r[a]["score"] for a in ALLIANCES)))
    def found(k):
        return sum(by_turn[k][a]["found"] for a in ALLIANCES)
    k = turns[0]
    for other in turns[1:]:
        if found(other) > found(k):
            k = other
    return {"turn": k, **by_turn[k]}


# --------------------------------------------------------------------------------------- matching two views
def register(frame_a: np.ndarray, frame_b: np.ndarray, region: np.ndarray | None = None,
             min_inliers: int = 40) -> np.ndarray | None:
    """The homography taking pixels of `frame_a` to `frame_b` when both show the same scene (same camera, or the
    same camera panned or zoomed), from ORB features inside `region` (a polygon in frame_a pixels); None when
    they do not match (a cut to another camera)."""
    if frame_a is None or frame_b is None:
        return None
    ga = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    mask = None
    if region is not None:
        mask = np.zeros(ga.shape, np.uint8)
        cv2.fillPoly(mask, [np.int32(region)], 255)
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(ga, mask)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < min_inliers or len(kb) < min_inliers:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inl is None or int(inl.sum()) < min_inliers or inl.mean() < 0.3:
        return None
    return H


def field_region(matrix: np.ndarray, pad_ft: float = 1.0) -> np.ndarray:
    """The field (grown by pad_ft) in the picture, as a polygon."""
    c = np.array([[-pad_ft, -pad_ft], [FIELD_FEET + pad_ft, -pad_ft], [FIELD_FEET + pad_ft, FIELD_FEET + pad_ft],
                  [-pad_ft, FIELD_FEET + pad_ft]])
    return _project(np.linalg.inv(matrix), c)


# ------------------------------------------------------------------------------------------------ the views
def view(matrix: np.ndarray, turn: int = 0, shifts: dict | None = None, source: str = "fit") -> dict:
    """What a moment is judged on: the field fit, the turn and each zone in field feet. With `shifts`, only the
    alliances in it have a zone (the others' tape was not found: not judged)."""
    names = ALLIANCES if shifts is None else tuple(shifts)
    shifts = shifts or {}
    return {"matrix": matrix, "turn": turn, "source": source,
            "zones": {a: zone_rect(a, turn, shifts.get(a, (0.0, 0.0))) for a in names}}


def _found(loc) -> dict:
    return {a: loc[a]["shift"] for a in ALLIANCES if loc[a]["found"]} if loc is not None else {}


def find_views(frames: dict, fields: dict) -> dict:
    """The view of each moment. `frames` {'start' | 'auto' | 'teleop': [BGR frames]} ('start' before the match),
    `fields` {moment: field matrix or None} (the field model's fit at that moment).
    -> {'auto': view | None, 'teleop': view | None, 'start': {...what was found on the tape...}}"""
    out = {"start": None, "auto": None, "teleop": None}
    m0 = fields.get("start")
    f0 = (frames.get("start") or [None])[-1]
    loc0 = locate_zones(frames.get("start") or [], m0) if m0 is not None else None
    base = None
    if _found(loc0):
        base = view(m0, loc0["turn"], _found(loc0), "tape")
    out["start"] = {"tape": loc0, "zones_found": sorted(_found(loc0))}
    for moment in ("auto", "teleop"):
        fm = (frames.get(moment) or [None])
        fm = fm[len(fm) // 2]
        if base is not None and fm is not None:
            H = register(f0, fm, field_region(m0))
            if H is not None:   # the same scene: pixels at this moment -> the start's pixels -> the field
                out[moment] = dict(base, matrix=m0 @ np.linalg.inv(H), source="tape, same view")
                continue
        mm = fields.get(moment)
        if mm is None:
            continue
        loc = locate_zones(frames.get(moment) or [], mm)
        if _found(loc):
            out[moment] = view(mm, loc["turn"], _found(loc), "tape, new view")
    return out


# ------------------------------------------------------------------------------------------------ judging
def parked(v: dict, path, alliance: str, t: float, window, margin: float = MARGIN_FT) -> bool | None:
    """Whether one robot is parked at time t on view `v`: the majority of its samples in t + window overlap its
    alliance's zone. None when it was not seen then."""
    zone = grown(v["zones"][alliance], margin)
    votes = []
    for p in _samples(path, t + window[0], t + window[1]):
        fp = footprint(v["matrix"], *p[1:5])
        if fp is not None:
            votes.append(_overlaps(fp, zone))
    if not votes:
        return None
    return sum(votes) * 2 > len(votes)


def windows(clock) -> dict:
    """The video times (from, to) each moment is looked at: before the start, the end of AUTO and the buzzer."""
    return {"start": (clock.start + PRE_WINDOW[0], clock.start + PRE_WINDOW[1]),
            "auto": (clock.auto_end + AUTO_WINDOW[0], clock.auto_end + AUTO_WINDOW[1]),
            "teleop": (clock.end + END_WINDOW[0], clock.end + END_WINDOW[1])}


def park_counts(views: dict | None, paths: dict, clock, margin: float = MARGIN_FT) -> dict | None:
    """PARK at the end of AUTO and at the buzzer, per robot and per alliance. `views` {'auto' | 'teleop': view or
    None} (`find_views`, or `view(matrix)` for a field known for the whole video); `paths` the robots' paths
    {name: [(t, cx, bottom, w, h), ...]} (names R1, R2, B1, B2); `clock` a `count.MatchClock`. A moment without a
    view is not judged (its counts are None). None without a clock or without any view.

    -> {'views': {moment: how it was found}, 'robots': {name: {'auto': bool | None, 'teleop': bool | None}},
        'red': {'auto': n | None, 'teleop': n | None, 'not_seen': n}, 'blue': {...}}"""
    if clock is None or not views or (views.get("auto") is None and views.get("teleop") is None):
        return None
    judged = {(a, p): views.get(p) is not None and a in views[p]["zones"] for a in ALLIANCES for p in ("auto", "teleop")}
    out = {"margin_ft": margin, "robots": {},
           "views": {p: (None if views.get(p) is None else
                         {"source": views[p]["source"], "turn": views[p]["turn"],
                          "zones": {a: [round(float(x), 2) for x in z] for a, z in views[p]["zones"].items()}})
                     for p in ("auto", "teleop")},
           "start": views.get("start")}
    for a in ALLIANCES:
        out[a] = {p: (0 if judged[a, p] else None) for p in ("auto", "teleop")}
        out[a]["not_seen"] = 0
    when = {"auto": (clock.auto_end, AUTO_WINDOW), "teleop": (clock.end, END_WINDOW)}
    for name, path in sorted(paths.items()):
        a = _alliance(name)
        if a is None or not path:
            continue
        r = {p: (parked(views[p], path, a, *when[p], margin) if judged[a, p] else None) for p in ("auto", "teleop")}
        out["robots"][name] = r
        for p in ("auto", "teleop"):
            if not judged[a, p]:
                continue
            if r[p]:
                out[a][p] = min(2, out[a][p] + 1)   # at most two robots per alliance
            elif r[p] is None:
                out[a]["not_seen"] += 1
    return out


# ------------------------------------------------------------------------------------------- from a video
def read_frames(video, times) -> list:
    cap = cv2.VideoCapture(str(video))
    out = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t)) * 1000.0)
            ok, frame = cap.read()
            out.append(frame if ok else None)
    finally:
        cap.release()
    return out


def park_from_video(video, clock, paths: dict, field_model=None, matrix: np.ndarray | None = None,
                    margin: float = MARGIN_FT) -> dict | None:
    """PARK for one video: the field at each moment from `field_model` (anything with `estimate_video`), or the
    saved `matrix` for all, the zones found on their tape, then `park_counts`. None without a clock or a field."""
    if clock is None or (field_model is None and matrix is None):
        return None
    win = windows(clock)
    frames = {m: read_frames(video, np.linspace(t0, t1, 3)) for m, (t0, t1) in win.items()}
    fields = {}
    for m, (t0, t1) in win.items():
        if field_model is None:
            fields[m] = matrix
            continue
        try:
            est = field_model.estimate_video(video, count=3, start_s=max(0.0, t0), end_s=t1)
        except Exception:  # noqa: BLE001 - a moment without a field is not judged
            est = None
        fields[m] = est.homography if est is not None and est.accepted else None
    views = find_views(frames, fields)
    return park_counts(views, paths, clock, margin)


def zone_outline(v: dict, alliance: str) -> list[list[float]]:
    """A view's zone in the picture (pixels), to draw it."""
    x0, y0, x1, y1 = v["zones"][alliance]
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    return [[round(float(u), 1), round(float(w), 1)] for u, w in _project(np.linalg.inv(v["matrix"]), quad)]


def official_park(score: dict) -> dict:
    """Robots parked from one alliance's official FTCScout breakdown: {'auto': n, 'teleop': n} (each robot's
    autoParkPoints / dcParkPoints is 5 when it parked)."""
    return {"auto": sum(1 for k in ("autoParkPoints1", "autoParkPoints2") if score.get(k)),
            "teleop": sum(1 for k in ("dcParkPoints1", "dcParkPoints2") if score.get(k))}


__all__ = ["ZONES", "MARGIN_FT", "MOMENTS", "windows", "footprint", "locate_zones", "register", "view", "find_views",
           "parked", "park_counts", "park_from_video", "zone_outline", "official_park", "zone_rect"]
