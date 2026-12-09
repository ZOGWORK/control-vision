"""Turn engine events into per-robot match analytics.

- Shot outcome: the HIVE cells are where most flights end, so target zones are learned per clip as the densest
  clusters of flight end points; a flight that ends inside a zone counts as "hive", otherwise "miss".
- Tips: steps in the overlay's per-alliance tip counter. Each tip is credited to the alliance robot with the most
  hive shots in the window before it; "shots for the tip" is the alliance's hive shots since its previous tip.
- Held: preload + intakes - shots per robot, clamped to [0, 4]; the preload is the smallest value that keeps the
  count non-negative (robots start with pre-loaded POLLEN).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math

import numpy as np

from .engine import MAX_HELD, MatchAnalyzer, Shot


ZONE_RADIUS_FRAC = 0.09


def learn_target_zones(shots: list[Shot], width: int, max_zones: int = 2) -> list[tuple[float, float, float]]:
    """Densest clusters of flight end points -> [(x, y, radius)]."""
    if len(shots) < 3:
        return []
    pts = np.array([s.end for s in shots], float)
    r = ZONE_RADIUS_FRAC * width
    zones = []
    alive = np.ones(len(pts), bool)
    for _ in range(max_zones):
        if alive.sum() < 3:
            break
        p = pts[alive]
        d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        counts = (d < r).sum(1)
        k = int(np.argmax(counts))
        # the first CELL must hold 12% of all end points; a second one 12% of those left after it, so the alliance
        # that shot less still gets its CELL (36 shots at one, 4 tight at the other: 4 of 4 left, not 4 of 40)
        if counts[k] < max(3, 0.12 * (len(pts) if not zones else len(p))):
            break
        members = p[d[k] < r]
        c = members.mean(0)
        zones.append((float(c[0]), float(c[1]), float(r * 1.3)))
        # remove this cluster's own points only: the two CELLs stand about one radius apart, so a wider cut would
        # swallow the second CELL's cluster and leave one zone for both alliances
        alive &= np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) >= r
    return zones


TAIL_POINTS = 4  # a flight's last points that decide where it ended (made or missed, which CELL), at every frame


def tail_points(stride: int = 1) -> int:
    """How many of a flight's last points to look at when every `stride`-th frame was analysed: about the same stretch
    of time as TAIL_POINTS consecutive frames."""
    return TAIL_POINTS if stride <= 1 else max(2, int(TAIL_POINTS / stride + 0.5))


def classify_shots(shots: list[Shot], zones, tail_n: int = TAIL_POINTS) -> None:
    for s in shots:
        if not zones:
            s.outcome = "unknown"
            continue
        hit = any(math.hypot(s.end[0] - x, s.end[1] - y) <= rr for x, y, rr in zones)
        # a flight passing through the zone near its end also counts (ball lost behind the cell frame)
        if not hit:
            tail = s.path[-tail_n:]
            hit = any(math.hypot(p[1] - x, p[2] - y) <= rr for p in tail for x, y, rr in zones)
        s.outcome = "hive" if hit else "miss"


def attribute_tips(shots: list[Shot], tip_steps: dict[str, list[tuple[float, int]]], lag_s: float = 1.5,
                   window_s: float = 12.0) -> list[dict]:
    tips = []
    for alliance, raw in tip_steps.items():
        steps: list[tuple[float, int]] = []
        for t, n in raw:  # a counter jump of 2+ in one sample arrives as one step per level at the same time
            if steps and steps[-1][0] == t:
                steps[-1] = (t, steps[-1][1] + n)
            else:
                steps.append((t, n))
        prev_t = -1e9
        for t, n in steps:
            ally = [s for s in shots if s.alliance == alliance and s.t_end <= t + lag_s]
            since = [s for s in ally if s.t_end > prev_t + lag_s]
            hive_since = [s for s in since if s.outcome == "hive"]
            recent = [s for s in hive_since if s.t_end >= t - window_s]  # no hive shot: no robot is credited
            by = defaultdict(int)
            for s in recent:
                if s.robot is not None:  # unattributed flights still count toward the alliance, not a robot
                    by[s.robot] += 1
            robot = max(by, key=by.get) if by else None
            for _ in range(n):
                tips.append({"t": round(t, 1), "alliance": alliance, "robot": robot,
                             "shots_since_prev_tip": len(since), "hive_shots_since_prev_tip": len(hive_since),
                             "levels_at_once": n,
                             "contributors": dict(by)})
            prev_t = t
    tips.sort(key=lambda d: d["t"])
    return tips


def held_timeline(an: MatchAnalyzer) -> dict[str, dict]:
    out = {}
    for name in an.robots.slots:
        ev = [(i.t, +1) for i in an.intakes if i.robot == name] + [(s.t_start, -1) for s in an.shots if s.robot == name]
        ev.sort(key=lambda e: (e[0], -e[1]))  # same frame: the intake first, so a grab-and-shoot is no phantom preload
        run, low = 0, 0
        for _, d in ev:
            run += d
            low = min(low, run)
        preload = min(MAX_HELD, -low)
        cur, series = preload, [(0.0, preload)]
        for t, d in ev:
            cur = max(0, min(MAX_HELD, cur + d))
            series.append((round(t, 2), cur))
        out[name] = {"preload_inferred": preload, "series": series,
                     "max_held": max(v for _, v in series), "end_held": series[-1][1]}
    return out


def assign_alliance_by_zone(an: MatchAnalyzer, zones, colours) -> int:
    """Robots shoot at their own alliance's CELL (95% of labelled made shots), so the coloured zone a flight ends
    in or nearest decides its alliance; bumper colour is close to a coin flip on broadcast video. The shot is
    re-credited to the nearest robot of that alliance at launch. When the nearest zone's colour is unknown the shot
    keeps its alliance (its CELL may be the other colour). Returns how many shots changed alliance."""
    from .engine import _nearest_robot_at
    changed = 0
    n = tail_points(getattr(an, "stride", 1))
    for s in an.shots:
        best, bd = None, 1e9
        for (x, y, r), c in zip(zones, colours):
            d = min(math.hypot(p[1] - x, p[2] - y) for p in (s.path[-n:] or [(s.t_end, *s.end[:2])])) / r
            if d < bd:
                best, bd = c, d
        if best is None or bd > 3.0:
            continue
        if s.alliance != best:
            changed += 1
            s.alliance = best
            p0 = s.path[0] if s.path else (s.t_start, *s.launch[:2])
            s.robot = _nearest_robot_at(an.robots, p0[0], p0[1], p0[2], 10.0, alliance=best, loose=True)
    return changed


CELL_PAD = 0.15        # a flight ending this far (fraction of the box) outside a detected CELL still counts as in
CELL_ALLIANCE_DIST = 2.5  # flights ending within this many CELL sizes take that CELL's colour as their alliance


def classify_by_cells(an: MatchAnalyzer, cell_track) -> None:
    """Outcome and alliance from detected CELL boxes at the time of each shot.

    hive = the flight's last points fall inside a CELL box (padded); alliance = colour of the CELL the flight ends in
    (robots shoot at their own alliance's CELL, 95% of labelled made shots). A flight that hits no CELL takes the
    colour of the nearest one only when CELLs of both colours were seen near the shot; with one colour seen (the
    target CELL may be hidden) it keeps the zone outcome and alliance. With no CELLs seen it keeps the zone result."""
    from .engine import _nearest_robot_at
    from .hive import cells_near
    for s in an.shots:
        cells = cells_near(cell_track, s.t_end)
        tail = s.path[-tail_points(getattr(an, "stride", 1)):] or [(s.t_end, *s.end[:2])]
        if not cells:
            continue  # no CELL seen near this time: keep the zone outcome
        both = {c[0] for c in cells} == {"red", "blue"}
        hit, hd, best, bd = None, 1e9, None, 1e9
        for colour, (x0, y0, x1, y1), _ in cells:
            px, py = CELL_PAD * (x1 - x0), CELL_PAD * (y1 - y0)
            size = max(x1 - x0, y1 - y0)
            d = min(math.hypot(p[1] - (x0 + x1) / 2, p[2] - (y0 + y1) / 2) for p in tail) / size
            # padded boxes of side-by-side CELLs overlap: a tail in both counts for the nearer CELL
            if d < hd and any(x0 - px <= p[1] <= x1 + px and y0 - py <= p[2] <= y1 + py for p in tail):
                hit, hd = colour, d
            if d < bd:
                best, bd = colour, d
        if not hit and not both:
            continue  # the other CELL was not seen: keep the zone outcome and the alliance rather than guess
        s.outcome = "hive" if hit else "miss"
        colour = hit or (best if bd <= CELL_ALLIANCE_DIST else None)
        if colour and colour != s.alliance:
            s.alliance = colour
            p0 = s.path[0] if s.path else (s.t_start, *s.launch[:2])
            s.robot = _nearest_robot_at(an.robots, p0[0], p0[1], p0[2], 10.0, alliance=colour, loose=True)


def moved_sizes(path) -> float | None:
    """How far a robot went over the video, in its own widths: the spread (10th to 90th percentile) of its ground
    point. A real robot drives (every robot on the labelled and practice videos: 2 or more); something taken for a
    robot that never moves (a poster on the wall, a robot parked off the field) stays near 0. None: no path."""
    if not path:
        return None
    a = np.asarray([p[:4] for p in path], dtype=float)   # t, centre x, bottom, width
    w = float(np.median(a[:, 3])) or 1.0
    dx = np.percentile(a[:, 1], 90) - np.percentile(a[:, 1], 10)
    dy = np.percentile(a[:, 2], 90) - np.percentile(a[:, 2], 10)
    return round(float(np.hypot(dx, dy)) / max(w, 1.0), 2)

def build_report(an: MatchAnalyzer, width: int, overlay=None, match_start_s: float = 0.0, frame=None,
                 cell_track=None) -> dict:
    zones = learn_target_zones(an.shots, width)
    classify_shots(an.shots, zones, tail_points(getattr(an, "stride", 1)))
    zone_cols = [None] * len(zones)
    if cell_track is not None:  # present, even if empty: classify_by_cells keeps zone results per shot, no zone alliance
        classify_by_cells(an, cell_track)
    elif frame is not None and zones:
        from .hive import zone_colours
        zone_cols = zone_colours(frame, zones)
        assign_alliance_by_zone(an, zones, zone_cols)
    tip_steps = {}
    if overlay is not None and overlay.present:
        live = getattr(overlay, "live_steps", None) or overlay.steps
        tip_steps = {"red": live("red_tips"), "blue": live("blue_tips")}
    tips = attribute_tips(an.shots, tip_steps)
    held = held_timeline(an)
    robots = {}
    for name, slot in an.robots.slots.items():
        sh = [s for s in an.shots if s.robot == name]
        it = [i for i in an.intakes if i.robot == name]
        hive = [s for s in sh if s.outcome == "hive"]
        speeds = [s.speed_fps for s in sh if s.speed_fps > 0]
        known = [x for x in sh if x.outcome in ("hive", "miss")]  # unknown outcomes are not misses
        robots[name] = {
            "alliance": slot.alliance,
            # one path point per analysed frame: at every n-th frame each point stands for n frames of video
            "seen_s": round(len(slot.path) * max(1, int(getattr(an, "stride", 1) or 1)) / max(an.fps, 1), 1),
            "moved": moved_sizes(slot.path),
            "intakes": len(it),
            "pollen_collected": sum(i.ball == "pollen" for i in it),
            "nectar_collected": sum(i.ball != "pollen" for i in it),
            "shots": len(sh),
            "pollen_shots": sum(s.ball == "pollen" for s in sh),
            "nectar_shots": sum(s.ball != "pollen" for s in sh),
            "hive_shots": len(hive),
            "accuracy": round(len(hive) / len(known), 3) if known else None,
            "launch_speed_fps_median": round(float(np.median(speeds)), 1) if speeds else None,
            "launch_angle_deg_median": round(float(np.median([s.angle_deg for s in sh])), 1) if sh else None,
            "tips": sum(1 for t in tips if t["robot"] == name),
            "shots_per_tip": None,
            "held": held[name],
        }
        n_tips = robots[name]["tips"]
        if n_tips:
            robots[name]["shots_per_tip"] = round(
                # tips that rose together share one window of shots: count that window once
                sum(t["shots_since_prev_tip"] / t.get("levels_at_once", 1) for t in tips if t["robot"] == name) / n_tips, 1)
    alliances = {}
    for a in ("red", "blue"):
        names = [n for n, r in robots.items() if r["alliance"] == a]
        alliances[a] = {k: sum(robots[n][k] for n in names) for k in
                        ("intakes", "pollen_collected", "nectar_collected")}
        # shots count by alliance, including flights whose launching robot was not identified
        ash = [x for x in an.shots if x.alliance == a]
        alliances[a]["shots"] = len(ash)
        alliances[a]["hive_shots"] = sum(x.outcome == "hive" for x in ash)
        alliances[a]["shots_unattributed"] = sum(x.robot is None for x in ash)
        alliances[a]["tips_overlay"] = overlay.final(f"{a}_tips") if overlay is not None and overlay.present else None
        alliances[a]["tips_live"] = len(tip_steps.get(a, []))
        alliances[a]["score_overlay"] = overlay.final(f"{a}_score") if overlay is not None and overlay.present else None
    alliances["unknown"] = {"shots": sum(x.alliance is None for x in an.shots),
                            "hive_shots": sum(x.alliance is None and x.outcome == "hive" for x in an.shots)}
    return {
        "frames": an.n_frames, "fps": an.fps, "target_zones": zones, "zone_colours": zone_cols,
        "robots": robots, "alliances": alliances, "tips": tips,
        "shots": [asdict(s) for s in an.shots],
        "intakes": [asdict(i) for i in an.intakes],
        "overlay_present": bool(overlay is not None and overlay.present),
    }
