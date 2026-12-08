"""SCORE: BIOBUZZ points from the counts in `count.py`, per alliance, with a running score over the match, and the
comparison with the official result.

Point values (Manual TU09, Table 10-2; checked against official breakdowns, e.g. USMIMIQ1 Q1 red: HIVE 56 =
2 TELEOP tips x 20 + 8 CELL balls x 2):

    LEAVE 3 per robot | PARK 5 per robot (AUTO and end of match) | HIVE TIP 20 | ball left in the upward CELL 2
    FLOWER 2 per ball + 5 bottom NECTAR bonus | GARDEN 1 per ball | MINOR / MAJOR FOUL 5 / 20 to the opponent

Vision counts LEAVE, TIPs and CELL balls. PARK, FLOWER, GARDEN and fouls are not counted ("not seen"), so the
fair comparison is with the official points for the same parts (`seen` below), and the official total is shown
beside it.
"""
from __future__ import annotations

LEAVE = 3
PARK = 5
TIP = 20
CELL_BALL = 2
GARDEN_BALL = 1
FLOWER_BALL = 2

SEEN = ("leave", "auto_tips", "teleop_tips", "cell_balls")          # what vision counts
NOT_SEEN = ("park", "flower", "garden", "fouls")                     # what it does not


def points(parts: dict) -> dict:
    """Points per part from counts {'leave', 'auto_tips', 'teleop_tips', 'cell_balls', ...}. A part that is None
    (not counted) stays None; `seen_total` sums the counted parts."""
    pts = {
        "leave": None if parts.get("leave") is None else LEAVE * parts["leave"],
        "auto_tips": None if parts.get("auto_tips") is None else TIP * parts["auto_tips"],
        "teleop_tips": None if parts.get("teleop_tips") is None else TIP * parts["teleop_tips"],
        "cell_balls": None if parts.get("cell_balls") is None else CELL_BALL * parts["cell_balls"],
        "park": None if parts.get("park") is None else PARK * parts["park"],
        "flower": parts.get("flower_points"),
        "garden": None if parts.get("garden") is None else GARDEN_BALL * parts["garden"],
        "fouls": parts.get("foul_points"),
    }
    pts["seen_total"] = sum(pts[k] or 0 for k in SEEN)
    return pts


def vision_parts(counts: dict, alliance: str) -> dict:
    """Counts for one alliance from `count.count_match` output."""
    a = counts["alliances"][alliance]
    return {"leave": a.get("leave"), "auto_tips": a.get("auto_tips"), "teleop_tips": a.get("teleop_tips"),
            "cell_balls": a.get("cell_end"), "park": a.get("park")}


def vision_score(counts: dict) -> dict:
    """{'red': points(...), 'blue': points(...)} from the counts."""
    return {a: points(vision_parts(counts, a)) for a in ("red", "blue")}


def running_score(counts: dict, alliance: str) -> list[tuple[float, int]]:
    """Points the alliance would have if the match ended at each moment: LEAVE from the end of AUTO, 20 per tip
    from its time, plus 2 per ball in the upward CELL at that moment. [(t, points)], one entry per CELL sample."""
    a = counts["alliances"][alliance]
    clock = counts.get("clock")
    leave_pts = LEAVE * (a.get("leave") or 0)
    auto_end = clock["start"] + 30.0 if clock else None
    tip_times = sorted(x["t"] for x in a.get("tips", []))
    out = []
    for t, balls in a.get("cell_series", []):
        if clock and not (clock["start"] - 1 <= t <= clock["end"] + 6):
            continue
        p = TIP * sum(1 for x in tip_times if x <= t) + CELL_BALL * int(round(balls))
        if auto_end is not None and t >= auto_end:
            p += leave_pts
        out.append((round(float(t), 2), int(p)))
    return out


# ------------------------------------------------------------------------------------------------ official
def official_parts(score: dict) -> dict:
    """Counts from one alliance's official FTCScout breakdown (`scores.red` / `scores.blue` of
    /rest/v1/events/2026/<code>/matches)."""
    leave = sum(1 for k in ("autoLeave1", "autoLeave2") if score.get(k))
    park = sum(1 for k in ("autoParkPoints1", "autoParkPoints2", "dcParkPoints1", "dcParkPoints2") if score.get(k))
    return {"leave": leave, "auto_tips": score.get("autoHiveTips"), "teleop_tips": score.get("dcHiveTips"),
            "cell_balls": score.get("dcHivePollenNectar"), "park": park,
            "flower_points": score.get("dcFlowerPoints"), "garden": score.get("dcGardenPollenNectar"),
            "foul_points": score.get("penaltyPointsByOpp"), "total": score.get("totalPoints")}


def official_score(score: dict) -> dict:
    parts = official_parts(score)
    pts = points(parts)
    pts["total"] = parts["total"]
    return pts


def compare(counts: dict, official: dict, overlay_final: dict | None = None) -> dict:
    """Vision against official, per alliance. `official` is FTCScout's {'red': {...}, 'blue': {...}} scores.
    Each alliance: per-part vision / official counts, vision and official seen points, the official total, and the
    overlay's last live score when given ({'red': n, 'blue': n})."""
    out = {}
    for a in ("red", "blue"):
        vp, op = vision_parts(counts, a), official_parts(official[a])
        vs, os_ = points(vp), points(op)
        out[a] = {
            "counts": {k: {"vision": vp.get(k), "official": op.get(k)} for k in SEEN},
            "vision_seen": vs["seen_total"], "official_seen": os_["seen_total"],
            "seen_error": vs["seen_total"] - os_["seen_total"],
            "official_total": op["total"],
            "official_not_seen": None if op["total"] is None else op["total"] - os_["seen_total"],
            "overlay_final": None if overlay_final is None else overlay_final.get(a),
        }
    vw = out["red"]["vision_seen"] - out["blue"]["vision_seen"]
    ow = (out["red"]["official_total"] or 0) - (out["blue"]["official_total"] or 0)
    out["winner"] = {"vision": "red" if vw > 0 else "blue" if vw < 0 else "tie",
                     "official": "red" if ow > 0 else "blue" if ow < 0 else "tie"}
    return out
