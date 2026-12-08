"""Drawing an analysed match on its video: thin rings on balls, compact robot tags, shot arcs and a per-robot panel.

Used by the live tracking picture (`live_view`) and by `scripts/analytics/render_trajectory_video.py`. Everything
here draws on a BGR frame in place with OpenCV; coordinates are the frame's own pixels (multiply by `scale` first
when the frame was shrunk). The per-robot numbers come from the result's shots (`run._shot_dict`):

- shots, made, missed, unknown (no outcome) and accuracy = made / (made + missed);
- volleys: shots from one robot launched within VOLLEY_GAP_S of the one before;
- cycle time: the median time between the starts of a robot's volleys.
"""
from __future__ import annotations

from statistics import median

import numpy as np

RED = (70, 70, 235)        # BGR
BLUE = (235, 150, 40)
GREY = (170, 170, 170)
WHITE = (245, 245, 245)
MADE = (90, 220, 90)       # green
MISSED = (60, 90, 245)     # orange-red
UNKNOWN = (190, 190, 190)
OUTCOME_COLOURS = {"made": MADE, "missed": MISSED}
VOLLEY_GAP_S = 1.5         # shots this close together from one robot are one volley
ARC_KEEP_S = 4.0           # an arc stays on screen this long after its flight ends, fading out
PANEL_ROWS = 6             # the panel has a fixed height (a video's frames must all be one size)


def alliance_colour(alliance: str | None) -> tuple[int, int, int]:
    return {"red": RED, "blue": BLUE}.get(alliance or "", GREY)


def robot_tag_text(slot: str | None, teams: dict | None = None) -> str:
    """The tag on a robot: its team number when known (`teams` maps slot -> team), else the slot ("R1")."""
    if slot and teams and teams.get(slot):
        return str(teams[slot])
    return slot or "robot"


def draw_ball_ring(img: np.ndarray, cx: float, cy: float, size: float, colour=WHITE, scale: float = 1.0) -> None:
    """A thin ring sized to the ball, no label."""
    import cv2
    r = max(3, int(round(size * scale / 2)) + 1)
    cv2.circle(img, (int(round(cx * scale)), int(round(cy * scale))), r, colour, 1, cv2.LINE_AA)


def draw_robot_tag(img: np.ndarray, box, text: str, colour, scale: float = 1.0) -> None:
    """Corner brackets on the robot's box and a small tag with `text` above it (no full box)."""
    import cv2
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    arm = max(6, min(x2 - x1, y2 - y1) // 5)
    for (x, y, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * arm, y), colour, 2, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * arm), colour, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.45
    (tw, th), _ = cv2.getTextSize(text, font, fs, 1)
    top = max(0, y1 - th - 8)
    cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 6), colour, -1)
    cv2.putText(img, text, (x1 + 4, top + th + 2), font, fs, WHITE, 1, cv2.LINE_AA)


def draw_shot_arcs(img: np.ndarray, shots: list[dict], t: float, scale: float = 1.0,
                   keep_s: float = ARC_KEEP_S) -> int:
    """Each shot's flight drawn up to time `t`: the arc so far, coloured by outcome (made green, missed orange-red,
    unknown grey), a dot at the release point and, once the flight has ended, a ring (made) or a cross (missed) at
    its end. Arcs fade out `keep_s` seconds after the flight ends. Returns how many arcs were drawn."""
    import cv2
    n = 0
    for s in shots:
        if s["t"] > t or t - s["t_end"] > keep_s:
            continue
        pts = [p for p in s.get("path") or [] if p[0] <= t]
        if not pts:
            continue
        colour = OUTCOME_COLOURS.get(s.get("outcome"), UNKNOWN)
        fade = 1.0 if t <= s["t_end"] else max(0.25, 1.0 - (t - s["t_end"]) / keep_s)
        col = tuple(int(c * fade) for c in colour)
        xy = np.array([[p[1] * scale, p[2] * scale] for p in pts], dtype=np.int32)
        if len(xy) > 1:
            cv2.polylines(img, [xy.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        lx, ly = (int(round(v * scale)) for v in s["launch"])
        cv2.circle(img, (lx, ly), 5, alliance_colour(s.get("alliance")), -1, cv2.LINE_AA)   # release point
        cv2.circle(img, (lx, ly), 5, WHITE, 1, cv2.LINE_AA)
        if t >= s["t_end"]:
            ex, ey = (int(round(v * scale)) for v in s["end"])
            if s.get("outcome") == "made":
                cv2.circle(img, (ex, ey), 7, col, 2, cv2.LINE_AA)
            elif s.get("outcome") == "missed":
                cv2.line(img, (ex - 6, ey - 6), (ex + 6, ey + 6), col, 2, cv2.LINE_AA)
                cv2.line(img, (ex - 6, ey + 6), (ex + 6, ey - 6), col, 2, cv2.LINE_AA)
        n += 1
    return n


def robot_stats(shots: list[dict], t: float | None = None) -> dict:
    """Per robot (shots without a robot under "?"), from the shots launched by time `t` (None: the whole video):
    {name: {"alliance", "shots", "made", "missed", "unknown", "accuracy", "volleys", "cycle_s"}}."""
    by: dict[str, list[dict]] = {}
    for s in shots:
        if t is not None and s["t"] > t:
            continue
        # a shot with no robot is kept under its alliance ("red ?"), or "?" when that is not known either
        by.setdefault(s.get("robot") or (f"{s['alliance']} ?" if s.get("alliance") else "?"), []).append(s)
    out = {}
    for name, mine in by.items():
        mine = sorted(mine, key=lambda s: s["t"])
        made = sum(s.get("outcome") == "made" for s in mine)
        missed = sum(s.get("outcome") == "missed" for s in mine)
        starts = []
        for s in mine:
            if not starts or s["t"] - last > VOLLEY_GAP_S:
                starts.append(s["t"])
            last = s["t"]
        gaps = [b - a for a, b in zip(starts, starts[1:])]
        alliances = [s.get("alliance") for s in mine if s.get("alliance")]
        out[name] = {"alliance": max(set(alliances), key=alliances.count) if alliances else None,
                     "shots": len(mine), "made": made, "missed": missed, "unknown": len(mine) - made - missed,
                     "accuracy": round(made / (made + missed), 3) if made + missed else None,
                     "volleys": len(starts), "cycle_s": round(median(gaps), 1) if gaps else None}
    return out


def draw_robot_panel(img: np.ndarray, stats: dict, teams: dict | None = None, title: str = "",
                     height: int | None = None) -> np.ndarray:
    """A strip under the picture, one row per robot: shots, made, missed, unknown, accuracy and cycle time.
    Returns a new image (the frame with the panel below it)."""
    import cv2
    rows = sorted(stats.items(), key=lambda kv: ("?" in kv[0], kv[0]))
    w = img.shape[1]
    line = 26
    h = height or (34 + line * PANEL_ROWS)
    rows = rows[:max(1, (h - 34) // line)]
    panel = np.full((h, w, 3), 24, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cols = ["Robot", "Shots", "Made", "Missed", "?", "Acc", "Cycle"]
    xs = [16] + [int(w * f) for f in (0.24, 0.36, 0.48, 0.61, 0.70, 0.83)]
    for x, c in zip(xs, cols):
        cv2.putText(panel, c, (x, 22), font, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    if title:
        (tw, _), _ = cv2.getTextSize(title, font, 0.45, 1)
        cv2.putText(panel, title, (w - tw - 12, 22), font, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
    for i, (name, st) in enumerate(rows):
        y = 22 + line * (i + 1)
        colour = alliance_colour(st["alliance"])
        cv2.circle(panel, (xs[0] + 5, y - 5), 5, colour, -1, cv2.LINE_AA)
        acc = "-" if st["accuracy"] is None else f"{100 * st['accuracy']:.0f}%"
        cyc = "-" if st["cycle_s"] is None else f"{st['cycle_s']:.1f} s"
        label = robot_tag_text(name, teams) if "?" not in name else (
            f"{name.split()[0].title()}, robot ?" if name != "?" else "no robot")
        vals = [label, st["shots"], st["made"], st["missed"],
                st["unknown"], acc, cyc]
        for k, (x, v) in enumerate(zip(xs, vals)):
            cv2.putText(panel, str(v), (x + (16 if k == 0 else 0), y), font, 0.55, WHITE, 1, cv2.LINE_AA)
    return np.vstack([img, panel])
