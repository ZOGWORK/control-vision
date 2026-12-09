"""Robots in an analysed video: named by alliance (Red 1, Red 2, Blue 1, Blue 2), with an optional team number and a
user fix for a robot's alliance.

The pipeline names its four robot slots R1, R2, B1, B2 from the bumper colour. People see **Red 1 · 27305** style
labels instead: the alliance and its order, then the team number when someone typed one (never required, never
read by OCR). A video showing one alliance only (a practice video) gives **Robot 1**, **Robot 2** in that colour.
What the user sets lives beside the result, ``analysis/video-<id>-robots.json``, so it survives a re-analysis of
the same video. ``apply_robot_info`` gives the result as shown: alliances fixed, shots following their robot, and the
score recomputed as the analysis made it (a score read from the overlay stays as read, except the CELL balls added
at the buzzer, which follow the shots)."""
from __future__ import annotations

import copy
import csv
import json
import re
from pathlib import Path

ALLIANCES = ("red", "blue")


def info_path(result_file: str | Path) -> Path:
    """``…/analysis/video-7.json`` -> ``…/analysis/video-7-robots.json``."""
    p = Path(result_file)
    return p.with_name(f"{p.stem}-robots.json")


def load_info(result_file: str | Path) -> dict:
    """{robot: {"alliance": "red"|"blue", "team": "27305"}} as saved; {} when none."""
    try:
        data = json.loads(info_path(result_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    clean = {}
    for name, entry in data.get("robots", data).items():
        if isinstance(entry, dict):
            item = {}
            if entry.get("alliance") in ALLIANCES:
                item["alliance"] = entry["alliance"]
            team = clean_team(entry.get("team"))
            if team:
                item["team"] = team
            if item:
                clean[str(name)] = item
    return clean


def save_info(result_file: str | Path, info: dict) -> Path:
    path = info_path(result_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"robots": info}, indent=1), encoding="utf-8")
    return path


def clean_team(text) -> str:
    """A team number as typed: digits (and letters, for off-season teams), at most 8; "" when empty."""
    return re.sub(r"[^0-9A-Za-z]", "", str(text or ""))[:8]


MIN_ROBOT_SEEN_S = 2.0   # a slot on the field for less than this is a stray detection that came and went, not a robot
                         # (on a short clip: a quarter of it)
MIN_ROBOT_MOVED = 0.3    # nor one that moved less than this many of its own widths all video (report.moved_sizes)...
STILL_AFTER_S = 20.0     # ...once seen this long: in a short clip a robot may hold still and shoot


def seen_robots(result: dict) -> list[str]:
    """The robots the video showed, in slot order R1, R2, B1, B2. A slot never filled is not a robot, and neither is
    one filled for under MIN_ROBOT_SEEN_S: something taken for a robot for a moment (a bumper-coloured shirt, a robot
    passing outside the field) that then vanished, or something that never moved (a poster on the wall). A real
    robot is on the field for most of the video and drives."""
    robots = result.get("robots") or {}
    window = result.get("window") or [0, 0]
    try:
        length = float(window[1]) - float(window[0])
    except (TypeError, ValueError, IndexError):
        length = 0.0
    min_seen = min(MIN_ROBOT_SEEN_S, 0.25 * length) if length > 0 else MIN_ROBOT_SEEN_S

    def still(r) -> bool:
        return r.get("moved") is not None and r["moved"] < MIN_ROBOT_MOVED and (r.get("seen_s") or 0) >= STILL_AFTER_S

    names = [n for n, r in robots.items() if (r.get("seen_s") or 0) >= min_seen and (r.get("seen_s") or 0) > 0
             and not still(r)]
    return sorted(names, key=lambda n: (n[:1] != "R", n))


def alliance_of(result: dict, name: str, info: dict | None = None) -> str | None:
    fix = (info or {}).get(name, {}).get("alliance")
    if fix in ALLIANCES:
        return fix
    robot = (result.get("robots") or {}).get(name) or {}
    a = robot.get("alliance") or {"R": "red", "B": "blue"}.get(name[:1])
    return a if a in ALLIANCES else None


def labels(result: dict, info: dict | None = None, *, with_team: bool = True) -> dict[str, str]:
    """{slot: label}: Red 1, Red 2, Blue 1, Blue 2 by alliance; Robot 1, Robot 2 when the video shows one alliance
    only; " · <team>" when a team number was entered."""
    info = info or {}
    names = seen_robots(result)
    by = {a: [n for n in names if alliance_of(result, n, info) == a] for a in ALLIANCES}
    one_side = sum(1 for a in ALLIANCES if by[a]) == 1
    out = {}
    for a in ALLIANCES:
        for number, name in enumerate(by[a], start=1):
            out[name] = f"Robot {number}" if one_side else f"{a.title()} {number}"
    for name in names:
        out.setdefault(name, name)
        team = info.get(name, {}).get("team")
        if with_team and team:
            out[name] += f" · {team}"
    return out


def label_of(result: dict, name: str | None, info: dict | None = None) -> str:
    if not name:
        return ""
    return labels(result, info).get(name, name)


def found_text(result: dict, info: dict | None = None) -> str:
    """What the video showed, in words: "2 red robots, 2 blue robots", "1 red robot", "No robots seen"."""
    names = seen_robots(result)
    parts = []
    for a in ALLIANCES:
        n = sum(1 for name in names if alliance_of(result, name, info) == a)
        if n:
            parts.append(f"{n} {a} robot{'' if n == 1 else 's'}")
    return ", ".join(parts) if parts else "No robots seen"


def is_full_match(result: dict, info: dict | None = None) -> bool:
    names = seen_robots(result)
    return all(sum(1 for n in names if alliance_of(result, n, info) == a) == 2 for a in ALLIANCES)


def apply_robot_info(result: dict | None, info: dict | None) -> dict | None:
    """The result as shown: each robot's alliance as fixed by the user, its shots following it, and the
    estimated score and timeline recomputed. Labels are added as ``robot_labels``. The saved result is unchanged."""
    if not result:
        return result
    info = info or {}
    out = copy.deepcopy(result)
    changed = False
    for name, robot in (out.get("robots") or {}).items():
        a = alliance_of(result, name, info)
        if a and robot.get("alliance") != a:
            robot["alliance"] = a
            changed = True
    if changed:
        for item in out.get("shots", []):   # tips keep the alliance the score overlay gave them
            if item.get("robot") in out["robots"]:
                item["alliance"] = out["robots"][item["robot"]]["alliance"]
        from control_vision.analytics.run import rescore   # as analyze_video scored it
        rescore(out)
    out["robot_labels"] = labels(out, info)
    out["robot_info"] = info
    return out


def export_csv(result: dict, folder: str | Path, stem: str | None = None) -> list[Path]:
    """Shots and robots of a shown result as two CSV files (with labels and team numbers); returns their paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = stem or Path(result.get("video_name") or "analysis").stem
    info = result.get("robot_info") or {}
    plain = labels(result, info, with_team=False)
    shots_path, robots_path = folder / f"{stem}-shots.csv", folder / f"{stem}-robots.csv"
    with open(shots_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "robot", "team", "alliance", "ball", "result"])
        for s in result.get("shots", []):
            robot = s.get("robot")
            w.writerow([s["t"], plain.get(robot, "") if robot else "",
                        info.get(robot, {}).get("team", "") if robot else "", s.get("alliance") or "",
                        s.get("ball") or "", s.get("outcome") or ""])
    with open(robots_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["robot", "team", "alliance", "shots", "made", "missed", "tips", "intakes"])
        for name in seen_robots(result):
            r = result["robots"].get(name, {})
            w.writerow([plain.get(name, name), info.get(name, {}).get("team", ""), r.get("alliance") or "",
                        r.get("shots", 0), r.get("made", 0), r.get("missed", 0), r.get("tips", 0),
                        r.get("intakes", 0)])
    return [shots_path, robots_path]
