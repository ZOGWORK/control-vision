"""The user's fixes to an analysed video's shots: a shot marked made or missed, or credited to another robot.

The analysis is automatic and the user only adjusts (docs/DESIGN.md "Simple flow"). A fix lives beside the result,
``analysis/video-<id>-shots.json``, keyed by the shot's start time to the hundredth of a second, so it survives a
re-analysis that finds the same shot (one that finds it at another time drops the fix). ``apply_shot_fixes`` gives
the result as shown: outcomes and robots replaced, each moved shot following its robot's alliance, the per-robot
counts recounted from the shots and an estimated score recomputed (a score read from the overlay stays as read).
The saved result is never changed."""
from __future__ import annotations

import copy
import json
from pathlib import Path

OUTCOMES = ("made", "missed")
NO_ROBOT = ""   # a fix that says no robot was seen launching the shot


def fixes_path(result_file: str | Path) -> Path:
    """``…/analysis/video-7.json`` -> ``…/analysis/video-7-shots.json``."""
    p = Path(result_file)
    return p.with_name(f"{p.stem}-shots.json")


def shot_key(shot: dict) -> str:
    return f"{float(shot['t']):.2f}"


def clean_fix(fix) -> dict:
    """Only what a fix may hold: ``outcome`` (made / missed) and ``robot`` (a slot name, or "" for none)."""
    if not isinstance(fix, dict):
        return {}
    out = {}
    if fix.get("outcome") in OUTCOMES:
        out["outcome"] = fix["outcome"]
    if isinstance(fix.get("robot"), str) and len(fix["robot"]) <= 16:
        out["robot"] = fix["robot"]
    return out


def load_fixes(result_file: str | Path) -> dict:
    """{shot key: fix} as saved; {} when none or unreadable."""
    try:
        data = json.loads(fixes_path(result_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    shots = data.get("shots") if isinstance(data, dict) else None
    if not isinstance(shots, dict):
        return {}
    return {str(k): f for k, f in ((k, clean_fix(v)) for k, v in shots.items()) if f}


def save_fixes(result_file: str | Path, fixes: dict) -> Path:
    path = fixes_path(result_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"shots": fixes}, indent=1), encoding="utf-8")
    return path


def set_fix(fixes: dict, shot: dict, original: dict | None, **change) -> dict:
    """``fixes`` with ``change`` (outcome= and/or robot=) applied to ``shot``. A field set back to what the analysis
    found is dropped, and a fix with nothing left is removed, so "Undo" is just setting the original values."""
    key = shot_key(shot)
    fix = dict(fixes.get(key, {}))
    fix.update(change)
    fix = clean_fix(fix)
    if original is not None:
        for field in ("outcome", "robot"):
            if field in fix and fix[field] == (original.get(field) or ("" if field == "robot" else None)):
                del fix[field]
    out = {k: v for k, v in fixes.items() if k != key}
    if fix:
        out[key] = fix
    return out


def apply_shot_fixes(result: dict | None, fixes: dict | None) -> dict | None:
    """The result as shown with the user's shot fixes. Each fixed shot gets ``fixed: True`` and keeps what the
    analysis said in ``found`` ({outcome, robot}). Without fixes the result is returned unchanged."""
    if not result or not fixes:
        return result
    out = copy.deepcopy(result)
    robots = out.get("robots") or {}
    changed = False
    for shot in out.get("shots", []):
        fix = fixes.get(shot_key(shot))
        if not fix:
            continue
        found = {"outcome": shot.get("outcome"), "robot": shot.get("robot")}
        if fix.get("outcome") in OUTCOMES:
            shot["outcome"] = fix["outcome"]
        if "robot" in fix and (fix["robot"] == NO_ROBOT or fix["robot"] in robots):
            shot["robot"] = fix["robot"] or None
            if shot["robot"]:
                shot["alliance"] = robots[shot["robot"]].get("alliance") or shot.get("alliance")
        if found != {"outcome": shot.get("outcome"), "robot": shot.get("robot")}:
            shot["fixed"] = True
            shot["found"] = found
            changed = True
    if not changed:
        return out
    for name, robot in robots.items():
        mine = [s for s in out["shots"] if s.get("robot") == name]
        robot["shots"] = len(mine)
        robot["made"] = sum(s["outcome"] == "made" for s in mine)
        robot["missed"] = sum(s["outcome"] == "missed" for s in mine)
        known = robot["made"] + robot["missed"]
        robot["accuracy"] = round(robot["made"] / known, 3) if known else None   # as report.py
    if out.get("score_source") != "overlay":
        from control_vision.analytics.run import estimate_points
        for a in ("red", "blue"):
            out.setdefault("timeline", {})[a] = estimate_points(out["shots"], out.get("tips", []), a)
            out.setdefault("score", {})[a] = out["timeline"][a][-1][1] if out["timeline"][a] else 0
    else:   # the overlay score stays as read; only the CELL balls added at the buzzer follow the shots
        from control_vision.analytics.run import rescore_overlay
        rescore_overlay(out)
    out["shots_fixed"] = sum(1 for s in out["shots"] if s.get("fixed"))
    return out
