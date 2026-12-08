"""HIVE TIPs from the CELL detector's boxes (HIVE pose changes), checked against the official tip counts and the
score overlay's tip times, on every cached match.

python tip_eval.py FTCSCOUT_DIR OUT_DIR ROOT [ROOT ...] [--grid]

Each ROOT holds cells/EV/Q.json (CELL track) and overlay/EV/Q.pkl (overlay timeline, used for the match clock and
as tip-time truth). Competitions are split by a fixed hash of the event code: "dev" (about a third) chooses the
settings with --grid, "test" is only measured. Writes OUT_DIR/tips.jsonl and OUT_DIR/tip_summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics import count as C  # noqa: E402
from control_vision.analytics.hive import parse_cell_track  # noqa: E402
from control_vision.analytics.io import load_overlay  # noqa: E402


def split_of(event: str) -> str:
    return "dev" if int(hashlib.sha256(event.encode()).hexdigest(), 16) % 3 == 0 else "test"


def official(ftc: Path, ev: str, q: str, cache: dict):
    if ev not in cache:
        p = ftc / f"{ev}.json"
        cache[ev] = {m["id"]: m["scores"] for m in json.loads(p.read_text(encoding="utf-8"))
                     if m.get("tournamentLevel") == "Quals" and m.get("scores")} if p.exists() else {}
    return cache[ev].get(int(q[1:])) if q.startswith("Q") else None


def match_times(pred: list[float], truth: list[float], tol: float = 4.0) -> int:
    """One-to-one matches within tol seconds (greedy by distance)."""
    pairs = sorted((abs(p - t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth) if abs(p - t) <= tol)
    used_p, used_t, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j); n += 1
    return n


def evaluate(matches, params) -> tuple[list, dict]:
    rows = []
    for m in matches:
        if params.get("method") == "stable":
            tips_by = {c: C.detect_tips_stable(m["cells"], c, m["clock"], threshold=params["threshold"],
                                               same_time=params["same_time"], hold=params["hold"], tol=params["tol"])
                       for c in ("red", "blue")}
        else:
            kw = dict(window=params["window"], threshold=params["threshold"])
            other = {c: C.pose_changes(m["cells"], c, **kw) for c in ("red", "blue")}
            tips_by = {c: C.detect_tips_pose(m["cells"], c, m["clock"], other["blue" if c == "red" else "red"],
                                             same_time=params["same_time"], **kw) for c in ("red", "blue")}
        for colour in ("red", "blue"):
            tips = tips_by[colour]
            off = m["off"][colour]
            ov_times = [t for t, _ in m["ov"].live_steps(f"{colour}_tips")] if m["ov"] else []
            rows.append({"event": m["ev"], "match": m["q"], "alliance": colour, "split": split_of(m["ev"]),
                         "vision": len(tips), "vision_auto": sum(x["period"] == "auto" for x in tips),
                         "official": off["autoHiveTips"] + off["dcHiveTips"], "official_auto": off["autoHiveTips"],
                         "overlay_final": m["ov"].final(f"{colour}_tips") if m["ov"] else None,
                         "overlay_times": ov_times, "vision_times": [x["t"] for x in tips],
                         "time_matched": match_times([x["t"] for x in tips], ov_times)})
    out = {}
    for split in ("dev", "test", "all"):
        rs = [r for r in rows if split == "all" or r["split"] == split]
        if not rs:
            continue
        v = np.array([r["vision"] for r in rs]); o = np.array([r["official"] for r in rs])
        tm = sum(r["time_matched"] for r in rs)
        out[split] = {"alliance_matches": len(rs), "events": len({r["event"] for r in rs}),
                      "exact": round(float(np.mean(v == o)), 3), "within1": round(float(np.mean(abs(v - o) <= 1)), 3),
                      "mae": round(float(np.mean(abs(v - o))), 3), "official_mean": round(float(o.mean()), 2),
                      "vision_mean": round(float(v.mean()), 2),
                      "baseline_mae_official_mean": round(float(np.mean(abs(o - o.mean()))), 3),
                      "time_recall_vs_overlay": round(tm / max(1, sum(len(r["overlay_times"]) for r in rs)), 3),
                      "time_precision_vs_overlay": round(tm / max(1, sum(r["vision"] for r in rs)), 3),
                      "auto_exact": round(float(np.mean([r["vision_auto"] == r["official_auto"] for r in rs])), 3)}
        ovr = [r for r in rs if r["overlay_final"] is not None]
        if ovr:
            out[split]["overlay_exact"] = round(float(np.mean([r["overlay_final"] == r["official"] for r in ovr])), 3)
            out[split]["overlay_n"] = len(ovr)
    return rows, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ftcscout")
    ap.add_argument("out")
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--method", choices=("stable", "pose"), default="stable")
    a = ap.parse_args()
    ftc, out = Path(a.ftcscout), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache, matches, seen = {}, [], set()
    for root in map(Path, a.roots):
        for cj in sorted((root / "cells").glob("*/*.json")):
            ev, q = cj.parent.name, cj.stem
            if (ev, q) in seen:
                continue
            off = official(ftc, ev, q, cache)
            if off is None:
                continue
            try:
                cells = parse_cell_track(json.loads(cj.read_text()))
            except (ValueError, TypeError):
                continue
            ov = load_overlay(root / "overlay" / ev / f"{q}.pkl")
            clock = C.MatchClock.from_overlay(ov)
            if clock is None:      # no match clock: tips cannot be placed in the match
                continue
            seen.add((ev, q))
            matches.append({"ev": ev, "q": q, "cells": cells, "ov": ov, "clock": clock, "off": off})
    print("matches", len(matches), flush=True)

    if a.method == "stable":
        params = {"method": "stable", **C.TIP_PARAMS}
        combos = [{"method": "stable", "hold": h, "tol": tl, "threshold": th, "same_time": 2.0}
                  for h, tl, th in itertools.product((2.0, 3.0, 5.0), (0.4, 0.6, 0.9), (0.6, 1.0, 1.5))]
    else:
        params = {"method": "pose", "window": 3, "threshold": 1.0, "same_time": 1.5}
        combos = [{"method": "pose", "window": w, "threshold": th, "same_time": 1.5}
                  for w, th in itertools.product((3, 4, 5, 6), (1.0, 1.5, 2.0))]
    grid_log = []
    if a.grid:
        dev = [m for m in matches if split_of(m["ev"]) == "dev"]
        best = None
        for p in combos:
            _, s = evaluate(dev, p)
            grid_log.append({**p, **s["dev"]})
            print(p, s["dev"]["mae"], s["dev"]["exact"], flush=True)
            if best is None or s["dev"]["mae"] < best[0]:
                best = (s["dev"]["mae"], p)
        params = best[1]
    rows, summary = evaluate(matches, params)
    with open(out / "tips.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary["params"] = params
    summary["grid"] = grid_log
    (out / "tip_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "grid"}, indent=1))


if __name__ == "__main__":
    main()
