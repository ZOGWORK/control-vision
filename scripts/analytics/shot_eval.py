"""Ball trajectories (shots) checked against the official HIVE results, on every cached match report.

python shot_eval.py FTCSCOUT_DIR OUT_DIR ROOT [ROOT ...]

Each ROOT holds reports/EV/Q.json (the analyzer's report: every tracked flight with its launch point, path, launching
robot and made/missed outcome). There is no per-shot truth, so the shots are checked against what the official
breakdown does give per alliance: HIVE points = TIPs x 20 + balls left in the up CELL x 2. Every ball in those points
went in by a shot, so an alliance's made shots should rise with its HIVE points.

Measured per split (competitions split by the same fixed hash as tip_eval: "dev" fits, "test" is only measured):
- correlation of made shots (and of all shots) with official HIVE points;
- a straight-line fit of HIVE points on made shots (fitted on dev), its test error against the baseline that always
  says the dev mean;
- made shots per official TIP (how many balls the tracker saw go in per tip);
- how often a shot has a launching robot (release point credited), and the made share.
Writes OUT_DIR/shots.jsonl (one row per alliance-match) and OUT_DIR/shot_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tip_eval import official, split_of  # noqa: E402


def alliance_rows(rep: dict, off: dict, ev: str, q: str) -> list[dict]:
    rows = []
    shots = rep.get("shots") or []
    for k, colour in ((1, "red"), (2, "blue")):
        o = off[colour]
        mine = [s for s in shots if s.get("alliance") == colour]
        made = [s for s in mine if s.get("outcome") in ("hive", "made")]
        tips = o["autoHiveTips"] + o["dcHiveTips"]
        balls = o["dcHivePollenNectar"]
        rows.append({"event": ev, "match": q, "alliance": colour, "split": split_of(ev),
                     "shots": len(mine), "made": len(made), "with_robot": sum(s.get("robot") is not None for s in mine),
                     "unknown_outcome": sum(s.get("outcome") == "unknown" for s in mine),
                     "official_tips": tips, "official_cell_balls": balls, "official_hive_points": 20 * tips + 2 * balls,
                     "vision_tips_overlay": sum(t.get("alliance") == colour for t in rep.get("tips") or [])})
    return rows


def corr(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def summarise(rows: list[dict]) -> dict:
    dev = [r for r in rows if r["split"] == "dev"]
    x = np.array([r["made"] for r in dev], float)
    y = np.array([r["official_hive_points"] for r in dev], float)
    slope, icpt = (np.polyfit(x, y, 1) if len(dev) > 2 and x.std() > 0 else (0.0, float(y.mean()) if len(y) else 0.0))
    out = {"fit_on_dev": {"points_per_made_shot": round(float(slope), 2), "intercept": round(float(icpt), 2)}}
    for split in ("dev", "test", "all"):
        rs = [r for r in rows if split == "all" or r["split"] == split]
        if not rs:
            continue
        made = np.array([r["made"] for r in rs], float)
        allsh = np.array([r["shots"] for r in rs], float)
        hp = np.array([r["official_hive_points"] for r in rs], float)
        tips = np.array([r["official_tips"] for r in rs], float)
        pred = slope * made + icpt
        with_tips = [r for r in rs if r["official_tips"] > 0]
        out[split] = {
            "alliance_matches": len(rs), "events": len({r["event"] for r in rs}),
            "shots_per_alliance_match": round(float(allsh.mean()), 2),
            "made_per_alliance_match": round(float(made.mean()), 2),
            "made_share": round(float(made.sum() / max(1, allsh.sum())), 3),
            "shots_with_launching_robot": round(sum(r["with_robot"] for r in rs) / max(1, allsh.sum()), 3),
            "corr_made_vs_hive_points": corr(made, hp), "corr_all_shots_vs_hive_points": corr(allsh, hp),
            "corr_made_vs_official_tips": corr(made, tips),
            "hive_points_mae_from_made_shots": round(float(np.mean(abs(pred - hp))), 2),
            "hive_points_mae_baseline_dev_mean": round(float(np.mean(abs(float(y.mean()) - hp))), 2),
            "official_hive_points_mean": round(float(hp.mean()), 2),
            "made_shots_per_official_tip_median": (round(float(np.median([r["made"] / r["official_tips"]
                                                                          for r in with_tips])), 2)
                                                   if with_tips else None),
            "alliance_matches_with_tips_and_zero_made": sum(r["made"] == 0 for r in with_tips),
            "alliance_matches_with_tips": len(with_tips),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ftcscout")
    ap.add_argument("out")
    ap.add_argument("roots", nargs="+")
    a = ap.parse_args()
    ftc, out = Path(a.ftcscout), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache, rows, seen, no_off = {}, [], set(), 0
    for root in map(Path, a.roots):
        for rp in sorted((root / "reports").glob("*/*.json")):
            ev, q = rp.parent.name, rp.stem
            if (ev, q) in seen:
                continue
            off = official(ftc, ev, q, cache)
            if off is None:
                no_off += 1
                continue
            try:
                rep = json.loads(rp.read_text())
            except ValueError:
                continue
            seen.add((ev, q))
            rows.extend(alliance_rows(rep, off, ev, q))
    with open(out / "shots.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = summarise(rows)
    s["matches"] = len(seen)
    s["reports_without_official"] = no_off
    (out / "shot_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
