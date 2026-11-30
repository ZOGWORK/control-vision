"""Pull Mac results and score the system against official FIRST alliance results.

python eval_batch.py [--sync] [--reanalyze]
- --sync       copy dets/overlay/reports from the three Mac minis into mac/<host>/
- --reanalyze  re-run the engine on every stored detection file with the current code (for tuning)
Metrics (no hand labels exist, so everything is checked against official per-alliance results):
- overlay tips final == official tips (exact) and overlay score final == official total
- engine alliance shots / hive shots vs official tips: correlation and shots-per-tip
"""
import json, pickle, shutil, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
for _p in (ROOT.parent / "control-vision", HERE.parents[1], HERE):
    sys.path.insert(0, str(_p))
HOSTS = {"amelia": "100.102.119.75", "derek": "100.64.169.42", "lexie": "100.77.36.51"}
KEY = str(Path.home() / ".ssh" / "dormlab_windows_ed25519")


def sync():
    for h, ip in HOSTS.items():
        old = ROOT / "mac" / (h + ".old")
        if old.exists() and not (ROOT / "mac" / h).exists():
            old.rename(ROOT / "mac" / h)  # a previous swap was interrupted after moving the good copy aside
        dst = ROOT / "mac" / h
        dst.mkdir(parents=True, exist_ok=True)
        try:
            p = subprocess.run(["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", f"{h}@{ip}",
                                "cd ~/cv5 && tar cf - $(ls -d reports dets overlay cells 2>/dev/null)"],
                               capture_output=True, timeout=900)
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(h, "SYNC FAILED", type(exc).__name__)
            continue
        if p.returncode != 0 or not p.stdout:
            print(h, "SYNC FAILED (ssh exit", p.returncode, ") - keeping the previous copy")
            continue
        new = dst.with_name(h + ".new")  # extract beside the good copy and swap only when the stream was complete
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        x = subprocess.run(["tar", "xf", "-", "-C", str(new)], input=p.stdout)
        if x.returncode != 0:
            shutil.rmtree(new, ignore_errors=True)
            print(h, "SYNC FAILED (tar exit", x.returncode, ") - keeping the previous copy")
            continue
        old = dst.with_name(h + ".old")
        if old.exists() and dst.exists():
            shutil.rmtree(old, ignore_errors=True)  # a finished earlier swap
        if dst.exists():
            dst.rename(old)
        new.rename(dst)
        shutil.rmtree(old, ignore_errors=True)
        print(h, "synced", len(list((dst / "reports").glob("*/*.json"))), "reports")


def collect(reanalyze: bool):
    manifest = {(r["event"], r["label"]): r for r in json.load(open(ROOT / "data" / "manifest.json"))}
    rows = []
    for rep_path in sorted((ROOT / "mac").glob("*/reports/*/*.json")):
        base = rep_path.parents[2]
        ev, lab = rep_path.parent.name, rep_path.stem
        m = manifest.get((ev, lab))
        if not m:
            continue
        try:
            if reanalyze:
                from analyze import analyze
                ov = base / "overlay" / ev / f"{lab}.pkl"
                overlay = pickle.load(open(ov, "rb")) if ov.exists() else None
                cj = base / "cells" / ev / f"{lab}.json"
                cells = [(t, [(c, tuple(b), sc) for c, b, sc in cs]) for t, cs in json.load(open(cj))] if cj.exists() else None
                rep = analyze(base / "dets" / ev / f"{lab}.npz", None, overlay, cells)
            else:
                rep = json.load(open(rep_path))
            new_rows = []
            for a in ("red", "blue"):
                off = m.get(f"{a}_score")
                if not off:
                    continue
                al = rep["alliances"][a]
                new_rows.append({"match": f"{ev}/{lab}", "alliance": a, "tips": off.get("tips"), "total": off.get("total"),
                                 "ov_tips": al.get("tips_overlay"), "ov_score": al.get("score_overlay"),
                                 "shots": al["shots"], "hive": al["hive_shots"], "intakes": al["intakes"],
                                 "overlay": rep.get("overlay_present")})
        except Exception as exc:  # one corrupt or old-format file must not sink the whole evaluation
            print("skip", ev, lab, type(exc).__name__, exc)
            continue
        rows += new_rows
    return rows


def summarize(rows):
    out = {"alliance_rows": len(rows), "matches": len({r["match"] for r in rows})}
    ov = [r for r in rows if r["overlay"] and r["ov_tips"] is not None and r["tips"] is not None]
    out["overlay_rows"] = len(ov)
    if ov:
        out["overlay_tips_exact"] = round(np.mean([r["ov_tips"] == r["tips"] for r in ov]), 3)
        sc = [r for r in ov if r["ov_score"] is not None]
        out["overlay_score_exact"] = round(np.mean([r["ov_score"] == r["total"] for r in sc]), 3) if sc else None
    g = [r for r in rows if r["tips"] is not None]
    if len(g) > 5:
        t = np.array([r["tips"] for r in g], float)
        for k in ("shots", "hive", "intakes"):
            v = np.array([r[k] for r in g], float)
            out[f"corr_{k}_vs_tips"] = round(float(np.corrcoef(v, t)[0, 1]), 3) if v.std() > 0 and t.std() > 0 else None
        tipped = [r for r in g if r["tips"] > 0]
        if tipped:
            out["hive_shots_per_official_tip"] = round(sum(r["hive"] for r in tipped) / sum(r["tips"] for r in tipped), 2)
            out["shots_per_official_tip"] = round(sum(r["shots"] for r in tipped) / sum(r["tips"] for r in tipped), 2)
        zero = [r for r in g if r["tips"] == 0]
        if zero:
            out["mean_hive_shots_when_no_tip"] = round(float(np.mean([r["hive"] for r in zero])), 2)
    return out


if __name__ == "__main__":
    if "--sync" in sys.argv:
        sync()
    rows = collect("--reanalyze" in sys.argv)
    s = summarize(rows)
    print(json.dumps(s, indent=1))
    json.dump({"summary": s, "rows": rows}, open(ROOT / "eval_summary.json", "w"), indent=1)
