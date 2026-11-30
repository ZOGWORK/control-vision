"""Pull Mac results and score the system against official FIRST alliance results.

python eval_batch.py [--sync] [--reanalyze]
- --sync       copy dets/overlay/reports from the three Mac minis into mac/<host>/
- --reanalyze  re-run the engine on every stored detection file with the current code (for tuning)
Metrics (no hand labels exist, so everything is checked against official per-alliance results):
- overlay tips final == official tips (exact) and overlay score final == official total
- engine alliance shots / hive shots vs official tips: correlation and shots-per-tip
"""
import json, pickle, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
for _p in (ROOT.parent / "control-vision", HERE.parents[1], HERE):
    sys.path.insert(0, str(_p))
HOSTS = {"amelia": "100.102.119.75", "derek": "100.64.169.42", "lexie": "100.77.36.51"}
KEY = str(Path.home() / ".ssh" / "dormlab_windows_ed25519")


def sync() -> list[str]:
    """Returns the hosts that synced (reachable and current)."""
    from control_vision.analytics.io import extract_tar_swap, restore_stranded
    synced = []
    for h, ip in HOSTS.items():
        dst = ROOT / "mac" / h
        try:
            restore_stranded(dst)  # a copy moved aside by a killed run is back in place even if this host fails now
            p = subprocess.run(["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", f"{h}@{ip}",
                                "cd ~/cv5 || exit 3; d=$(ls -d reports dets overlay cells 2>/dev/null); if [ -n \"$d\" ] && [ -n \"$(find $d -type f | head -1)\" ]; then tar cf - $d; fi"],
                               capture_output=True, timeout=900)
            if p.returncode != 0:
                raise OSError(f"ssh exit {p.returncode}")
            if not p.stdout:
                print(h, "nothing to sync yet")
                synced.append(h)  # reachable and up to date
                continue
            extract_tar_swap(p.stdout, dst)  # a failed stream never touches the previous copy
        except (subprocess.TimeoutExpired, OSError) as exc:
            print(h, "SYNC FAILED -", exc, "- keeping the previous copy")
            continue
        print(h, "synced", len(list((dst / "reports").glob("*/*.json"))), "reports")
        synced.append(h)
    return synced


def collect(reanalyze: bool, hosts=None):
    manifest = {(r["event"], r["label"]): r for r in json.load(open(ROOT / "data" / "manifest.json"))}
    rows = []
    # reanalyze: every stored detections file (a run that died before its report still has dets); else the reports
    pattern = "dets/*/*.npz" if reanalyze else "reports/*/*.json"
    reps = [p for h in (hosts or HOSTS) for p in (ROOT / "mac" / h).glob(pattern)]  # not <host>.old / .new
    seen = set()
    for rep_path in sorted(reps):
        base = rep_path.parents[2]
        ev, lab = rep_path.parent.name, rep_path.stem
        m = manifest.get((ev, lab))
        if not m or (ev, lab) in seen:  # a match on two minis (re-run, reassigned shard) counts once
            continue
        try:
            if reanalyze:
                from analyze import analyze
                from control_vision.analytics.hive import parse_cell_track
                from control_vision.analytics.io import load_or
                from control_vision.analytics.io import load_overlay
                overlay = load_overlay(base / "overlay" / ev / f"{lab}.pkl")  # damaged or wrong type: score without it
                cjp = base / "cells" / ev / f"{lab}.json"
                cells = load_or(cjp, lambda f: parse_cell_track(json.load(f)), mode="r")
                if cjp.exists() and not cells:  # truncated, wrong-shaped or []: no clip here to detect CELLs again
                    raise ValueError("damaged CELL cache")
                from control_vision.analytics.detect import load_detections
                d0 = load_detections(base / "dets" / ev / f"{lab}.npz")[0]
                if not d0 or d0[0].colour is None:  # no clip here to compute bumper colours from
                    raise ValueError("colourless detections")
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
        seen.add((ev, lab))  # only a copy that scored: a corrupt first copy leaves the match to the next host's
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
    from control_vision.analytics.io import single_instance
    (ROOT / "mac").mkdir(parents=True, exist_ok=True)
    _lock = single_instance(ROOT / "mac" / ".eval.lock")  # one sync/evaluation at a time on mac/
    if _lock is None:
        sys.exit("another eval_batch run is using this folder")
    hosts = None
    if "--sync" in sys.argv:
        hosts = sync()
        if not hosts:
            sys.exit("no host synced; not evaluating stale copies (eval_summary.json left unchanged)")
        if len(hosts) < len(HOSTS):
            print("evaluating only the hosts synced this run:", ", ".join(hosts))
    rows = collect("--reanalyze" in sys.argv, hosts)
    if not rows:  # keep the last good eval_summary.json and say so
        sys.exit("no usable reports collected; eval_summary.json left unchanged")
    s = summarize(rows)
    print(json.dumps(s, indent=1))
    from control_vision.analytics.io import write_atomic
    write_atomic(ROOT / "eval_summary.json",
                 lambda f: json.dump({"summary": s, "hosts": hosts or list(HOSTS), "rows": rows}, f, indent=1))
