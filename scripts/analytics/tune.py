"""Autonomous tuning loop for the shot/intake thresholds, scored against official per-alliance HIVE tips.

No hand labels exist, so the objective is agreement with official results: a good shot detector's per-alliance
hive-shot count should rise with the alliance's official tip count (Pearson r over all alliance-matches), and
alliances with zero tips should show few hive shots. Ball tracking is the slow part and does not depend on the
thresholds, so tracks are computed once per match (cached) and only the cheap event stage is re-run per config.

python tune.py [--loop]   (writes tune_results.json, and final/ with its reports and the best_params.json that made them)
"""
import itertools, json, pickle, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
for _p in (ROOT.parent / "control-vision", HERE.parents[1], HERE):
    sys.path.insert(0, str(_p))
HOSTS = {"amelia": "100.102.119.75", "derek": "100.64.169.42", "lexie": "100.77.36.51"}
KEY = str(Path.home() / ".ssh" / "dormlab_windows_ed25519")
from control_vision.analytics.io import (cache_tagged, extract_tar_swap, load_overlay, remove_swapped,  # noqa: E402
                                        load_track_cache, restore_stranded, single_instance, swap_dir, tag_cache,
                                        write_atomic)

GRID = {"speed": [2.0, 3.0, 4.5, 6.0], "rise": [0.0, 1.5], "zone": [0.06, 0.09, 0.12], "pts": [3, 4]}


def sync():
    failed = []
    for src in ("cv", "cv5"):
        for h, ip in HOSTS.items():
            dst = ROOT / "sync" / src / h
            try:
                p = subprocess.run(["ssh", "-i", KEY, "-o", "StrictHostKeyChecking=no", f"{h}@{ip}",
                                    f"if [ -d ~/{src} ]; then cd ~/{src} && d=$(ls -d dets overlay 2>/dev/null); "
                                    f"if [ -n \"$d\" ] && [ -n \"$(find $d -type f | head -1)\" ]; then tar cf - $d; fi; fi"],
                                   capture_output=True,
                                   timeout=1800)
            except (subprocess.TimeoutExpired, OSError) as exc:
                failed.append(f"{h}:{src} {type(exc).__name__}")
                continue
            if p.returncode != 0:
                failed.append(f"{h}:{src} ssh exit {p.returncode}")
                continue
            if not p.stdout:  # that host has no ~/{src}, or no files in it yet: drop any old local copy
                try:
                    remove_swapped(dst)  # under the swap lock: a reader of this copy finishes first
                except OSError as exc:
                    failed.append(f"{h}:{src} {exc}")
                continue
            try:
                extract_tar_swap(p.stdout, dst)  # a truncated stream never mixes into the live cache
            except OSError as exc:
                failed.append(f"{h}:{src} {exc}")
    if failed:
        raise RuntimeError("sync failed, not tuning on stale data: " + ", ".join(failed))


def build_tracks(det: Path):
    """Run the tracker once and cache the analyzer (with its finished ball tracks); None if that match fails."""
    try:
        return _build_tracks(det)
    except Exception as exc:  # a file that loads but breaks tracking must not end the whole run
        print("skip", det, type(exc).__name__, exc, flush=True)
        return None


def _build_tracks(det: Path):
    # outside sync/, which every sync swaps wholesale; keyed by the synced file's path below sync/
    cache = ROOT / "track_cache" / det.relative_to(ROOT / "sync").with_suffix(".tracks.pkl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    st = det.stat()
    from control_vision.analytics.engine import TRACKER_VERSION
    version = f"{TRACKER_VERSION} {st.st_size} {int(st.st_mtime)}"  # other tracker code: rebuild  # tar keeps the mini's mtime: a re-detected file changes this
    if cache.exists():
        if cache_tagged(cache, version) and load_track_cache(cache) is not None:
            return cache
        cache.unlink()  # stale (detections changed), truncated or wrong-shaped: rebuild
    from control_vision.analytics.detect import load_detections
    from control_vision.analytics.engine import MatchAnalyzer
    try:
        dets, fps, size = load_detections(det)
    except Exception as exc:  # truncated by a partial sync: skip this match, keep tuning
        print("skip", det, type(exc).__name__, exc, flush=True)
        return None
    if not dets or dets[0].colour is None:
        return None
    an = MatchAnalyzer(fps)
    an.keep_tracks = True
    for d in dets:
        an.step(d, None)
    an.finish()
    _st = write_atomic(cache, lambda f: pickle.dump((an, size), f), "wb")
    tag_cache(cache, version, _st)
    return cache


def score_config(args):
    caches, params = args
    from control_vision.analytics import engine, report
    engine.MIN_SHOT_SPEED_FPS, engine.MIN_RISE_DIAM, report.ZONE_RADIUS_FRAC, engine.MIN_FLIGHT_PTS = params
    rows = []
    for cache, official, ovp in caches:
        loaded = load_track_cache(cache)
        if loaded is None:
            continue  # damaged since build_tracks accepted it: skip this match
        an, size = loaded
        an.rescore()
        overlay = load_overlay(ovp)  # a damaged overlay costs this match its tips, not the run
        rep = report.build_report(an, size[0], overlay)
        for a in ("red", "blue"):
            rows.append((official[a], rep["alliances"][a]["hive_shots"], rep["alliances"][a]["shots"]))
    t = np.array([r[0] for r in rows], float)
    h = np.array([r[1] for r in rows], float)
    s = np.array([r[2] for r in rows], float)
    r_h = float(np.corrcoef(h, t)[0, 1]) if h.std() > 0 and t.std() > 0 else 0.0
    r_s = float(np.corrcoef(s, t)[0, 1]) if s.std() > 0 and t.std() > 0 else 0.0
    return {"params": params, "r_hive_vs_tips": round(r_h, 3), "r_exact": r_h, "r_shots_vs_tips": round(r_s, 3),
            "mean_hive": round(float(h.mean()), 2), "mean_shots": round(float(s.mean()), 2),
            "hive_per_tip": round(float(h[t > 0].sum() / max(1, t[t > 0].sum())), 2),
            "hive_when_no_tip": round(float(h[t == 0].mean()), 2) if (t == 0).any() else None, "n": len(rows)}


MIN_TUNE_MATCHES = 10


def main_once():
    restore_stranded(ROOT / "final")  # a final/ moved aside by a killed swap is back even if this run fails early
    sync()
    manifest = {(r["event"], r["label"]): r for r in json.load(open(ROOT / "data" / "manifest.json"))}
    found = {s: sorted((ROOT / "sync" / s).glob("*/dets/*/*.npz")) for s in ("cv5", "cv")}
    # prefer v0.5 detections: cv only when cv5 has fewer than 20 and cv has more
    src = "cv5" if len(found["cv5"]) >= 20 or len(found["cv5"]) >= len(found["cv"]) else "cv"
    dets = found[src]
    with Pool(6) as pool:
        caches = pool.map(build_tracks, dets)
    chosen = {}  # (ev, lab) -> item: the same match synced from two hosts counts once
    for det, cache in zip(dets, caches):
        ev, lab = det.parent.name, det.stem
        m = manifest.get((ev, lab))
        if cache is None or not m or any((m.get(f"{a}_score") or {}).get("tips") is None for a in ("red", "blue")):
            continue
        ov = det.parents[2] / "overlay" / ev / f"{lab}.pkl"
        prev = chosen.get((ev, lab))
        if prev is not None and (load_overlay(prev[2]) is not None or load_overlay(ov) is None):
            continue  # keep the first copy unless only this one has a readable overlay (tip attribution needs it)
        chosen[(ev, lab)] = (cache, {"red": m["red_score"]["tips"], "blue": m["blue_score"]["tips"]}, str(ov))
    items = list(chosen.values())
    if len(items) < MIN_TUNE_MATCHES:  # a correlation over a handful of alliances is noise (2 points give r = 1)
        raise RuntimeError(f"{len(items)} usable matches in sync/{src} (need {MIN_TUNE_MATCHES}); "
                           "previous tune_results.json and best_params.json kept")
    configs = list(itertools.product(GRID["speed"], GRID["rise"], GRID["zone"], GRID["pts"]))
    with Pool(6) as pool:
        res = pool.map(score_config, [(items, c) for c in configs])
    # best correlation first; on a tie, fewer hive shots credited to alliances that scored no tips
    res.sort(key=lambda r: (-r["r_exact"], r["hive_when_no_tip"] if r["hive_when_no_tip"] is not None else 0.0))
    write_atomic(ROOT / "tune_results.json",
                 lambda f: json.dump({"source": src, "matches": len(items), "time": time.ctime(), "results": res}, f, indent=1))
    rs = [r["r_exact"] for r in res]
    if not (np.isfinite(rs[0]) and rs[0] > 0 and rs[0] > min(rs)):
        raise RuntimeError(f"no config correlates with tips (best r={rs[0]}, all tied={rs[0] == min(rs)}); "
                           "best_params.json and final/ left unchanged")
    best = res[0]["params"]
    # final per-match reports with the best params
    import shutil
    restore_stranded(ROOT / "final")
    shutil.rmtree(ROOT / "final.new", ignore_errors=True)
    if (ROOT / "final.new").exists():  # a leftover report from an older run must never be published as this run's
        raise RuntimeError(f"cannot clear {ROOT / 'final.new'}; final/ and best_params.json left unchanged")
    from control_vision.analytics import engine, report
    written = 0  # reports this run wrote (not whatever the staging folder holds)
    engine.MIN_SHOT_SPEED_FPS, engine.MIN_RISE_DIAM, report.ZONE_RADIUS_FRAC, engine.MIN_FLIGHT_PTS = best
    for cache, official, ovp in items:
        loaded = load_track_cache(cache)
        if loaded is None:
            continue
        an, size = loaded
        an.rescore()
        overlay = load_overlay(ovp)
        rep = report.build_report(an, size[0], overlay)
        det = Path(cache).with_suffix("").with_suffix(".npz")
        ev, lab = det.parent.name, det.stem
        rep["match"] = manifest[(ev, lab)]
        rep["tune_params"] = list(best)  # each report says which params made it, whatever best_params.json says
        out = ROOT / "final.new" / ev / f"{lab}.json"  # staged: final/ and best_params.json change together
        out.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(out, lambda f: json.dump(rep, f, indent=1, default=float))
        written += 1
    if written < len(items):  # a cache that stopped loading since scoring: a partial set must not replace final/
        raise RuntimeError(f"{written} of {len(items)} final reports written; final/ and best_params.json left unchanged")
    # best_params.json is staged inside final.new, so the reports and the params that made them swap in together
    write_atomic(ROOT / "final.new" / "best_params.json", lambda f: json.dump(
        {"MIN_SHOT_SPEED_FPS": best[0], "MIN_RISE_DIAM": best[1], "ZONE_RADIUS_FRAC": best[2], "MIN_FLIGHT_PTS": best[3],
         "objective": res[0]}, f, indent=1))
    # one swap publishes reports and params together; no separate top-level copy that a kill between two writes could
    # leave out of step (a stale one from older runs is removed, so nothing reads it)
    swap_dir(ROOT / "final.new", ROOT / "final")
    try:  # published above; removing the stale top-level copy is cleanup only
        (ROOT / "best_params.json").unlink(missing_ok=True)
    except OSError as exc:
        print(f"warning: final/ published, but the old {ROOT / 'best_params.json'} remains: {exc}", flush=True)
    print(time.ctime(), src, len(items), "matches; best", res[0], flush=True)


if __name__ == "__main__":
    # one tune per ROOT: sync swaps, track caches and final/ are shared, so an overlapping run would race this one
    _lock = single_instance(ROOT / ".tune.lock")
    if _lock is None:
        sys.exit("another tune.py run is using this folder")
    while True:
        try:
            main_once()
        except Exception as exc:
            import traceback; traceback.print_exc()
            if "--loop" not in sys.argv:
                sys.exit(1)  # schedulers and operators must see the failure; best_params.json was left as it was
        if "--loop" not in sys.argv:
            break
        time.sleep(1800)
