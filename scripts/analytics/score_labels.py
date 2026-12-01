"""Score the shot engine against hand labels (labels/<EV>/<Q>.json, see labels/LABELING.md).

python score_labels.py [--params speed,rise,zone,pts] [--verbose]

The engine is re-run from cached ball tracks (track_cache/cv5/<host>/dets/<EV>/<Q>.tracks_<TRACKER_VERSION>.pkl, built
by --build here), so threshold changes can be scored without re-detecting. Matching is one-to-one by launch time within MATCH_S seconds (labels
are read off 0.25 s tiles, and the engine's launch is its first fast flight frame).

Reports per label set: shot recall and precision, hive ("made") recall and precision, alliance attribution
accuracy on matched shots, and per-window counts.
"""
import argparse, json, pickle, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "analytics-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
MATCH_S = 0.8
LABEL_CELL_MAX_DT = float("inf")  # labelled boxes hold until the framing changes (the next label)
_CACHE = {}
CELL_ALLIANCE = False
ZONE_COLOUR = False
CELL_MODEL = None
_MODEL = {}
from control_vision.analytics import engine as _engine
ENGINE_DEFAULTS = (_engine.MIN_LAUNCH_ANGLE_DEG, _engine.REQUIRE_OWNER)  # captured before any params override them


def cell_cache_key(model: str) -> str:
    """Ultralytics runs keep weights at <run>/weights/best.pt, so the run name identifies them; any other file by its
    own name."""
    p = Path(model)
    return p.parent.parent.name if p.stem in ("best", "last") and p.parent.name == "weights" else p.stem


def cell_track(ev, lab):
    """Detected CELLs about once a second for a labelled clip, cached under cells_det/<model>/."""
    cache = ROOT / "cells_det" / cell_cache_key(CELL_MODEL) / ev / f"{lab}.json"
    from control_vision.analytics.io import cache_tagged, file_digest, tag_cache
    clip = ROOT / "clips" / ev / f"{lab}.mp4"
    st = clip.stat()  # no clip: the CELLs cannot be checked or detected (the caller skips this match)
    tag = f"{clip.name} {st.st_size} {int(st.st_mtime)} | {Path(CELL_MODEL).name} {file_digest(CELL_MODEL)}"
    # untagged caches predate tagging and were made from the clip and weights now on disk
    if cache.exists() and not cache_tagged(cache, tag, tag):
        cache.unlink()  # another clip or other weights under the same name: detect again
    if cache.exists():
        try:
            from control_vision.analytics.hive import parse_cell_track
            tr = parse_cell_track(json.load(open(cache)))
            if tr:
                return tr
            cache.unlink()  # [] cannot come from detect_cells (it raises instead): a damaged or old cache
        except (ValueError, TypeError, KeyError, IndexError, OSError):
            try:
                cache.unlink()  # truncated, wrong-shaped or unreadable: detect again
            except OSError:
                pass  # e.g. a directory in the way; the write below then fails loudly
    from control_vision.analytics.hive import detect_cells
    if CELL_MODEL not in _MODEL:  # keyed by path: another --cell-model in this process loads its own weights
        from ultralytics import YOLO
        dig = file_digest(CELL_MODEL)
        m = YOLO(CELL_MODEL)
        if file_digest(CELL_MODEL) != dig:
            raise RuntimeError(f"{CELL_MODEL} changed while loading")
        _MODEL[CELL_MODEL] = (m, dig)
    model, dig = _MODEL[CELL_MODEL]
    if not tag.endswith(f" {dig}"):  # replaced since this process loaded it: the tag would name weights not used
        raise RuntimeError(f"{CELL_MODEL} was replaced during this run; run again")
    tr = detect_cells(model, clip, every_s=1.0, device=0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    from control_vision.analytics.io import write_atomic
    _st = write_atomic(cache, lambda f: json.dump(tr, f))
    tag_cache(cache, tag, _st)
    return tr
_FRAMES = {}
FINAL_PARAMS = None  # params read from final/best_params.json (or the older top-level copy): final/ was made with them


def median_frame(ev, lab):
    """Median of a few mid-match frames (robots and flying balls drop out; the HIVE stays)."""
    if (ev, lab) not in _FRAMES:
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(str(ROOT / "clips" / ev / f"{lab}.mp4"))
        fr = []
        try:
            for t in (45, 75, 105, 135, 165):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, f = cap.read()
                if ok:
                    fr.append(f)
        finally:
            cap.release()
        _FRAMES[(ev, lab)] = np.median(np.stack(fr), 0).astype(np.uint8) if fr else None
    return _FRAMES[(ev, lab)]
from control_vision.analytics.engine import TRACKER_VERSION  # noqa: E402
TRACKS = f"tracks_{TRACKER_VERSION}"  # bump when the tracker (not just shot thresholds) changes; rebuild with --build


def build(det):
    """Run robot + ball tracking once on a detections file and cache the analyzer; None if that match fails."""
    try:
        return _build(det)
    except Exception as exc:  # one bad match must not end the pool and every build after it
        print("skip", det, type(exc).__name__, exc, flush=True)
        return None


def _build(det):
    from control_vision.analytics.detect import load_detections
    from control_vision.analytics.engine import MatchAnalyzer
    # outside sync/, which tune swaps wholesale on every sync
    out = ROOT / "track_cache" / Path(det).resolve().relative_to((ROOT / "sync").resolve()).with_suffix(f".{TRACKS}.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    from control_vision.analytics.io import cache_tagged, load_track_cache, tag_cache
    st = Path(det).stat()
    version = f"{st.st_size} {int(st.st_mtime)}"  # a re-detected, re-synced file changes this
    if out.exists():
        # untagged caches predate tagging and were built from the detections now on disk
        if cache_tagged(out, version, legacy=version) and load_track_cache(out) is not None:
            return str(out)
        out.unlink()  # stale, truncated or wrong-shaped: rebuild
    try:
        dets, fps, size = load_detections(det)
    except Exception as exc:  # truncated by a partial sync: skip this match
        print("skip", det, type(exc).__name__, exc, flush=True)
        return None
    if not dets or dets[0].colour is None:  # no bumper colours: no robot slot could ever start (as tune.py skips)
        print("skip", det, "no detections or no colour column", flush=True)
        return None
    an = MatchAnalyzer(fps)
    an.keep_tracks = True
    for d in dets:
        an.step(d, None)
    an.finish()
    from control_vision.analytics.io import write_atomic
    _st = write_atomic(out, lambda f: pickle.dump((an, size), f), "wb")
    tag_cache(out, version, _st)
    return str(out)


def build_labeled():
    from multiprocessing import Pool
    dets = []
    for lf in ROOT.glob("labels/*/*.json"):
        try:
            L = json.load(open(lf))
            L["event"], L["label"]
        except Exception as exc:
            print("skip label file", lf, type(exc).__name__, exc, flush=True)
            continue
        dets += [str(p) for p in ROOT.glob(f"sync/cv5/*/dets/{L['event']}/{L['label']}.npz")]
    with Pool(6) as pool:
        for o in pool.imap_unordered(build, dets):
            print("built", o, flush=True)


def expand(shots):
    out = []
    for s in shots:
        for _ in range(int(s.get("count", 1) or 1)):
            out.append(s)
    return out


def engine_report(ev, lab, params=None):
    from control_vision.analytics import engine, report
    if params:
        engine.MIN_SHOT_SPEED_FPS, engine.MIN_RISE_DIAM, report.ZONE_RADIUS_FRAC, engine.MIN_FLIGHT_PTS = params[:4]
        engine.MIN_LAUNCH_ANGLE_DEG = params[4] if len(params) > 4 else ENGINE_DEFAULTS[0]
        engine.REQUIRE_OWNER = bool(params[5]) if len(params) > 5 else ENGINE_DEFAULTS[1]
    if (ev, lab) not in _CACHE:
        _CACHE[(ev, lab)] = None
        for cache in sorted(ROOT.glob(f"track_cache/cv5/*/dets/{ev}/{lab}.{TRACKS}.pkl")):  # same host wins every run
            from control_vision.analytics.io import load_or
            from control_vision.analytics.io import load_overlay, load_track_cache
            from control_vision.analytics.io import cache_tagged
            src = (ROOT / "sync" / cache.relative_to(ROOT / "track_cache")).with_name(f"{lab}.npz")
            if not src.exists():
                continue  # its detections are gone from sync/: nothing says these tracks are current
            st = src.stat()
            version = f"{st.st_size} {int(st.st_mtime)}"  # as _build tags it: re-detected or re-synced since -> stale
            if not cache_tagged(cache, version, legacy=version):
                continue  # built from other detections: another host's copy, else the final/ report (run --build)
            loaded = load_track_cache(cache)
            if loaded is None:
                continue  # unreadable or wrong-shaped cache: try another host's copy, else the final/ report
            an, size = loaded
            host = cache.parents[2].name
            overlay = load_overlay(ROOT / "sync" / "cv5" / host / "overlay" / ev / f"{lab}.pkl")
            _CACHE[(ev, lab)] = (an, size, overlay)
            break
    if _CACHE[(ev, lab)] is not None:
        an, size, overlay = _CACHE[(ev, lab)]
        an.rescore()
        frame = median_frame(ev, lab) if ZONE_COLOUR else None
        if ZONE_COLOUR and frame is None:  # without it build_report would quietly use bumper colours instead
            raise LookupError("no readable clip frame for --zone-colour")
        return report.build_report(an, size[0], overlay, frame=frame,
                                   cell_track=cell_track(ev, lab) if CELL_MODEL else None)
    if params and tuple(params) != FINAL_PARAMS:  # final/ reports were made with other params: would mix results
        raise LookupError(f"no {TRACKS} track cache (run --build)")
    if CELL_MODEL or ZONE_COLOUR:  # final/ reports use learned zones without either: would mix methods
        raise LookupError(f"no {TRACKS} track cache for a CELL / zone-colour run (run --build)")
    return json.load(open(ROOT / "final" / ev / f"{lab}.json"))


def cell_outcomes(eng_shots, cells, pad=0.15, max_dt=LABEL_CELL_MAX_DT):
    """Re-classify engine shots with the labelled CELL boxes (tests outcome logic apart from zone learning). The camera
    pans and zooms, so labels give boxes at several times: each shot uses, per colour, the boxes labelled nearest its
    end (within `max_dt`; by default any distance: boxes are labelled at the few times the framing changed and hold
    until the next label, and a 15 s limit dropped alliance accuracy 0.84 -> 0.60 by leaving shots unjudged)."""
    def near(t):
        out = []
        for colour in {c["colour"] for c in cells}:
            mine = [c for c in cells if c["colour"] == colour]
            tn = min((c.get("t", 0.0) for c in mine), key=lambda x: abs(x - t))
            if abs(tn - t) <= max_dt:
                out += [c for c in mine if c.get("t", 0.0) == tn]
        return out

    for s in eng_shots:
        tail = s["path"][-4:] or [(s["t_end"], *s["end"][:2])]
        now = near(s["t_end"])
        if not now:
            continue  # no labelled boxes for this part of the match
        boxes = []
        for c in now:
            x0, y0, x1, y1 = c["box"]
            px, py = pad * (x1 - x0), pad * (y1 - y0)
            boxes.append((x0 - px, y0 - py, x1 + px, y1 + py))
        cols = [c["colour"] for c in now]
        s["outcome"] = "hive" if any(b[0] <= p[1] <= b[2] and b[1] <= p[2] <= b[3] for p in tail for b in boxes) else "miss"
        if CELL_ALLIANCE:
            # robots shoot at their own alliance's CELL (95% of labelled made shots): the CELL the flight ends
            # nearest decides the alliance, which beats bumper colour (about coin-flip accuracy)
            ex, ey = tail[-1][1], tail[-1][2]
            d = [((b[0] + b[2]) / 2 - ex) ** 2 + ((b[1] + b[3]) / 2 - ey) ** 2 for b in boxes]
            s["alliance"] = cols[int(min(range(len(d)), key=d.__getitem__))]


def match(lab_shots, eng_shots):
    """One-to-one pairs within MATCH_S: as many as possible, and among those the smallest total time difference.
    Closest-first greedy is not maximal (in a volley it can pair two middle shots and leave both ends unmatched);
    earliest-first is maximal but pairs shots further apart than needed. On a time line an optimal matching never
    crosses, so a DP over both lists in time order finds it."""
    li = sorted(range(len(lab_shots)), key=lambda i: lab_shots[i]["t"])
    ej = sorted(range(len(eng_shots)), key=lambda j: eng_shots[j]["t_start"])
    tl = [lab_shots[i]["t"] for i in li]
    te = [eng_shots[j]["t_start"] for j in ej]
    n, m = len(li), len(ej)
    # best[i][j] = (pairs, -total |dt|) using the first i labelled and first j engine shots
    best = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cand = max(best[i - 1][j], best[i][j - 1])
            d = abs(te[j - 1] - tl[i - 1])
            if d <= MATCH_S:
                c, cost = best[i - 1][j - 1]
                cand = max(cand, (c + 1, cost - d))
            best[i][j] = cand
    out, i, j = [], n, m
    while i > 0 and j > 0:
        d = abs(te[j - 1] - tl[i - 1])
        c, cost = best[i - 1][j - 1]
        if d <= MATCH_S and best[i][j] == (c + 1, cost - d):
            out.append((li[i - 1], ej[j - 1])); i -= 1; j -= 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def score(params=None, verbose=False, label_cells=False):
    tot = {"lab": 0, "eng": 0, "tp": 0, "lab_made": 0, "eng_hive": 0, "hive_tp": 0, "ally_ok": 0, "ally_n": 0}
    rows = []
    for lf in sorted(ROOT.glob("labels/*/*.json")):
        if lf.parent.name == "labels" or lf.name == "tasks.json":
            continue
        try:
            L = json.load(open(lf))
            ev, lab = L["event"], L["label"]
        except Exception as exc:
            print("skip label file", lf, type(exc).__name__, exc, flush=True)
            continue
        try:
            rep = engine_report(ev, lab, params)
        except Exception as exc:  # no readable cache or final report for this match
            print("skip", ev, lab, type(exc).__name__, exc, flush=True)
            continue
        try:
            match_rows = []
            if label_cells and L.get("cells"):
                cell_outcomes(rep["shots"], L["cells"])
            for w in L["windows"]:
                ls = [s for s in expand(L["shots"]) if w[0] <= s["t"] < w[1] and s.get("outcome") != "unclear"]
                es = [s for s in rep["shots"] if w[0] <= s["t_start"] < w[1]]
                m = match(ls, es)
                made = [i for i, s in enumerate(ls) if s["outcome"] in ("red_cell", "blue_cell")]
                hive = [j for j, s in enumerate(es) if s.get("outcome") == "hive"]
                hive_tp = sum(1 for i, j in m if i in made and j in hive)
                ally = [(ls[i]["shooter_alliance"], es[j]["alliance"]) for i, j in m
                        if ls[i].get("shooter_alliance") in ("red", "blue")]
                r = {"match": f"{ev}/{lab}", "win": w, "lab": len(ls), "eng": len(es), "tp": len(m),
                     "lab_made": len(made), "eng_hive": len(hive), "hive_tp": hive_tp,
                     "ally_ok": sum(a == b for a, b in ally), "ally_n": len(ally)}
                match_rows.append(r)
        except Exception as exc:  # a label file that parses but is malformed (wrong types, non-dict shots, ...)
            print("skip", ev, lab, type(exc).__name__, exc, flush=True)
            continue
        for r in match_rows:
            rows.append(r)
            for k in tot:
                tot[k] += r[k]
            if verbose:
                print(r)
    f = lambda a, b: round(a / b, 3) if b else None
    summ = {"windows": len(rows), "labeled_shots": tot["lab"], "engine_shots": tot["eng"],
            "recall": f(tot["tp"], tot["lab"]), "precision": f(tot["tp"], tot["eng"]),
            "labeled_made": tot["lab_made"], "engine_hive": tot["eng_hive"],
            "made_recall": f(tot["hive_tp"], tot["lab_made"]), "hive_precision": f(tot["hive_tp"], tot["eng_hive"]),
            "alliance_acc": f(tot["ally_ok"], tot["ally_n"]), "params": params}
    return summ, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--label-cells", action="store_true", help="classify hive shots with the labelled CELL boxes")
    ap.add_argument("--grid", action="store_true", help="grid-search thresholds, rank by shot F1")
    ap.add_argument("--cell-alliance", action="store_true", help="with --label-cells: alliance = nearest CELL colour")
    ap.add_argument("--zone-colour", action="store_true", help="colour learned zones from clip pixels -> alliance")
    ap.add_argument("--cell-model", help="CELL detector weights: outcome + alliance from detected CELLs")
    ap.add_argument("--build", action="store_true", help=f"(re)build {TRACKS} track caches for labelled matches")
    a = ap.parse_args()
    CELL_ALLIANCE = a.cell_alliance
    ZONE_COLOUR = a.zone_colour
    CELL_MODEL = a.cell_model
    # tune --loop swaps sync/<src>/<host>/ and final/ while running; hold their swap locks so every read here sees a
    # whole copy, never the moment between moving the old one aside and the new one in
    from control_vision.analytics.io import hold_swap_locks
    _held = hold_swap_locks([ROOT / "final"] + sorted(p for p in (ROOT / "sync" / "cv5").glob("*")
                                                        if p.is_dir() and "." not in p.name))
    if CELL_MODEL and not Path(CELL_MODEL).exists():  # else every match would fail and look like missing caches
        sys.exit(f"CELL weights not found: {CELL_MODEL}")
    user_params = None
    if a.params:  # checked before a long --build, and named in the error (not left to fail every match)
        try:
            user_params = tuple(float(v) for v in a.params.split(","))
        except ValueError:
            sys.exit(f"--params must be 4 to 6 numbers separated by commas (got {a.params!r})")
        if not 4 <= len(user_params) <= 6:
            sys.exit(f"--params must be 4 to 6 numbers separated by commas (got {len(user_params)}: {a.params!r})")
    if a.build:
        build_labeled()

    def norm(p):
        return (p[0], p[1], p[2], int(p[3])) + tuple(p[4:])

    pf = ROOT / "final" / "best_params.json"  # swapped in with final/, so it matches those reports
    pf = pf if pf.exists() else ROOT / "best_params.json"
    if pf.exists():  # tune's params made final/: a match without a track cache is scored from its final/ report
        b = json.load(open(pf))  # (also when --params names those same values)
        FINAL_PARAMS = norm((b["MIN_SHOT_SPEED_FPS"], b["MIN_RISE_DIAM"], b["ZONE_RADIUS_FRAC"], b["MIN_FLIGHT_PTS"],
                             b.get("MIN_LAUNCH_ANGLE_DEG", ENGINE_DEFAULTS[0]),
                             int(b.get("REQUIRE_OWNER", ENGINE_DEFAULTS[1]))))
    if user_params is not None:
        p = norm(user_params)
    elif FINAL_PARAMS is not None:  # the current weak-supervision best
        p = FINAL_PARAMS
    elif a.build:  # a build-only run on a fresh tree: the caches are built, nothing to score with yet
        print(f"track caches built; no --params and no {pf}, so nothing scored")
        sys.exit(0)
    else:
        sys.exit(f"no --params and no {pf}")
    if a.grid:
        import itertools
        res = []
        for sp, rise, pts, ang, own in itertools.product([2.0, 3.0, 4.5, 6.0], [0.0, 1.0, 2.0], [3, 5],
                                                         [-90, 0, 30], [1, 0]):
            s, _ = score((sp, rise, p[2], pts, ang, own), False, a.label_cells)
            r, pr = s["recall"] or 0, s["precision"] or 0
            s["f1"] = round(2 * r * pr / (r + pr), 3) if r + pr else 0
            res.append(s)
        res.sort(key=lambda s: -s["f1"])
        for s in res[:10]:
            print(json.dumps(s))
        if not any(r["windows"] for r in res):
            sys.exit("no labelled window was scored (no readable track caches: run --build)")
    else:
        s, _ = score(p, a.verbose, a.label_cells)
        print(json.dumps(s, indent=1))
        if not s["windows"]:
            sys.exit("no labelled window was scored (no readable track caches: run --build)")
