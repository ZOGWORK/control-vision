"""Training data for a learned shot model: every candidate flight of the ball tracker, as a short feature sequence,
labelled shot / not a shot and made / missed from the hand labels.

python shot_model_data.py OUT.npz --labels ROOT [--tracks NAME] [--solo NAME=LABELS.json=DETS.pkl ...]
python shot_model_data.py SHARD_DIR --pseudo DETS_ROOT [--exclude EV,EV] [--workers 6]

ROOT is a score_labels workspace (labels/<EV>/<Q>.json, sync/, track_cache/ built with score_labels.py --build);
--tracks picks its track caches (default score_labels' TRACKS). --solo adds a practice video: its hand labels
(the hand/<name>/labels.json format) and the detections recorded from the app's analysis (a pickle of
({frame index: FrameDetections}, cells)), replayed through the engine here.

Candidates are the engine's flights at its default thresholds (every flight a rule shot starts from) plus the extra
flights found with loose thresholds, so each rule shot's start is a candidate. Inside each labelled window they are paired one-to-one with labelled shots by launch time (score_labels.match, 0.8 s); a paired
candidate is a shot, made when the label says it went in a CELL. The rule engine's own shots for the same windows
(default thresholds, outcome from the labelled CELL boxes as in score_labels --label-cells) are saved beside them, so a
model can be compared with the rules on exactly the same matches. Nothing here reads pixels: features are the
tracker's points, scaled by the ball's own apparent diameter, and the flight's end relative to the labelled CELLs
(GLOB_CELL columns; shot_model_train.py hides them from the shot head, as the rules use no CELL to find a shot).
Each build prints the candidate ceiling: the share of labelled shots paired with any candidate.

--pseudo labels unlabelled matches (DETS_ROOT/**/<EV>/<Q>.npz detection files) from the rule engine, keeping only
confident calls: a candidate the rules keep as a shot that flies at least PSEUDO_MIN_PTS points and rises at least
PSEUDO_MIN_RISE diameters is a shot; one the rules do not keep that is slow (< 1.5 ft/s median) or rises under one
diameter is not; a candidate that overlaps a rule shot on the same track without being its flight is left out, as
are the rest. One shard per match (SHARD_DIR/<EV>__<Q>.npz, made unknown), skipped when
it exists, so a stopped run picks up where it was. Events in --exclude (the labelled ones) are never used.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SEQ = 24          # points resampled over the flight
CTX = 6           # tracker points kept before and after it
LOOSE = {"MIN_SHOT_SPEED_FPS": 1.0, "MIN_RISE_DIAM": 0.5, "MIN_FLIGHT_PTS": 3}
STEP_F = 7        # per step: dx, dy (diameters from the launch), size ratio, conf, near a robot, valid, part
GLOB_F = 17
GLOB_CELL = (9, 10, 11, 12, 13)   # inside a labelled CELL, distance, offset x / y, has labelled CELLs
PSEUDO_MIN_PTS = 6
PSEUDO_MIN_RISE = 3.0


def _with(module, values: dict):
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    return old


def candidates(tracks) -> list[tuple]:
    """(track, a, b, base): every flight at the engine's default thresholds (base True), then every loose flight not
    already there (base False). A loose flight often contains a base flight on the same track (the ball still moving
    slowly before or after it); such twins are handled by the callers and by shot_model_train's overlap suppression."""
    from control_vision.analytics import engine
    out = []
    for tr in tracks:
        base = engine.find_flights(tr)
        old = _with(engine, LOOSE)
        try:
            loose = engine.find_flights(tr)
        finally:
            _with(engine, old)
        have = set(base)
        out += [(tr, a, b, True) for a, b in base] + [(tr, a, b, False) for a, b in loose if (a, b) not in have]
    return out


def _cells_near(cells: list, t: float) -> list:
    """The labelled CELL boxes nearest in time to t, per colour (as score_labels.cell_outcomes)."""
    out = []
    for colour in {c["colour"] for c in cells}:
        mine = [c for c in cells if c["colour"] == colour]
        tn = min((c.get("t", 0.0) for c in mine), key=lambda x: abs(x - t))
        out += [c for c in mine if c.get("t", 0.0) == tn]
    return out


def features(tr, a: int, b: int, cells: list) -> tuple[np.ndarray, np.ndarray]:
    from control_vision.analytics.engine import BALL_CLASSES, BALL_DIAMETER_IN, _speed_series
    pts = tr.pts
    flight = pts[a:b]
    t0, x0, y0 = flight[0][:3]
    s0 = max(2.0, float(np.median([p[3] for p in flight[:3]])))
    seq = np.zeros((CTX + SEQ + CTX, STEP_F), np.float32)

    def put(row, p, k, part):
        seq[row] = ((p[1] - x0) / s0, (p[2] - y0) / s0, p[3] / s0, p[4], tr.near_robot[k] is not None, 1.0, part)

    for r, k in enumerate(range(a - CTX, a)):
        if k >= 0:
            put(r, pts[k], k, -1.0)
    idx = np.linspace(0, len(flight) - 1, SEQ).round().astype(int)
    for r, i in enumerate(idx):
        put(CTX + r, flight[i], a + i, 0.0)
    for r, k in enumerate(range(b, b + CTX)):
        if k < len(pts):
            put(CTX + SEQ + r, pts[k], k, 1.0)
    sp = _speed_series(pts)[a:b] * BALL_DIAMETER_IN[tr.cls] / 12.0
    dur = flight[-1][0] - t0
    rise = (y0 - min(p[2] for p in flight)) / s0
    k4 = min(len(flight) - 1, 4)
    ang = np.degrees(np.arctan2(-(flight[k4][2] - y0), abs(flight[k4][1] - x0) + 1e-6))
    # where the flight ends against the labelled CELL boxes of that moment (nearest box; inside with 15% pad)
    ex, ey = flight[-1][1], flight[-1][2]
    inside, dbest, rel = 0.0, 9.0, (0.0, 0.0)
    for c in _cells_near(cells, flight[-1][0]) if cells else []:
        x1, y1, x2, y2 = c["box"]
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        for p in flight[-4:]:
            if x1 - .15 * w <= p[1] <= x2 + .15 * w and y1 - .15 * h <= p[2] <= y2 + .15 * h:
                inside = 1.0
        d = np.hypot((ex - (x1 + x2) / 2) / w, (ey - (y1 + y2) / 2) / h)
        if d < dbest:
            dbest, rel = float(d), ((ex - (x1 + x2) / 2) / w, (ey - (y1 + y2) / 2) / h)
    cls = [float(tr.cls == c) for c in BALL_CLASSES]
    g = np.array([dur, len(flight), float(np.median(sp)), float(np.max(sp)), rise, ang / 90.0, s0 / 20.0,
                  float(tr.ended_live), float(a > 0 and tr.near_robot[a - 1] is not None),
                  inside, min(dbest, 9.0), rel[0], rel[1], float(bool(cells)), *cls], np.float32)
    assert len(g) == GLOB_F
    return seq, g


def rule_shots(an, size, cells: list) -> list[dict]:
    """The rule engine's shots (default thresholds) with outcomes from the labelled CELL boxes."""
    import score_labels
    from control_vision.analytics import report
    an.rescore()
    shots = report.build_report(an, size[0], None)["shots"]
    if cells:
        score_labels.cell_outcomes(shots, cells)
    return [{"t": s["t_start"], "made": s.get("outcome") == "hive"} for s in shots]


def one_match(name: str, an, size, L: dict, rows: list, meta: list, rules: list) -> None:
    import score_labels
    cells = L.get("cells") or []
    windows = L.get("windows") or [[L["match_start_s"], L["match_end_s"]]]
    cands = candidates(an.tracks)
    rs = rule_shots(an, size, cells)
    for w in windows:
        ls = [s for s in score_labels.expand(L["shots"]) if w[0] <= s["t"] < w[1] and s.get("outcome") != "unclear"]
        cs = [c for c in cands if w[0] <= c[0].pts[c[1]][0] < w[1]]
        es = [{"t_start": c[0].pts[c[1]][0]} for c in cs]
        pair = dict((j, i) for i, j in score_labels.match(ls, es))
        span = [(c[0].id, c[0].pts[c[1]][0], c[0].pts[c[2] - 1][0]) for c in cs]
        for j, (tr, a, b, _base) in enumerate(cs):
            seq, g = features(tr, a, b, cells)
            i = pair.get(j)
            made = -1 if i is None else int(ls[i]["outcome"] in ("red_cell", "blue_cell"))
            # an unpaired candidate overlapping a paired one on the same track is the same flight cut differently:
            # not trained on either way (twin), but kept for scoring
            twin = i is None and any(k in pair and span[k][0] == span[j][0] and span[k][1] <= span[j][2]
                                     and span[j][1] <= span[k][2] for k in range(len(cs)))
            rows.append((seq, g, int(i is not None), made))
            meta.append({"match": name, "t": round(float(tr.pts[a][0]), 3), "t_end": round(float(tr.pts[b - 1][0]), 3),
                         "track": int(tr.id), "twin": bool(twin)})
        rules.append({"match": name, "window": w,
                      "labels": [{"t": s["t"], "made": s["outcome"] in ("red_cell", "blue_cell")} for s in ls],
                      "rules": [s for s in rs if w[0] <= s["t"] < w[1]]})


def labelled_matches(root: Path, tracks: str):
    import score_labels
    from control_vision.analytics.io import load_track_cache
    score_labels.ROOT, score_labels.TRACKS = root, tracks
    for lf in sorted(root.glob("labels/*/*.json")):
        if lf.name == "tasks.json":
            continue
        try:
            L = json.load(open(lf))
            L["event"], L["label"], L["shots"]
        except (ValueError, KeyError) as exc:
            print("bad label file", lf, exc, flush=True)
            continue
        caches = sorted(root.glob(f"track_cache/cv5/*/dets/{L['event']}/{L['label']}.{tracks}.pkl"))
        loaded = load_track_cache(caches[0]) if caches else None
        if loaded is None:
            print("no track cache", L["event"], L["label"], flush=True)
            continue
        an, size = loaded
        yield f"{L['event']}/{L['label']}", an, size, L


def solo_match(spec: str):
    from control_vision.analytics.engine import MatchAnalyzer
    name, lab, pkl = spec.split("=")
    dets, _ = pickle.loads(Path(pkl).read_bytes())
    order = [dets[k] for k in sorted(dets)]
    fps = 1.0 / float(np.median(np.diff([d.t for d in order[:200]])))
    an = MatchAnalyzer(fps)
    an.keep_tracks = True
    for d in order:
        an.step(d, None)
    an.finish()
    return f"solo/{name}", an, (1920, 1080), json.load(open(lab))


def pseudo_shard(job: tuple) -> str:
    """Pseudo-label one unlabelled match (see the module doc); returns a status line."""
    det, out = job
    if Path(out).exists():
        return f"have {out}"
    try:
        from control_vision.analytics.detect import load_detections
        from control_vision.analytics.engine import MatchAnalyzer
        dets, fps, size = load_detections(det)
        if not dets or dets[0].colour is None:
            return f"skip {det}: no detections or no colour column"
        an = MatchAnalyzer(fps)
        an.keep_tracks = True
        for d in dets:
            an.step(d, None)
        an.finish()
        kept = [(s.track_id, s.t_start, s.t_end) for s in an.shots]   # the rule engine's shots, default thresholds
        seqs, gs, ys = [], [], []
        for tr, a, b, base in candidates(an.tracks):
            seq, g = features(tr, a, b, [])
            t0, t1 = tr.pts[a][0], tr.pts[b - 1][0]
            rule = base and any(tid == tr.id and abs(ts - t0) < 1e-6 for tid, ts, _ in kept)   # the rule shot's own flight
            overlap = any(tid == tr.id and ts <= t1 and t0 <= te for tid, ts, te in kept)
            npts, rise, med_speed = g[1], g[4], g[2]
            if rule and npts >= PSEUDO_MIN_PTS and rise >= PSEUDO_MIN_RISE:
                y = 1
            elif not overlap and (med_speed < 1.5 or rise < 1.0):
                y = 0
            else:
                continue
            seqs.append(seq); gs.append(g); ys.append(y)
        tmp = Path(out).with_suffix(f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, seq=np.stack(seqs) if seqs else np.zeros((0, CTX + SEQ + CTX, STEP_F), np.float32),
                            glob=np.stack(gs) if gs else np.zeros((0, GLOB_F), np.float32), y_shot=np.array(ys, np.int8))
        tmp.replace(out)
        return f"made {out}: {len(ys)} candidates, {sum(ys)} shots"
    except Exception as exc:   # one bad file must not end the run
        return f"skip {det}: {type(exc).__name__} {exc}"


def pseudo_main(out_dir: Path, root: Path, exclude: set, workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.tmp*.npz"):   # left by a killed worker; the loop's lock means no writer is running
        f.unlink()
    jobs, seen = [], set()
    for det in sorted(root.glob("**/*.npz")):
        ev, q = det.parent.name, det.stem
        if ev in exclude or (ev, q) in seen or "verify" in det.parts:
            continue
        seen.add((ev, q))
        jobs.append((str(det), str(out_dir / f"{ev}__{q}.npz")))
    print(f"{len(jobs)} matches", flush=True)
    # a killed worker raises BrokenProcessPool here, so the run exits non-zero and its watcher starts it again
    with ProcessPoolExecutor(workers) as pool:
        for line in pool.map(pseudo_shard, jobs):
            print(line, flush=True)
    made = sum(1 for f in out_dir.glob("*.npz") if ".tmp" not in f.name)
    print(f"{made} shards", flush=True)
    if not made:   # also a mistyped or empty DETS_ROOT, which finds no match at all
        sys.exit(f"no shard in {out_dir} ({len(jobs)} matches found under {root}): check DETS_ROOT and the detection files")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--labels")
    ap.add_argument("--pseudo")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--solo", nargs="*", default=[])
    a = ap.parse_args()
    if a.pseudo:
        return pseudo_main(Path(a.out), Path(a.pseudo), set(filter(None, a.exclude.split(","))), a.workers)
    import score_labels
    rows: list[tuple] = []
    meta: list[dict] = []
    rules: list[dict] = []
    for name, an, size, L in labelled_matches(Path(a.labels), a.tracks or score_labels.TRACKS):
        one_match(name, an, size, L, rows, meta, rules)
        print(name, "candidates", sum(m["match"] == name for m in meta), flush=True)
    for spec in a.solo:
        name, an, size, L = solo_match(spec)
        one_match(name, an, size, L, rows, meta, rules)
        print(name, "candidates", sum(m["match"] == name for m in meta), flush=True)
    if not rows:
        sys.exit("no labelled match loaded: check --labels and its track caches")
    ceil = [len(score_labels.match(w["labels"], [{"t_start": m["t"]} for m in meta
                                                   if m["match"] == w["match"] and w["window"][0] <= m["t"] < w["window"][1]]))
            for w in rules]
    nlab = sum(len(w["labels"]) for w in rules)
    print(f"{len({w['match'] for w in rules})} matches; candidate ceiling: {sum(ceil)} of {nlab} labelled shots"
          f" paired with a candidate", flush=True)
    seq, g, ys, ym = zip(*rows)
    np.savez_compressed(a.out, seq=np.stack(seq), glob=np.stack(g), y_shot=np.array(ys, np.int8),
                        y_made=np.array(ym, np.int8), meta=json.dumps(meta), rules=json.dumps(rules))
    print(f"{len(rows)} candidates, {sum(ys)} shots ({sum(1 for v in ym if v == 1)} made) -> {a.out}")


if __name__ == "__main__":
    main()
