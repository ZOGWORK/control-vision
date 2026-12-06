"""Count and score real matches from the batch caches and compare every count with the official result.

python count_eval.py ROOT FTCSCOUT_DIR OUT_DIR [--reader det|pixel] [--fit-events EV1,EV2] [--ball-area A]
                     [--events EV1,EV2] [--conf 0.25]

ROOT holds the mac_worker caches for each match: dets/EV/Q.npz, cells/EV/Q.json, overlay/EV/Q.pkl,
reports/EV/Q.json and cellcrops/EV/Q/<t>_<colour>_<x0>_<y0>_<x1>_<y1>.jpg (CELL crops, padded 15%).
FTCSCOUT_DIR holds /rest/v1/events/2026/<EV>/matches JSON per event (the official breakdown).

--reader det (default): balls in the upward CELL are the detector's ball boxes inside it (dets + cells caches; works
for every cached match). --reader pixel: ball-coloured pixels in the CELL crops (only matches with cellcrops/).
--fit-events (pixel reader): competitions used to choose BALL_AREA (balls per CELL reading) against the official end-of-match
CELL counts; every other competition is scored with that value and never used to choose it.
Writes OUT_DIR/matches.jsonl (one line per match: counts, vision score, comparison) and OUT_DIR/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_vision.analytics import count as C  # noqa: E402
from control_vision.analytics.detect import load_detections  # noqa: E402
from control_vision.analytics.hive import parse_cell_track  # noqa: E402
from control_vision.analytics.io import load_overlay  # noqa: E402

READER, CONF, LEAVE, END_WINDOW = "det", 0.25, True, None
from control_vision.analytics.score import SEEN, compare, vision_score  # noqa: E402
from tip_eval import split_of  # noqa: E402  (same dev/test split of competitions as the tip evaluation)

PAD = 0.15  # mac_worker.keep_cell_crops


def crop_readings(folder: Path) -> list[tuple[float, str, float | None]]:
    """(t, colour, reading) for the upward CELL of each colour in each crop sample."""
    import cv2
    by_t: dict[float, list] = {}
    for p in folder.glob("*.jpg"):
        parts = p.stem.split("_")
        t, colour = float(parts[0]), parts[1]
        box = tuple(float(v) for v in parts[2:6])
        by_t.setdefault(t, []).append((colour, box, p))
    out = []
    for t in sorted(by_t):
        rows = by_t[t]
        up = C.upward_cells([(c, b, 1.0) for c, b, _ in rows])
        for colour, box in up.items():
            path = next(p for c, b, p in rows if c == colour and b == box)
            img = cv2.imread(str(path))
            if img is None:
                continue
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            origin = (int(max(0, x0 - PAD * w)), int(max(0, y0 - PAD * h)))
            out.append((t, colour, C.cell_reading(img, box, colour, origin=origin)))
    return out


def official_match(ftc: Path, ev: str, label: str):
    p = ftc / f"{ev}.json"
    if not p.exists() or not label.startswith("Q"):
        return None
    for m in json.loads(p.read_text(encoding="utf-8")):
        if m.get("tournamentLevel") == "Quals" and m.get("id") == int(label[1:]) and m.get("scores"):
            return m["scores"]
    return None


def load_match(root: Path, ev: str, q: str):
    """Detections are loaded for AUTO only (the LEAVE count is the only count that reads them here)."""
    det = root / "dets" / ev / f"{q}.npz"
    ov = load_overlay(root / "overlay" / ev / f"{q}.pkl")
    rep_p = root / "reports" / ev / f"{q}.json"
    rep = json.loads(rep_p.read_text()) if rep_p.exists() else None
    clock = C.MatchClock.from_overlay(ov)
    dets = load_detections(det, (clock.start - 1, clock.auto_end + 1))[0] if det.exists() and clock and LEAVE else None
    crops = root / "cellcrops" / ev / q
    cj = root / "cells" / ev / f"{q}.json"
    track = parse_cell_track(json.loads(cj.read_text())) if cj.exists() else None
    readings = None
    if READER == "pixel":
        readings = crop_readings(crops) if crops.is_dir() else None
    else:
        cc = root / "cellcounts" / ev / f"{q}.json"     # dump_cell_counts.py output (made where the dets are)
        if cc.exists():
            pts = json.loads(cc.read_text())["points"]
            readings = [(t, c, n) for c, p in pts.items() for t, n in p]
        elif det.exists() and track:
            series = C.det_cell_series(det, track, conf=CONF)
            readings = [(t, c, n) for c, p in series.points.items() for t, n in p]
    return dets, ov, rep, readings, track


def counts_for(readings, ball_area, clock, dets, rep, last_t, track):
    s = C.CellSeries()
    for t, colour, r in readings or []:
        s.add(colour, t, C.balls_from_reading(r, ball_area) if READER == "pixel" else r)
    return C.count_match(s, clock, dets, rep, last_t=last_t, cell_track=track)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("ftcscout")
    ap.add_argument("out")
    ap.add_argument("--fit-events", default="")
    ap.add_argument("--ball-area", type=float, default=None)
    ap.add_argument("--events", default="")
    ap.add_argument("--reader", choices=("det", "pixel"), default="det")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--end-window", default="", help="seconds before,after the match end for the CELL count")
    ap.add_argument("--roots", default="", help="more ROOT folders, comma-separated (one match counted once)")
    ap.add_argument("--no-leave", action="store_true", help="skip LEAVE (reads the detections; slow without them)")
    a = ap.parse_args()
    global READER, CONF, LEAVE, END_WINDOW
    READER, CONF, LEAVE = a.reader, a.conf, not a.no_leave
    END_WINDOW = tuple(float(v) for v in a.end_window.split(",")) if a.end_window else None
    root, ftc, out = Path(a.root), Path(a.ftcscout), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = {e for e in a.events.split(",") if e}
    fit = {e for e in a.fit_events.split(",") if e}

    matches, seen = [], set()
    for root, cj in [(r, c) for r in [root] + [Path(x) for x in a.roots.split(",") if x]
                     for c in sorted((r / "cells").glob("*/*.json"))]:
        ev, q = cj.parent.name, cj.stem
        if (ev, q) in seen:
            continue
        seen.add((ev, q))
        if want and ev not in want:
            continue
        off = official_match(ftc, ev, q)
        if off is None:
            continue
        dets, ov, rep, readings, track = load_match(root, ev, q)
        clock = C.MatchClock.from_overlay(ov)
        last_t = None
        overlay_final = None
        if ov is not None and ov.present is not False and ov.samples:
            overlay_final = {x: ov.final(f"{x}_score") for x in ("red", "blue")}
        matches.append(dict(ev=ev, q=q, dets=dets, clock=clock, rep=rep, readings=readings, off=off, track=track,
                            last_t=last_t, overlay_final=overlay_final))
        print("loaded", ev, q, "crops" if readings else "no crops", "clock" if clock else "no clock", flush=True)

    ball_area = a.ball_area or C.BALL_AREA
    fit_log = []
    if fit and READER == "pixel":
        # end-of-match readings of the fit competitions against the official CELL counts
        pairs = []
        for m in matches:
            if m["ev"] in fit and m["readings"] and m["clock"]:
                for colour in ("red", "blue"):
                    v = [r for t, c, r in m["readings"] if c == colour and r is not None
                         and m["clock"].end - 1 <= t <= m["clock"].end + 6]
                    if v:
                        pairs.append((float(np.median(v)), m["off"][colour]["dcHivePollenNectar"]))
        best = None
        for area in np.linspace(0.001, 0.03, 59):
            mae = float(np.mean([abs(round(r / area) - n) for r, n in pairs])) if pairs else 1e9
            fit_log.append((round(float(area), 5), round(mae, 3)))
            if best is None or mae < best[1]:
                best = (float(area), mae)
        if best and pairs:
            ball_area = best[0]
        print(f"fit on {len(pairs)} alliance ends: ball_area {ball_area:.4f} (MAE {best[1]:.2f})", flush=True)

    rows = []
    with open(out / "matches.jsonl", "w") as f:
        for m in matches:
            counts = counts_for(m["readings"], ball_area, m["clock"], m["dets"], m["rep"], m["last_t"], m["track"])
            if not m["readings"]:   # no CELL readings for this match: CELL counts are unknown, not zero
                for colour in ("red", "blue"):
                    counts["alliances"][colour].update(cell_end=None)
            if not m["track"]:
                for colour in ("red", "blue"):
                    counts["alliances"][colour].update(auto_tips=None, teleop_tips=None)
            if END_WINDOW and m["clock"]:
                for colour in ("red", "blue"):
                    if counts["alliances"][colour]["cell_end"] is not None:
                        s_ = C.CellSeries({colour: [(t, n) for t, c, n in m["readings"] if c == colour]})
                        counts["alliances"][colour]["cell_end"] = C.end_count(s_, colour, m["clock"], before=END_WINDOW[0],
                                                                             after=END_WINDOW[1])
            cmp = compare(counts, m["off"], m["overlay_final"])
            split = ("fit" if m["ev"] in fit else "test") if fit else split_of(m["ev"])
            row = {"event": m["ev"], "match": m["q"], "split": split,
                   "has_cells": bool(m["readings"]), "clock": counts["clock"], "leave": counts.get("leave"),
                   "vision_score": vision_score(counts), "compare": cmp,
                   "tips": {c: counts["alliances"][c]["tips"] for c in ("red", "blue")},
                   "balls_to_tip": {c: counts["alliances"][c]["balls_to_tip"] for c in ("red", "blue")},
                   "cell_series": {c: counts["alliances"][c]["cell_series"] for c in ("red", "blue")},
                   "robots": counts.get("robots")}
            f.write(json.dumps(row, default=float) + "\n")
            rows.append(row)

    summary = {"reader": READER, "conf": CONF, "ball_area": ball_area if READER == "pixel" else None, "fit_events": sorted(fit), "fit_log": fit_log}
    for split in ("fit", "dev", "test"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        s = {"matches": len(rs), "with_cell_counts": sum(r["has_cells"] for r in rs)}
        for part in SEEN:
            pairs = [(r["compare"][c]["counts"][part]["vision"], r["compare"][c]["counts"][part]["official"])
                     for r in rs for c in ("red", "blue")
                     if r["compare"][c]["counts"][part]["vision"] is not None
                     and r["compare"][c]["counts"][part]["official"] is not None]
            if pairs:
                v, o = np.array(pairs, float).T
                s[part] = {"n": len(pairs), "exact": round(float(np.mean(v == o)), 3),
                           "within1": round(float(np.mean(abs(v - o) <= 1)), 3),
                           "mae": round(float(np.mean(abs(v - o))), 2),
                           "official_mean": round(float(o.mean()), 2), "vision_mean": round(float(v.mean()), 2),
                           "baseline_mae_official_mean": round(float(np.mean(abs(o - o.mean()))), 2)}
        full = [r for r in rs if r["has_cells"]]
        if full:
            err = np.array([r["compare"][c]["seen_error"] for r in full for c in ("red", "blue")], float)
            s["seen_points"] = {"n": len(err), "mae": round(float(np.mean(abs(err))), 1),
                                "mean_error": round(float(err.mean()), 1),
                                "within10": round(float(np.mean(abs(err) <= 10)), 3)}
            # winner from the parts vision sees, against the official winner (full totals)
            agree = [r["compare"]["winner"]["vision"] == r["compare"]["winner"]["official"] for r in full]
            s["winner_agreement"] = round(float(np.mean(agree)), 3)
            s["not_seen_points_mean"] = round(float(np.mean([r["compare"][c]["official_not_seen"]
                                                             for r in full for c in ("red", "blue")])), 1)
        summary[split] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary.get(k) for k in ("fit", "dev", "test", "ball_area")}, indent=1))


if __name__ == "__main__":
    main()
