"""Balls in each upward CELL over time, counted from cached detections, for every match in a batch folder.

python dump_cell_counts.py ROOT [--conf 0.25]

ROOT holds dets/EV/Q.npz and cells/EV/Q.json (mac_worker caches). Writes ROOT/cellcounts/EV/Q.json:
{"conf": c, "points": {"red": [[t, n], ...], "blue": [...]}} (skips matches already written). Runs where the
detections are (the Mac minis), so only the small count files need copying.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))          # on the minis: control_vision next to this file
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # in the repo
from control_vision.analytics.count import det_cell_series  # noqa: E402
from control_vision.analytics.hive import parse_cell_track  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    root = Path(a.root)
    done = 0
    for det in sorted((root / "dets").glob("*/*.npz")):
        ev, q = det.parent.name, det.stem
        cj = root / "cells" / ev / f"{q}.json"
        out = root / "cellcounts" / ev / f"{q}.json"
        if out.exists() or not cj.exists():
            continue
        try:
            s = det_cell_series(det, parse_cell_track(json.loads(cj.read_text())), conf=a.conf)
        except Exception as exc:  # a damaged cache: skip it, keep going
            print(ev, q, "failed", exc, flush=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"conf": a.conf, "points": s.points}))
        tmp.replace(out)
        done += 1
        if done % 50 == 0:
            print("done", done, flush=True)
    print("finished", done, flush=True)


if __name__ == "__main__":
    main()
