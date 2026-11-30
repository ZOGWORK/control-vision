"""Score one local clip with the Mac worker's steps: detect (MPS) -> HIVE CELLs -> overlay -> report.

python mac_score_clip.py CLIP EVENT LABEL WEIGHTS IMGSZ [CELL_WEIGHTS] [--out DIR]
Used to check the Mac path against the laptop on the hand-labelled matches (copy the laptop's clip over so label
times line up). Writes DIR/{dets,cells,overlay,reports}/<EVENT>/<LABEL>.* (default DIR = ./verify) and keeps the clip.
"""
import json, pickle, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repo checkout; on the Macs control_vision sits next to this file
sys.path.insert(0, str(HERE))
from control_vision.analytics.detect import iter_detections, load_detections, save_detections, video_fps
from control_vision.analytics.hive import detect_cells, parse_cell_track
from control_vision.analytics.overlay import OverlayTimeline, read_overlay
from control_vision.analytics.io import load_or, write_atomic
from analyze import analyze

args = [a for a in sys.argv[1:]]
out = HERE / "verify"
if "--out" in args:
    k = args.index("--out")
    out = Path(args[k + 1])
    del args[k:k + 2]
clip, ev, lab, weights, imgsz = Path(args[0]), args[1], args[2], args[3], int(args[4])
cell_weights = Path(args[5] if len(args) > 5 else Path.home() / "cv" / "cells-v1.pt")
cj = out / "cells" / cell_weights.stem / ev / f"{lab}.json"
if not cj.exists() and not cell_weights.exists():  # checked before minutes of detection (also re-checked below)
    sys.exit(f"CELL weights not found: {cell_weights}")

import cv2
from ultralytics import YOLO

t0 = time.time()
det = out / "dets" / f"{Path(weights).stem}-{imgsz}" / ev / f"{lab}.npz"  # keyed by the model that made it
det.parent.mkdir(parents=True, exist_ok=True)
if det.exists():
    try:
        load_detections(det)
    except Exception:
        det.unlink()  # unreadable cache: detect again
if not det.exists():
    cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
    dets = list(iter_detections(YOLO(weights), clip, imgsz=imgsz, conf=0.10, batch=8, device="mps", half=False))
    save_detections(dets, det, video_fps(clip), size)
t1 = time.time()
cj.parent.mkdir(parents=True, exist_ok=True)
cells = load_or(cj, lambda f: parse_cell_track(json.load(f)), mode="r") or None  # [] = damaged cache
if cells is None:  # missing, unreadable or wrong-shaped: run the CELL model
    if not cell_weights.exists():
        sys.exit(f"CELL weights not found: {cell_weights}")
    track = detect_cells(YOLO(str(cell_weights)), clip, every_s=1.0, device="mps")
    write_atomic(cj, lambda f: json.dump(track, f))
    cells = parse_cell_track(track)
t2 = time.time()
ov = out / "overlay" / ev / f"{lab}.pkl"
ov.parent.mkdir(parents=True, exist_ok=True)
overlay = load_or(ov, pickle.load)
if not isinstance(overlay, OverlayTimeline):  # missing, unreadable or the wrong type: read it again
    overlay = read_overlay(clip, every_s=1.0)
    write_atomic(ov, lambda f: pickle.dump(overlay, f), "wb")
rep = analyze(det, None, overlay, cells)
rp = out / "reports" / ev / f"{lab}.json"
rp.parent.mkdir(parents=True, exist_ok=True)
json.dump(rep, open(rp, "w"), indent=1, default=float)
n_cells = sum(len(cs) for _, cs in cells)
print(ev, lab, f"det {t1-t0:.0f}s cells {t2-t1:.0f}s ({len(cells)} samples, {n_cells} boxes) "
      f"total {time.time()-t0:.0f}s shots {len(rep['shots'])}", flush=True)
