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
from control_vision.analytics.overlay import read_overlay
from control_vision.analytics.io import (cache_tagged, file_digest, load_or, load_overlay, single_instance, tag_cache,
                                         write_atomic)
from analyze import analyze

args = [a for a in sys.argv[1:]]
out = HERE / "verify"
if "--out" in args:
    k = args.index("--out")
    if k + 1 >= len(args) or args[k + 1].startswith("--"):
        sys.exit("--out needs a directory; usage: " + __doc__)
    out = Path(args[k + 1])
    del args[k:k + 2]
    if "--out" in args:
        sys.exit("--out given twice; usage: " + __doc__)
if len(args) < 5:
    sys.exit(__doc__)
try:
    imgsz = int(args[4])
except ValueError:
    sys.exit(f"IMGSZ must be an integer (got {args[4]!r}); usage: " + __doc__)
clip, ev, lab, weights = Path(args[0]), args[1], args[2], args[3]
out.mkdir(parents=True, exist_ok=True)
_lock = single_instance(out / ".verify.lock")  # two runs would unlink each other's caches and share one report path
if _lock is None:
    sys.exit(f"another mac_score_clip run is writing {out}; wait for it or use another --out")
cell_weights = Path(args[5] if len(args) > 5 else Path.home() / "cv" / "cells-v1.pt")
cj = out / "cells" / cell_weights.stem / ev / f"{lab}.json"
if not Path(weights).exists():  # before any cache is judged against it (a typo must not discard detections)
    sys.exit(f"weights not found: {weights}")

import cv2
from ultralytics import YOLO

t0 = time.time()
if not clip.exists():
    sys.exit(f"clip not found: {clip}")  # never report a score for a clip that was not read
src_tag = f"{clip.name} {file_digest(clip)}"  # caches must come from this very clip (a same-size re-cut differs)


def model_id(w) -> str:
    """Weights identity by content: two runs' weights/best.pt share a name, not their bytes."""
    w = Path(w)
    return f"{w.name} {file_digest(w)}" if w.exists() else f"{w.name} missing"


det_tag = f"{src_tag} | {model_id(weights)} {imgsz}"
cell_tag = f"{src_tag} | {model_id(cell_weights)}"
cell_cache_ok = bool(cj.exists() and cell_weights.exists() and cache_tagged(cj, cell_tag)
                     and load_or(cj, lambda f: parse_cell_track(json.load(f)), mode="r"))
if not cell_cache_ok and not cell_weights.exists():  # checked before minutes of detection
    sys.exit(f"CELL weights not found: {cell_weights}")
det = out / "dets" / f"{Path(weights).stem}-{imgsz}" / ev / f"{lab}.npz"  # keyed by the model that made it
det.parent.mkdir(parents=True, exist_ok=True)
if det.exists() and not cache_tagged(det, det_tag):
    det.unlink()  # made from another (or an untracked) clip or weights file: detect again
if det.exists():
    try:
        d0 = load_detections(det)[0]
        usable = bool(d0) and d0[0].colour is not None
    except Exception:
        usable = False
    if not usable:
        det.unlink()  # unreadable or colourless cache: detect again
if not det.exists():
    cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
    det_model = YOLO(weights)
    if f"| {model_id(weights)} {imgsz}" not in det_tag:  # replaced since the digest: the tag would name other weights
        sys.exit("detector weights changed while starting; run again")
    dets = list(iter_detections(det_model, clip, imgsz=imgsz, conf=0.10, batch=8, device="mps", half=False))
    _st = save_detections(dets, det, video_fps(clip), size)
    tag_cache(det, det_tag, _st)
t1 = time.time()
cj.parent.mkdir(parents=True, exist_ok=True)
if cj.exists() and not cell_cache_ok:  # the same verdict as the early check (weights present, tag and content good)
    cj.unlink()  # another clip or CELL weights file, or damaged
cells = load_or(cj, lambda f: parse_cell_track(json.load(f)), mode="r") or None  # [] = damaged cache
if cells is None:  # missing, unreadable or wrong-shaped: run the CELL model
    if not cell_weights.exists():
        sys.exit(f"CELL weights not found: {cell_weights}")
    cmodel = YOLO(str(cell_weights))
    if not cell_tag.endswith(f"| {model_id(cell_weights)}"):  # replaced since the digest
        sys.exit("CELL weights changed while starting; run again")
    track = detect_cells(cmodel, clip, every_s=1.0, device="mps")
    _st = write_atomic(cj, lambda f: json.dump(track, f))
    tag_cache(cj, cell_tag, _st)
    cells = parse_cell_track(track)
t2 = time.time()
ov = out / "overlay" / ev / f"{lab}.pkl"
ov.parent.mkdir(parents=True, exist_ok=True)
if ov.exists() and not cache_tagged(ov, src_tag):
    ov.unlink()
overlay = load_overlay(ov)
if overlay is None:  # missing, unreadable or the wrong type: read it again
    overlay = read_overlay(clip, every_s=1.0)
    _st = write_atomic(ov, lambda f: pickle.dump(overlay, f), "wb")
    tag_cache(ov, src_tag, _st)
rep = analyze(det, None, overlay, cells)
rp = out / "reports" / ev / f"{lab}.json"
rp.parent.mkdir(parents=True, exist_ok=True)
write_atomic(rp, lambda f: json.dump(rep, f, indent=1, default=float))
n_cells = sum(len(cs) for _, cs in cells)
print(ev, lab, f"det {t1-t0:.0f}s cells {t2-t1:.0f}s ({len(cells)} samples, {n_cells} boxes) "
      f"total {time.time()-t0:.0f}s shots {len(rep['shots'])}", flush=True)
