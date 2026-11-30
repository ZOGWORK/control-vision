"""Laptop GPU pass over the locally downloaded clips with v0.5 @960 -> sync/cv5/laptop/{dets,overlay} (tune.py input)."""
import pickle, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "control-vision"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo checkout
from control_vision.analytics.detect import iter_detections, save_detections, video_fps
from control_vision.analytics.overlay import read_overlay
from ultralytics import YOLO
import cv2
OUT = ROOT / "sync" / "cv5" / "laptop"
model = YOLO(str(ROOT.parent / "detector-v4/runs-v0.5.0/biobuzz-0.5.0-s960/weights/best.pt"))
for clip in sorted((ROOT / "clips").glob("*/*.mp4")):
    ev, lab = clip.parent.name, clip.stem
    det = OUT / "dets" / ev / f"{lab}.npz"; ov = OUT / "overlay" / ev / f"{lab}.pkl"
    t0 = time.time()
    if not det.exists():
        det.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
        save_detections(list(iter_detections(model, clip, imgsz=960, conf=0.10, batch=16, device=0)), det, video_fps(clip), size)
    if not ov.exists():
        ov.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(read_overlay(clip, every_s=1.0), open(ov, "wb"))
    print(ev, lab, f"{time.time()-t0:.0f}s", flush=True)
