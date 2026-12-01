"""Laptop GPU pass over the locally downloaded clips with v0.5 @960 -> sync/cv5/laptop/{dets,overlay} (tune.py input)."""
import pickle, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
for _p in (ROOT.parent / "control-vision", HERE.parents[1], HERE):
    sys.path.insert(0, str(_p))
from control_vision.analytics.detect import iter_detections, load_detections, save_detections, video_fps
from control_vision.analytics.overlay import read_overlay
from control_vision.analytics.io import cache_tagged, file_digest, load_overlay, single_instance, tag_cache, write_atomic
from ultralytics import YOLO
import cv2
OUT = ROOT / "sync" / "cv5" / "laptop"
OUT.mkdir(parents=True, exist_ok=True)
_lock = single_instance(OUT / ".worker.lock")  # a second run would race this one's caches and temp files
if _lock is None:
    sys.exit("another laptop_worker run is writing this folder")
WEIGHTS = ROOT.parent / "detector-v4/runs-v0.5.0/biobuzz-0.5.0-s960/weights/best.pt"
if not WEIGHTS.exists():
    sys.exit(f"detector weights missing: {WEIGHTS}")
W_ID = f"{WEIGHTS.name} {file_digest(WEIGHTS)} 960"  # by content: weights replaced in place re-detect every clip
model = None  # loaded on the first clip without cached detections
done_ok = n_clips = 0
for clip in sorted(p for p in (ROOT / "clips").glob("*/*.mp4") if not p.name.endswith(".dl.mp4")):  # not partials
    ev, lab = clip.parent.name, clip.stem
    n_clips += 1
    det = OUT / "dets" / ev / f"{lab}.npz"; ov = OUT / "overlay" / ev / f"{lab}.pkl"
    try:
        t0 = time.time()
        st = clip.stat()
        src = f"{clip.name} {st.st_size} {int(st.st_mtime)}"  # a re-downloaded (corrected) clip changes this
        # untagged caches predate tagging and were made from the clip now on disk
        det_tag = f"{src} | {W_ID}"  # detections depend on the clip and the weights; the overlay only on the clip
        if det.exists() and not cache_tagged(det, det_tag):  # untagged or clip-only tags: model unknown, detect again
            det.unlink()
        if ov.exists() and not cache_tagged(ov, src, src):
            ov.unlink()
        if det.exists():
            try:
                ok = load_detections(det)[0]
                ok = bool(ok) and ok[0].colour is not None  # tune skips colourless (pre-colour) detections
            except Exception:
                ok = False
            if not ok:
                det.unlink()  # unreadable or colourless cache: detect again while the clip is here
        if ov.exists() and load_overlay(ov) is None:
            ov.unlink()  # unreadable or wrong-typed overlay: read it again
        if not det.exists():
            det.parent.mkdir(parents=True, exist_ok=True)
            if model is None:
                model = YOLO(str(WEIGHTS))
                if f"{WEIGHTS.name} {file_digest(WEIGHTS)} 960" != W_ID:  # replaced between digest and load
                    sys.exit("detector weights changed during startup; run again")
            cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
            _st = save_detections(list(iter_detections(model, clip, imgsz=960, conf=0.10, batch=16, device=0)), det, video_fps(clip), size)
            tag_cache(det, det_tag, _st)
        if not ov.exists():
            ov.parent.mkdir(parents=True, exist_ok=True)
            tl = read_overlay(clip, every_s=1.0)
            _st = write_atomic(ov, lambda f: pickle.dump(tl, f), "wb")
            tag_cache(ov, src, _st)
    except Exception as exc:  # e.g. an undecodable clip: skip it, keep going
        print(ev, lab, "FAILED", type(exc).__name__, exc, flush=True)
        continue
    print(ev, lab, f"{time.time()-t0:.0f}s", flush=True)
    done_ok += 1
if n_clips == 0:
    sys.exit(f"no clips found under {ROOT / 'clips'}")
if done_ok < n_clips:  # any failed clip: a scheduler or tune run must not read this as complete
    sys.exit(f"{n_clips - done_ok} of {n_clips} clips failed")
