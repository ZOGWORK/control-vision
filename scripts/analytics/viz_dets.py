import sys, cv2, numpy as np
from pathlib import Path as _P
_HERE = _P(__file__).resolve()
for _p in (_HERE.parents[2] / "control-vision", _HERE.parents[2], _HERE.parent):  # analytics-v1 copy, repo, scripts
    sys.path.insert(0, str(_p))
from control_vision.analytics.detect import iter_frames, load_detections
USAGE = "python viz_dets.py DETS.npz CLIP.mp4 T0 T1 OUT.jpg"
if len(sys.argv) != 6:
    sys.exit(USAGE)
try:
    t0, t1 = float(sys.argv[3]), float(sys.argv[4])
except ValueError:
    sys.exit("T0 and T1 must be seconds; " + USAGE)
import math
if not (math.isfinite(t0) and math.isfinite(t1)):
    sys.exit("T0 and T1 must be finite seconds; " + USAGE)
if t1 <= t0:
    sys.exit("t1 must be after t0")
try:
    dets, fps, size = load_detections(sys.argv[1])
except Exception as exc:  # missing, truncated or not a detections file
    sys.exit(f"cannot read detections {sys.argv[1]}: {type(exc).__name__}: {exc}")
try:  # iter_frames lands on the frame at t0 (it decodes forward when a seek is refused or lands elsewhere)
    f = next(iter_frames(sys.argv[2], 1, t0, t1))[2]
except (StopIteration, OSError) as exc:
    sys.exit(f"cannot read a frame at t={t0} from {sys.argv[2]}: {exc}")
for d in dets:
    if not (t0 <= d.t <= t1): continue
    hue = int(170 * (d.t - t0) / (t1 - t0))
    colr = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    for b, s, k in zip(d.boxes, d.scores, d.classes):
        if k == 0 or s < 0.15: continue
        cv2.circle(f, (int((b[0]+b[2])/2), int((b[1]+b[3])/2)), 3, colr, -1)
if not cv2.imwrite(sys.argv[5], cv2.resize(f, (1280, 720)), [cv2.IMWRITE_JPEG_QUALITY, 75]):
    sys.exit(f"could not write {sys.argv[5]}")
