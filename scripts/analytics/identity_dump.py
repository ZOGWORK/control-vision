"""Run the detector over a clip once and keep what robot-identity work needs, so tracking can be re-run offline.

    python scripts/analytics/identity_dump.py CLIP OUTDIR [--detector best.pt] [--stride N]

Writes OUTDIR/dets.npz (detections with bumper colour, ``detect.save_detections``) and OUTDIR/crops.pkl (64x64 JPEG
crops of every robot box scoring >= 0.3 on every 3rd processed frame, keyed by (frame index, detection index)).
60 fps clips are read at stride 2 (30 fps), as the app's tracker is tuned for. Used by identity_eval.py.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import cv2
    from control_vision.analytics.detect import ROBOT, detect_batch, iter_frames, save_detections
    from control_vision.analytics.run import load_yolo, probe

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--detector", required=True, help="ball/robot weights (the app's: see app/model_finder.py)")
    ap.add_argument("--stride", type=int, default=0)
    a = ap.parse_args()
    info = probe(a.clip)
    stride = a.stride or (2 if info["fps"] > 45 else 1)
    model = load_yolo(a.detector)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dets, crops, buf = [], {}, []
    started = time.time()

    def flush():
        for (i, _, frame), d in zip(buf, detect_batch(model, buf, imgsz=960, conf=0.10, device=0, half=True)):
            dets.append(d)
            if (i // stride) % 3:
                continue
            for k in d.of(ROBOT):
                if d.scores[k] < 0.3:
                    continue
                x0, y0, x1, y1 = (int(v) for v in d.boxes[k])
                c = frame[max(0, y0):y1, max(0, x0):x1]
                if c.size:
                    c = cv2.resize(c, (64, 64), interpolation=cv2.INTER_AREA)
                    crops[(i, int(k))] = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        buf.clear()

    for i, t, frame in iter_frames(a.clip, stride):
        buf.append((i, t, frame))
        if len(buf) >= 8:
            flush()
    flush()
    save_detections(dets, out / "dets.npz", info["fps"], (info["width"], info["height"]))
    with open(out / "crops.pkl", "wb") as f:
        pickle.dump({"stride": stride, "fps": info["fps"], "clip": str(a.clip), "crops": crops}, f)
    print(a.clip, len(dets), "frames", len(crops), "crops", round(time.time() - started), "s", flush=True)


if __name__ == "__main__":
    main()
