"""Mac mini batch worker: download clip -> detect (MPS) -> overlay timeline -> per-robot report -> delete clip.

python mac_worker.py SHARD NSHARDS WEIGHTS IMGSZ
Keeps dets/*.npz, overlay/*.pkl and reports/*.json (small); the video is deleted after each match (disks are small).
"""
import json, pickle, random, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from control_vision.analytics.detect import iter_detections, save_detections, video_fps
from control_vision.analytics.overlay import read_overlay
from analyze import analyze

shard, nshards, weights, imgsz = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
rows = json.load(open(HERE / "manifest.json"))
skip = set(json.load(open(HERE / "skip.json"))) if (HERE / "skip.json").exists() else set()
random.seed(11)
by_ev = {}
for r in rows:
    if r["level"] == "qual" and r.get("red_score") and r["red_score"].get("total") is not None:
        by_ev.setdefault(r["event"], []).append(r)
for ev in by_ev:
    random.shuffle(by_ev[ev])
order = []
for k in range(40):  # round-robin over events so every event is covered early
    for ev in sorted(by_ev):
        if k < len(by_ev[ev]):
            order.append(by_ev[ev][k])
order = [r for r in order if f'{r["event"]}/{r["label"]}' not in skip]
mine = order[shard::nshards]

from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
model = YOLO(weights)
(HERE / "clips").mkdir(exist_ok=True)
mine = [r for r in mine if not (HERE / "reports" / r["event"] / f'{r["label"]}.json').exists()]


def fetch(r):
    clip = HERE / "clips" / f'{r["event"]}_{r["label"]}.mp4'
    if not clip.exists():
        end = r["end"] or r["t"] + 240
        subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                        "bv*[height<=1080][ext=mp4]/bv*[height<=1080]", "--download-sections",
                        f"*{max(0, r['t'] - 3)}-{end + 5}", "-o", str(clip),
                        f"https://www.youtube.com/watch?v={r['videoId']}"], check=True, timeout=1500)
    return clip


pool = ThreadPoolExecutor(3)
futs = [pool.submit(fetch, r) for r in mine[:3]]
for n, r in enumerate(mine):
    ev, lab = r["event"], r["label"]
    rep_path = HERE / "reports" / ev / f"{lab}.json"
    clip = HERE / "clips" / f"{ev}_{lab}.mp4"
    try:
        t0 = time.time()
        fut = futs[n]
        if n + 3 < len(mine):
            futs.append(pool.submit(fetch, mine[n + 3]))
        fut.result()
        t1 = time.time()
        det = HERE / "dets" / ev / f"{lab}.npz"
        det.parent.mkdir(parents=True, exist_ok=True)
        if not det.exists():
            import cv2
            cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
            dets = list(iter_detections(model, clip, imgsz=imgsz, conf=0.10, batch=8, device="mps", half=False))
            save_detections(dets, det, video_fps(clip), size)
        t2 = time.time()
        ov = HERE / "overlay" / ev / f"{lab}.pkl"
        ov.parent.mkdir(parents=True, exist_ok=True)
        if not ov.exists():
            pickle.dump(read_overlay(clip, every_s=1.0), open(ov, "wb"))
        overlay = pickle.load(open(ov, "rb"))
        rep = analyze(det, None, overlay)
        rep["match"] = r
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rep, open(rep_path, "w"), indent=1, default=float)
        print(ev, lab, f"dl {t1-t0:.0f}s det {t2-t1:.0f}s total {time.time()-t0:.0f}s", flush=True)
    except Exception:
        print(ev, lab, "FAILED", traceback.format_exc()[-600:], flush=True)
    finally:
        for p in clip.parent.glob(f"{ev}_{lab}.mp4*"):
            p.unlink()
