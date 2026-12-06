"""Training frames only: download each match clip, keep N evenly spaced frames, delete the clip.

python fetch_frames.py MANIFEST.json OUT_DIR SHARD NSHARDS [--events AUCMP] [--frames 40]

Much faster than mac_worker (no detection): for adding whole competitions to the training set. Frames go to
OUT_DIR/frames/EV/Q/f<index>.jpg (the layout pseudo_dataset.py reads). A match whose frame folder already has
frames is skipped, so the script can be stopped and run again.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def keep_frames(clip: Path, out: Path, n: int) -> int:
    import cv2
    cap = cv2.VideoCapture(str(clip))
    total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    lo, hi = int(5 * fps), total - int(5 * fps)
    saved = 0
    if hi > lo:
        out.mkdir(parents=True, exist_ok=True)
        for k in range(n):
            idx = lo + (hi - lo) * k // max(1, n - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(str(out / f"f{idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
    cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("shard", type=int)
    ap.add_argument("nshards", type=int)
    ap.add_argument("--events", default="")
    ap.add_argument("--frames", type=int, default=40)
    a = ap.parse_args()
    want = {e for e in a.events.split(",") if e}
    rows = [r for r in json.load(open(a.manifest)) if r.get("level") == "qual" and (not want or r["event"] in want)]
    rows.sort(key=lambda r: (r["event"], int(r["label"][1:]) if r["label"][1:].isdigit() else 0))
    out = Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    for r in rows[a.shard::a.nshards]:
        ev, q = r["event"], r["label"]
        dest = out / "frames" / ev / q
        if dest.is_dir() and any(dest.glob("*.jpg")):
            continue
        clip = out / "clips" / f"{ev}_{q}.mp4"
        end = r["end"] or r["t"] + 240
        try:
            subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                            "bv*[height<=1080][ext=mp4]/bv*[height<=1080]", "--download-sections",
                            f"*{max(0, r['t'] - 3)}-{end + 5}", "-o", str(clip),
                            f"https://www.youtube.com/watch?v={r['videoId']}"], check=True, timeout=1500)
            n = keep_frames(clip, dest, a.frames)
            print(ev, q, "frames", n, flush=True)
        except Exception as exc:
            print(ev, q, "FAILED", exc, flush=True)
        finally:
            for p in out.glob(f"clips/{ev}_{q}*"):
                p.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
