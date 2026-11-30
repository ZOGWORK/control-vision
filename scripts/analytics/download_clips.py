"""Download a diverse sample of match clips (1080p video only) listed in data/manifest.json.

python -B download_clips.py N_PER_EVENT MAX_TOTAL  -> clips/<EVENT>/<label>.mp4 ; data/clips.json records what exists.
Footage is public YouTube streams, local research use only; never redistributed.
"""
import json, random, subprocess, sys, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
WORK = ROOT.parent
YTDLP = WORK / "control-vision" / "work" / "yt-dlp" / "bin" / "yt-dlp.exe"
FFMPEG = WORK / "control-vision-packaging" / "dist" / "ControlVision" / "_internal" / "imageio_ffmpeg" / "binaries"
n_per, max_total = int(sys.argv[1]), int(sys.argv[2])
rows = json.load(open(ROOT / "data" / "manifest.json"))
random.seed(7)
by_ev = {}
for r in rows:
    if r["level"] == "qual" and all((r.get(f"{a}_score") or {}).get("total") is not None for a in ("red", "blue")):
        by_ev.setdefault(r["event"], []).append(r)
pick = []
for ev, ms in sorted(by_ev.items()):
    ms = sorted(ms, key=lambda m: -(m["red_score"]["total"] + m["blue_score"]["total"]))
    top = ms[: max(1, len(ms) // 3)]
    random.shuffle(top)
    pick += top[:n_per]
random.shuffle(pick)
pick = pick[:max_total]
ff = next(FFMPEG.glob("ffmpeg*.exe"))
ffdir = ROOT / "tools"; ffdir.mkdir(exist_ok=True)
if not (ffdir / "ffmpeg.exe").exists():
    import shutil; shutil.copy(ff, ffdir / "ffmpeg.exe")


def _get(r):
    out = ROOT / "clips" / r["event"] / f"{r['label']}.mp4"
    if out.exists() and out.stat().st_size > 1e6:
        return r, "have"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".dl.mp4")  # renamed to `out` only after a clean exit, so "have" is complete
    end = r["end"] or r["t"] + 240
    cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f", "bv*[height<=1080][ext=mp4]/bv*[height<=1080]",
           "--download-sections", f"*{max(0, r['t'] - 3)}-{end + 5}", "--ffmpeg-location", str(ffdir),
           "-o", str(part), f"https://www.youtube.com/watch?v={r['videoId']}"]
    env = dict(os.environ, PYTHONPATH=str(YTDLP.parents[1]))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, env=env)
    except subprocess.TimeoutExpired:
        for q in out.parent.glob(part.name + "*"):
            q.unlink()
        return r, "fail timeout"
    if p.returncode == 0 and part.exists() and part.stat().st_size > 1e6:
        part.replace(out)
        return r, "ok"
    for q in out.parent.glob(part.name + "*"):
        q.unlink()
    return r, f"fail (exit {p.returncode}) " + p.stderr[-300:]


def get(r):
    try:
        return _get(r)
    except OSError as exc:  # rename or cleanup failed (e.g. a file still held open): fail this clip only
        return r, f"fail {type(exc).__name__}: {exc}"


done = []
with ThreadPoolExecutor(8) as ex:
    for r, st in ex.map(get, pick):
        print(r["event"], r["label"], st, flush=True)
        if st in ("ok", "have"):
            done.append(r)
            json.dump(done, open(ROOT / "data" / "clips.json", "w"))
print("done", len(done))
