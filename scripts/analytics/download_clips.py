"""Download a diverse sample of match clips (1080p video only) listed in data/manifest.json.

python -B download_clips.py N_PER_EVENT MAX_TOTAL  -> clips/<EVENT>/<label>.mp4 ; data/clips.json records what exists.
Footage is public YouTube streams, local research use only; never redistributed.
"""
import json, random, subprocess, sys, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "control-vision", HERE.parents[1], HERE.parent):  # analytics-v1 copy, repo
    sys.path.insert(0, str(_p))
from control_vision.analytics.io import file_stamp, cache_tagged, load_or, single_instance, tag_cache, write_atomic  # noqa: E402
ROOT = HERE.parent if (HERE.parent / "data").exists() else HERE.parents[2] / "analytics-v1"  # analytics-v1 copy / repo
WORK = ROOT.parent
YTDLP = WORK / "control-vision" / "work" / "yt-dlp" / "bin" / "yt-dlp.exe"
FFMPEG = WORK / "control-vision-packaging" / "dist" / "ControlVision" / "_internal" / "imageio_ffmpeg" / "binaries"
n_per, max_total = int(sys.argv[1]), int(sys.argv[2])
(ROOT / "clips").mkdir(exist_ok=True)
_lock = single_instance(ROOT / "clips" / ".download.lock")
if _lock is None:
    sys.exit("another download_clips run is active on this folder")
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
if not (ffdir / "ffmpeg.exe").exists() or (ffdir / "ffmpeg.exe").stat().st_size != ff.stat().st_size:
    import shutil  # a copy cut short by a kill or a full disk is redone, never reused
    shutil.copy(ff, ffdir / "ffmpeg.exe.part")
    (ffdir / "ffmpeg.exe.part").replace(ffdir / "ffmpeg.exe")


def _get(r):
    out = ROOT / "clips" / r["event"] / f"{r['label']}.mp4"
    src = " ".join(str(r[k]) for k in ("videoId", "t", "end"))  # a corrected manifest row means other footage
    # untagged clips predate tagging and were cut from the manifest row then current
    if out.exists() and out.stat().st_size > 1e6 and cache_tagged(out, src, src):
        return r, "have"
    # a clip that is here but rejected (short, or cut from another manifest row) goes now, so a failed download
    # cannot leave the wrong footage under this label for laptop_worker to detect
    out.unlink(missing_ok=True)
    out.with_name(out.name + ".tag").unlink(missing_ok=True)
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
        _st = file_stamp(part)  # of the downloaded bytes, before they are published
        part.replace(out)
        tag_cache(out, src, _st)
        return r, "ok"
    for q in out.parent.glob(part.name + "*"):
        q.unlink()
    return r, f"fail (exit {p.returncode}) " + p.stderr[-300:]


def get(r):
    try:
        return _get(r)
    except OSError as exc:  # rename or cleanup failed (e.g. a file still held open): fail this clip only
        return r, f"fail {type(exc).__name__}: {exc}"


# earlier runs' records stay while their clip is still on disk
got = 0  # clips this run fetched or found
done = {(r["event"], r["label"]): r for r in load_or(ROOT / "data" / "clips.json", json.load, [], "r")
        if isinstance(r, dict) and (ROOT / "clips" / str(r.get("event")) / f'{r.get("label")}.mp4').exists()}
with ThreadPoolExecutor(8) as ex:
    for r, st in ex.map(get, pick):
        print(r["event"], r["label"], st, flush=True)
        if st in ("ok", "have"):
            got += 1
            done[(r["event"], r["label"])] = r
        elif done.pop((r["event"], r["label"]), None) is None:
            continue  # no record to drop
        recs = list(done.values())  # a failed pick's old record goes with its (rejected, removed) clip
        write_atomic(ROOT / "data" / "clips.json", lambda f: json.dump(recs, f))
print("done", len(done), "recorded;", got, "of", len(pick), "picked clips present")
if pick and got == 0:  # every pick failed (no yt-dlp, no network): not a successful run
    sys.exit(f"all {len(pick)} downloads failed")
