"""Mac mini batch worker: download clip -> detect (MPS) -> HIVE CELLs -> overlay timeline -> report -> delete clip.

python mac_worker.py SHARD NSHARDS WEIGHTS IMGSZ [CELL_WEIGHTS]
Keeps dets/*.npz, cells/*.json, overlay/*.pkl and reports/*.json (small); the video is deleted after each match
(disks are small). CELL_WEIGHTS defaults to ~/cv/cells-v1.pt; when that file exists the CELL detector runs once a
second and the report takes shot outcome and alliance from the detected CELLs (else from learned end-point zones).
"""
import json, pickle, random, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # repo checkout; on the Macs control_vision sits next to this file
sys.path.insert(0, str(HERE))
from control_vision.analytics.detect import iter_detections, load_detections, save_detections, video_fps
from control_vision.analytics.overlay import read_overlay
from control_vision.analytics.engine import ANALYSIS_VERSION
from control_vision.analytics.hive import detect_cells, parse_cell_track
from control_vision.analytics.io import (file_stamp, cache_tagged, file_digest, free_gb, load_or, load_overlay, run_unblocked,
                                        single_instance, tag_cache, write_atomic)
from analyze import analyze

if len(sys.argv) < 5:
    sys.exit(__doc__)
try:
    shard, nshards, weights, imgsz = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
except ValueError:
    sys.exit(f"SHARD, NSHARDS and IMGSZ must be integers (got {sys.argv[1:5]}); usage: {__doc__}")
if not 0 <= shard < nshards:  # an out-of-range shard would select nothing and report "complete"
    sys.exit(f"shard must be in 0..{nshards - 1} (got {shard} of {nshards})")
if not Path(weights).exists():  # before the lock and the clip cleanup
    sys.exit(f"weights not found: {weights}")
cell_weights = Path(sys.argv[5] if len(sys.argv) > 5 else Path.home() / "cv" / "cells-v1.pt")
if len(sys.argv) > 5 and not cell_weights.exists():
    sys.exit(f"CELL weights not found: {cell_weights}")  # only the default path may be absent (learned-zone fallback)

rows = json.load(open(HERE / "manifest.json"))
skip = load_or(HERE / "skip.json", lambda f: set(json.load(f)), None, "r")



if skip is None:
    if (HERE / "skip.json").exists():
        print("skip.json unreadable: no matches excluded", flush=True)
    skip = set()
random.seed(11)
by_ev = {}
for r in rows:
    if r["level"] == "qual" and r.get("red_score") and r["red_score"].get("total") is not None:
        by_ev.setdefault(r["event"], []).append(r)
for ev in by_ev:
    random.shuffle(by_ev[ev])
order = []
for k in range(max(map(len, by_ev.values()), default=0)):  # round-robin over events: every event covered early
    for ev in sorted(by_ev):
        if k < len(by_ev[ev]):
            order.append(by_ev[ev][k])
order = [r for r in order if f'{r["event"]}/{r["label"]}' not in skip]
mine = order[shard::nshards]

from concurrent.futures import ThreadPoolExecutor
(HERE / "clips").mkdir(exist_ok=True)
# one worker per folder: clips, caches and temp files are shared, so a second instance would race the first
_lock = single_instance(HERE / "worker.lock")
if _lock is None:
    sys.exit("another mac_worker is running in this folder")
# clips are deleted after each match, so anything here is left over: half downloads from a killed run, or a clip
# whose delete failed (its match may already be done and never come back to remove it); the lock means none is in use
for p in (HERE / "clips").glob("*.mp4*"):
    try:
        p.unlink()
    except OSError as exc:
        print("could not delete", p.name, exc, flush=True)
# weights named by content: replacing v050.pt or cells-v1.pt in place (as the scp deployment does) changes the tag
det_digest = file_digest(weights)
cell_digest = file_digest(cell_weights) if cell_weights.exists() else None
det_model = f"{Path(weights).name} {det_digest} {imgsz}"
cell_model_id = f"{cell_weights.name} {cell_digest}" if cell_digest else "zones"
# caches from before tagging were all made by these exact files (the only models the minis have run with this layout;
# same SHA-256 on amelia, derek and lexie) from the manifest row then current
DET_LEGACY, CELL_LEGACY = "v050.pt 346cd00e6a9f67bd 960", "cells-v1.pt 467be375cedef9a0"


def source(r) -> str:
    """The footage a cache came from: a corrected manifest row (other video or window) must not reuse it."""
    return " ".join(str(r[k]) for k in ("videoId", "t", "end"))


def report_tag(r) -> str:
    """What a report was made from: detector, CELL model (or learned zones), footage and analysis code version."""
    return f"{det_model} | {cell_model_id} | {source(r)} | {ANALYSIS_VERSION}"


def report_done(r) -> bool:
    """A report that parses and was made by these models from this footage. Untagged reports predate tagging: they
    were made by v050.pt @960 from the then-current row, with CELLs exactly when a CELL cache was written for the
    match (the worker writes it before the report), else from learned zones."""
    p = HERE / "reports" / r["event"] / f'{r["label"]}.json'
    had_cells = (HERE / "cells" / r["event"] / f'{r["label"]}.json').exists()
    # untagged reports were made by analysis code older than any ANALYSIS_VERSION ("a0"), so they are re-scored
    legacy = f"{DET_LEGACY} | {CELL_LEGACY if had_cells else 'zones'} | {source(r)} | a0"
    return load_or(p, json.load, mode="r") is not None and cache_tagged(p, report_tag(r), legacy)


mine = [r for r in mine if not report_done(r)]
if not mine:
    print("shard complete: every match has a current report", flush=True)
    sys.exit(0)


from ultralytics import YOLO
model = YOLO(weights)
cell_model = YOLO(str(cell_weights)) if cell_weights.exists() else None
# the files loaded must be the ones the tags name: a deployment that replaced one since the digest would mislabel
if (file_digest(weights) != det_digest or (cell_model is None) != (cell_digest is None)
        or (cell_model is not None and file_digest(cell_weights) != cell_digest)):
    sys.exit("weights changed while starting up; run again")
print("cell model", cell_weights if cell_model else "none (learned zones)", flush=True)


def caches_complete(r) -> bool:
    """Every cache this match needs is present and tagged for this footage and these models: no clip needed."""
    ev, lab, src = r["event"], r["label"], source(r)
    det, cj, ov = (HERE / "dets" / ev / f"{lab}.npz", HERE / "cells" / ev / f"{lab}.json",
                   HERE / "overlay" / ev / f"{lab}.pkl")
    return (det.exists() and cache_tagged(det, f"{det_model} {src}", f"{DET_LEGACY} {src}")
            and (cell_model is None or (cj.exists() and cache_tagged(cj, f"{cell_model_id} {src}", f"{CELL_LEGACY} {src}")))
            and ov.exists() and cache_tagged(ov, src, src))


def fetch(r, force=False):
    """The match's clip, downloaded if needed; None (no download) when every cache is already there, unless `force`."""
    if not force and caches_complete(r):
        return None
    clip = HERE / "clips" / f'{r["event"]}_{r["label"]}.mp4'
    if clip.exists() and not cache_tagged(clip, source(r)):
        clip.unlink()  # left by a killed run for another (or an unknown) manifest row: download again
    if not clip.exists():  # only complete downloads are renamed to `clip`
        part = clip.with_name(clip.stem + ".dl.mp4")
        end = r["end"] or r["t"] + 240
        run_unblocked([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "-f",
                       "bv*[height<=1080][ext=mp4]/bv*[height<=1080]", "--download-sections",
                       f"*{max(0, r['t'] - 3)}-{end + 5}", "-o", str(part),
                       f"https://www.youtube.com/watch?v={r['videoId']}"], timeout=1500)
        _st = file_stamp(part)  # of the downloaded bytes, before they are published
        part.replace(clip)
        tag_cache(clip, source(r), _st)
    return clip


MIN_FREE_GB = 2.0  # a clip is up to ~1 GB and three download at once; below this, stop before the disk fills
done_ok = 0
pool = ThreadPoolExecutor(3)
futs = [pool.submit(fetch, r) for r in mine[:3]]
stopped = None
for n, r in enumerate(mine):
    if free_gb(HERE) < MIN_FREE_GB:  # a full disk fails every write after it (amelia, 2026-12-01)
        stopped = f"stopped before {r['event']} {r['label']}: {free_gb(HERE):.1f} GB free, need {MIN_FREE_GB:.0f}"
        print(stopped, flush=True)
        break
    ev, lab = r["event"], r["label"]
    rep_path = HERE / "reports" / ev / f"{lab}.json"
    clip = HERE / "clips" / f"{ev}_{lab}.mp4"
    fut = futs[n]
    if n + 3 < len(mine):
        futs.append(pool.submit(fetch, mine[n + 3]))
    src = source(r)
    det_tag, cell_tag = f"{det_model} {src}", f"{cell_model_id} {src}"
    try:
        t0 = time.time()
        det =HERE / "dets" / ev / f"{lab}.npz"
        det.parent.mkdir(parents=True, exist_ok=True)
        if not cache_tagged(det, det_tag, f"{DET_LEGACY} {src}"):
            det.unlink()  # made by other detector weights: detect again
        if det.exists():
            try:
                d0 = load_detections(det)[0]
                usable = bool(d0) and d0[0].colour is not None  # colours cannot be computed later without the clip
            except Exception:
                usable = False
            if not usable:
                det.unlink()  # unreadable or colourless cache: detect again
        cj = HERE / "cells" / ev / f"{lab}.json"
        cj.parent.mkdir(parents=True, exist_ok=True)
        if cell_model is not None and not cache_tagged(cj, cell_tag, f"{CELL_LEGACY} {src}"):
            cj.unlink()  # made by other CELL weights: detect again
        cells = load_or(cj, lambda f: parse_cell_track(json.load(f)), mode="r") if cell_model is not None else None
        cells = cells or None  # [] cannot come from detect_cells (it raises instead): a damaged or old cache
        ov = HERE / "overlay" / ev / f"{lab}.pkl"
        ov.parent.mkdir(parents=True, exist_ok=True)
        if not cache_tagged(ov, src, src):
            ov.unlink()  # read from other footage: read it again
        overlay = load_overlay(ov)  # None if unreadable or not an overlay timeline: read it again below
        have_all = det.exists() and (cell_model is None or cells) and overlay is not None
        try:
            got = fut.result()
        except Exception:
            if not have_all:
                raise
            print(ev, lab, "download failed, every cache present: scoring from caches", flush=True)
            got = "cached"
        if got is None and not have_all:  # a cache that looked complete before the download turned out unusable
            fetch(r, force=True)
        t1 = time.time()
        if not det.exists():
            import cv2
            cap = cv2.VideoCapture(str(clip)); size = (int(cap.get(3)), int(cap.get(4))); cap.release()
            dets = list(iter_detections(model, clip, imgsz=imgsz, conf=0.10, batch=8, device="mps", half=False))
            _st = save_detections(dets, det, video_fps(clip), size)
            tag_cache(det, det_tag, _st)
        t2 = time.time()
        if cell_model is not None:
            if cells is None:  # missing, unreadable, wrong-shaped or empty: run the CELL model
                raw = detect_cells(cell_model, clip, every_s=1.0, device="mps")
                _st = write_atomic(cj, lambda f: json.dump(raw, f))
                tag_cache(cj, cell_tag, _st)
                cells = parse_cell_track(raw)
        t3 = time.time()
        if overlay is None:  # missing, unreadable or the wrong type: read the overlay again
            overlay = read_overlay(clip, every_s=1.0)
            _st = write_atomic(ov, lambda f: pickle.dump(overlay, f), "wb")
            tag_cache(ov, src, _st)
        rep = analyze(det, None, overlay, cells)
        rep["match"] = r
        rep["models"] = report_tag(r)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        _st = write_atomic(rep_path, lambda f: json.dump(rep, f, indent=1, default=float))
        tag_cache(rep_path, report_tag(r), _st)
        print(ev, lab, f"dl {t1-t0:.0f}s det {t2-t1:.0f}s cells {t3-t2:.0f}s total {time.time()-t0:.0f}s", flush=True)
        done_ok += 1
    except Exception:
        print(ev, lab, "FAILED", traceback.format_exc()[-600:], flush=True)
    finally:
        try:
            fut.result()  # a failure before the wait: let the download finish so it cannot recreate the clip later
        except Exception:
            pass
        for p in [*clip.parent.glob(f"{ev}_{lab}.mp4*"), *clip.parent.glob(f"{ev}_{lab}.dl.mp4*")]:
            try:
                p.unlink()
            except OSError as exc:
                print(ev, lab, "could not delete", p.name, exc, flush=True)
if stopped:
    pool.shutdown(wait=True, cancel_futures=True)
    for p in (HERE / "clips").glob("*.mp4*"):  # downloads already started for matches this run will not reach
        try:
            p.unlink()
        except OSError:
            pass
    sys.exit(stopped)
if done_ok < len(mine):  # any failed match: let launchd / the operator see it (the rest are kept)
    sys.exit(f"{len(mine) - done_ok} of {len(mine)} matches failed")
