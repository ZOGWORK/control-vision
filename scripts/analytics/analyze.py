"""Analyze one clip from stored detections (+ overlay timeline when available) -> reports/<EVENT>/<label>.json"""
import sys, json, pickle
from pathlib import Path
_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[2] / "control-vision", _HERE.parents[2], _HERE.parent):  # analytics-v1 copy, repo, Mac
    sys.path.insert(0, str(_p))
from control_vision.analytics.detect import load_detections, iter_frames, save_detections, ROBOT
from control_vision.analytics.engine import alliance_of
import numpy as np
from control_vision.analytics.engine import MatchAnalyzer
from control_vision.analytics.report import build_report


def analyze(det_path: Path, clip: Path | None, overlay=None, cell_track=None):
    """cell_track: hive.detect_cells output; when given, shot outcome and alliance come from the detected CELLs."""
    dets, fps, size = load_detections(det_path)
    if not dets:  # damaged or placeholder cache: nothing was detected from any frame
        raise ValueError(f"no frames in {det_path}")
    an = MatchAnalyzer(fps)
    need_frames = dets and dets[0].colour is None and clip is not None
    frames = iter_frames(clip) if need_frames else None
    found = 0
    for d in dets:
        f = None
        if frames is not None:
            try:
                for i, t, fr in frames:
                    if i == d.index:
                        f = fr
                        found += 1
                        break
            except OSError:  # clip missing or unreadable: no bumper colours, and nothing is cached
                frames = None
            col = np.zeros(len(d.classes), np.int8)
            for k in np.flatnonzero(d.classes == ROBOT):
                a = alliance_of(f, d.boxes[k]) if f is not None else None
                col[k] = 1 if a == "red" else 2 if a == "blue" else 0
            d.colour = col
        an.step(d, None)
    if dets[0].colour is None or (need_frames and found < len(dets)):
        # no bumper colours (no clip, or a missing/short one): no robot slot could be seeded, so the report would
        # look complete with no robots
        raise OSError(f"no bumper colours for {det_path}: clip {clip} missing, unreadable or short")
    an.finish()
    if need_frames:  # every frame found: colours are complete and worth caching
        try:
            save_detections(dets, det_path, fps, size)
        except OSError as exc:  # only the cache is lost; the analysis is done and its report still counts
            print(f"warning: colours not cached in {det_path}: {exc}", file=sys.stderr)
    return build_report(an, size[0], overlay, cell_track=cell_track)


if __name__ == "__main__":
    ok = 0
    for det in sys.argv[1:]:
        det = Path(det)
        ev, lab = det.parent.name, det.stem
        from control_vision.analytics.io import load_or
        from control_vision.analytics.io import load_overlay
        overlay = load_overlay(Path("overlay") / ev / f"{lab}.pkl")  # unreadable: no overlay, not no run
        from control_vision.analytics.hive import parse_cell_track
        cjp = Path("cells") / ev / f"{lab}.json"
        cells = load_or(cjp, lambda f: parse_cell_track(json.load(f)), mode="r") or None
        if cjp.exists() and cells is None:  # damaged ([] or unreadable): not silently scored from learned zones
            print(ev, lab, "FAILED damaged CELL cache", cjp)
            continue
        try:
            rep = analyze(det, Path("clips") / ev / f"{lab}.mp4", overlay, cells)
        except Exception as exc:  # one bad detections file: report it, carry on with the rest
            print(ev, lab, "FAILED", type(exc).__name__, exc)
            continue
        out = Path("reports") / ev / f"{lab}.json"
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            from control_vision.analytics.io import write_atomic
            write_atomic(out, lambda f: json.dump(rep, f, indent=1, default=float))
        except OSError as exc:  # an unwritable report path fails this match only
            print(ev, lab, "FAILED writing report", type(exc).__name__, exc)
            continue
        ok += 1
        print(ev, lab, "zones", rep["target_zones"])
        for n, r in rep["robots"].items():
            print(" ", n, {k: v for k, v in r.items() if k != "held"}, "held max/end", r["held"]["max_held"], r["held"]["end_held"])
    if not sys.argv[1:]:
        sys.exit("usage: analyze.py DETS.npz [...] (no detections files given; nothing analysed)")
    if ok == 0:
        sys.exit("no report written: every detections file failed")
