"""Robot identity: labelling pages, and identity metrics against the labels.

Inputs come from identity_dump.py (DUMPDIR/dets.npz, DUMPDIR/crops.pkl; DUMPDIR's name is the clip, e.g.
USALATQ_Q12). Labels are tracker-free: every 2 s, every robot box (score >= 0.35) of that frame is shown on a page and
named by a person as one of the match's robots (A, B, ...: tests/fixtures/robot_identity/<CLIP>.txt), "?" when
unsure or two robots share the box, "x" when it is not a robot. ``fixture`` freezes a text file plus the page keys
into <CLIP>.json: [frame, detection, label] rows, so any tracker can be scored on the same detections.

    python scripts/analytics/identity_eval.py pages DUMPDIR...      # label_pageN.png + label_keys.json
    python scripts/analytics/identity_eval.py sheets DUMPDIR...     # per-slot crop strips of the v6 tracker
    python scripts/analytics/identity_eval.py fixture DUMPDIR...    # <CLIP>.txt + keys -> <CLIP>.json
    python scripts/analytics/identity_eval.py score DUMPDIR... [--tracker v6|repaired] [--json OUT]

Metrics per clip (labelled robot boxes only):
- id_accuracy: name the match's robots one-to-one with the tracker's identities in the best way; the share of
  labelled boxes given exactly their robot's name (boxes given no name count as wrong). 1.0 = every robot kept one
  name all match.
- purity: per identity, share of its labelled boxes that are its most frequent robot (box-weighted).
- switches: per identity, how often the robot under the name changes in time order, summed.
- alliance_errors: labelled boxes named for the other alliance.
- coverage: labelled boxes given any name.  not_robot_named: "x" boxes given a robot name.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FIXTURES = ROOT / "tests" / "fixtures" / "robot_identity"


def load(dump: Path):
    from control_vision.analytics.detect import load_detections
    dets, fps, size = load_detections(dump / "dets.npz")
    with open(dump / "crops.pkl", "rb") as f:
        meta = pickle.load(f)
    return dets, fps, size, meta


def crop_features(meta: dict) -> dict:
    """Appearance signatures of the dumped 64x64 crops, keyed (frame, det), as the app computes them online."""
    import cv2
    from control_vision.analytics.identity import appearance
    cache = meta.get("_feats")
    if cache is None:
        cache = meta["_feats"] = {key: appearance(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
                                  for key, jpg in meta["crops"].items()}
    return cache


_LOGS: dict = {}


def run_tracker(dets, fps: float, meta: dict) -> dict[tuple[int, int], str]:
    """{(frame index, detection index): robot name} after the identity repair: the engine's online robot tracker,
    then identity.repair on its log, exactly as MatchAnalyzer.finish runs it (balls are not needed here). The
    online log is cached per clip, so parameter sweeps re-run only the repair."""
    from control_vision.analytics.engine import RobotTracker
    from control_vision.analytics.identity import repair
    key = meta["clip"]
    if key not in _LOGS:
        tr = RobotTracker()
        for d in dets:
            tr.update(d, None)
        _LOGS[key] = tr.log
    ident = repair(_LOGS[key], crop_features(meta))
    return {k: v for k, v in ident._by_det.items() if v}


def baseline(dets) -> dict[tuple[int, int], str]:
    """The v6 online tracker's slot per detection."""
    from control_vision.analytics.engine import RobotTracker
    tr = RobotTracker()
    out = {}
    for d in dets:
        for k, name in tr.update(d, None).items():
            out[(d.index, int(k))] = name
    return out


def sheets(dump: Path, every_s: float = 1.0) -> None:
    import cv2
    dets, fps, size, meta = load(dump)
    crops = meta["crops"]
    t_of = {d.index: d.t for d in dets}
    col_of = {(d.index, k): int(d.colour[k]) if d.colour is not None else 0 for d in dets for k in range(len(d.scores))}
    by_slot = defaultdict(list)
    for (fi, k), name in sorted(baseline(dets).items()):
        if (fi, k) in crops:
            by_slot[name].append((t_of[fi], fi, k))
    for name, items in by_slot.items():
        picked, last = [], -1e9
        for t, fi, k in items:
            if t - last >= every_s:
                picked.append((t, fi, k))
                last = t
        cols, cell = 20, 72
        rows = (len(picked) + cols - 1) // cols
        sheet = np.full((rows * (cell + 14), cols * cell, 3), 255, np.uint8)
        for n, (t, fi, k) in enumerate(picked):
            img = cv2.imdecode(np.frombuffer(crops[(fi, k)], np.uint8), cv2.IMREAD_COLOR)
            r, c = divmod(n, cols)
            y, x = r * (cell + 14), c * cell
            sheet[y:y + 64, x + 4:x + 68] = img
            mark = {1: "r", 2: "b"}.get(col_of[(fi, k)], "-")
            cv2.putText(sheet, f"{t:.0f}{mark}", (x + 4, y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        cv2.imwrite(str(dump / f"sheet_{name}.png"), sheet)
        print(dump / f"sheet_{name}.png", len(picked), "crops", f"{items[0][0]:.0f}-{items[-1][0]:.0f}s")


def label_pages(dump: Path, every_s: float = 2.0, rows: int = 12, cols: int = 2, per_row: int = 5) -> None:
    """Tracker-free labelling pages: every `every_s`, every robot detection (score >= 0.35) of that frame side by
    side, numbered left to right, cropped from the video at up to 120 px. Writes DUMPDIR/label_pageN.png and
    DUMPDIR/label_keys.json ([{"t", "dets": [[frame, det], ...]}, ...], one per row in page order)."""
    import cv2
    from control_vision.analytics.detect import iter_frames
    dets, fps, size, meta = load(dump)
    picked, last = {}, -1e9
    for d in dets:
        ks = [int(k) for k in d.of(0) if d.scores[k] >= 0.35]
        if ks and d.t - last >= every_s:
            ks.sort(key=lambda k: d.boxes[k][0])
            picked[d.index] = (d.t, ks[:per_row], d)
            last = d.t
    images = {}
    for i, t, frame in iter_frames(meta["clip"], meta["stride"]):
        if i in picked:
            _, ks, d = picked[i]
            for k in ks:
                x0, y0, x1, y1 = (int(v) for v in d.boxes[k])
                c = frame[max(0, y0):y1, max(0, x0):x1]
                s = 120 / max(c.shape[:2])
                images[(i, k)] = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
    cell, head, rh = 124, 50, 140
    page_rows = rows * cols
    order = sorted(picked)
    keys = []
    for p in range(0, len(order), page_rows):
        page = order[p:p + page_rows]
        img = np.full((rows * rh, cols * (head + per_row * cell) + 10, 3), 255, np.uint8)
        for n, fi in enumerate(page):
            t, ks, d = picked[fi]
            c, r = divmod(n, rows)
            x0, y = c * (head + per_row * cell) + 10, r * rh
            cv2.putText(img, f"{t:.0f}s", (x0, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            row = []
            for j, k in enumerate(ks):
                crop = images[(fi, k)]
                x = x0 + head + j * cell
                img[y + 2:y + 2 + crop.shape[0], x:x + crop.shape[1]] = crop
                mark = {1: "r", 2: "b"}.get(int(d.colour[k]) if d.colour is not None else 0, "")
                cv2.putText(img, f"{j + 1}{mark}", (x + 2, y + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1)
                row.append([fi, k])
            keys.append({"t": round(t, 2), "dets": row})
            cv2.line(img, (x0, y + rh - 1), (x0 + head + per_row * cell, y + rh - 1), (190, 190, 190), 1)
        cv2.imwrite(str(dump / f"label_page{p // page_rows + 1}.png"), img)
    (dump / "label_keys.json").write_text(json.dumps(keys))
    print(dump.name, len(order), "rows", (len(order) + page_rows - 1) // page_rows, "pages")


def read_label_text(path: Path, keys: list[dict]) -> dict:
    """A label text file + the pages' keys -> {"cast": {robot: alliance}, "dets": [[frame, det, label], ...]}
    ("?" dropped; "x" kept: not a robot)."""
    cast, rows = {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("cast"):
            cast = dict(item.split("=") for item in line.split()[1:])
            continue
        t, *tokens = line.split()
        rows[round(float(t))] = tokens
    out = []
    for row in keys:
        tokens = rows.get(round(row["t"]))
        if tokens is None:
            continue
        if len(tokens) != len(row["dets"]):
            raise ValueError(f"{path.name} t={row['t']}: {len(tokens)} labels for {len(row['dets'])} boxes")
        for (fi, k), label in zip(row["dets"], tokens):
            if label == "?":
                continue
            if label != "x" and label not in cast:
                raise ValueError(f"{path.name} t={row['t']}: unknown robot {label}")
            out.append([fi, k, label])
    return {"cast": cast, "dets": out}


def score(dets, labels: dict, given: dict) -> dict:
    """Identity metrics of `given` ({(frame, det): name}) against one clip's labels."""
    t_of = {d.index: d.t for d in dets}
    cast = labels["cast"]
    truth = {(fi, k): r for fi, k, r in labels["dets"] if r != "x"}
    not_robot = [(fi, k) for fi, k, r in labels["dets"] if r == "x"]
    per_id = defaultdict(list)
    for key, robot in truth.items():
        ident = given.get(key)
        if ident is not None:
            per_id[ident].append((t_of[key[0]], robot))
    pure = total = switches = wrong_alliance = 0
    detail = {}
    for ident, items in sorted(per_id.items()):
        items.sort()
        counts = Counter(r for _, r in items)
        pure += counts.most_common(1)[0][1]
        total += len(items)
        sw = sum(1 for a, b in zip(items, items[1:]) if a[1] != b[1])
        switches += sw
        ia = "red" if ident.startswith("R") else "blue"
        wrong_alliance += sum(1 for _, r in items if cast[r] != ia)
        detail[ident] = {"n": len(items), "robots": dict(sorted(counts.items())), "switches": sw}
    names, robots = sorted(per_id), sorted(cast)
    best = 0
    for perm in permutations(names + [None] * len(robots), len(robots)):
        hit = sum(Counter(r for _, r in per_id[n])[robot] for robot, n in zip(robots, perm) if n is not None)
        best = max(best, hit)
    return {"labelled": len(truth), "covered": total, "coverage": round(total / max(1, len(truth)), 3),
            "purity": round(pure / max(1, total), 3), "id_accuracy": round(best / max(1, len(truth)), 3),
            "switches": switches, "alliance_errors": wrong_alliance,
            "not_robot_named": sum(1 for key in not_robot if given.get(key)), "not_robot": len(not_robot),
            "identities": detail}


def fixture_labels(dump: Path) -> dict:
    """Labels for a dump: tests/fixtures/robot_identity/<CLIP>.json if frozen, else <CLIP>.txt + the dump's keys."""
    js = FIXTURES / f"{dump.name}.json"
    if js.exists():
        return json.loads(js.read_text(encoding="utf-8"))
    keys = json.loads((dump / "label_keys.json").read_text())
    return read_label_text(FIXTURES / f"{dump.name}.txt", keys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("sheets", "pages", "fixture", "score"))
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--tracker", default="repaired", choices=("v6", "repaired"))
    ap.add_argument("--json", help="write the per-clip metrics here")
    a = ap.parse_args()
    if a.cmd in ("sheets", "pages"):
        for dump in a.dumps:
            (sheets if a.cmd == "sheets" else label_pages)(Path(dump))
        return
    if a.cmd == "fixture":
        for dump in a.dumps:
            dump = Path(dump)
            keys = json.loads((dump / "label_keys.json").read_text())
            lab = read_label_text(FIXTURES / f"{dump.name}.txt", keys)
            (FIXTURES / f"{dump.name}.json").write_text(json.dumps(lab, separators=(",", ":")))
            print(dump.name, len(lab["dets"]), "labelled boxes")
        return
    rows = {}
    for dump in a.dumps:
        dump = Path(dump)
        dets, fps, _, meta = load(dump)
        labels = fixture_labels(dump)
        given = baseline(dets) if a.tracker == "v6" else run_tracker(dets, fps, meta)
        r = rows[dump.name] = score(dets, labels, given)
        print(f"{dump.name:18s} id_acc {r['id_accuracy']:.3f} purity {r['purity']:.3f} switches {r['switches']:3d} "
              f"alliance_err {r['alliance_errors']:3d} coverage {r['coverage']:.3f} "
              f"not_robot_named {r['not_robot_named']}/{r['not_robot']}  "
              + "  ".join(f"{k}:{v['robots']}" for k, v in r["identities"].items()), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
