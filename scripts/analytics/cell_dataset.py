"""Build a YOLO dataset of HIVE CELLs (classes: 0 red_cell, 1 blue_cell) from labels/cells/<EV>/<Q>.json.

python cell_dataset.py OUT_DIR [--val EV/Q ...] [--test-from-shot-labels]

- Every labelled frame becomes a training image.
- Labels are also copied to frames at t +/- 1.5 s and +/- 3 s when the image inside every labelled box (padded) barely
  changed. That means the camera held still and no CELL tipped; otherwise the copied boxes would be wrong.
- Boxes marked "unsure" (mostly hidden, edges guessed) are greyed out in the image and not labelled, so the
  detector is neither taught a guessed box nor punished for finding a CELL there.
- Frames with "no_hive" are kept as negatives.
- Val is split by clip (never a frame of a val clip in train).
- --test-from-shot-labels writes a test split from docs/shot_labels (the 20 shot-labelled matches, never used for
  training). Their CELL lists are not always complete, so only recall is meaningful there.
"""
import argparse, json, random, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "analytics-v1"
REPO = Path(__file__).resolve().parents[2]
CLS = {"red": 0, "blue": 1}
SHIFTS = (-3.0, -1.5, 1.5, 3.0)


def grab(cap, t):
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    return f if ok else None


def boxes_still(f0, f1, boxes, thr=14.0):
    H, W = f0.shape[:2]
    for x0, y0, x1, y1 in boxes:
        px, py = int(0.15 * (x1 - x0)), int(0.15 * (y1 - y0))
        a, b = max(0, int(x0) - px), max(0, int(y0) - py)
        c, d = min(W, int(x1) + px), min(H, int(y1) + py)
        if c <= a or d <= b:
            continue
        diff = cv2.absdiff(cv2.cvtColor(f0[b:d, a:c], cv2.COLOR_BGR2GRAY), cv2.cvtColor(f1[b:d, a:c], cv2.COLOR_BGR2GRAY))
        if float(np.median(diff)) > thr * 0.4 or float(diff.mean()) > thr:
            return False
    return True


def write(out, split, name, frame, cells):
    H, W = frame.shape[:2]
    frame = frame.copy()
    for c in cells:
        if c.get("unsure"):  # mostly hidden, edges guessed: grey it out instead of teaching a guessed box
            x0, y0, x1, y1 = [int(v) for v in c["box"]]
            frame[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 114
    cells = [c for c in cells if not c.get("unsure")]
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = []
    for c in cells:
        if c.get("colour") not in CLS:
            continue
        x0, y0, x1, y1 = [float(v) for v in c["box"]]
        x0, x1 = max(0, min(x0, x1)), min(W, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(H, max(y0, y1))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        lines.append(f"{CLS[c['colour']]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--val", nargs="*", default=None)
    ap.add_argument("--test-from-shot-labels", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    files = sorted((ROOT / "labels" / "cells").glob("*/*.json"))
    keys = [f"{f.parent.name}/{f.stem}" for f in files]
    random.seed(3)
    val = set(a.val) if a.val is not None else set(random.sample(keys, max(1, len(keys) // 7)))
    n = {"train": 0, "val": 0, "shifted": 0}
    for f, key in zip(files, keys):
        L = json.load(open(f))
        split = "val" if key in val else "train"
        cap = cv2.VideoCapture(str(ROOT / "clips" / f.parent.name / f"{f.stem}.mp4"))
        for fr in L.get("frames", []):
            f0 = grab(cap, fr["t"])
            if f0 is None:
                continue
            cells = fr.get("cells", [])
            stem = f"{key.replace('/', '_')}_{fr['t']:06.1f}"
            write(out, split, stem, f0, cells)
            n[split] += 1
            if split != "train" or not cells:
                continue
            boxes = [c["box"] for c in cells]
            for dt in SHIFTS:
                f1 = grab(cap, fr["t"] + dt)
                if f1 is not None and boxes_still(f0, f1, boxes):
                    write(out, split, f"{stem}_s{dt:+.1f}", f1, cells)
                    n["shifted"] += 1
    if a.test_from_shot_labels:
        for f in sorted((REPO / "docs" / "shot_labels").glob("*/*.json")):
            L = json.load(open(f))
            cap = cv2.VideoCapture(str(ROOT / "clips" / f.parent.name / f"{f.stem}.mp4"))
            by_t = {}
            for c in L.get("cells", []):
                by_t.setdefault(c.get("t"), []).append(c)
            for t, cells in by_t.items():
                if t is None:
                    continue
                f0 = grab(cap, float(t))
                if f0 is not None:
                    write(out, "test", f"{f.parent.name}_{f.stem}_{float(t):06.1f}", f0, cells)
                    n["test"] = n.get("test", 0) + 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        + ("test: images/test\n" if a.test_from_shot_labels else "")
        + "names:\n  0: red_cell\n  1: blue_cell\n")
    print(n, "val clips:", sorted(val))


if __name__ == "__main__":
    main()
