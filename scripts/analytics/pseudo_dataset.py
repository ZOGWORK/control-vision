"""Training images from the new competitions, labelled by a teacher detector (machine labels, not hand-checked).

python pseudo_dataset.py FRAMES_ROOT CELLS_ROOT TEACHER.pt OUT_DIR [--exclude USAZFLQ,USWASAM1] [--cell-model C.pt]
                         [--conf 0.4] [--robot-conf 0.5] [--imgsz 960]

FRAMES_ROOT/EV/Q/*.jpg are the frames mac_worker kept (CV_KEEP_FRAMES); CELLS_ROOT/cells/EV/Q.json is the match's
CELL track. A match is skipped when:
- its competition is excluded (holdouts are never used for training);
- its HIVE is cropped: in more than half of the CELL samples an upward CELL touches the top of the frame
  (the case where the hive or field is cut off, which made the Salk meet hard);
- the CELL detector saw no CELL in most samples (not a field view).
Boxes the teacher finds at or above `--conf` (balls) / `--robot-conf` (robots) become YOLO labels; an image with no
box is kept as a background image. Writes OUT_DIR/images, OUT_DIR/labels and OUT_DIR/pseudo_manifest.csv
(image, event, match, boxes, teacher, teacher_sha256). Whole competitions go in; none are split across sets.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics.count import upward_cells  # noqa: E402
from control_vision.analytics.hive import parse_cell_track  # noqa: E402


def hive_ok(cells_json: Path, top_px: float = 3.0) -> tuple[bool, str]:
    if not cells_json.exists():
        return False, "no CELL track"
    track = parse_cell_track(json.loads(cells_json.read_text()))
    seen = [upward_cells(row) for _, row in track]
    with_cells = [u for u in seen if u]
    if len(with_cells) < 0.5 * max(1, len(seen)):
        return False, f"CELLs seen in {len(with_cells)} of {len(seen)} samples"
    cropped = sum(1 for u in with_cells if any(b[1] <= top_px for b in u.values()))
    if cropped > 0.5 * len(with_cells):
        return False, f"HIVE cropped at the top in {cropped} of {len(with_cells)} samples"
    return True, ""


def hive_ok_frames(cell_model, frames, top_px: float = 3.0) -> tuple[bool, str]:
    """hive_ok from the match's kept frames instead of its CELL track."""
    import cv2
    from control_vision.analytics.hive import cells_in_frame
    seen = []
    for f in frames:
        img = cv2.imread(str(f))
        if img is not None:
            seen.append(upward_cells(cells_in_frame(cell_model, img)))
    with_cells = [u for u in seen if u]
    if len(with_cells) < 0.5 * max(1, len(seen)):
        return False, f"CELLs seen in {len(with_cells)} of {len(seen)} frames"
    cropped = sum(1 for u in with_cells if any(b[1] <= top_px for b in u.values()))
    if cropped > 0.5 * len(with_cells):
        return False, f"HIVE cropped at the top in {cropped} of {len(with_cells)} frames"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("cells_root")
    ap.add_argument("teacher")
    ap.add_argument("out")
    ap.add_argument("--exclude", default="USAZFLQ,USWASAM1")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--robot-conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--tta", action="store_true", help="test-time augmentation (flips and scales) for steadier labels")
    ap.add_argument("--device", default=None, help="cpu, 0 (CUDA) or mps (Apple); default: Ultralytics picks")
    ap.add_argument("--cell-model", default="", help="CELL detector, for matches kept as frames only (no CELL track)")
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO
    exclude = {e for e in a.exclude.split(",") if e}
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    teacher = YOLO(a.teacher)
    cell_model = YOLO(a.cell_model) if a.cell_model else None
    sha = hashlib.sha256(Path(a.teacher).read_bytes()).hexdigest()
    rows, skipped = [], []
    for mdir in sorted(p for p in Path(a.frames).glob("*/*") if p.is_dir()):
        ev, q = mdir.parent.name, mdir.name
        if ev in exclude:
            skipped.append((ev, q, "excluded competition"))
            continue
        cj = Path(a.cells_root) / "cells" / ev / f"{q}.json"
        if not cj.exists() and cell_model is not None:   # frames-only matches: look for the CELLs on the frames
            ok, why = hive_ok_frames(cell_model, sorted(mdir.glob("*.jpg")))
        else:
            ok, why = hive_ok(cj)
        if not ok:
            skipped.append((ev, q, why))
            continue
        for img in sorted(mdir.glob("*.jpg")):
            frame = cv2.imread(str(img))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            r = teacher.predict(frame, imgsz=a.imgsz, conf=min(a.conf, a.robot_conf), verbose=False, augment=a.tta,
                                  device=a.device)[0]
            lines = []
            for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if s < (a.robot_conf if int(c) == 0 else a.conf):
                    continue
                lines.append(f"{int(c)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
            name = f"{ev}-{q}-{img.stem}"
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            rows.append({"image": f"images/{name}.jpg", "event": ev, "match": q, "boxes": len(lines),
                         "teacher": Path(a.teacher).name, "teacher_sha256": sha})
    with open(out / "pseudo_manifest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "event", "match", "boxes", "teacher", "teacher_sha256"])
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "skipped_matches.csv", "w", newline="") as f:
        csv.writer(f).writerows([("event", "match", "reason"), *skipped])
    events = sorted({r["event"] for r in rows})
    print(f"{len(rows)} images from {len({(r['event'], r['match']) for r in rows})} matches in {events}; "
          f"{len(skipped)} matches skipped")


if __name__ == "__main__":
    main()
