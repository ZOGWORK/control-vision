"""Detector v0.7 candidate: YOLO11m at 960 px on the human-checked biobuzz-v4 event split.

python train_v7.py DATA_YAML OUT_DIR [--epochs 40] [--batch 4] [--model yolo11m.pt] [--resume]

DATA_YAML is the event-separated split (whole competitions per split; the holdout competitions USAZFLQ and
USWASAM1 are not in it). Hue augmentation is off because colour is the class (red vs blue NECTAR). Writes the
Ultralytics run to OUT_DIR/<name> and a training record (config, dataset hash, start/end) next to it.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--name", default="biobuzz-0.7.0-m960")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    from ultralytics import YOLO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = out / a.name
    cfg = dict(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers, project=str(out),
               name=a.name, exist_ok=True, patience=15, optimizer="SGD", lr0=0.01, cos_lr=True, seed=0,
               deterministic=False, hsv_h=0.0, hsv_s=0.2, hsv_v=0.2, mosaic=1.0, close_mosaic=5, fliplr=0.5,
               amp=True, plots=True, val=True)
    record = {"model": a.model, "config": cfg, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "data_yaml_sha256": file_sha256(Path(a.data))}
    manifest = Path(a.data).parent / "split_manifest.csv"
    if manifest.exists():
        record["split_manifest_sha256"] = file_sha256(manifest)
    (out / f"{a.name}.record.json").write_text(json.dumps(record, indent=1))
    if a.resume and (run / "weights" / "last.pt").exists():
        YOLO(str(run / "weights" / "last.pt")).train(resume=True)
    else:
        YOLO(a.model).train(**cfg)
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / f"{a.name}.record.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
