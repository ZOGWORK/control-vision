"""Detector v0.7 candidate: YOLO11m at 960 px on the human-checked biobuzz-v4 event split.

python train_v7.py DATA_YAML OUT_DIR [--epochs 40] [--batch 4] [--model yolo11m.pt] [--name N] [--hours H] [--resume]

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


def run_dir(out: Path, name: str) -> Path:
    """Where the run is: OUT/name, or where Ultralytics put an older run started with a relative OUT."""
    if (out / name).exists():
        return out / name
    from ultralytics.utils import SETTINGS
    for cand in Path(SETTINGS["runs_dir"]).glob(f"**/{name}"):
        if (cand / "weights").exists():
            return cand
    return out / name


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
    ap.add_argument("--hours", type=float, default=None, help="stop after this many hours (Ultralytics `time`)")
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--device", default=None, help="cpu, 0 (CUDA) or mps (Apple); default: Ultralytics picks")
    a = ap.parse_args()

    from ultralytics import YOLO
    out = Path(a.out).resolve()   # absolute: Ultralytics puts a relative project under its own runs folder
    out.mkdir(parents=True, exist_ok=True)
    run = out / a.name
    cfg = dict(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers, project=str(out),
               name=a.name, exist_ok=True, patience=15, optimizer="SGD", lr0=a.lr0, cos_lr=True, seed=0,
               deterministic=False, hsv_h=0.0, hsv_s=0.2, hsv_v=0.2, mosaic=1.0, close_mosaic=5, fliplr=0.5,
               amp=True, plots=True, val=True)
    if a.hours:
        cfg["time"] = a.hours
    if a.device:
        cfg["device"] = a.device
    record = {"model": a.model, "config": cfg, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "data_yaml_sha256": file_sha256(Path(a.data))}
    manifest = Path(a.data).parent / "split_manifest.csv"
    if manifest.exists():
        record["split_manifest_sha256"] = file_sha256(manifest)
    last = run_dir(out, a.name) / "weights" / "last.pt"
    rec_path = out / f"{a.name}.record.json"
    if a.resume and last.exists() and rec_path.exists():   # keep the settings the run started with
        record = json.loads(rec_path.read_text())
        record.setdefault("resumed", []).append(time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    rec_path.write_text(json.dumps(record, indent=1))
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.model).train(**cfg)
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec_path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
