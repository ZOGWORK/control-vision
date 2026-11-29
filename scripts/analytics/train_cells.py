"""Train the HIVE CELL detector (red_cell, blue_cell) on the dataset from cell_dataset.py.

python train_cells.py DATA_YAML RUN_DIR [--epochs 80] [--imgsz 960] [--model yolo11n.pt]

CELLs are large, distinctive objects, so YOLO11n is enough. Colour is the class, so hue augmentation is off.
Left-right flips are fine: a mirrored red CELL is still red.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("run")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[2] / "models" / "yolo11n.pt"))
    a = ap.parse_args()
    run = Path(a.run).resolve()  # ultralytics puts a relative project under ./runs/
    YOLO(a.model).train(data=a.data, project=str(run.parent), name=run.name, exist_ok=True, epochs=a.epochs,
                        imgsz=a.imgsz, batch=8, device=0, workers=2, patience=25, hsv_h=0.0, hsv_s=0.3,
                        fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=False, verbose=False)
