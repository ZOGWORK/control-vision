"""Detectors on the human-checked holdout competitions (USAZFLQ, USWASAM1): never used for training or model choice.

python holdout_eval.py HOLDOUT_YAML OUT_JSON NAME=WEIGHTS [NAME=WEIGHTS ...] [--imgsz 960] [--device cpu]

HOLDOUT_YAML is a dataset yaml whose `val` is the holdout images (the SDET split's holdout.yaml). Ultralytics
validator at confidence 0.001 (full precision-recall curve), IoU 0.7 NMS; writes overall and per-class P, R, mAP50,
mAP50-95 for each model to OUT_JSON. Runs on the CPU by default so it does not compete with training on the GPU.
"""
import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from ultralytics import YOLO
    res = {"data": a.data, "imgsz": a.imgsz, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "models": {}}
    out = Path(a.out)
    for spec in a.models:
        name, w = spec.split("=", 1)
        t0 = time.time()
        m = YOLO(w).val(data=a.data, split="val", imgsz=a.imgsz, batch=8, conf=0.001, iou=0.7, device=a.device,
                        workers=0, plots=False, verbose=False, project=str(out.parent / "val_runs"), name=name,
                        exist_ok=True)
        mp, mr, map50, map_ = (float(x) for x in m.box.mean_results())
        per = {}
        for i, cid in enumerate(m.box.ap_class_index):
            p, r, a50, a5095 = (float(x) for x in m.box.class_result(i))
            per[m.names[int(cid)]] = {"P": round(p, 4), "R": round(r, 4), "mAP50": round(a50, 4), "mAP50_95": round(a5095, 4)}
        res["models"][name] = {"weights": w, "P": round(mp, 4), "R": round(mr, 4), "mAP50": round(map50, 4),
                               "mAP50_95": round(map_, 4), "per_class": per, "seconds": round(time.time() - t0)}
        print(name, res["models"][name]["mAP50"], res["models"][name]["mAP50_95"], flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
