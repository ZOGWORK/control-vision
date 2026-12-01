"""v0.5.0 candidate: YOLO11s at imgsz 960 on biobuzz-v4.

Why: balls (2.8"/3.6") are only a few pixels at 640 on 1080p streams; 960 gives 2.25x the pixels per ball.
Starts from the YOLO11s run that was paused at epoch 2 (COCO -> biobuzz, last.pt), not from scratch.
Holdouts are not used. Resumable: rerun with --resume.
"""
import os, sys
from pathlib import Path

V4 = Path(__file__).resolve().parents[1]
RUN = V4 / "runs-v0.5.0" / "biobuzz-0.5.0-s960"


def stay_awake() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main() -> None:
    os.environ["YOLO_OFFLINE"] = "True"
    stay_awake()
    from ultralytics import YOLO
    if "--resume" in sys.argv:
        YOLO(str(RUN / "weights" / "last.pt")).train(resume=True)
        return
    YOLO(str(V4 / "runs-v0.4.0" / "biobuzz-0.4.0-s" / "weights" / "last.pt")).train(
        data=str(V4 / "dataset" / "biobuzz-v4" / "data.yaml"), epochs=10, batch=8, imgsz=960, device=0,
        workers=6, seed=0, project=str(RUN.parent), name=RUN.name, exist_ok=False, cache=False,
        lr0=0.005, warmup_epochs=1, patience=5, close_mosaic=2,
        hsv_h=0.0, hsv_s=0.2, hsv_v=0.2, plots=False, amp=True)


if __name__ == "__main__":
    main()
