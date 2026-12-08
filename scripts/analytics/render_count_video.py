"""Render a short demo video of COUNT and SCORE: detector boxes with short names (robot, pollen, red nectar, blue
nectar), the upward CELL of each alliance with its ball count, HIVE TIPs as they are counted, and each alliance's
running vision score.

python render_count_video.py VIDEO RESULT.json DETECTOR CELL_MODEL OUT.mp4 [--start S] [--end S] [--width 1280]

RESULT.json is the output of score_video.py for the same video (counts, running score). Detection is re-run on the
rendered frames only, so the boxes drawn are the model's own boxes on those frames.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics.count import upward_cells  # noqa: E402
from control_vision.analytics.detect import DISPLAY_NAMES  # noqa: E402
from control_vision.analytics.hive import cells_in_frame  # noqa: E402

COLOURS = {0: (200, 200, 200), 1: (40, 215, 250), 2: (80, 80, 255), 3: (255, 170, 60)}   # BGR per class
ALLIANCE = {"red": (70, 70, 235), "blue": (235, 150, 40)}


def value_at(series, t, default=0):
    v = default
    for ts, x in series or []:
        if ts <= t:
            v = x
        else:
            break
    return v


def main() -> None:
    import cv2
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("result")
    ap.add_argument("detector")
    ap.add_argument("cell_model")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()
    res = json.loads(Path(a.result).read_text())
    counts = res["counts"]
    det, cm = YOLO(a.detector), YOLO(a.cell_model)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    end = a.end if a.end is not None else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    writer, cells_row, last_cells_t = None, [], -1e9
    font = cv2.FONT_HERSHEY_SIMPLEX
    while True:
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or t > end:
            break
        r = det.predict(frame, imgsz=960, conf=a.conf, verbose=False)[0]
        if t - last_cells_t >= 1.0:   # the CELL model runs once a second, as in the analysis
            cells_row, last_cells_t = cells_in_frame(cm, frame), t
        for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            x0, y0, x1, y1 = b.astype(int)
            col = COLOURS.get(c, (255, 255, 255))
            cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2 if c == 0 else 1)
            cv2.putText(frame, DISPLAY_NAMES[c], (x0, max(12, y0 - 4)), font, 0.45 if c else 0.6, col, 1, cv2.LINE_AA)
        for colour, box in upward_cells(cells_row).items():
            x0, y0, x1, y1 = (int(v) for v in box)
            n = value_at(counts["alliances"][colour]["cell_series"], t, None)
            cv2.rectangle(frame, (x0, y0), (x1, y1), ALLIANCE[colour], 3)
            label = f"{colour} CELL: {'?' if n is None else int(round(n))} balls"
            cv2.putText(frame, label, (x0, min(frame.shape[0] - 6, y1 + 22)), font, 0.7, ALLIANCE[colour], 2, cv2.LINE_AA)
        # score panel
        panel_h = 70
        cv2.rectangle(frame, (0, 0), (frame.shape[1], panel_h), (25, 25, 25), -1)
        x = 20
        for colour in ("red", "blue"):
            al = counts["alliances"][colour]
            tips = sum(1 for tip in al["tips"] if tip["t"] <= t)
            pts = value_at(res["running_score"][colour], t, 0)
            txt = f"{colour.upper()}  {pts} pts   tips {tips}"
            cv2.putText(frame, txt, (x, 45), font, 1.0, ALLIANCE[colour], 2, cv2.LINE_AA)
            x += frame.shape[1] // 2
        cv2.putText(frame, f"{int(t // 60)}:{int(t % 60):02d}  vision count (leave + tips + CELL balls)",
                    (20, panel_h - 6), font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        s = a.width / frame.shape[1]
        out = cv2.resize(frame, (a.width, int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
        writer.write(out)
    if writer is not None:
        writer.release()
    cap.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
