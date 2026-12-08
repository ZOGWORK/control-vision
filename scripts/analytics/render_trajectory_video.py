"""Render an analysed match with its trajectories: thin rings on balls, robot tags with corner brackets, each shot's
arc from its release point (made green, missed orange-red), and a per-robot panel (shots, made, missed, unknown,
accuracy, cycle time) under the picture.

python render_trajectory_video.py VIDEO RESULT.json DETECTOR OUT.mp4 [--start S] [--end S] [--width 1280]
                                  [--still T OUT.jpg] [--teams R1=10653,B1=10084] [--whole]

RESULT.json is the app's analysis of the same video (`analytics.run.analyze_video`, or score_video.py): the shots and
their paths come from it. The detector is re-run on the rendered frames only, for the rings and robot tags, so they
are the model's own boxes on those frames. The panel counts shots launched so far (`--whole`: the whole video).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from control_vision.analytics import annotate as A  # noqa: E402
from control_vision.analytics.detect import ROBOT, detect_batch  # noqa: E402

ROBOT_CONF, BALL_CONF = 0.35, 0.25


def draw_frame(frame, t, d, shots, teams, scale, whole_stats=None):
    import cv2
    img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else frame.copy()
    for k in range(len(d.scores)):
        c = int(d.classes[k])
        if c == ROBOT:
            if d.scores[k] < ROBOT_CONF:
                continue
            ally = {1: "red", 2: "blue"}.get(int(d.colour[k]) if d.colour is not None else 0)
            text = teams.get(ally) or (ally.title() if ally else "Robot")
            A.draw_robot_tag(img, d.boxes[k], text, A.alliance_colour(ally), scale)
        elif d.scores[k] >= BALL_CONF:
            x1, y1, x2, y2 = d.boxes[k]
            ring = {2: A.RED, 3: A.BLUE}.get(c, A.WHITE)
            A.draw_ball_ring(img, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1), ring, scale)
    A.draw_shot_arcs(img, shots, t, scale)
    stats = whole_stats if whole_stats is not None else A.robot_stats(shots, t)
    clock = f"{int(t // 60)}:{int(t % 60):02d}"
    return A.draw_robot_panel(img, stats, teams, title=f"{clock}  {'whole video' if whole_stats else 'so far'}")


def main() -> None:
    import cv2
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("result")
    ap.add_argument("detector")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--still", nargs=2, metavar=("T", "OUT_JPG"))
    ap.add_argument("--teams", default="", help="tag text per alliance or slot, e.g. red=10653 or R1=10653")
    ap.add_argument("--whole", action="store_true", help="panel shows the whole video, not shots so far")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    res = json.loads(Path(a.result).read_text())
    shots = res["shots"]
    teams = dict(kv.split("=", 1) for kv in a.teams.split(",") if "=" in kv)
    whole = A.robot_stats(shots) if a.whole else None
    model = YOLO(a.detector)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    end = a.end if a.end is not None else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    still_t = float(a.still[0]) if a.still else None
    writer = None
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    i = 0
    while True:
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or t > end:
            break
        scale = a.width / frame.shape[1]
        kw = {"device": a.device} if a.device else {}
        d = detect_batch(model, [(i, t, frame)], imgsz=960, conf=0.15, **kw)[0]
        out = draw_frame(frame, t, d, shots, teams, scale, whole)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
        writer.write(out)
        if still_t is not None and abs(t - still_t) < 0.5 / fps:
            cv2.imwrite(a.still[1], out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        i += 1
    if writer is not None:
        writer.release()
    cap.release()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
