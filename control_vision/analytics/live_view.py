"""The live tracking picture shown on Analyse video while a run goes: the frame the detector just saw, with each robot
boxed in its alliance colour and named by the tracker, and each ball the tracker is following drawn with its trail.

Drawn on the analysis thread at a few frames a second (`LivePreview` throttles), on a copy shrunk to `width` pixels,
so it costs the analysis almost nothing.
"""
from __future__ import annotations

import time

import numpy as np

from .detect import BLUE_NECTAR, POLLEN, RED_NECTAR, ROBOT, FrameDetections

# BGR
RED = (70, 70, 235)
BLUE = (235, 150, 40)
GREY = (170, 170, 170)
BALL_COLOURS = {POLLEN: (40, 215, 250), RED_NECTAR: (80, 80, 255), BLUE_NECTAR: (255, 170, 60)}
TRAIL_S = 1.0          # seconds of trail behind each ball
ROBOT_CONF = 0.35      # the robot tracker's own threshold (engine.RobotTracker)


def robot_label(slot: str | None) -> tuple[str, tuple[int, int, int]]:
    """"R1" -> ("Red 1", red); None (no slot took the box) -> ("Robot", grey)."""
    if not slot:
        return "Robot", GREY
    if slot[0] == "R":
        return f"Red {slot[1:]}", RED
    if slot[0] == "B":
        return f"Blue {slot[1:]}", BLUE
    return slot, GREY


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def draw_live(frame: np.ndarray, d: FrameDetections, taken: dict, ball_tracks=(), shots: int = 0,
              width: int = 960, flights=()) -> np.ndarray:
    """A shrunk copy of `frame` with robots (corner brackets and a short tag), balls (thin rings sized to the ball,
    no labels) with a short trail, each recent shot's arc from its release point (`flights`: shot dicts, as
    `annotate.draw_shot_arcs` takes them) and the time and shot count."""
    import cv2

    from . import annotate

    h, w = frame.shape[:2]
    s = min(1.0, width / max(1, w))
    img = cv2.resize(frame, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)         if s < 1.0 else frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for k in d.of(ROBOT):
        if d.scores[k] < ROBOT_CONF:
            continue
        slot = taken.get(int(k))
        _, colour = robot_label(slot)
        annotate.draw_robot_tag(img, d.boxes[k], slot or "robot", colour, s)

    for tr in ball_tracks:
        pts = [p for p in tr.pts if d.t - p[0] <= TRAIL_S]
        if not pts:
            continue
        colour = BALL_COLOURS.get(tr.cls, BALL_COLOURS[POLLEN])
        xy = np.array([[p[1] * s, p[2] * s] for p in pts], dtype=np.int32)
        if len(xy) > 1:
            cv2.polylines(img, [xy.reshape(-1, 1, 2)], False, colour, 1, cv2.LINE_AA)
        if d.t - pts[-1][0] < 0.1:   # seen on this frame (or just before): a thin ring sized to the ball
            ring = annotate.WHITE if tr.cls == POLLEN else colour
            annotate.draw_ball_ring(img, pts[-1][1], pts[-1][2], pts[-1][3], ring, s)

    annotate.draw_shot_arcs(img, list(flights), d.t, s)

    hud = f"{_clock(d.t)}   {shots} shot{'s' if shots != 1 else ''} so far"
    (tw, th), _ = cv2.getTextSize(hud, font, 0.6, 1)
    cv2.rectangle(img, (8, 8), (8 + tw + 16, 8 + th + 14), (20, 20, 20), -1)
    cv2.putText(img, hud, (16, 8 + th + 6), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def flight_dict(shot) -> dict:
    """An engine Shot as the shot dict `annotate.draw_shot_arcs` draws (outcome made / missed / unknown)."""
    return {"t": float(shot.t_start), "t_end": float(shot.t_end), "alliance": shot.alliance,
            "outcome": {"hive": "made", "miss": "missed"}.get(shot.outcome, "unknown"),
            "launch": [float(v) for v in shot.launch[:2]], "end": [float(v) for v in shot.end[:2]],
            "path": [[float(p[0]), float(p[1]), float(p[2])] for p in shot.path]}


class LivePreview:
    """`analyze_video(preview=...)` callback that draws at most `fps` pictures a second and hands each to `emit`."""

    def __init__(self, emit, fps: float = 12.0, width: int = 960, clock=time.monotonic):
        self.emit = emit
        self.interval = 1.0 / fps
        self.width = width
        self.clock = clock
        self._last = -1e9

    def __call__(self, frame, d, taken, analyzer) -> None:
        now = self.clock()
        if now - self._last < self.interval:
            return
        self._last = now
        balls = analyzer.balls.tracks if analyzer is not None else ()
        shots = analyzer.shots if analyzer is not None else []
        recent = [flight_dict(x) for x in shots[-12:] if d.t - x.t_end <= 4.0]   # arcs of the last few seconds
        self.emit(draw_live(frame, d, taken, balls, len(shots), self.width, recent))
