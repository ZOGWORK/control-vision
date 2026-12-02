"""A tiny synthetic video and stub models for the video-analysis tests: no YOLO weights, no GPU, a second to run."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FPS = 30.0
SIZE = (320, 180)
FRAMES = 60
LAUNCH = 10   # frame the ball leaves the robot
LAND = 34     # frame the ball is last seen


def write_video(path: Path, frames: int = FRAMES, size=SIZE, fps: float = FPS) -> Path:
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise OSError("no mp4v encoder")
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 40, np.uint8)
        frame[120:160, 40:80] = (40, 40, 200)  # a red robot (BGR), bumper colour fills the box
        cv2.putText(frame, str(i), (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def ball_at(i: int):
    """The ball's centre on frame i: a flight from the robot (x 60, y 120) up and right, landing near (220, 70)."""
    if not LAUNCH <= i <= LAND:
        return None
    k = (i - LAUNCH) / (LAND - LAUNCH)
    x = 60 + 160 * k
    y = 120 - 220 * k + 170 * k * k
    return x, y


class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = _Tensor(np.reshape(xyxy, (-1, 4))), _Tensor(cls), _Tensor(conf)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class StubDetector:
    """Ultralytics-shaped: predict(list of frames) -> results with boxes. Reads the frame number drawn in the frame
    is not needed: it counts calls instead, frames arrive in order."""

    name = "stub-detector.pt"

    def __init__(self):
        self.seen = 0
        self.start_index = 0

    def predict(self, frames, **kwargs):
        out = []
        for _ in frames:
            i = self.start_index + self.seen
            self.seen += 1
            xyxy, cls, conf = [[40, 120, 80, 160]], [0], [0.9]
            b = ball_at(i)
            if b is not None:
                x, y = b
                xyxy.append([x - 5, y - 5, x + 5, y + 5]); cls.append(1); conf.append(0.8)
            out.append(_Result(_Boxes(xyxy, cls, conf)))
        return out


class StubCells:
    """A red and a blue CELL; the flight above ends in the blue one... unless `hit` is False."""

    name = "stub-cells.pt"

    def __init__(self, hit: bool = True):
        self.hit = hit

    def predict(self, frame, **kwargs):
        boxes = [[200, 50, 240, 90] if self.hit else [280, 140, 310, 170], [120, 20, 150, 50]]
        return [_Result(_Boxes(boxes, [1, 0], [0.9, 0.9]))]
