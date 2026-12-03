"""Find a video's field in the background, with no clicks (docs/FIELD_CALIBRATION.md).

The window starts ``AutoCalibrationWorker`` when a video is added or opened without saved corners, and again after
an analysis. The worker samples a few frames, runs the field model on them and emits the combined ``FieldEstimate``
(or None). The window saves an accepted estimate as the video's calibration; an unsure one is not saved and Field
map asks for four clicks instead, saying why.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal

from control_vision.analytics.field_model import FieldModel

FRAMES = 5   # frames sampled across the video; more than one makes a person standing on a corner matter less


class AutoCalibrationWorker(QObject):
    done = Signal(int, object)   # video id, FieldEstimate or None
    failed = Signal(int, str)

    def __init__(self, video_id: int, path: str | Path, model: FieldModel, frames: int = FRAMES):
        super().__init__()
        self.video_id, self.path, self.model, self.frames = int(video_id), str(path), model, frames

    def run(self) -> None:
        try:
            estimate = self.model.estimate_video(self.path, self.frames)
        except Exception as exc:  # a broken model file, a video that cannot be read: no corners, never a crash
            self.failed.emit(self.video_id, str(exc))
            return
        self.done.emit(self.video_id, estimate)


__all__ = ["AutoCalibrationWorker", "FRAMES"]
