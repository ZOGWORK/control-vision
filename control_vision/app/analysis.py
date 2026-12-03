"""Video analysis in the app: the model settings and the background worker around `analytics.run.analyze_video`."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Signal

from control_vision.analytics.run import AnalysisOptions, analyze_video

CONFIG_ENV = "CONTROL_VISION_CONFIG_DIR"  # tests and portable installs point this at their own folder
SPEEDS = ((1, "Every frame (most accurate)"), (2, "Every 2nd frame (about 2x faster)"),
          (3, "Every 3rd frame (about 3x faster)"))
VIDEO_FILTER = "Videos (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.wmv);;All files (*)"


def config_dir() -> Path:
    override = os.environ.get(CONFIG_ENV)
    if override:
        return Path(override)
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation)
    return Path(base or Path.home() / ".control_vision")


@dataclass
class AnalysisSettings:
    """The models the analysis runs with. Set once for the app (not per project): weights live outside projects."""
    detector: str = ""      # ball and robot detector (.pt)
    cell_model: str = ""    # HIVE CELL detector (.pt), optional
    imgsz: int = 960
    stride: int = 1

    @staticmethod
    def path() -> Path:
        return config_dir() / "analysis.json"

    @classmethod
    def load(cls) -> "AnalysisSettings":
        try:
            data = json.loads(cls.path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {k: data[k] for k in asdict(cls()) if k in data}
        try:
            out = cls(**known)
            out.imgsz, out.stride = int(out.imgsz), max(1, int(out.stride))
            return out
        except (TypeError, ValueError):
            return cls()

    def save(self) -> None:
        path = self.path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def problem(self) -> str | None:
        """Why an analysis cannot start with these settings, or None."""
        if not self.detector:
            return "Choose the ball and robot model before analysing."
        if not Path(self.detector).is_file():
            return f"The ball and robot model is missing: {self.detector}"
        if self.cell_model and not Path(self.cell_model).is_file():
            return f"The CELL model is missing: {self.cell_model}"
        return None

    def options(self, start_s: float = 0.0, end_s: float | None = None) -> AnalysisOptions:
        return AnalysisOptions(detector=self.detector or None, cell_model=self.cell_model or None,
                               imgsz=self.imgsz, stride=self.stride, start_s=start_s, end_s=end_s)


class AnalysisWorker(QObject):
    """Runs one analysis off the UI thread. `models` (detector, cell_model, ocr) are for tests: stubs instead of the
    YOLO weights named in the options."""
    progress = Signal(str, float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, video: Path, options: AnalysisOptions, models: dict | None = None):
        super().__init__()
        self.video = Path(video)
        self.options = options
        self.models = models or {}
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            result = analyze_video(self.video, self.options, progress=lambda *a: self.progress.emit(*a),
                                   cancelled=lambda: self.cancelled, **self.models)
        except InterruptedError:
            self.failed.emit("Analysis was cancelled.")
            return
        except Exception as exc:  # shown to the user; the run log has the details
            self.failed.emit(f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc))
            return
        self.done.emit(result)
