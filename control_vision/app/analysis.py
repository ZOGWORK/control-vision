"""Video analysis in the app: the model settings and the background worker around `analytics.run.analyze_video`."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Signal
from PySide6.QtGui import QImage

from control_vision.analytics.run import AnalysisOptions, analyze_video

CONFIG_ENV = "CONTROL_VISION_CONFIG_DIR"  # tests and portable installs point this at their own folder
# Analysis speed: (key, what the person sees, frames a second looked at; None: every frame). A 60 fps stream at 30 a
# second is every 2nd frame, about twice as fast with the same shots found (docs/ANALYSIS_SPEED.md); 30 fps video is
# looked at whole either way.
BALANCED, ACCURATE, FASTEST = "balanced", "accurate", "fastest"
SPEEDS = ((BALANCED, "Balanced (recommended): 30 frames a second", 30.0),
          (ACCURATE, "Every frame: slower on 60 fps video", None),
          (FASTEST, "Fastest: 15 frames a second, may miss quick shots", 15.0))
SPEED_FPS = {key: fps for key, _, fps in SPEEDS}
VIDEO_FILTER = "Videos (*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.wmv);;All files (*)"


def unreadable_video_text(path: str | Path, exc: BaseException) -> str:
    """Why a chosen file cannot be analysed, in plain words (never a traceback)."""
    from control_vision.pipeline.ingest import VideoError
    name = Path(path).name
    if isinstance(exc, VideoError):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return f"{name} was not found. It may have been moved or deleted."
    if isinstance(exc, PermissionError):
        return f"{name} can't be read: Windows denied access to it. Copy it to Documents and try again."
    return (f"{name} can't be opened as a video. It may be damaged, not finished copying or downloading, or not a "
            "video file.")


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def analysis_error_text(exc: BaseException, video: str | Path, fps: float | None = None) -> str:
    """Why an analysis stopped, in plain words for the Analyse video page (the run log keeps the details)."""
    import re
    name = Path(video).name
    text = str(exc)
    stopped = re.search(r"decoding stopped at frame (\d+) of (\d+)", text)
    if stopped:
        if fps is None:
            try:
                from control_vision.analytics.run import probe
                fps = probe(video)["fps"]
            except Exception:
                fps = None
        if fps:
            at, total = int(stopped.group(1)) / fps, int(stopped.group(2)) / fps
            return (f"{name} is damaged after {_clock(at)} (of {_clock(total)}): the pictures stop decoding there. "
                    f"Tick \"Only part of it\" and end at {_clock(max(0, at - 1))}, or export the video again.")
        return f"{name} is damaged part-way through: the pictures stop decoding. Export the video again."
    if "no frames decoded" in text:
        return (f"No pictures could be decoded from {name}. It may be damaged or use a format this computer can't "
                "play. Export it again as MP4 (H.264).")
    if "cannot open video" in text:
        return unreadable_video_text(video, exc)
    if "out of memory" in text.lower():
        return ("The graphics card ran out of memory. Close other programs that use it, or choose a faster speed "
                "in Analysis settings, then try again.")
    if isinstance(exc, ValueError) and text:
        return text[0].upper() + text[1:]
    return f"The analysis stopped: {text or type(exc).__name__}"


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
    speed: str = BALANCED   # a key of SPEEDS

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
        if "speed" not in known and isinstance(data, dict):
            # before speeds had names: "every 2nd/3rd frame" was a choice to go faster; "every frame" was only the
            # old default, so it moves to the new one
            try:
                known["speed"] = FASTEST if int(data.get("stride", 1)) >= 2 else BALANCED
            except (TypeError, ValueError):
                pass
        try:
            out = cls(**known)
            out.imgsz = int(out.imgsz)
            if out.speed not in SPEED_FPS:
                out.speed = BALANCED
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

    def options(self, start_s: float = 0.0, end_s: float | None = None,
                field_corners: list | None = None) -> AnalysisOptions:
        """The analysis options. The field keeps robots off it out of the analysis: the video's saved corners
        (`field_corners`, from Field map) when it has them, else the field model (found like the others)."""
        field_model = None
        if not field_corners:
            try:
                from control_vision.app.model_finder import find_field_model
                field_model = find_field_model() or None
            except Exception:  # noqa: BLE001 - optional: without it every robot box counts, as before
                field_model = None
        return AnalysisOptions(detector=self.detector or None, cell_model=self.cell_model or None,
                               imgsz=self.imgsz, target_fps=SPEED_FPS.get(self.speed, SPEED_FPS[BALANCED]),
                               start_s=start_s, end_s=end_s, field_corners=field_corners or None,
                               field_model=field_model)


def bgr_to_qimage(img) -> QImage:
    """An OpenCV BGR picture as a QImage that owns its pixels (safe to send to the UI thread)."""
    import numpy as np
    rgb = np.ascontiguousarray(img[..., ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class AnalysisWorker(QObject):
    """Runs one analysis off the UI thread. `models` (detector, cell_model, ocr) are for tests: stubs instead of the
    YOLO weights named in the options."""
    progress = Signal(str, float, str)
    frame = Signal(QImage)   # the live tracking picture, a few times a second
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
            from control_vision.analytics.live_view import LivePreview
            live = LivePreview(lambda img: self.frame.emit(bgr_to_qimage(img)))
            result = analyze_video(self.video, self.options, progress=lambda *a: self.progress.emit(*a),
                                   cancelled=lambda: self.cancelled, preview=live, **self.models)
        except InterruptedError:
            self.failed.emit("Analysis was cancelled.")
            return
        except Exception as exc:  # shown to the user in plain words
            self.failed.emit(analysis_error_text(exc, self.video))
            return
        self.done.emit(result)
