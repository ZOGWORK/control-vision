"""Record: film a match or practice with a camera on this computer, then analyse the recording.

Qt Multimedia does the capture: a `QCamera` in a `QMediaCaptureSession`, previewed in a `QVideoWidget` and written
by a `QMediaRecorder` into the project's recordings folder. The camera only runs while this page is shown. On Stop
the page emits `recorded(path)`; the window adds the file to the project and, when "Analyse when I stop" is on,
starts the analysis and opens the results when it is done.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from control_vision.ui.components import Callout, TokenLabel, VisionCard, make_button
from control_vision.ui.icons import VisionIcon
from control_vision.ui.states import EmptyStateCard


def cameras() -> list:
    """The video inputs Qt can see (QCameraDevice), or [] when Qt Multimedia is unavailable."""
    try:
        from PySide6.QtMultimedia import QMediaDevices
        return list(QMediaDevices.videoInputs())
    except ImportError:
        return []


def recording_path(folder: Path, now: datetime | None = None) -> Path:
    now = now or datetime.now()
    return Path(folder) / f"recording-{now:%Y%m%d-%H%M%S}.mp4"


class RecordPage(QWidget):
    recorded = Signal(object)    # Path of the finished recording
    open_projects = Signal()

    def __init__(self, folder: Callable[[], Path | None] | None = None,
                 list_cameras: Callable[[], list] = cameras):
        super().__init__()
        self.setObjectName("Page")
        self.folder = folder or (lambda: None)
        self.list_cameras = list_cameras
        self.devices: list = []
        self.camera = self.session = self.recorder = None
        self._started = 0.0
        self._output: Path | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.actions = QWidget()
        actions = QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        self.stop_btn = make_button("Stop", "danger", icon=VisionIcon.SQUARE)
        self.stop_btn.clicked.connect(lambda *_: self.stop())
        self.stop_btn.hide()
        self.record_btn = make_button("Record", "primary", icon=VisionIcon.CIRCLE_DOT)
        self.record_btn.clicked.connect(lambda *_: self.start())
        actions.addWidget(self.stop_btn)
        actions.addWidget(self.record_btn)

        self.no_project = EmptyStateCard("No project open", "Recordings are saved in a project, with their "
                                         "analysis. Open one first.", "Open projects", self.open_projects.emit,
                                         icon=VisionIcon.FOLDER_OPEN)
        layout.addWidget(self.no_project)
        self.no_camera = EmptyStateCard("No camera found", "Connect a webcam, a phone used as a webcam or a capture "
                                        "card, then check again. You can also analyse a video file instead.",
                                        "Check again", self.refresh_devices, icon=VisionIcon.VIDEO_OFF)
        layout.addWidget(self.no_camera)
        self.error = Callout("", "danger")
        self.error.hide()
        layout.addWidget(self.error)

        self.camera_card = VisionCard(title="Camera")
        top = QHBoxLayout()
        top.setSpacing(8)
        self.device_combo = QComboBox()
        self.device_combo.setAccessibleName("Camera")
        self.device_combo.currentIndexChanged.connect(self._device_changed)
        top.addWidget(self.device_combo, 1)
        self.elapsed = TokenLabel("", "number", "live")
        top.addWidget(self.elapsed)
        self.camera_card.body.addLayout(top)
        self.preview_host = QVBoxLayout()
        self.preview = None  # QVideoWidget, made when the camera first starts
        self.camera_card.body.addLayout(self.preview_host, 1)
        self.analyse_after = QCheckBox("Analyse when I stop")
        self.analyse_after.setChecked(True)
        self.camera_card.body.addWidget(self.analyse_after)
        self.note = TokenLabel("Recordings are saved as MP4 in the project's recordings folder. Live scoring "
                               "while recording is not available yet: the analysis runs when you stop.",
                               "caption", "text_faint", wrap=True)
        self.camera_card.body.addWidget(self.note)
        layout.addWidget(self.camera_card, 1)
        layout.addStretch(0)  # empty states keep their own height (the camera card takes the room when shown)
        for card in (self.no_project, self.no_camera):
            card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._tick)
        self.has_project = False
        self.refresh_devices()

    # ---- state
    def recording(self) -> bool:
        return self._output is not None

    def set_project(self, has_project: bool) -> None:
        self.has_project = has_project
        self._sync()

    def refresh_devices(self) -> None:
        self.devices = self.list_cameras()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        for device in self.devices:
            self.device_combo.addItem(device.description())
        self.device_combo.blockSignals(False)
        self._sync()
        if self.isVisible():
            self._start_camera()

    def _sync(self) -> None:
        has_camera = bool(self.devices)
        self.no_project.setVisible(not self.has_project)
        self.no_camera.setVisible(self.has_project and not has_camera)
        self.camera_card.setVisible(self.has_project and has_camera)
        running = self.recording()
        self.record_btn.setVisible(not running)
        self.record_btn.setEnabled(self.has_project and has_camera)
        self.stop_btn.setVisible(running)
        self.device_combo.setEnabled(not running)
        if not running:
            self.elapsed.setText("")

    # ---- camera
    def showEvent(self, event):
        super().showEvent(event)
        self._start_camera()

    def hideEvent(self, event):
        super().hideEvent(event)
        if not self.recording():
            self._stop_camera()

    def _device_changed(self, *_):
        if not self.recording():
            self._stop_camera()
            if self.isVisible():
                self._start_camera()

    def _start_camera(self) -> None:
        if self.camera is not None or not self.devices or not self.has_project:
            return
        from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaRecorder
        from PySide6.QtMultimediaWidgets import QVideoWidget
        if self.preview is None:
            self.preview = QVideoWidget()
            self.preview.setMinimumHeight(320)
            self.preview.setAccessibleName("Camera preview")
            self.preview_host.addWidget(self.preview)
        device = self.devices[max(0, self.device_combo.currentIndex())]
        self.camera = QCamera(device)
        self.camera.errorOccurred.connect(lambda _e, text: self._fail(f"The camera stopped: {text}"))
        self.session = QMediaCaptureSession()
        self.session.setCamera(self.camera)
        self.session.setVideoOutput(self.preview)
        self.recorder = QMediaRecorder()
        self.recorder.errorOccurred.connect(lambda _e, text: self._fail(f"Recording failed: {text}"))
        self.recorder.recorderStateChanged.connect(self._recorder_state)
        self.session.setRecorder(self.recorder)
        self.camera.start()

    def _stop_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
        self.camera = self.session = self.recorder = None

    # ---- recording
    def start(self) -> None:
        folder = self.folder()
        if folder is None or not self.devices:
            return
        self._start_camera()
        if self.recorder is None:
            return
        from PySide6.QtMultimedia import QMediaFormat, QMediaRecorder
        out = recording_path(Path(folder) / "recordings")
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt = QMediaFormat(QMediaFormat.FileFormat.MPEG4)
        fmt.setVideoCodec(QMediaFormat.VideoCodec.H264)
        self.recorder.setMediaFormat(fmt)
        self.recorder.setQuality(QMediaRecorder.Quality.HighQuality)
        self.recorder.setOutputLocation(QUrl.fromLocalFile(str(out)))
        self.error.hide()
        self._output = out
        self._started = time.monotonic()
        self.recorder.record()
        self.timer.start()
        self._sync()

    def stop(self) -> None:
        if self.recorder is not None and self.recording():
            self.recorder.stop()  # the file is final once the state is StoppedState (_recorder_state)

    def _recorder_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaRecorder
        if state != QMediaRecorder.RecorderState.StoppedState or self._output is None:
            return
        actual = self.recorder.actualLocation().toLocalFile() if self.recorder is not None else ""
        path = Path(actual) if actual else self._output
        self._finish()
        if path.is_file() and path.stat().st_size > 0:
            self.recorded.emit(path)
        elif not self.error.isVisible():
            self._fail("The recording could not be saved. Check that the project folder can be written to.")

    def _finish(self) -> None:
        self.timer.stop()
        self._output = None
        self._sync()

    def _fail(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()
        if self.recording():
            self._finish()

    def _tick(self) -> None:
        seconds = int(time.monotonic() - self._started)
        self.elapsed.setText(f"Recording {seconds // 60}:{seconds % 60:02d}")
