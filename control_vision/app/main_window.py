from __future__ import annotations

import logging
import json
import re
import sqlite3
import csv
import shutil
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRectF, QSize, Qt, QThread, QTimer, Signal, QUrl
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QIcon, QShortcut
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox,
    QSlider, QSpinBox, QVBoxLayout, QWidget, QTabWidget,
    QTableWidget, QTableWidgetItem, QDoubleSpinBox, QInputDialog, QHeaderView, QListWidgetItem, QCheckBox, QTextBrowser,
    QGroupBox, QFrame, QScrollArea, QSizePolicy, QSplitter,
)
from qfluentwidgets import (
    FluentWindow, NavigationItemPosition, ProgressBar, SearchLineEdit,
    ToolTipFilter, ToolTipPosition, setCustomStyleSheet,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget

from control_vision.pipeline.ingest import VideoError, probe_video
from control_vision.pipeline.tracking import track_video
from control_vision.pipeline.manual_tracking import track_seeded_video
from control_vision.pipeline.cycles import count_zone_cycles
from control_vision.pipeline.clips import create_highlight, thumbnail
from control_vision.pipeline.stats import robot_statistics
from control_vision.pipeline.live_score import propose_events, read_live_overlay
from control_vision.pipeline.scoreboard_ocr import read_scoreboard
from control_vision.scout.exports import export_scout_json, export_stats_csv, match_scoreboard
from control_vision.storage.database import ProjectDatabase
from control_vision.game.scoreboard import classify_match_time
from control_vision.app import theme
from control_vision.ui import theme as ui_theme
from control_vision.ui import tokens
from control_vision.ui.icons import VisionIcon
from control_vision.ui.components import (Callout, Kbd, StageList, TokenLabel, VisionCard, VisionIconButton, make_button,
                                         style_input, toast)
from control_vision.ui.shell import (NavGroupToggle, NavHeader, NavItem, TitlePill, VisionBreadcrumbBar, VisionTitleBar, count_badge,
                                     style_count_badge)
from control_vision.ui.responsive import FlowLayout, ReflowLayout, holder as responsive_holder
from control_vision.ui.table import STATUS_ROLE, style_table
from control_vision.app import library as project_library
from control_vision.app import widgets
from control_vision.app.pages.home import HomePage
from control_vision.app.pages.projects import ProjectsPage
from control_vision.app.pages.wizard import NewProjectWizard
from control_vision.app.pages.import_page import ImportPage
from control_vision.app.pages.splitter import SplitterPage
from control_vision.app.pages.calibrate import CalibratePage
from control_vision.app.pages.identity import IdentityPage
from control_vision.app.pages.queue import ProcessingQueue, queue_rows
from control_vision.app.pages.results import AllianceResult, MatchResults, MatchResultsPage, points_by_phase
from control_vision.app.fieldmap import FieldMap, FieldMapPage
from control_vision.app.analysis import VIDEO_FILTER, AnalysisWorker, unreadable_video_text
from control_vision.app.download import DownloadWorker, validate_url
from control_vision.app.media import ffmpeg_executable
from control_vision.app.media import read_frame
from control_vision.app.pages.analysis import (STAGE_DOWNLOAD, STAGE_SAVE as ANALYSIS_STAGE_SAVE,
                                               AnalyzeVideoPage, clock)
from control_vision.app.pages.record import RecordPage
from control_vision.analytics.run import load_result, result_path, save_result
from control_vision.app.pages import settings as settings_page_module
from control_vision.app.pages.account import AccountController, WelcomeScreen
from control_vision.ui import brand
from control_vision.ui import page as page_traits
from control_vision.ui.wash import WashLayer

# Review and timeline rows keep the stored status and confidence for re-tinting.
EVENT_STATUS_ROLE = Qt.ItemDataRole.UserRole + 1
EVENT_CONFIDENCE_ROLE = Qt.ItemDataRole.UserRole + 2


class FrameCanvas(QLabel):
    """The Processing queue's video frame. It is video, so it is black in every theme and its overlays take the
    canvas colours (``tokens.DARK``): alliance red and blue, the accent for corners and a polygon being drawn, the
    review amber for the scoring-element ROI."""

    clicked = Signal(int, int)
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(288, 162)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # The label draws only the frame (or the placeholder); paintEvent puts the black 16:9 canvas under it.
        self.setStyleSheet(f"background:transparent;color:{tokens.DARK.text_muted};border:none")
        self._frame_size = (0, 0)
        self.roi_points: list[list[float]] = []
        self.named_rois: dict[str, list[list[float]]] = {}
        self.show_placeholder()

    def show_placeholder(self, text: str = "Choose a match in the queue to see its first frame"):
        self.clear()
        self._frame_size = (0, 0)
        self.setText(text)

    def canvas_rect(self) -> QRectF:
        """Where the black canvas is drawn: the frame's own size when there is one, else 16:9, centred."""
        pixmap = self.pixmap()
        if pixmap is not None and not pixmap.isNull():
            width, height = pixmap.width() / pixmap.devicePixelRatio(), pixmap.height() / pixmap.devicePixelRatio()
        else:
            width = min(self.width(), self.height() * 16 / 9)
            height = width * 9 / 16
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(tokens.DARK.canvas))
        radius = tokens.RADIUS["control"]
        painter.drawRoundedRect(self.canvas_rect(), radius, radius)
        painter.end()
        super().paintEvent(event)

    @staticmethod
    def annotation_colour(index: int, label: str) -> str:
        """A robot's alliance colour (its label ends "(red)" or "(blue)"); corners and other marks in the accent."""
        canvas = tokens.DARK
        if label.endswith("(red)"):
            return canvas.red
        if label.endswith("(blue)"):
            return canvas.blue
        return canvas.accent

    @staticmethod
    def roi_colour(name: str) -> str:
        canvas = tokens.DARK
        return {"goal_roi": canvas.review, "scoreboard_red_roi": canvas.red,
                "scoreboard_blue_roi": canvas.blue}.get(name, canvas.text_muted)

    def show_frame(self, frame: np.ndarray, annotations: list[tuple[int, int, str]] | None = None):
        self._last_frame = frame.copy()
        canvas = tokens.DARK
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        image = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for index, (x, y, label) in enumerate(annotations or []):
            color = QColor(self.annotation_colour(index, label))
            painter.setPen(QPen(color, 4))
            painter.drawEllipse(x - 7, y - 7, 14, 14)
            painter.setPen(QColor(canvas.text))
            painter.drawText(x + 10, y, label)
        for name, points in self.named_rois.items():
            if len(points) < 3: continue
            painter.setPen(QPen(QColor(self.roi_colour(name)), 2))
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        if len(self.roi_points) >= 3:
            painter.setPen(QPen(QColor(canvas.accent), 3))
            painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in self.roi_points]))
        elif self.roi_points:
            painter.setPen(QPen(QColor(canvas.accent), 3))
            for x, y in self.roi_points: painter.drawEllipse(int(x) - 4, int(y) - 4, 8, 8)
        painter.end()
        self._frame_size = (w, h)
        self.setPixmap(pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def mousePressEvent(self, event):
        pixmap = self.pixmap()
        if pixmap is None or not self._frame_size[0]:
            return
        x_pad = (self.width() - pixmap.width()) / 2
        y_pad = (self.height() - pixmap.height()) / 2
        x = (event.position().x() - x_pad) * self._frame_size[0] / pixmap.width()
        y = (event.position().y() - y_pad) * self._frame_size[1] / pixmap.height()
        if 0 <= x < self._frame_size[0] and 0 <= y < self._frame_size[1]:
            self.clicked.emit(round(x), round(y))

    def mouseDoubleClickEvent(self, event):
        self.finished.emit()


class ProcessingWorker(QObject):
    progress = Signal(str, float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        started = time.monotonic()
        def report(stage, percent, detail):
            elapsed = time.monotonic() - started
            self.progress.emit(stage, percent, f"{detail} · elapsed {elapsed:.0f}s")
        try:
            if self.args[10] == "seeded_optical_flow":
                result = track_seeded_video(self.args[0], self.args[2], self.args[3], self.args[11],
                                            self.args[4], lambda: self.cancelled, report,
                                            self.args[5], self.args[6])
            else:
                result = track_video(*self.args[:5], cancel=lambda: self.cancelled,
                                     progress=report, logger=self.args[5], photos_dir=self.args[6], confidence_threshold=self.args[7], goal_roi=self.args[8], reid_model_path=self.args[9],
                                     alliances=self.args[11], reseeds=(self.args[12] if len(self.args) > 12 else None) or None)
            self.done.emit((result, self.args[10]))
        except InterruptedError:
            self.failed.emit("Processing was cancelled.")
        except Exception as exc:
            self.args[5].exception("Processing failed")
            self.failed.emit(str(exc))


class ScoreboardOcrWorker(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, video_path: Path, red_roi: list[list[float]], blue_roi: list[list[float]]):
        super().__init__()
        self.video_path = video_path
        self.red_roi = red_roi
        self.blue_roi = blue_roi
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            self.done.emit(read_scoreboard(self.video_path, self.red_roi, self.blue_roi,
                                           progress=lambda percent, detail: self.progress.emit(percent, detail),
                                           cancel=lambda: self.cancelled))
        except InterruptedError:
            self.failed.emit("Scoreboard OCR was cancelled.")
        except Exception as exc:
            self.failed.emit(str(exc))


class LiveScoreWorker(QObject):
    """Reads the live score overlay and proposes events, off the UI thread."""
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, video_path: Path):
        super().__init__()
        self.video_path = video_path
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        try:
            reading = read_live_overlay(self.video_path,
                                        progress=lambda percent, detail: self.progress.emit(percent, detail),
                                        cancel=lambda: self.cancelled)
            proposal = propose_events(reading["samples"])
            self.done.emit({"complete": reading["complete"], "stopped_early": reading["stopped_early"],
                            "read_until_s": reading["read_until_s"], "duration_s": reading["duration_s"],
                            "events": proposal["events"], "match_start_s": proposal.get("match_start_s")})
        except InterruptedError:
            self.failed.emit("Reading the live score overlay was cancelled.")
        except Exception as exc:
            self.failed.emit(str(exc))


class IdentityDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Robot identity")
        form = QFormLayout(self)
        self.team = QSpinBox(); self.team.setRange(1, 99999); self.team.setValue(1)
        self.alliance = QComboBox(); self.alliance.addItems(["red", "blue"])
        form.addRow("Team number", self.team)
        form.addRow("Alliance", self.alliance)
        buttons = QHBoxLayout(); buttons.addStretch(1)
        self.cancel_btn = make_button("Cancel", "plain"); self.ok_btn = make_button("OK", "primary")
        self.cancel_btn.clicked.connect(self.reject); self.ok_btn.clicked.connect(self.accept)
        self.ok_btn.setDefault(True)
        buttons.addWidget(self.cancel_btn); buttons.addWidget(self.ok_btn)
        form.addRow(buttons)


class PreviewDialog(QDialog):
    def __init__(self, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Preview — {path.name}"); self.resize(800, 520)
        layout = QVBoxLayout(self); self.video = QVideoWidget(); layout.addWidget(self.video)
        controls = QHBoxLayout(); self.play = make_button("Play / Pause", "outline", icon=VisionIcon.PLAY); self.time = QLabel("Ready")
        controls.addWidget(self.play); controls.addWidget(self.time); layout.addLayout(controls)
        self.player = QMediaPlayer(self); self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio); self.player.setVideoOutput(self.video)
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.play.clicked.connect(lambda: self.player.play() if self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState else self.player.pause())
        self.player.positionChanged.connect(lambda ms: self.time.setText(f"{ms / 1000:.1f}s"))
        self.finished.connect(lambda _: self.player.stop())


def missing_robot_labels(robots, robot_ids, track_rows) -> list[str]:
    """Labels of seeded robots that have no track rows, in seed order."""
    tracked = {int(row[0]) for row in track_rows}
    by_id = {int(robot["id"]): robot for robot in robots}
    labels = []
    for robot_id in robot_ids:
        if int(robot_id) in tracked:
            continue
        robot = by_id.get(int(robot_id))
        labels.append(f"team {robot['team_number']} ({robot['alliance']})" if robot else f"robot {robot_id}")
    return labels


def _video_switch_blocked_quietly(window) -> bool:
    """Whether any run is active (the same runs _video_switch_blocked checks), without telling the user."""
    if (getattr(window, "_processing_active", False) or getattr(window, "_ocr_active", False)
            or getattr(window, "_live_active", False) or getattr(window, "_analysis_active", False)
            or getattr(window, "_download_active", False)):
        return True
    for thread in (getattr(window, "_thread", None), getattr(window, "_ocr_thread", None),
                   getattr(window, "_live_thread", None), getattr(window, "_analysis_thread", None)):
        try:
            if thread is not None and thread.isRunning():
                return True
        except RuntimeError:  # Qt already deleted a finished thread.
            continue
    return False


def _video_switch_blocked(window) -> bool:
    if (getattr(window, "_processing_active", False) or getattr(window, "_ocr_active", False)
            or getattr(window, "_live_active", False) or getattr(window, "_analysis_active", False)
            or getattr(window, "_download_active", False)):
        QMessageBox.information(window, "Analysis in progress",
                                "Wait for processing or scoreboard OCR to finish, or cancel processing, before changing projects or videos.")
        return True
    for thread in (getattr(window, "_thread", None), getattr(window, "_ocr_thread", None),
                   getattr(window, "_live_thread", None), getattr(window, "_analysis_thread", None)):
        try:
            if thread is not None and thread.isRunning():
                QMessageBox.information(window, "Analysis in progress",
                                        "Wait for processing or scoreboard OCR to finish, or cancel processing, before changing projects or videos.")
                return True
        except RuntimeError:
            # Qt may already have deleted a finished OCR thread.
            continue
    return False


def workflow_steps(*, project_open: bool, video_name: str | None, corners: int, field_zones: int, rois: int,
                   robots: int, analysis_status: str | None, processing: bool) -> list[dict]:
    """State of each setup step shown in the Analysis panel, in workflow order.

    Each step is ``{"key", "title", "state", "detail"}`` where state is one of
    done, current, todo, optional, running or failed. "current" marks the first
    required step that is not done; zones and ROIs are optional for processing.
    """
    video_done = video_name is not None
    steps = [
        {"key": "video", "title": "Match video", "done": video_done, "required": True,
         "detail": video_name if video_done else ("Import or load a match video." if project_open
                                                  else "Create or open a project first.")},
        {"key": "calibrate", "title": "Field calibration", "done": corners == 4, "required": True,
         "detail": f"{corners}/4 corners selected" if corners != 4 else "4/4 corners saved"},
        {"key": "zones", "title": "Zones and ROIs", "done": bool(field_zones or rois), "required": False,
         "detail": (f"{field_zones} zone(s) · {rois} ROI(s)" if field_zones or rois
                    else "Optional: draw zones for cycles and ROIs for scoreboard OCR.")},
        {"key": "robots", "title": "Robot identities", "done": robots > 0, "required": True,
         "detail": f"{robots}/4 robots seeded"},
        {"key": "process", "title": "Process", "done": analysis_status == "ready", "required": True,
         "detail": {"ready": "Analysis ready. Review flagged events next.",
                    "failed": "The last analysis did not finish.",
                    "running": "Analysis did not finish. Process again."}.get(
                        analysis_status or "", "Not processed yet.")},
    ]
    current_found = False
    for step in steps:
        if step["key"] == "process" and processing:
            step["state"], step["detail"] = "running", "Processing…"
            current_found = True
        elif step["key"] == "process" and analysis_status in {"failed", "running"} and video_done:
            step["state"] = "failed"
        elif step["done"]:
            step["state"] = "done"
        elif not step["required"]:
            step["state"] = "optional"
        elif not current_found and (project_open or step["key"] == "video"):
            step["state"] = "current"
            current_found = True
        else:
            step["state"] = "todo"
        del step["done"], step["required"]
    return steps


# Tab indices. 0-8 are the original pages; the pages from the UI report come after them, then phase 4's.
QUEUE_TAB = 1
SETTINGS_TAB, RULES_TAB = 7, 8
HOME_TAB, PROJECTS_TAB, WIZARD_TAB, DATASETS_TAB, MODELS_TAB = 9, 10, 11, 12, 13
IMPORT_TAB, SPLITTER_TAB, CALIBRATE_TAB, IDENTITY_TAB = 14, 15, 16, 17
RESULTS_TAB, FIELD_MAP_TAB = 18, 19
ANALYZE_TAB, RECORD_TAB = 20, 21

# The sidebar (docs/DESIGN.md "Simple flow"): the main path first, then everything else under one "Advanced" group
# that is closed by default (and remembered). Entries are (tab, label, Lucide icon); ("advanced", ...) is the group's
# row. The first nine pages get Ctrl+1..Ctrl+9 in this order. Settings opens from the title bar; the current project's
# page (tab 0) is reached from the breadcrumb's project part.
NAV_ENTRIES = (
    (HOME_TAB, "Home", VisionIcon.HOUSE), (ANALYZE_TAB, "Analyse video", VisionIcon.SCAN_SEARCH),
    (RESULTS_TAB, "Match results", VisionIcon.TROPHY), (FIELD_MAP_TAB, "Field map", VisionIcon.MAP),
    (RECORD_TAB, "Record", VisionIcon.VIDEO), (PROJECTS_TAB, "Projects", VisionIcon.FOLDER_OPEN),
    (RULES_TAB, "BIOBUZZ rules", VisionIcon.BOOK_OPEN),
    ("advanced", "Advanced", None),
    (IMPORT_TAB, "Import videos", VisionIcon.FILE_VIDEO), (SPLITTER_TAB, "Livestream splitter", VisionIcon.SCISSORS),
    (CALIBRATE_TAB, "Calibrate field", VisionIcon.SCAN), (IDENTITY_TAB, "Robots", VisionIcon.BOT),
    (QUEUE_TAB, "Processing queue", VisionIcon.LIST_VIDEO), (3, "Review queue", VisionIcon.FLAG),
    (4, "Scoring timeline", VisionIcon.CHART_GANTT), (2, "Cycles and stats", VisionIcon.REPEAT),
    (5, "Highlights", VisionIcon.CLAPPERBOARD), (6, "Score and export", VisionIcon.FILE_OUTPUT),
    (DATASETS_TAB, "Datasets", VisionIcon.DATABASE), (MODELS_TAB, "Models", VisionIcon.BOX),
)
# The pages under "Advanced".
ADVANCED_TABS = tuple(key for key, _, _ in NAV_ENTRIES[[k for k, _, _ in NAV_ENTRIES].index("advanced") + 1:])
ADVANCED_SETTING = "sidebar/advanced_open"

# Pages with no sidebar row of their own highlight their parent's row and have their own page title.
NAV_PARENTS = {WIZARD_TAB: PROJECTS_TAB, 0: PROJECTS_TAB}
PAGE_TITLES = {0: "Current project", WIZARD_TAB: "New project", SETTINGS_TAB: "Settings"}
# The page header's one sentence of context (docs/DESIGN.md "Page header"). The project and the match are in the
# breadcrumb, so the sentence says what the page is for.
PAGE_SENTENCES = {
    0: "The open project's file and match videos.",
    QUEUE_TAB: "Runs one match at a time on this computer. Set the selected match up, then process it.",
    2: "Zone-trip cycles and movement for each robot in the loaded match.",
    3: "Proposed events count toward the score only after you confirm them against the video.",
    4: "Every proposed and reviewed event of the loaded match, in match time.",
    5: "Short clips around each scoring event, to check and to share.",
    6: "The official score, the referee's ruling and the export files for the loaded match.",
    RULES_TAB: "The BIOBUZZ rules Control Vision scores by.",
    PROJECTS_TAB: "Every project on this computer.",
    IMPORT_TAB: "Add match videos to the open project.",
    SPLITTER_TAB: "Cut a livestream into one video per match.",
    CALIBRATE_TAB: "Click the four field corners so positions can be measured in feet.",
    IDENTITY_TAB: "Say which robot is which before a match is processed.",
    RESULTS_TAB: "Scored from video. The official score is shown beside ours, never mixed in.",
    FIELD_MAP_TAB: "Where each robot went, from above, in the loaded match.",
    ANALYZE_TAB: "Choose a video and get every shot, the score and the tips. Match, practice and phone videos all work.",
    RECORD_TAB: "Film with a camera on this computer. The recording is analysed when you stop.",
    DATASETS_TAB: "Training data for the detector.",
    MODELS_TAB: "Detector model versions.",
}
# Below this window width the sidebar goes compact (48px, icons and tooltips only).
SIDEBAR_COMPACT_BELOW = 1100
# The spec's minimum window (docs/DESIGN.md "Minimum window").
MINIMUM_WINDOW = (800, 600)
# The setup checklist beside the match preview on the Processing queue.
SETUP_WIDTH = 296
# Results pages that stay unavailable until a video is processed. Match results stays open: it says what is
# missing in the match's own words (UI skill rule 5).
RESULT_TABS = (2, 3, 4, 5, 6, FIELD_MAP_TAB)
# The stages of a processing run around the tracker's own stage (named by the tracker as it reports).
STAGE_PREPARE, STAGE_SAVE = "Read video and settings", "Count cycles and propose events"

SHORTCUTS = (
    ("Ctrl+1 … Ctrl+9", "Go to the first nine sidebar pages"),
    ("Ctrl+K", "Search projects"),
    ("Ctrl+N", "New project"),
    ("Ctrl+O", "Open a project file"),
    ("Ctrl+,", "Settings"),
    ("? or F1", "Show these shortcuts"),
)


def shortcuts_html() -> str:
    rows = "".join(f"<tr><td style='padding:2px 16px 2px 0'><b>{keys}</b></td><td>{text}</td></tr>"
                   for keys, text in SHORTCUTS)
    return f"<table>{rows}</table>"


def _label(text: str, role: str | None = None, tone: str | None = None, wrap: bool = False) -> QLabel:
    if tone:
        return Callout(text, tone, wrap=wrap)
    label = QLabel(text)
    if role: label.setProperty("role", role)
    if tone: label.setProperty("tone", tone)
    label.setWordWrap(wrap)
    return label


class MainWindow(FluentWindow):
    def __init__(self):
        # Fluent widgets take their family from qfluentwidgets' config (Segoe UI unless told otherwise) when they are
        # built, and FluentWindow builds its own in super().__init__: point it at the chosen UI font first.
        ui_theme.set_ui_family(theme.saved_font_family())
        ui_theme.apply_font_families()
        super().__init__()
        self.setWindowIcon(brand.app_icon())
        self._build_frame()
        self.setWindowTitle("Control Vision — Match analysis")
        self.resize(1360, 860)
        # The spec's 1100 x 700: the expanded 232px sidebar, the setup checklist and the minimum video and map widths
        # fit (test_minimum_window_width_fits_every_panel); below 1100 the sidebar goes compact.
        self.setMinimumSize(*MINIMUM_WINDOW)
        self.db: ProjectDatabase | None = None
        self._field_model = None            # analytics.field_model.FieldModel, found lazily (tests set a stub)
        self._auto_states: dict[int, str] = {}   # video id -> "running" | "found" | "unsure", this session
        self._auto_threads: dict = {}
        self._auto_calibration_inline = False    # tests: run the field model on the calling thread
        self.project_id = None
        self.video_id = None
        self.video_path: Path | None = None
        self.metadata = None
        self.corners: list[list[float]] = []
        self.zones: dict = {}
        self._drawing_zone = False
        self.seed_points: list[tuple[int, int, int]] = []
        self.robot_labels: list[str] = []
        self.tracks: dict[int, list[tuple[float, float, float]]] = {}
        self.cycles: list[dict] = []
        self.events = []
        self.photo_rows = []
        self.capture = None
        self.logger = None
        self.current_time = 0.0
        self.duration = 0.0
        self._project_name = None
        self._step_widgets: dict[str, tuple[QLabel, QLabel]] = {}
        self._theme_mode = theme.saved_mode()
        self._body_px = theme.saved_body_px()
        self._font_family = theme.saved_font_family()
        self._motion = theme.saved_motion()
        self._tokens = theme.apply_theme(QApplication.instance(), self._theme_mode, self._body_px, self._motion,
                                         self._font_family)
        self.library = project_library.ProjectLibrary()
        self.model_store = project_library.ModelStore()
        self._wizard_names: set[str] = set()
        # There is no status bar: messages are toasts (notify), the breadcrumb says which project and match are
        # open, and processing progress is an inline bar in the title bar (_build_title_bar).
        self.last_message = ""
        self._toast = None
        self._breadcrumb_tooltip = ""

        # Processing queue (tab 1): the project's matches on top; below, the selected match's setup checklist and
        # its preview (video frame and field map). Processing runs one match at a time; its stages and run log are
        # the checklist's last step. docs/DESIGN.md "Set up and process -> Processing queue".
        self.project_btn = make_button("&New project…", "primary", icon=VisionIcon.PLUS)
        self.open_project_btn = make_button("&Open project", "outline")
        self.video_btn = make_button("Import video", "outline", size="sm")
        self.load_video_btn = make_button("Load saved video", "outline", size="sm")
        self.corner_btn = make_button("Select 4 corners", "outline", size="sm")
        self.corner_btn.setToolTip("Click the field corners in order: top-left, top-right, bottom-right, bottom-left.")
        self.robot_btn = make_button("Seed a robot", "outline", size="sm")
        self.robot_btn.setToolTip("Click a robot near its ground-contact point, then enter its team and alliance.")
        self.reuse_calibration_btn = make_button("Reuse calibration", "outline", size="sm")
        self.reuse_calibration_btn.setToolTip("Copy corners and zones from another video in this project.")
        self.process_btn = make_button("Process match", "primary", icon=VisionIcon.PLAY)
        self.process_btn.setToolTip("Process the selected match on this computer")
        self.cancel_btn = make_button("Cancel", "plain")
        self.cancel_btn.setToolTip("Stop processing after the current frame")
        self.cancel_btn.hide()
        self.add_videos_btn = make_button("Add videos", "outline", icon=VisionIcon.PLUS)
        self.add_videos_btn.setToolTip("Add match videos to this project")
        self.sample_rate = QComboBox(); self.sample_rate.addItems(["5", "6", "7", "8", "9", "10"]); self.sample_rate.setCurrentText("8")
        self.sample_rate.setAccessibleName("Sample rate (frames per second)")
        self.zone_type = QComboBox(); self.zone_type.addItems(["scoring", "pickup", "park"])
        self.zone_type.setAccessibleName("Zone type")
        self.zone_btn = make_button("Draw zone", "outline", size="sm")
        self.goal_roi_btn = make_button("Scoring-element ROI", "outline", size="sm")
        self.goal_roi_btn.setToolTip("Draw an image-space polygon around a HIVE CELL, FLOWER or GARDEN on the frame.")
        self.red_score_roi_btn = make_button("Red score ROI", "outline", size="sm")
        self.red_score_roi_btn.setToolTip("Set red scoreboard ROI: outline the red score digits on the final results screen.")
        self.blue_score_roi_btn = make_button("Blue score ROI", "outline", size="sm")
        self.blue_score_roi_btn.setToolTip("Set blue scoreboard ROI: outline the blue score digits on the final results screen.")
        self.zone_remove_combo = QComboBox(); self.zone_remove_combo.setAccessibleName("Zone or ROI to remove")
        self.zone_remove_btn = make_button("Remove", "danger", size="sm")
        self.zone_remove_btn.setToolTip("Remove the selected zone or ROI")
        self.zone_help = _label("Draw zones on the map; double-click to finish a polygon. Geometry is user supplied.",
                                role="muted", wrap=True)
        self.zone_btn.setToolTip(self.zone_help.text())
        fps_label = QLabel("Sample &fps"); fps_label.setBuddy(self.sample_rate)
        self.stage_list = StageList()
        self.log_view = QListWidget(); self.log_view.setAccessibleName("Run log")
        self.log_view.setWordWrap(True); self.log_view.setMinimumHeight(72)
        self.log_view.setObjectName("RunLog")
        self.log_view.setFont(ui_theme.code())

        steps_page = QWidget(); steps_page.setObjectName("Page"); steps_layout = QVBoxLayout(steps_page)
        steps_layout.setContentsMargins(0, 0, 8, 0); steps_layout.setSpacing(16)
        steps_layout.addWidget(self._step_card("video", 1, "Match video", [[self.video_btn, self.load_video_btn]]))
        steps_layout.addWidget(self._step_card("calibrate", 2, "Field calibration", [[self.corner_btn, self.reuse_calibration_btn]]))
        steps_layout.addWidget(self._step_card("zones", 3, "Zones and ROIs", [
            [self.zone_type, self.zone_btn], [self.goal_roi_btn], [self.red_score_roi_btn, self.blue_score_roi_btn],
            [self.zone_remove_combo, self.zone_remove_btn], self.zone_help]))
        steps_layout.addWidget(self._step_card("robots", 4, "Robot identities", [[self.robot_btn]]))
        run_log_label = _label("Run log", role="muted")
        self._process_step = self._step_card("process", 5, "Process", [[fps_label, self.sample_rate], self.stage_list,
                                                                        run_log_label, self.log_view])
        steps_layout.addWidget(self._process_step)
        steps_layout.addStretch(1)
        self.steps_scroll = QScrollArea(); self.steps_scroll.setObjectName("PageScroll"); self.steps_scroll.setWidgetResizable(True)
        self.steps_scroll.setWidget(steps_page); self.steps_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.steps_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setup_card = VisionCard(title="Set up")
        self.setup_card.setMinimumWidth(SETUP_WIDTH)
        self.setup_card.body.setContentsMargins(16, 12, 8, 12)
        self.setup_card.body.addWidget(self.steps_scroll)

        self.canvas = FrameCanvas(); self.field_map = FieldMap(legend=True, minimum=176)
        self.canvas.setAccessibleName("Match video frame"); self.field_map.setAccessibleName("Field map")
        splitter = QSplitter(Qt.Orientation.Horizontal); splitter.addWidget(self.canvas); splitter.addWidget(self.field_map)
        splitter.setStretchFactor(0, 3); splitter.setStretchFactor(1, 2); splitter.setChildrenCollapsible(False)
        self.preview_card = VisionCard(title="Match preview")
        self.preview_card.body.addWidget(splitter, 1)
        bottom = QHBoxLayout(); bottom.setSpacing(12)
        self.slider = QSlider(Qt.Orientation.Horizontal); self.slider.setRange(0, 1000)
        self.slider.setAccessibleName("Video position")
        self.time_label = TokenLabel("0:00.0 / 0:00.0", "number", "text_muted")
        bottom.addWidget(self.slider, 1); bottom.addWidget(self.time_label)
        self.preview_card.body.addLayout(bottom)
        self.progress_label = _label("Create a project, import a video, calibrate and seed robot identities to begin.",
                                     tone="info", wrap=True)
        self.progress_label.setAccessibleName("Analysis status")
        self.preview_card.body.addWidget(self.progress_label)

        self.queue = ProcessingQueue()
        root = QWidget(); root.setObjectName("Page"); layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(12)
        layout.addWidget(self.queue, 2); self._queue_page_layout = layout
        # The setup checklist beside the preview (a fixed 296px column); on a narrow window the preview moves under
        # the checklist and both take the full width (docs/DESIGN.md "Responsive").
        self.preview_card.setMinimumWidth(480)
        self.setup_card.setMinimumHeight(360)
        self.queue_lower = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignTop)
        self.queue_lower.add(self.setup_card, row_width=SETUP_WIDTH)
        self.queue_lower.add(self.preview_card, 1)
        layout.addWidget(responsive_holder(self.queue_lower), 3)
        queue_actions = FlowLayout(spacing=8, align=Qt.AlignmentFlag.AlignRight)
        self.queue_actions = responsive_holder(queue_actions)
        for button in (self.cancel_btn, self.add_videos_btn, self.process_btn):
            queue_actions.addWidget(button)

        self.tabs = QTabWidget()
        home_page = QWidget(); home_page.setObjectName("Page"); home_layout = QHBoxLayout(home_page)
        home_layout.setContentsMargins(0, 0, 0, 0); home_layout.setSpacing(12)
        home_main = QVBoxLayout(); home_main.setSpacing(12)
        project_card = VisionCard(); project_layout = project_card.body
        self.home_project_label = _label("No project is open", role="title")
        self.home_project_path = _label("Create a project folder, or open an existing Control Vision project database.",
                                        role="muted", wrap=True)
        self.home_project_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        project_actions = QHBoxLayout()
        project_actions.addWidget(self.open_project_btn); project_actions.addWidget(self.project_btn); project_actions.addStretch(1)
        project_layout.addWidget(self.home_project_label); project_layout.addWidget(self.home_project_path)
        project_layout.addSpacing(6); project_layout.addLayout(project_actions)
        home_main.addWidget(project_card)
        videos_card = VisionCard(title="Match videos"); videos_layout = videos_card.body
        videos_layout.addWidget(_label("Recent videos in this project — double-click to load.", role="muted"))
        self.home_recent = QListWidget(); self.home_recent.setAccessibleName("Recent videos in this project")
        self.home_recent.itemDoubleClicked.connect(lambda item: self.load_saved_video_id(item.data(Qt.ItemDataRole.UserRole)))
        self.home_empty = _label("No videos yet. Import a match video to start.", role="muted")
        home_actions = QHBoxLayout()
        home_import = make_button("&Import video", "outline"); home_load = make_button("&Load selected video", "outline")
        home_import.clicked.connect(self.import_video)
        home_load.clicked.connect(lambda: self.load_saved_video_id(self.home_recent.currentItem().data(Qt.ItemDataRole.UserRole) if self.home_recent.currentItem() else None))
        home_actions.addWidget(home_import); home_actions.addWidget(home_load); home_actions.addStretch(1)
        videos_layout.addWidget(self.home_recent, 1); videos_layout.addWidget(self.home_empty); videos_layout.addLayout(home_actions)
        home_main.addWidget(videos_card, 1)
        home_layout.addLayout(home_main, 1)
        guide_card = VisionCard(title="Workflow"); guide_card.setFixedWidth(330); guide_layout = guide_card.body
        guide = _label(
            "<ol style='margin-left:-18px'>"
            "<li><b>Import</b> a match video into the project.</li>"
            "<li><b>Calibrate</b>: click the four field corners.</li>"
            "<li><b>Zones</b>: draw pickup, scoring and park zones and any ROIs.</li>"
            "<li><b>Seed robots</b>: click each robot and enter its team.</li>"
            "<li><b>Process</b> the match on this computer.</li>"
            "<li><b>Review</b> every flagged event against the video.</li>"
            "<li><b>Export</b> statistics, Scout JSON and clips.</li></ol>"
            "<p>Candidates stay <b>pending review</b> until you confirm them. Unknown beats wrong: "
            "leave a value unassigned when the video does not show it.</p>", wrap=True)
        guide.setTextFormat(Qt.TextFormat.RichText)
        guide_layout.addWidget(guide); guide_layout.addStretch(1)
        home_layout.addWidget(guide_card)
        self.tabs.addTab(home_page, "Home / Projects")
        self.tabs.addTab(root, "Analysis")
        self.cycles_table = QTableWidget(0, 6)
        self.cycles_table.setHorizontalHeaderLabels(["Team", "Alliance", "Start", "End", "Pickup", "Scoring"])
        self.cycles_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.cycles_table.cellDoubleClicked.connect(self.jump_to_cycle)
        cycles_page = QWidget(); cycles_page.setObjectName("Page"); cycles_layout = QVBoxLayout(cycles_page)
        cycles_layout.setContentsMargins(0, 0, 0, 0); cycles_layout.setSpacing(12)
        self.stats_table = QTableWidget(0, 9)
        self.stats_table.setHorizontalHeaderLabels(["Team", "Alliance", "Cycles", "Avg cycle (s)", "Top speed (ft/s)", "Distance (ft)", "Time per zone (s)", "Confirmed points", "Ranking points"])
        self.stats_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        cycles_layout.addWidget(_label("Zone-trip cycle list. Cycle counts use pickup-to-scoring zone transitions and have medium confidence until ball detection is available.", tone="info", wrap=True))
        cycles_card = VisionCard(title="Zone-trip cycles"); cycles_card.count_label.setText("Double-click to seek")
        cycles_card.body.setContentsMargins(0, 0, 0, 0); cycles_card.body.addWidget(self.cycles_table)
        stats_card = VisionCard(title="Per-robot movement statistics")
        stats_card.body.setContentsMargins(0, 0, 0, 0); stats_card.body.addWidget(self.stats_table)
        cycles_layout.addWidget(cycles_card, 3); cycles_layout.addWidget(stats_card, 2)
        self.tabs.addTab(cycles_page, "Cycles && Stats")
        self.review_table = QTableWidget(0, 9)
        self.review_table.setHorizontalHeaderLabels(["Time", "Team", "Robot alliance", "Points to", "Event type", "Points", "Confidence", "Status", "Clip"])
        self.review_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.review_table.cellDoubleClicked.connect(self.preview_review_event)
        review_page = QWidget(); review_page.setObjectName("Page"); review_layout = QVBoxLayout(review_page)
        review_layout.setContentsMargins(0, 0, 0, 0); review_layout.setSpacing(12)
        progress_row = QHBoxLayout(); progress_row.setSpacing(12)
        self.review_progress_label = TokenLabel("Reviewed —", "label", "text_muted")
        self.review_progress_label.setAccessibleName("Review progress")
        self.review_progress = ProgressBar(); self.review_progress.setRange(0, 100)
        self.review_progress.setFixedHeight(tokens.SIZE["progress_block"])
        self.review_progress.setAccessibleName("Reviewed events")
        progress_row.addWidget(self.review_progress_label); progress_row.addWidget(self.review_progress, 1)
        review_layout.addLayout(progress_row)
        review_card = VisionCard(title="Needs review"); review_card.count_label.setText("Double-click to preview the clip or seek the video")
        self.review_card = review_card
        review_card.body.setContentsMargins(0, 0, 0, 0); review_card.body.addWidget(self.review_table)
        review_layout.addWidget(review_card, 1)
        scoring_config_path = Path(__file__).resolve().parents[1] / "config" / "scoring_biobuzz.json"
        self.scoring_config = json.loads(scoring_config_path.read_text(encoding="utf-8"))
        self.event_types = {entry["id"]: entry for entry in self.scoring_config["review_event_types"]}
        self.review_robot = QComboBox(); self.review_points = QSpinBox(); self.review_points.setRange(-999, 999)
        self.review_robot.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.review_robot.setMinimumContentsLength(16)
        self.review_alliance = QComboBox(); self.review_alliance.addItem("Robot alliance", None); self.review_alliance.addItem("Red", "red"); self.review_alliance.addItem("Blue", "blue")
        self.review_confidence = QComboBox(); self.review_confidence.addItems(["low", "medium", "high"])
        self.review_type = QComboBox(); self.review_type.addItem("Unclassified / other", "unclassified")
        for event_type in self.scoring_config["review_event_types"]: self.review_type.addItem(event_type["label"], event_type["id"])
        self.review_type.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.review_type.setMinimumContentsLength(16)
        self.confirm_btn = make_button("&Confirm", "primary", icon=VisionIcon.CHECK)
        self.confirm_btn.setToolTip("Confirm the selected event (C)")
        self.reject_btn = make_button("Re&ject", "danger", icon=VisionIcon.X)
        self.reject_btn.setToolTip("Reject the selected event (X)")
        # The fields wrap onto a second line on a narrow window; the buttons stay together (docs/DESIGN.md
        # "Responsive").
        review_box = VisionCard(title="Review selected event"); review_grid = FlowLayout(spacing=12)
        review_box.body.addWidget(responsive_holder(review_grid))
        for column, (text, widget, name) in enumerate((
                ("&Event type", self.review_type, "Event type"),
                ("Attributed &robot", self.review_robot, "Attributed robot"),
                ("&Points", self.review_points, "Points"),
                ("Points &go to", self.review_alliance, "Alliance receiving the points"),
                ("Con&fidence", self.review_confidence, "Confidence"))):
            label = QLabel(text); label.setBuddy(widget); widget.setAccessibleName(name)
            field = QVBoxLayout(); field.setSpacing(4); field.addWidget(label); field.addWidget(widget)
            review_grid.addWidget(responsive_holder(field))
        review_buttons = QHBoxLayout(); review_buttons.setSpacing(8)
        review_buttons.addWidget(self.reject_btn); review_buttons.addWidget(self.confirm_btn)
        buttons_box = QVBoxLayout(); buttons_box.setSpacing(4); buttons_box.addStretch(1); buttons_box.addLayout(review_buttons)
        review_grid.addWidget(responsive_holder(buttons_box))
        self.review_rule_hint = _label("Scoring is awarded to an alliance under the manual; select robot attribution and point recipient separately.", tone="info", wrap=True)
        review_box.body.addWidget(self.review_rule_hint)
        review_layout.addWidget(review_box)
        # The gate (UI skill rule 4): a match can't be scored until its review queue is empty, and the page says so.
        self.review_gate = Callout("", "pending", icon=VisionIcon.LOCK)
        self.review_gate.setAccessibleName("Score and export gate")
        self.review_gate.set_action("Next event (N)", self.select_next_review_event)
        review_layout.addWidget(self.review_gate)
        self.tabs.addTab(review_page, "Review Queue")
        for keys, slot in (("C", lambda: self._review_key("confirmed")), ("X", lambda: self._review_key("rejected")),
                           ("N", self.select_next_review_event)):
            shortcut = QShortcut(QKeySequence(keys), review_page)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)
        self.scoring_table = QTableWidget(0, 8)
        self.scoring_table.setHorizontalHeaderLabels(["Time", "Team", "Robot alliance", "Points to", "Event type", "Points", "Confidence", "Status"])
        self.scoring_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.scoring_table.cellDoubleClicked.connect(self.jump_to_event)
        scoring_page = QWidget(); scoring_page.setObjectName("Page"); scoring_layout = QVBoxLayout(scoring_page)
        scoring_layout.setContentsMargins(0, 0, 0, 0)
        self.add_event_btn = make_button("Add event at current video time", "outline", icon=VisionIcon.PLUS)
        scoring_card = VisionCard(title="All events"); scoring_card.count_label.setText("Double-click to seek the video")
        scoring_card.add_action(self.add_event_btn)
        scoring_card.body.setContentsMargins(0, 0, 0, 0); scoring_card.body.addWidget(self.scoring_table)
        scoring_layout.addWidget(scoring_card, 1)
        self.tabs.addTab(scoring_page, "Scoring Timeline")
        self.clip_list = QListWidget(); self.clip_list.itemDoubleClicked.connect(self.preview_selected_clip)
        self.clip_list.setIconSize(QSize(120, 68)); self.clip_list.setSpacing(2); self.clip_list.setAccessibleName("Highlight clips")
        clips_page = QWidget(); clips_page.setObjectName("Page"); clips_layout = QVBoxLayout(clips_page)
        clips_layout.setContentsMargins(0, 0, 0, 0); clips_layout.setSpacing(12)
        self.generate_clips_btn = make_button("Generate highlight clips", "primary", icon=VisionIcon.CLAPPERBOARD)
        self.generate_clips_btn.setToolTip("Cut a short clip around every scoring candidate that is not rejected")
        self.preview_clip_btn = make_button("Preview selected clip", "outline")
        self.clip_export_btn = make_button("Export selected clip", "outline")
        clips_controls = QHBoxLayout(); clips_controls.addWidget(self.preview_clip_btn); clips_controls.addWidget(self.clip_export_btn); clips_controls.addStretch(1); clips_controls.addWidget(self.generate_clips_btn)
        clips_layout.addLayout(clips_controls); clips_layout.addWidget(self.clip_list, 1); self.tabs.addTab(clips_page, "Highlights")
        export_page = QWidget(); export_page.setObjectName("Page"); export_layout = QVBoxLayout(export_page)
        export_layout.setContentsMargins(0, 0, 8, 0); export_layout.setSpacing(12)
        self.export_gate = Callout("", "pending", icon=VisionIcon.LOCK)
        self.export_gate.setAccessibleName("Score and export gate")
        self.export_gate.set_action("Open review queue", lambda: self._go_to_tab(3))
        self.export_gate.hide()
        export_layout.addWidget(self.export_gate)
        self.official_red = QLineEdit(); self.official_blue = QLineEdit(); self.official_red.setPlaceholderText("Optional"); self.official_blue.setPlaceholderText("Optional")
        self.official_red.setAccessibleName("Scoreboard / official red total"); self.official_blue.setAccessibleName("Scoreboard / official blue total")
        score_box = VisionCard(title="Official score"); score_layout = score_box.body
        official_row = QHBoxLayout(); official_row.addWidget(QLabel("Scoreboard / official red total")); official_row.addWidget(self.official_red); official_row.addSpacing(16); official_row.addWidget(QLabel("Scoreboard / official blue total")); official_row.addWidget(self.official_blue)
        score_layout.addLayout(official_row)
        self.read_scoreboard_btn = make_button("Read final scoreboard from video", "outline")
        self.use_ocr_btn = make_button("Use OCR reading in score comparison", "outline")
        self.use_ocr_btn.setEnabled(False)
        self.scoreboard_ocr_status = _label("Seek to the final results screen, then draw tight red and blue score ROIs in the Processing queue. OCR proposes a multi-frame reading for your review.", tone="info", wrap=True)
        self.scoreboard_ocr_status.setAccessibleName("Scoreboard OCR status")
        ocr_row = QHBoxLayout(); ocr_row.addWidget(self.read_scoreboard_btn); ocr_row.addWidget(self.use_ocr_btn); ocr_row.addStretch(1)
        score_layout.addLayout(ocr_row); score_layout.addWidget(self.scoreboard_ocr_status)
        self.read_live_score_btn = make_button("Read live score overlay", "outline")
        self.read_live_score_btn.setToolTip("Read the FTC Live overlay through the match and add its HIVE TIPS, foul credits "
                                            "and other score changes to Review as flagged events.")
        self.live_score_status = _label("The live overlay gives each alliance's score changes with their time. Events are "
                                        "added to Review flagged, with no robot: choose the robot only if the video shows it.",
                                        tone="info", wrap=True)
        self.live_score_status.setAccessibleName("Live score overlay status")
        live_row = QHBoxLayout(); live_row.addWidget(self.read_live_score_btn); live_row.addStretch(1)
        score_layout.addLayout(live_row); score_layout.addWidget(self.live_score_status)
        self.score_compare = _label("Video totals include confirmed events only.", tone="info", wrap=True)
        self.score_compare.setAccessibleName("Score comparison")
        score_layout.addWidget(self.score_compare)
        export_layout.addWidget(score_box)
        export_layout.addWidget(self._build_ruling_box())
        rp_box = VisionCard(title="Ranking Point thresholds"); rp_layout = rp_box.body
        rp_row = QHBoxLayout()
        self.swarm_threshold = QSpinBox(); self.swarm_threshold.setRange(0, 999); self.swarm_threshold.setValue(16)
        self.pollinator_1_threshold = QSpinBox(); self.pollinator_1_threshold.setRange(0, 99); self.pollinator_1_threshold.setValue(4)
        self.pollinator_2_threshold = QSpinBox(); self.pollinator_2_threshold.setRange(0, 99); self.pollinator_2_threshold.setValue(7)
        for text, spin in (("SWARM threshold", self.swarm_threshold), ("POLLINATOR 1 tips", self.pollinator_1_threshold), ("POLLINATOR 2 tips", self.pollinator_2_threshold)):
            spin.setAccessibleName(text); rp_row.addWidget(QLabel(text)); rp_row.addWidget(spin); rp_row.addSpacing(12)
        rp_row.addStretch(1)
        rp_layout.addLayout(rp_row)
        self.ranking_summary = _label("Ranking Points follow the selected event thresholds.", wrap=True); rp_layout.addWidget(self.ranking_summary)
        export_layout.addWidget(rp_box)
        self.csv_export_btn = make_button("Export statistics CSV", "outline"); self.json_export_btn = make_button("Export Scout JSON", "primary", icon=VisionIcon.FILE_OUTPUT)
        self.photos_export_btn = make_button("Export robot photos", "outline")
        self.files_box = VisionCard(title="Export files"); export_row = QHBoxLayout(); self.files_box.body.addLayout(export_row)
        export_row.addWidget(self.csv_export_btn); export_row.addWidget(self.photos_export_btn); export_row.addStretch(1); export_row.addWidget(self.json_export_btn)
        export_layout.addWidget(self.files_box); export_layout.addStretch(1)
        self.tabs.addTab(self._scroll_page(export_page), "Export")
        # Settings (docs/DESIGN.md "Brand pass: as built"): plain words, short forms, the font picker and the optional
        # Control Scout account. The page puts its controls on the window under the names used below.
        self.account = AccountController(parent=self)
        settings_page = settings_page_module.build(self, shortcuts_html())
        self.settings_dialog = self._build_settings_dialog(self._scroll_page(settings_page))
        # Settings opens as a window from the top bar; the tab only points there.
        self.tabs.addTab(widgets.EmptyState("Settings open in their own window", "Use Settings in the top bar, or Ctrl+,.",
                                            "Open settings", self.open_settings, primary=False), "Settings")
        rules_page = QWidget(); rules_page.setObjectName("Page"); rules_layout = QVBoxLayout(rules_page)
        rules_layout.setContentsMargins(0, 0, 0, 0)
        self.rules_browser = QTextBrowser(); self.rules_browser.setOpenExternalLinks(True)
        self.rules_browser.setMarkdown(self.build_rules_reference())
        rules_layout.addWidget(self.rules_browser); self.tabs.addTab(rules_page, "BIOBUZZ Rules")
        for table in (self.cycles_table, self.stats_table, self.review_table, self.scoring_table):
            table.setAlternatingRowColors(True)
            table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setShowGrid(False)
            table.verticalHeader().setVisible(False)
            table.verticalHeader().setDefaultSectionSize(30)
        for table in (self.review_table, self.scoring_table):
            table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for table in (self.cycles_table, self.stats_table, self.review_table, self.scoring_table):
            style_table(table)
        for table, name in ((self.cycles_table, "Zone-trip cycles"), (self.stats_table, "Per-robot statistics"),
                            (self.review_table, "Review queue"), (self.scoring_table, "Scoring timeline")):
            table.setAccessibleName(name)
        self.home_page = HomePage()
        self.projects_page = ProjectsPage()
        self.wizard = NewProjectWizard(self.model_store, lambda: self._wizard_names, self._default_project_folder)
        self.tabs.addTab(self.home_page, "Home")
        self.tabs.addTab(self.projects_page, "Projects")
        self.tabs.addTab(self.wizard, "New project")
        self.tabs.addTab(widgets.PlannedPage(
            "Datasets", "Labelled frames, the train / validation / holdout split and class balance will live here.",
            "Not available in this build yet. Training data stays where the training scripts keep it."), "Datasets")
        self.tabs.addTab(widgets.PlannedPage(
            "Models", "Compare trained model versions and choose the one new projects use.",
            "Not available in this build yet. You can add a model file in the New project wizard today.",
            "New project", self.show_new_project_wizard), "Models")
        self.import_page = ImportPage()
        self.splitter_page = SplitterPage(lambda: self.ffmpeg_path_edit.text().strip() or None)
        self.calibrate_page = CalibratePage()
        self.identity_page = IdentityPage()
        self.tabs.addTab(self.import_page, "Import videos")
        self.tabs.addTab(self.splitter_page, "Livestream splitter")
        self.tabs.addTab(self.calibrate_page, "Calibrate field")
        self.tabs.addTab(self.identity_page, "Robots")
        self.results_page = MatchResultsPage()
        self.field_map_page = FieldMapPage()
        self.tabs.addTab(self.results_page, "Match results")
        self.tabs.addTab(self.field_map_page, "Field map")
        self.analysis_result = None
        self.robot_info: dict = {}   # the user's robot alliances and team numbers for the loaded analysis
        self.shot_fixes: dict = {}   # the user's fixes to its shots (app/shot_fixes.py)
        self._analysis_active = False
        self._analysis_worker = None
        self._analysis_thread = None
        self._shot_frame = None
        self._download_active = False
        self._download_worker = None
        self._download_thread = None
        self._analysis_models = None  # tests: stub models for the analysis a download or recording starts
        self.analyze_page = AnalyzeVideoPage()
        # Recordings go into the open project, or a shared folder until the project is made for them.
        self.record_page = RecordPage(lambda: self.project_dir() or self._default_project_folder("Recordings"))
        self.tabs.addTab(self.analyze_page, "Analyse video")
        self.tabs.addTab(self.record_page, "Record")
        self.tabs.tabBar().hide()
        self.tabs.setDocumentMode(True)
        # Overview pages get the wash and the readable width; forms and text pages the readable width only
        # (ui/page.py). Pages whose top is a video, a canvas or a wide table keep the full width and no wash.
        # Match results is the overview of an analysed video; Analyse video, Field map and Record keep to the readable
        # width (their video and frames scale down inside it) without the wash.
        for overview_page in (self.home_page, self.projects_page, self.tabs.widget(MODELS_TAB), self.results_page):
            page_traits.overview(overview_page)
        for readable_page in (self.wizard, self.tabs.widget(DATASETS_TAB), self.tabs.widget(SETTINGS_TAB), rules_page,
                              self.analyze_page, self.field_map_page, self.record_page):
            page_traits.readable(readable_page)
        self._build_shell()
        self.tabs.currentChanged.connect(self._tab_changed)

        self.project_btn.clicked.connect(self.show_new_project_wizard)
        self.home_page.new_project.connect(self.show_new_project_wizard)
        self.home_page.analyse.connect(lambda: self._go_to_tab(ANALYZE_TAB))
        self.home_page.resume.connect(lambda: self.open_library_project(self.library.last()))
        self.home_page.open_project.connect(self.open_library_project)
        self.home_page.open_processing.connect(lambda: self._go_to_tab(1))
        self.projects_page.open_project.connect(self.open_library_project)
        self.projects_page.new_project.connect(self.show_new_project_wizard)
        self.projects_page.duplicate.connect(self.duplicate_project_file)
        self.projects_page.archive.connect(self.set_project_archived)
        self.projects_page.delete.connect(self.delete_project_file)
        self.projects_page.export_db.connect(self.export_project_db)
        self.projects_page.locate.connect(self.locate_project_file)
        self.projects_page.forget.connect(self.forget_project_file)
        self.wizard.created.connect(self._wizard_created)
        self.wizard.cancelled.connect(lambda: self.tabs.setCurrentIndex(HOME_TAB))
        self.wizard.open_models.connect(lambda: self._go_to_tab(MODELS_TAB))
        self.tabs.currentChanged.connect(self._page_shown)
        for page in (self.import_page, self.splitter_page, self.calibrate_page, self.identity_page):
            page.new_project.connect(self.show_new_project_wizard)
        self.import_page.imported.connect(self._videos_added)
        self.import_page.open_splitter.connect(self.open_in_splitter)
        self.import_page.open_calibrate.connect(self.open_in_calibrate)
        self.import_page.open_identity.connect(self.open_in_identity)
        self.import_page.download_link.connect(self.download_and_analyse)
        self.splitter_page.clips_created.connect(self._videos_added)
        self.splitter_page.open_calibrate.connect(lambda: self.tabs.setCurrentIndex(CALIBRATE_TAB))
        self.calibrate_page.saved.connect(self._setup_saved)
        self.calibrate_page.continue_identity.connect(self.open_in_identity)
        self.identity_page.saved.connect(self._setup_saved)
        self.identity_page.continue_processing.connect(self._continue_to_processing)
        self.open_project_btn.clicked.connect(self.open_project)
        self.queue.match_chosen.connect(self.load_saved_video_id)
        self.queue.add_videos.connect(self._add_videos)
        self.add_videos_btn.clicked.connect(self._add_videos)
        self.results_page.open_queue.connect(lambda: self._go_to_tab(QUEUE_TAB))
        self.results_page.open_projects.connect(lambda: self._go_to_tab(PROJECTS_TAB))
        self.results_page.open_analyse.connect(lambda: self._go_to_tab(ANALYZE_TAB))
        self.results_page.analysis.robot_info_changed.connect(self._robot_info_changed)
        self.results_page.analysis.shot_fix.connect(self._shot_fixed)
        self.results_page.analysis.export_csv.connect(lambda: self.export_analysis_csv())
        self.results_page.open_review.connect(lambda: self._go_to_tab(3))
        self.results_page.open_timeline.connect(lambda: self._go_to_tab(4))
        self.results_page.export_scout.connect(self.export_json)
        self.field_map_page.open_queue.connect(lambda: self._go_to_tab(ANALYZE_TAB))
        self.field_map_page.corners_saved.connect(self._field_corners_saved)
        self.field_map_page.download_field_model.connect(self.start_field_model_download)
        self.analyze_page.choose_video.connect(self.choose_analysis_video)
        self.analyze_page.file_dropped.connect(self.analyse_file)
        self.analyze_page.model_ready.connect(self._model_ready)
        self.analyze_page.model_changed.connect(self._refresh_top_bar)
        self.analyze_page.download_models.connect(self.start_model_download)
        self.analyze_page.cancel_model_download.connect(self.cancel_model_download)
        self.analyze_page.analyze.connect(lambda: self.start_analysis())
        self.analyze_page.download.connect(self.start_download)
        self.analyze_page.cancel.connect(self.cancel_analysis)
        self.analyze_page.open_projects.connect(lambda: self._go_to_tab(PROJECTS_TAB))
        self.analyze_page.open_results.connect(lambda: self._go_to_tab(RESULTS_TAB))
        self.analyze_page.record.connect(lambda: self._go_to_tab(RECORD_TAB))
        self.record_page.open_projects.connect(lambda: self._go_to_tab(PROJECTS_TAB))
        self.record_page.recorded.connect(self._recorded)
        self.results_page.analysis.frame_at = self._analysis_frame
        self.video_btn.clicked.connect(self.import_video)
        self.load_video_btn.clicked.connect(self.load_saved_video)
        self.corner_btn.clicked.connect(self.select_corner)
        self.robot_btn.clicked.connect(self.seed_robot)
        self.zone_btn.clicked.connect(self.start_zone_drawing)
        self.goal_roi_btn.clicked.connect(self.start_roi_drawing)
        self.red_score_roi_btn.clicked.connect(lambda: self.start_named_roi_drawing("scoreboard_red_roi"))
        self.blue_score_roi_btn.clicked.connect(lambda: self.start_named_roi_drawing("scoreboard_blue_roi"))
        self.zone_remove_btn.clicked.connect(self.remove_selected_zone)
        self.reuse_calibration_btn.clicked.connect(self.reuse_calibration)
        self.process_btn.clicked.connect(self.process)
        self.cancel_btn.clicked.connect(self.cancel_process)
        self.canvas.clicked.connect(self.canvas_click)
        self.canvas.finished.connect(self.finish_roi)
        self.field_map.clicked.connect(self.zone_map_click)
        self.field_map.finished.connect(self.finish_zone)
        self.slider.valueChanged.connect(self.seek)
        self.confirm_btn.clicked.connect(lambda: self.review_selected("confirmed"))
        self.reject_btn.clicked.connect(lambda: self.review_selected("rejected"))
        self.review_type.currentIndexChanged.connect(self.review_type_changed)
        self.review_robot.currentIndexChanged.connect(self.review_type_changed)
        self.review_table.currentCellChanged.connect(self.load_review_selection)
        self.add_event_btn.clicked.connect(self.add_manual_event)
        self.generate_clips_btn.clicked.connect(self.generate_clips)
        self.preview_clip_btn.clicked.connect(self.preview_selected_clip)
        self.clip_export_btn.clicked.connect(self.export_selected_clip)
        self.csv_export_btn.clicked.connect(self.export_csv)
        self.json_export_btn.clicked.connect(self.export_json)
        self.photos_export_btn.clicked.connect(self.export_photos)
        self.read_scoreboard_btn.clicked.connect(self.start_scoreboard_ocr)
        self.read_live_score_btn.clicked.connect(self.start_live_score)
        self.use_ocr_btn.clicked.connect(self.apply_scoreboard_ocr)
        self.official_red.textChanged.connect(self.update_score_comparison)
        self.official_blue.textChanged.connect(self.update_score_comparison)
        self.review_alliance.currentIndexChanged.connect(self.update_score_comparison)
        self.official_red.editingFinished.connect(self.save_official_scores)
        self.official_blue.editingFinished.connect(self.save_official_scores)
        self.match_type_combo.currentIndexChanged.connect(self.match_type_changed)
        for control in (self.disq_red, self.disq_blue, self.match_final_check):
            control.toggled.connect(self.save_match_ruling)
        self.ruling_combo.currentIndexChanged.connect(self.save_match_ruling)
        self.swarm_threshold.editingFinished.connect(self.save_official_scores); self.pollinator_1_threshold.editingFinished.connect(self.save_official_scores); self.pollinator_2_threshold.editingFinished.connect(self.save_official_scores)
        self.swarm_threshold.valueChanged.connect(self.update_score_comparison); self.pollinator_1_threshold.valueChanged.connect(self.update_score_comparison); self.pollinator_2_threshold.valueChanged.connect(self.update_score_comparison)
        self.settings_save_btn.clicked.connect(self.save_settings)
        self.model_browse_btn.clicked.connect(self.browse_model)
        self.reid_browse_btn.clicked.connect(self.browse_reid)
        self.ffmpeg_browse_btn.clicked.connect(self.browse_ffmpeg)
        self.theme_combo.currentIndexChanged.connect(self.theme_changed)
        self.font_combo.currentIndexChanged.connect(self.font_changed)
        self.text_size_slider.valueChanged.connect(self.text_size_changed)
        self.text_size_slider.sliderMoved.connect(lambda px: settings_page_module.refresh_preview(self, px))
        self.font_reset_btn.clicked.connect(self.reset_font)
        self.account.changed.connect(self._refresh_account_pill)
        self.account.failed.connect(lambda message: self.notify(message, "info"))
        self.motion_combo.currentIndexChanged.connect(self.motion_changed)
        try:
            QApplication.instance().styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        except AttributeError:  # Qt older than 6.5 has no colour-scheme hint.
            pass
        self.timer = QTimer(self); self.timer.setInterval(100); self.timer.timeout.connect(self.refresh_video)
        self._mode = None
        self._worker = None
        self._thread = None
        self._processing_active = False
        self._ocr_worker = None
        self._ocr_thread = None
        self._ocr_active = False
        self._live_worker = None
        self._live_thread = None
        self._live_active = False
        self._live_video_id = None
        self.scoreboard_ocr = None
        # No video is loaded yet, so there are no results to show.
        self._set_results_enabled(False)
        self.tabs.setCurrentIndex(HOME_TAB)
        self._tab_changed(self.tabs.currentIndex())
        self._refresh_workflow()
        self.refresh_dashboard()

    # ----- Shell: sidebar navigation, page header, theme -----

    def _build_frame(self):
        """The FluentWindow frame: our title bar across the full width, the sidebar below it, no Mica."""
        self.setMicaEffectEnabled(False)  # the window paints bg itself; Mica would tint it on Windows 11
        self.setTitleBar(VisionTitleBar(self))
        # FluentWindow raised its own (now replaced) title bar on display-mode changes.
        self.navigationInterface.displayModeChanged.disconnect()
        self.navigationInterface.displayModeChanged.connect(self.titleBar.raise_)
        self.hBoxLayout.setContentsMargins(0, tokens.SIZE["title_bar"], 0, 0)
        self.widgetLayout.setContentsMargins(0, 0, 0, 0)

    def resizeEvent(self, event):
        # FluentWindow starts its title bar right of a 48px sidebar; ours spans the window, the sidebar below it.
        self.titleBar.move(0, 0)
        self.titleBar.resize(self.width(), self.titleBar.height())
        if getattr(self, "welcome", None) is not None:
            self.welcome.setGeometry(self.rect())

    def _build_shell(self):
        """Sidebar navigation, the title bar's breadcrumb and pills, and the page header over the page stack."""
        self._build_navigation()
        self._build_title_bar()
        content = QWidget(); content.setObjectName("Page"); content_layout = QVBoxLayout(content)
        content.setProperty("isStackedTransparent", True)
        content_layout.setContentsMargins(tokens.SIZE["page_pad_x"], tokens.SIZE["page_pad_top"],
                                          tokens.SIZE["page_pad_x"], tokens.SIZE["page_pad_bottom"])
        content_layout.setSpacing(0)
        # The wash (overview pages) under everything else on the page area; the header and the page sit in a column
        # that stops at the readable width on overview and form pages (ui/page.py), and spans the window elsewhere.
        self._page_policies: dict[int, QSizePolicy] = {}
        self.wash = WashLayer(content)
        self.page_column = QWidget(); self.page_column.setObjectName("PageColumn")
        self.page_column.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        column = QVBoxLayout(self.page_column); column.setContentsMargins(0, 0, 0, 0); column.setSpacing(12)
        self.page_title = QLabel(""); self.page_title.setObjectName("PageTitle")
        self.page_context = QLabel(""); self.page_context.setObjectName("PageContext")
        self.page_context.setWordWrap(True)
        text_box = QWidget(); text_box.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        text = QVBoxLayout(text_box); text.setContentsMargins(0, 0, 0, 0); text.setSpacing(2)
        text.addWidget(self.page_title); text.addWidget(self.page_context)
        # The page's own actions sit on the right of the header, bottom-aligned with the sentence; primary rightmost.
        # On a narrow window they move under the sentence instead of squeezing it (docs/DESIGN.md "Responsive").
        self.page_header = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignBottom, stack_spacing=8)
        self.page_header.add(text_box, 1)
        self.page_actions = {QUEUE_TAB: self.queue_actions, RESULTS_TAB: self.results_page.actions,
                             ANALYZE_TAB: self.analyze_page.actions, RECORD_TAB: self.record_page.actions}
        for actions in self.page_actions.values():
            self.page_header.add(actions)
            actions.hide()
        column.addWidget(responsive_holder(self.page_header))
        # The pages scroll down, never sideways: a page taller than a small window scrolls as a whole, and every
        # page fits the width of the smallest window.
        self.page_scroll = QScrollArea(); self.page_scroll.setObjectName("PageScroll")
        self.page_scroll.setWidgetResizable(True)
        self.page_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.page_scroll.viewport().setAutoFillBackground(False)
        self.page_scroll.setStyleSheet("QScrollArea#PageScroll { background: transparent; border: none; }")
        self.page_scroll.setWidget(self.tabs)
        column.addWidget(self.page_scroll, 1)
        row = QHBoxLayout(); row.setContentsMargins(0, 0, 0, 0); row.setSpacing(0)
        row.addWidget(self.page_column, 1)
        row.addStretch(0)
        content_layout.addLayout(row, 1)
        self.stackedWidget.addWidget(content)
        self._updateStackedBackground()
        for keys, slot in (("Ctrl+N", self.show_new_project_wizard), ("Ctrl+O", self.open_project),
                           ("Ctrl+,", self.open_settings), ("F1", self.show_shortcuts), ("Ctrl+K", self.focus_search)):
            QShortcut(QKeySequence(keys), self).activated.connect(slot)
        self._style_shell()

    def _build_navigation(self):
        nav = self.navigationInterface
        nav.setMenuButtonVisible(False)
        nav.setReturnButtonVisible(False)
        nav.setExpandWidth(tokens.SIZE["sidebar"])
        nav.setMinimumExpandWidth(SIDEBAR_COMPACT_BELOW)
        nav.setAccessibleName("Sections")
        nav.panel.scrollLayout.setSpacing(2)
        self.nav_items: dict[int, NavItem] = {}
        self.nav_headers: list[NavHeader] = []
        self._nav_labels: dict[int, str] = {}
        self._nav_tooltips: dict[int, str] = {}
        self._nav_shortcuts: dict[int, str] = {}
        self._nav_badges: dict[int, object] = {}
        self._review_pending = 0
        shortcut_number = 0
        for key, text, icon in NAV_ENTRIES:
            if key == "advanced":
                self.advanced_toggle = NavGroupToggle(text)
                self.advanced_toggle.setToolTip("Setup, review, training and the other expert pages")
                nav.addWidget("group-advanced", self.advanced_toggle, position=NavigationItemPosition.SCROLL)
                self.advanced_toggle.toggled.connect(self._advanced_toggled)
                continue
            item = NavItem(icon, text)
            nav.addWidget(f"page-{key}", item, onClick=lambda *_, index=key: self._nav_clicked(index),
                          position=NavigationItemPosition.SCROLL)
            shortcut_number += 1
            if shortcut_number <= 9:
                self._nav_shortcuts[key] = f"Ctrl+{shortcut_number}"
                shortcut = QShortcut(QKeySequence(self._nav_shortcuts[key]), self)
                shortcut.activated.connect(lambda index=key: self._go_to_tab(index))
            self._nav_tooltips[key] = f"{text} ({self._nav_shortcuts[key]})" if key in self._nav_shortcuts else text
            # Fluent's own navigation tooltip shows only while the sidebar is compact; this one always shows, so
            # the shortcut and "what unlocks it" can be read on the expanded sidebar too.
            item.setToolTip(self._nav_tooltips[key])
            item.installEventFilter(ToolTipFilter(item, tokens.DURATION_MS["tooltip"], ToolTipPosition.RIGHT))
            self.nav_items[key] = item
            self._nav_labels[key] = text
        self.advanced_toggle.set_open(theme.settings().value(ADVANCED_SETTING, False, type=bool), emit=False)
        self._show_advanced(self.advanced_toggle.is_open())
        if self.width() >= SIDEBAR_COMPACT_BELOW:
            nav.expand(useAni=False)

    def _show_advanced(self, open_: bool):
        for key in ADVANCED_TABS:
            self.nav_items[key].setVisible(open_)

    def _advanced_toggled(self, open_: bool):
        """The Advanced group opened or closed by its row: shown or hidden, and remembered."""
        self._show_advanced(open_)
        try:
            theme.settings().setValue(ADVANCED_SETTING, open_)
        except Exception:  # settings that cannot be written still work for this session
            pass

    def _build_title_bar(self):
        bar = self.titleBar
        self.breadcrumb = VisionBreadcrumbBar(bar)
        self.breadcrumb.setObjectName("Breadcrumb")
        self.breadcrumb.setAccessibleName("Location")
        self.breadcrumb.currentItemChanged.connect(self._breadcrumb_clicked)
        bar.add_left(self.breadcrumb, stretch=1)
        self.status_progress = ProgressBar(bar)
        self.status_progress.setRange(0, 100)
        self.status_progress.setFixedSize(140, tokens.SIZE["progress_inline"])
        self.status_progress.setAccessibleName("Processing progress")
        self.status_progress.hide()
        self.top_model = TitlePill(clickable=True)
        self.top_model.setAccessibleName("Detector model")
        self.top_model.clicked.connect(lambda: self._go_to_tab(MODELS_TAB))
        # The account pill: "Local only" (lock) with no account, the username (initials) once one is linked.
        # Clicking it opens Settings, where the account is.
        self.top_scout = TitlePill("Local only", icon=VisionIcon.LOCK, clickable=True)
        self.top_scout.clicked.connect(self.open_settings)
        self._refresh_account_pill()
        self.top_search = SearchLineEdit()
        self.top_search.setPlaceholderText("Search projects")
        self.top_search.setAccessibleName("Search projects")
        self.top_search.setFixedWidth(240)
        self.top_search.setClearButtonEnabled(True)
        # The search field per "Inputs" (style_input: surface_3, line_strong, the accent edge on focus and the
        # keyboard focus ring), with the Ctrl K hint inside as a kbd.
        style_input(self.top_search)
        self.top_search_hint = Kbd("Ctrl K", self.top_search)
        self.top_search_hint.setObjectName("SearchHint")
        self.top_search.hBoxLayout.insertWidget(0, self.top_search_hint, 0, Qt.AlignmentFlag.AlignVCenter)
        self.top_search.textChanged.connect(lambda text: self.top_search_hint.setVisible(not text))
        self.top_search.returnPressed.connect(self._search_projects)
        self.top_search.searchSignal.connect(lambda *_: self._search_projects())
        self.settings_btn = VisionIconButton(VisionIcon.SETTINGS)
        self.settings_btn.setToolTip("Settings (Ctrl+,)")
        self.settings_btn.setAccessibleName("Settings")
        self.settings_btn.clicked.connect(self.open_settings)
        # On a narrow window the search field gives way to this button, which opens the Projects search.
        self.search_btn = VisionIconButton(VisionIcon.SEARCH)
        self.search_btn.setToolTip("Search projects (Ctrl+K)")
        self.search_btn.setAccessibleName("Search projects")
        self.search_btn.clicked.connect(self.focus_search)
        for widget in (self.top_model, self.top_scout, self.settings_btn, self.search_btn):
            widget.installEventFilter(ToolTipFilter(widget, tokens.DURATION_MS["tooltip"], ToolTipPosition.BOTTOM))
        for widget in (self.status_progress, self.top_model, self.top_scout, self.top_search, self.search_btn,
                       self.settings_btn):
            bar.add_right(widget)
        # The breadcrumb hides its leading parts behind "…" rather than pushing the right side over.
        self.breadcrumb.setMinimumWidth(96)
        bar.set_collapsible(self.top_search, self.search_btn, [self.top_model, self.top_scout])

    def _refresh_account_pill(self):
        """The title bar's account pill follows the account: "Local only", "Signing in..." or the username."""
        account, state = self.account.account(), self.account.state()
        if state == "signed_in" and account is not None:
            self.top_scout.set_content("", account.username)
            self.top_scout.set_avatar(account.initials())
            self.top_scout.setAccessibleName(f"Signed in as {account.username}")
            self.top_scout.setToolTip(f"Signed in to Control Scout as {account.username}. Your projects stay on "
                                      "this computer.")
        else:
            self.top_scout.set_avatar(None, VisionIcon.LOCK)
            self.top_scout.set_content("Signing in\u2026" if state == "signing_in" else "Local only")
            self.top_scout.setAccessibleName("Local only")
            self.top_scout.setToolTip("Nothing leaves this computer")

    def maybe_show_welcome(self) -> bool:
        """Show the first-run welcome once per computer. Returns whether it is showing."""
        if self.account.store.welcome_seen() or self.account.state() == "signed_in":
            return False
        self.welcome = WelcomeScreen(self.account, self)
        self.welcome.done.connect(self._welcome_done)
        self.welcome.setGeometry(self.rect())
        self.welcome.show()
        self.welcome.raise_()
        self.welcome.setFocus()
        return True

    def _welcome_done(self):
        self.account.store.set_welcome_seen()
        welcome, self.welcome = self.welcome, None
        if welcome is not None:
            if self.account.state() == "signing_in":
                self.account.cancel()
            welcome.hide()
            welcome.deleteLater()

    def _style_shell(self):
        """Re-read the palette into the shell: window background, sidebar, title bar, badges, search hint."""
        t = self._tokens
        # Fluent paints the window in its light or its dark colour, and Dark and Dim are both Fluent's dark theme:
        # the dark colour is the active dark palette's bg (Dark's while Light is showing).
        dark = t if t.name != "light" else tokens.DARK
        self.setCustomBackgroundColor(QColor(tokens.LIGHT.bg), QColor(dark.bg))
        panel_qss = (f"NavigationPanel[menu=false] {{ background-color: {t.surface_1}; border: none;"
                     f" border-right: 1px solid {t.line}; border-radius: 0px; }}\n"
                     f"NavigationPanel[menu=true] {{ background-color: {t.surface_2}; border: 1px solid {t.line_strong};"
                     f" border-left: none; border-radius: 0px; border-top-right-radius: 12px;"
                     f" border-bottom-right-radius: 12px; }}")
        setCustomStyleSheet(self.navigationInterface.panel, panel_qss, panel_qss)
        self.titleBar.refresh()
        self.breadcrumb.setFont(ui_theme.body())
        for item in self.nav_items.values():
            item.setFont(ui_theme.body())
            item.update()
        for header in self.nav_headers:
            header.setFont(ui_theme.caption())
            header.update()
        for badge in self._nav_badges.values():
            style_count_badge(badge, badge.property("tone"))
        for pill in (self.top_model, self.top_scout):
            pill.set_content(pill.label(), pill.value(), pill.dot())
        self.navigationInterface.setIndicatorAnimationEnabled(not theme.reduces_motion(self._motion))
        self.wash.set_reduced_motion(theme.reduces_motion(self._motion))
        self.update()

    # ----- Shell: toasts, breadcrumb, sidebar state -----

    def notify(self, text: str, tone: str = "info"):
        """Tell the user something that used to go to the status bar: a toast at the bottom right.

        Success and information hide after 4 s; an error stays until it is dismissed (docs/DESIGN.md "toasts").
        The newest message replaces the previous one, so step-by-step instructions don't pile up."""
        self.last_message = text
        if not self.isVisible():
            return
        if self._toast is not None:
            try:
                self._toast.close()
            except RuntimeError:  # already closed and deleted
                pass
        self._toast = toast(self, text, tone)

    def focus_search(self):
        if self.top_search.isHidden():
            # A narrow window has no room for the field: the Projects page's own search takes its place.
            self._go_to_tab(PROJECTS_TAB)
            self.projects_page.search.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.projects_page.search.selectAll()
            return
        self.top_search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.top_search.selectAll()

    def _refresh_breadcrumb(self):
        """Project › Match › Page. With no project open the first part says so (the status bar used to)."""
        bar = self.breadcrumb
        bar.blockSignals(True)
        try:
            bar.clear()
            bar.addItem("project", self._project_name or "No project open")
            if self.video_path is not None:
                bar.addItem("match", self.match_label())
            bar.addItem("page", self.page_title.text())
        finally:
            bar.blockSignals(False)
        bar.updateGeometry()
        project = bar.item("project")
        if project is not None:
            project.setToolTip(self._breadcrumb_tooltip)

    def match_label(self) -> str | None:
        """The loaded match as people say it: its match number ("Q-12") when the project has one, else the file name."""
        if self.video_path is None:
            return None
        if self.db and self.video_id is not None:
            try:
                row = self.db.connection.execute("SELECT match_number FROM videos WHERE id=?", (self.video_id,)).fetchone()
            except (sqlite3.Error, AttributeError, TypeError):
                row = None
            if row is not None and row[0]:
                return str(row[0])
        return self.video_path.stem

    def breadcrumb_parts(self) -> list[str]:
        return [item.text for item in self.breadcrumb.items]

    def _breadcrumb_clicked(self, route_key: str):
        """The project part opens the current project's page, the match part its setup page."""
        if route_key == "project":
            self._go_to_tab(0 if self.db is not None else HOME_TAB)
        elif route_key == "match":
            self._go_to_tab(1)
        self._refresh_breadcrumb()  # clicking a part drops the parts after it; put them back

    def _show_processing(self, active: bool):
        """The title bar's inline progress bar, the neutral count pill on the Processing queue, and Cancel."""
        self.wash.set_busy(active)  # the machine is working: the wash holds still
        self.status_progress.setVisible(active)
        self._set_nav_badge(QUEUE_TAB, "1" if active else None, "neutral")
        self.cancel_btn.setVisible(active)
        self.process_btn.setEnabled(not active)

    def _set_nav_badge(self, key: int, text: str | None, tone: str):
        badge = self._nav_badges.pop(key, None)
        if badge is not None:
            badge.hide()
            badge.deleteLater()
        if text:
            self._nav_badges[key] = count_badge(self.nav_items[key], text, tone)

    def nav_badge_text(self, key: int) -> str | None:
        badge = self._nav_badges.get(key)
        return badge.text() if badge is not None else None

    def current_nav_key(self) -> int | None:
        item = self.navigationInterface.panel.currentItem()
        return next((key for key, widget in self.nav_items.items() if widget is item), None)

    def _build_settings_dialog(self, page: QWidget) -> QDialog:
        dialog = QDialog(self); dialog.setWindowTitle("Settings"); dialog.setModal(True)
        dialog.resize(780, 720)
        if isinstance(page, QScrollArea):
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout = QVBoxLayout(dialog); layout.setContentsMargins(20, 16, 20, 16)
        layout.addWidget(page, 1)
        buttons = QHBoxLayout(); buttons.addStretch(1)
        close = make_button("Close", "outline")
        close.clicked.connect(dialog.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        dialog.close_btn = close
        return dialog

    def keyPressEvent(self, event):
        # "?" opens the shortcuts only when no text field took the key, so "?" can still be typed.
        if event.text() == "?":
            self.show_shortcuts()
            return
        super().keyPressEvent(event)

    def open_settings(self):
        # 780 x 720, or less on a small screen: the dialog never opens taller or wider than the screen has room for.
        screen = self.screen().availableGeometry() if self.screen() is not None else None
        if screen is not None and not self.settings_dialog.isVisible():
            self.settings_dialog.resize(min(780, screen.width() - 32), min(720, screen.height() - 32))
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def show_shortcuts(self):
        box = QMessageBox(self); box.setWindowTitle("Keyboard shortcuts")
        box.setTextFormat(Qt.TextFormat.RichText); box.setText(shortcuts_html())
        box.setStandardButtons(QMessageBox.StandardButton.Close)
        box.open()

    def _search_projects(self):
        self.projects_page.search.setText(self.top_search.text())
        self._go_to_tab(PROJECTS_TAB)

    def _page_shown(self, index: int):
        if index in (HOME_TAB, PROJECTS_TAB):
            self.refresh_dashboard()
        elif index == IMPORT_TAB:
            self.import_page.refresh_project()
        elif index == CALIBRATE_TAB:
            self.calibrate_page.refresh_videos()
        elif index == IDENTITY_TAB:
            self.identity_page.refresh_videos()

    # ----- Match setup: import, livestream, calibrate, robots -----

    def _sync_setup_pages(self):
        """Give the setup pages the open project (or none)."""
        db, project_id = (self.db, self.project_id) if self.db is not None and self.project_id is not None else (None, None)
        pages = (self.import_page, self.splitter_page, self.calibrate_page, self.identity_page)
        try:
            folder = self.project_dir() if db is not None else None
            for page in pages:
                if page is self.splitter_page:
                    page.set_project(db, project_id, folder)
                else:
                    page.set_project(db, project_id)
        except (sqlite3.Error, TypeError, AttributeError, KeyError, ValueError) as exc:
            # A project the pages cannot read (ValueError: damaged calibration JSON) leaves them empty instead of breaking the window.
            for page in pages:
                if page is self.splitter_page:
                    page.set_project(None, None, None)
                else:
                    page.set_project(None, None)
            self._show_status(f"The setup pages could not read this project: {exc}", "danger")

    def setup_edits_allow_leaving(self) -> bool:
        """Ask before unsaved calibration or robots are lost by switching project."""
        for page in (getattr(self, "calibrate_page", None), getattr(self, "identity_page", None)):
            if page is not None and not page.confirm_discard():
                return False
        return True

    def _videos_added(self, video_ids):
        self.refresh_home()
        self.import_page.refresh_project()
        self.calibrate_page.refresh_videos()
        self.identity_page.refresh_videos()
        self._show_status(f"Added {len(video_ids)} video(s) to the project. Calibrate each one next.", "success")

    def open_in_splitter(self, path):
        self.tabs.setCurrentIndex(SPLITTER_TAB)
        self.splitter_page.open_source(Path(path))

    def open_in_calibrate(self, video_id: int):
        page = self.calibrate_page
        if page.video is None or int(page.video["id"]) != int(video_id):
            if not page.confirm_discard():
                return  # Cancel keeps the user where they were.
            page.load_video(int(video_id))
        self.tabs.setCurrentIndex(CALIBRATE_TAB)

    def open_in_identity(self, video_id: int):
        page = self.identity_page
        if page.video is None or int(page.video["id"]) != int(video_id):
            if not page.confirm_discard():
                return  # Cancel keeps the user where they were.
            page.load_video(int(video_id))
        self.tabs.setCurrentIndex(IDENTITY_TAB)

    def _setup_saved(self, video_id: int):
        """Calibration or robots changed in the database: reload them if that video is the one loaded."""
        self.import_page.refresh_project()
        if self.video_id is not None and int(self.video_id) == int(video_id) and not _video_switch_blocked_quietly(self):
            self.load_saved_video_id(int(video_id))
        else:
            self._refresh_workflow()

    def _continue_to_processing(self, video_id: int):
        if self.video_id is None or int(self.video_id) != int(video_id):
            self.load_saved_video_id(int(video_id))
        if self.video_id is None or int(self.video_id) != int(video_id):
            return  # A run is active (already explained): do not show another match's processing.
        self.tabs.setCurrentIndex(1)

    # ----- Projects: library, dashboard and the new project wizard -----

    def _library_names(self) -> set[str]:
        return {summary.display_name for summary in self.library.summaries()}

    @staticmethod
    def _default_project_folder(name: str) -> Path:
        return Path.home() / "Documents" / "Control Vision" / name

    def refresh_dashboard(self):
        summaries = self.library.summaries()
        active = self.model_store.active()
        processing = None
        if getattr(self, "_processing_active", False):
            video = self.video_path.name if self.video_path else "a match"
            processing = f"Processing {video}" + (f" in {self._project_name}" if self._project_name else "")
        self.home_page.refresh(summaries, project_library.home_stats(summaries), active, self.library.last(), processing)
        self.projects_page.refresh(summaries, active.name if active else None)
        self._refresh_top_bar()

    def _refresh_top_bar(self):
        """The title bar's model pill and the breadcrumb's project details (event, project file) tooltip."""
        details = None
        if self.db and self.project_id is not None:
            try:
                details = self.db.project_details(self.project_id)
            except (sqlite3.Error, AttributeError, TypeError):
                details = None
        details = details if isinstance(details, dict) else {}
        event = " · ".join(str(part) for part in (details.get("event_name"), details.get("event_code"),
                                                  details.get("event_date")) if part)
        path = getattr(self.db, "path", None) if self.db else None
        file_name = Path(path).name if isinstance(path, (str, Path)) else ""
        self._breadcrumb_tooltip = "\n".join(part for part in (event, file_name) if part)
        model = details.get("model_name")
        found = getattr(getattr(self, "analyze_page", None), "found", None)
        if model:
            self.top_model.set_content("Model", str(model), "success")
            self.top_model.setToolTip(f"Detector model {model}. Open Models")
        elif found is not None and found.detector:
            # No project model, but Analyse video has one (found on this computer or chosen): say that one.
            from control_vision.app.model_finder import display_name
            model = display_name(found.detector)
            self.top_model.set_content("Model", model, "success")
            self.top_model.setToolTip(f"Detection model for Analyse video: {found.detector}. Open Models")
        else:
            self.top_model.set_content("No model", dot="review")
            self.top_model.setToolTip("No detector model in this project. Open Models")
        self.top_model.setAccessibleName(f"Detector model: {model}" if model else "Detector model: none")
        self._refresh_breadcrumb()

    def _remember_project(self):
        """Add the open project to the library and record when it was opened."""
        if not self.db or self.project_id is None:
            return
        try:
            self.db.touch_project(self.project_id, project_library.now_iso())
            self.library.register(Path(self.db.path))
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            self._show_status(f"The project is open, but the recent list was not updated: {exc}", "pending")
        self.refresh_dashboard()

    def show_new_project_wizard(self):
        if _video_switch_blocked(self): return
        self._wizard_names = self._library_names()
        if self.tabs.currentIndex() != WIZARD_TAB:
            self.wizard.reset()
        self.tabs.setCurrentIndex(WIZARD_TAB)

    def _wizard_created(self, path):
        if self.open_project_path(Path(path)):
            self.tabs.setCurrentIndex(1)
        else:
            self.tabs.setCurrentIndex(HOME_TAB)

    def _is_open_project(self, path) -> bool:
        current = getattr(self.db, "path", None) if self.db else None
        try:
            return current is not None and Path(current).resolve() == Path(path).resolve()
        except OSError:
            return False

    def duplicate_project_file(self, path):
        source = Path(path)
        summary = project_library.summarize_project(source)
        name = project_library.unique_name(f"{summary.display_name} copy", self._library_names())
        folder = QFileDialog.getExistingDirectory(self, f"Choose a folder for \"{name}\"")
        if not folder:
            return
        target = Path(folder) / "control_vision.sqlite"
        try:
            project_library.duplicate_project(source, target, name)
            settings = source.parent / "settings.json"
            if settings.is_file() and not (Path(folder) / "settings.json").exists():
                shutil.copy2(settings, Path(folder) / "settings.json")
            (Path(folder) / "run_logs").mkdir(exist_ok=True)
            self.library.register(target, make_last=False)
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.critical(self, "Could not duplicate the project", str(exc))
            return
        self._show_status(f"Duplicated as \"{name}\". Videos and calibration were copied; results were not.", "success")
        self.refresh_dashboard()

    def set_project_archived(self, path, archived: bool):
        path = Path(path)
        try:
            if self._is_open_project(path):
                self.db.set_project_details(self.project_id, archived=int(bool(archived)))
            else:
                if not path.is_file():
                    raise FileNotFoundError(f"{path} is missing.")
                database = ProjectDatabase(path)
                try:
                    project = database.connection.execute("SELECT id FROM projects ORDER BY id LIMIT 1").fetchone()
                    if project is None:
                        raise ValueError("This file has no Control Vision project.")
                    database.set_project_details(project["id"], archived=int(bool(archived)))
                finally:
                    database.close()
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.critical(self, "Could not change the project", str(exc))
            return
        self.refresh_dashboard()

    def delete_project_file(self, path):
        path = Path(path)
        summary = project_library.summarize_project(path)
        if summary.missing:
            # Nothing to move to the Recycle Bin: just drop the stale entry.
            self.forget_project_file(path)
            return
        if self._is_open_project(path):
            QMessageBox.information(self, "Project is open",
                                    f"\"{summary.display_name}\" is open. Open another project before deleting it.")
            return
        matches = f"{summary.matches} match" + ("" if summary.matches == 1 else "es")
        answer = QMessageBox.question(
            self, "Delete project",
            f"Delete \"{summary.display_name}\" ({matches})?\n\nThe project file moves to the Recycle Bin. "
            "Match videos are not deleted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not project_library.remove_file_to_trash(path):
            QMessageBox.critical(self, "Could not delete the project",
                                 "The file could not be moved to the Recycle Bin, so nothing was deleted.")
            return
        self.library.forget(path)
        self._show_status(f"Moved \"{summary.display_name}\" to the Recycle Bin.", "success")
        self.refresh_dashboard()

    def export_project_db(self, path):
        path = Path(path)
        summary = project_library.summarize_project(path)
        target, _ = QFileDialog.getSaveFileName(self, "Export project file", f"{summary.display_name}.db",
                                                "Control Vision project (*.db *.sqlite)")
        if not target:
            return
        try:
            project_library.export_project_file(path, Path(target))
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.critical(self, "Could not export the project", str(exc))
            return
        self._show_status(f"Project file saved to {target}.", "success")

    def locate_project_file(self, path):
        selected, _ = QFileDialog.getOpenFileName(self, "Locate project file", "", "Control Vision project (*.sqlite *.db)")
        if not selected:
            return
        self.library.replace(Path(path), Path(selected))
        self.refresh_dashboard()

    def forget_project_file(self, path):
        self.library.forget(Path(path))
        self.refresh_dashboard()

    def _mark_exported(self):
        if not self.db or self.project_id is None:
            return
        try:
            self.db.set_project_details(self.project_id, last_exported=project_library.now_iso())
        except (sqlite3.Error, AttributeError, TypeError):
            pass

    def _scroll_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea(); scroll.setObjectName("PageScroll"); scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _step_card(self, key: str, number: int, title: str, rows) -> QWidget:
        """One step of the setup checklist: its number (a check when done), title, state line and controls. The steps
        are sections of the one setup card, not cards of their own (cards never nest)."""
        card = QWidget(); card.setObjectName("Page"); card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0); card_layout.setSpacing(6)
        head = QHBoxLayout(); head.setSpacing(8)
        number_label = _label(str(number), role="step-number")
        head.addWidget(number_label); head.addWidget(_label(title, role="section"), 1)
        card_layout.addLayout(head)
        state_label = _label("", role="step-state", wrap=True)
        state_label.setAccessibleName(f"{title} status")
        card_layout.addWidget(state_label)
        for row in rows:
            if isinstance(row, QWidget):
                card_layout.addWidget(row); continue
            row_layout = QHBoxLayout(); row_layout.setSpacing(6)
            for widget in row: row_layout.addWidget(widget, 0 if isinstance(widget, QLabel) else 1)
            card_layout.addLayout(row_layout)
        self._step_widgets[key] = (number_label, state_label)
        return card

    def _go_to_tab(self, index: int):
        if index == SETTINGS_TAB:
            self.open_settings(); return
        if self.tabs.isTabEnabled(index):
            self.tabs.setCurrentIndex(index)

    def _nav_clicked(self, index: int):
        if self.tabs.isTabEnabled(index):
            self.tabs.setCurrentIndex(index)
        self._sync_selection()  # a refused page leaves the current page's row selected

    def _sync_selection(self):
        index = self.tabs.currentIndex()
        # A page without its own sidebar entry highlights its parent (the wizard and the project belong to Projects).
        key = index if index in self.nav_items else NAV_PARENTS.get(index)
        if key in ADVANCED_TABS and not self.advanced_toggle.is_open():
            # An expert page reached by a link or a shortcut: open the group so its row shows (not remembered).
            self.advanced_toggle.set_open(True, emit=False)
            self._show_advanced(True)
        if key is not None:
            self.navigationInterface.setCurrentItem(f"page-{key}")

    def _tab_changed(self, index: int):
        self._sync_selection()
        self._apply_page_traits(self.tabs.widget(index))
        self.page_title.setText(self._nav_labels.get(index, PAGE_TITLES.get(index, self.tabs.tabText(index))))
        self.page_context.setText(PAGE_SENTENCES.get(index, ""))
        self.page_context.setVisible(bool(self.page_context.text()))
        for tab, actions in getattr(self, "page_actions", {}).items():
            actions.setVisible(tab == index and tab != RESULTS_TAB)
        if index == RESULTS_TAB:
            self.refresh_results()
        elif index == FIELD_MAP_TAB:
            self._refresh_field_map_page()
        self._refresh_breadcrumb()

    def _apply_page_traits(self, page: QWidget | None):
        """The wash and the readable width, for the page shown (ui/page.py)."""
        if not hasattr(self, "wash"):
            return
        wash = page_traits.has_wash(page)
        previous = getattr(self, "_washed_page", None)
        if previous is not None and previous is not page:
            theme.set_flag(previous, "washed", False)
        if page is not None:
            theme.set_flag(page, "washed", wash)
        self._washed_page = page if wash else None
        self.wash.set_active(wash)
        self.page_column.setMaximumWidth(page_traits.READABLE_WIDTH if page_traits.is_readable(page) else 16777215)
        # The page stack's minimum is the shown page's, not the largest hidden page's: QStackedLayout leaves out
        # pages whose size policy is Ignored (docs/DESIGN.md "Responsive").
        ignored = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        for i in range(self.tabs.count()):
            other = self.tabs.widget(i)
            if other is page:
                policy = self._page_policies.pop(id(other), None)
                if policy is not None:
                    other.setSizePolicy(policy)
            elif id(other) not in self._page_policies:
                self._page_policies[id(other)] = other.sizePolicy()
                other.setSizePolicy(ignored)

    def _sync_nav(self):
        """Mirror tab availability and the current tab in the sidebar."""
        for index, item in self.nav_items.items():
            item.setEnabled(self.tabs.isTabEnabled(index))
            item.setToolTip(self._nav_tooltip(index))
        self._tab_changed(self.tabs.currentIndex())

    def _nav_tooltip(self, index: int) -> str:
        if index in RESULT_TABS and not self.tabs.isTabEnabled(index):
            return f"{self._nav_labels[index]}: process the video to see results"
        if index == 3 and self._review_pending:
            shortcut = f" ({self._nav_shortcuts[3]})" if 3 in self._nav_shortcuts else ""
            return f"Review queue: {self._review_pending} event(s) need review{shortcut}"
        return self._nav_tooltips[index]

    def _set_review_badge(self, flagged: int):
        """The review count is an amber pill on a normal row; the row's label never changes colour."""
        self._review_pending = flagged
        item = self.nav_items[3]
        item.setToolTip(self._nav_tooltip(3))
        item.setAccessibleName(f"Review queue, {flagged} waiting" if flagged else "Review queue")
        self._set_nav_badge(3, str(flagged) if flagged else None, "review")

    def theme_changed(self, *_):
        mode = self.theme_combo.currentData()
        if mode not in theme.THEME_MODES: return
        theme.save_mode(mode)
        self._theme_mode = mode
        self._apply_theme()

    def text_size_changed(self, px: int):
        """Settings > Appearance > Text size: the body size in px, applied to the whole app at once."""
        px = int(px)
        if not tokens.BODY_PX_RANGE[0] <= px <= tokens.BODY_PX_RANGE[1] or px == self._body_px:
            settings_page_module.refresh_preview(self)
            return
        theme.save_body_px(px)
        self._body_px = px
        self._apply_theme()

    def font_changed(self, *_):
        """Settings > Appearance > Font: the UI family, applied to the whole app (Fluent widgets included)."""
        family = self.font_combo.currentData()
        if not family or family == self._font_family:
            return
        theme.save_font_family(family)
        self._font_family = family
        self._apply_theme()

    def reset_font(self):
        """Back to Control Scout's type: Inter at 13 px."""
        for control, value in ((self.font_combo, self.font_combo.findData(tokens.FONT_UI)),
                               (self.text_size_slider, tokens.BODY_PX)):
            control.blockSignals(True)
            control.setCurrentIndex(value) if control is self.font_combo else control.setValue(value)
            control.blockSignals(False)
        changed = (self._font_family, self._body_px) != (tokens.FONT_UI, tokens.BODY_PX)
        theme.save_font_family(tokens.FONT_UI)
        theme.save_body_px(tokens.BODY_PX)
        self._font_family, self._body_px = tokens.FONT_UI, tokens.BODY_PX
        if changed:
            self._apply_theme()
        settings_page_module.refresh_preview(self)

    def motion_changed(self, *_):
        motion = self.motion_combo.currentData()
        if motion not in theme.MOTION_MODES: return
        theme.save_motion(motion)
        self._motion = motion
        self._apply_theme()

    def _system_scheme_changed(self, *_):
        if self._theme_mode == "system":
            self._apply_theme()

    def _apply_theme(self):
        self._tokens = theme.apply_theme(QApplication.instance(), self._theme_mode, self._body_px, self._motion,
                                         self._font_family)
        settings_page_module.refresh_preview(self)
        if getattr(self, "welcome", None) is not None:
            self.welcome.restyle()
        for table in (self.review_table, self.scoring_table):
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                if item is not None:
                    self._paint_event_row(table, row, item.data(EVENT_STATUS_ROLE), item.data(EVENT_CONFIDENCE_ROLE))
        flagged = sum(1 for event in self.events if event["status"] == "flagged")
        self._set_review_badge(flagged)
        self._style_shell()

    def _paint_event_row(self, table: QTableWidget, row: int, status, confidence):
        """Tint a review or timeline row so pending and low-confidence events stand out."""
        first = table.item(row, 0)
        if first is not None:
            first.setData(EVENT_STATUS_ROLE, status); first.setData(EVENT_CONFIDENCE_ROLE, confidence)
        background, foreground = theme.row_colours(self._tokens, status, confidence)
        for column in range(table.columnCount()):
            item = table.item(row, column)
            if item is None: continue
            item.setBackground(QBrush(QColor(background)) if background else QBrush())
            item.setForeground(QBrush(QColor(foreground)) if foreground else QBrush())

    def _show_status(self, text: str, tone: str = "info"):
        """Show an analysis message; every message sets its own tone so none inherits the last one."""
        self.progress_label.set_tone(tone)
        self.progress_label.setText(text)

    def _refresh_workflow(self):
        """Update the setup steps, the page context line and the breadcrumb."""
        status = None
        if self.db and self.video_id is not None:
            # This only updates labels and runs on error paths too (a failed
            # save, a locked database), so it must never raise over them.
            try:
                row = self.db.connection.execute("SELECT analysis_status FROM videos WHERE id=?", (self.video_id,)).fetchone()
                status = str(row["analysis_status"]) if row else None
            except (sqlite3.Error, TypeError, KeyError, IndexError):
                status = None
        field_zones = sum(1 for name in self.zones if not str(name).endswith("_roi"))
        steps = workflow_steps(project_open=bool(self.db and self.project_id is not None),
                               video_name=self.video_path.name if self.video_path else None,
                               corners=len(self.corners), field_zones=field_zones, rois=len(self.zones) - field_zones,
                               robots=len(self.seed_points), analysis_status=status,
                               processing=self._processing_active)
        for step in steps:
            number_label, state_label = self._step_widgets[step["key"]]
            theme.set_state(number_label, step["state"]); theme.set_state(state_label, step["state"])
            number_label.setText("✓" if step["state"] == "done" else str(list(self._step_widgets).index(step["key"]) + 1))
            state_label.setText(step["detail"])
        self.setup_card.set_count(self.match_label())
        self.preview_card.set_count(self.match_label())
        widgets.disable_with_reason(self.process_btn, not self._processing_active and self.video_path is not None,
                                    "Choose a match in the queue first" if self.video_path is None else "Processing")
        self.refresh_queue()
        if self.tabs.currentIndex() == RESULTS_TAB:
            self.refresh_results()
        self._refresh_breadcrumb()

    # ----- Processing queue, Match results, Field map -----

    def refresh_queue(self):
        """The queue table from the database: every match of the open project, the loaded one selected."""
        progress = getattr(self, "_progress", None)
        rows = queue_rows(self.db, self.project_id, active_video_id=self.video_id,
                          processing=self._processing_active, progress=progress)
        self.queue.set_rows(rows, has_project=bool(self.db and self.project_id is not None), current=self.video_id)
        # An empty queue is one small card; the setup and preview below take the room the table would have had.
        self._queue_page_layout.setStretchFactor(self.queue, 2 if rows else 0)

    def _add_videos(self):
        if self.db is None or self.project_id is None:
            self.show_new_project_wizard()
            return
        self._go_to_tab(IMPORT_TAB)

    def _robots_and_tracks(self):
        """(robots, {track index: points}, alliances, labels) for the loaded match's trails."""
        if not self.db or self.video_id is None:
            return [], {}, {}, {}
        robots = [dict(row) for row in self.db.robots_for_video(self.video_id)]
        by_robot: dict[int, list] = {}
        for row in self.db.tracks_for_video(self.video_id):
            row = tuple(row)
            by_robot.setdefault(int(row[0]), []).append((row[2], row[3], row[4]))
        tracks, alliances, labels = {}, {}, {}
        for robot in robots:
            points = by_robot.get(int(robot["id"]))
            if not points:
                continue
            index = len(tracks)
            tracks[index] = points
            alliances[index] = robot["alliance"]
            labels[index] = str(robot["team_number"])
        return robots, tracks, alliances, labels

    def match_results(self) -> MatchResults:
        """What Match results shows for the loaded match, from the one store (the project database)."""
        if not self.db or self.project_id is None:
            return MatchResults("no_project")
        if self.video_id is None or self.video_path is None:
            return MatchResults("no_match")
        name = self.match_label()
        row = self.db.connection.execute("SELECT * FROM videos WHERE id=?", (self.video_id,)).fetchone()
        status = row["analysis_status"] if row else None
        if self._processing_active:
            return MatchResults("processing", name)
        if status in ("failed", "running"):
            return MatchResults("failed", name)
        if status != "ready":
            return MatchResults("not_processed", name)
        events = [dict(event) for event in self.db.events_for_video(self.video_id)]
        robots, tracks, alliances, labels = self._robots_and_tracks()
        try:
            board = self.current_scoreboard(events, robots)
        except ValueError:
            board = None
        teams = {alliance: [str(robot["team_number"]) for robot in robots if robot["alliance"] == alliance]
                 for alliance in ("red", "blue")}
        points = board["alliance_points"] if board else {"red": None, "blue": None}
        dq = set(board["ruling"]["playoff_disqualified"]) if board else set()
        official = {"red": row["official_red"], "blue": row["official_blue"]}
        cycles = self.db.cycles_for_video(self.video_id)
        counts: dict[int, int] = {}
        for cycle in cycles:
            counts[int(cycle["robot_id"])] = counts.get(int(cycle["robot_id"]), 0) + 1
        hive = board["ranking_points"] if board and "ranking_points" in board else {}
        tips = {alliance: hive[alliance].get("hive_tips") for alliance in ("red", "blue")
                if alliance in hive and isinstance(hive[alliance], dict) and "hive_tips" in hive[alliance]}
        return MatchResults(
            "ready", name,
            red=AllianceResult(points["red"], official["red"], teams["red"], "red" in dq),
            blue=AllianceResult(points["blue"], official["blue"], teams["blue"], "blue" in dq),
            phases=points_by_phase(events, robots, self.scoring_config["match_periods_s"]),
            confirmed=sum(event["status"] == "confirmed" for event in events),
            rejected=sum(event["status"] == "rejected" for event in events),
            flagged=sum(event["status"] == "flagged" for event in events),
            hive_tips=tips,
            cycles=[(str(robot["team_number"]), robot["alliance"], counts.get(int(robot["id"]), 0)) for robot in robots],
            tracks=tracks, track_alliances=alliances, track_labels=labels, zones=self.zones,
            preview_only=(row["tracking_mode"] == "seeded_optical_flow"))

    def refresh_results(self):
        if getattr(self, "analysis_result", None) and not self._processing_active:
            source = self.db.video_source(self.video_id) if self.db is not None and self.video_id is not None else None
            self.results_page.show_analysis(dict(self.shown_analysis(), source=source))
            self.results_page.actions.setVisible(False)
            return
        try:
            results = self.match_results()
        except (sqlite3.Error, TypeError, KeyError, ValueError):
            results = MatchResults("no_match")
        self.results_page.show_results(results)
        # Its header actions make sense only once there is a result to open or export.
        self.results_page.actions.setVisible(self.tabs.currentIndex() == RESULTS_TAB and results.state == "ready")

    def shown_analysis(self) -> dict | None:
        """The loaded analysis as shown: robots named by alliance, the user's fixes and team numbers applied."""
        from control_vision.app.robots import apply_robot_info
        from control_vision.app.shot_fixes import apply_shot_fixes
        shown = apply_robot_info(getattr(self, "analysis_result", None), getattr(self, "robot_info", {}))
        return apply_shot_fixes(shown, getattr(self, "shot_fixes", {}))

    def _robot_file(self) -> Path | None:
        video_id = getattr(self, "_analysis_video_id", None) if self.video_id is None else self.video_id
        folder = self.project_dir()
        return result_path(folder, video_id) if folder is not None and video_id is not None else None

    def _load_robot_info(self):
        from control_vision.app.robots import load_info
        from control_vision.app.shot_fixes import load_fixes
        path = self._robot_file()
        self.robot_info = load_info(path) if path is not None else {}
        self.shot_fixes = load_fixes(path) if path is not None else {}

    def _robot_info_changed(self, info: dict):
        """A robot card was edited: keep it with the video (it survives a re-analysis) and show it everywhere."""
        from control_vision.app.robots import save_info
        self.robot_info = info
        path = self._robot_file()
        if path is not None:
            try:
                save_info(path, info)
            except OSError as exc:
                self.notify(f"Could not save the robot details: {exc}", "danger")
        self.refresh_results()
        self._refresh_field_map_page()

    def _shot_fixed(self, index: int, change: dict):
        """A shot was marked made or missed, or credited to another robot (or undone): keep the fix with the video
        and show it everywhere (counts, the estimated score, the field map, the CSV export)."""
        from control_vision.app.shot_fixes import save_fixes, set_fix, shot_key
        found = (getattr(self, "analysis_result", None) or {}).get("shots") or []
        if not 0 <= index < len(found):
            return
        original = found[index]
        if change:
            self.shot_fixes = set_fix(self.shot_fixes, original, original, **change)
        else:   # Undo: back to what the analysis found
            self.shot_fixes = {k: v for k, v in self.shot_fixes.items() if k != shot_key(original)}
        path = self._robot_file()
        if path is not None:
            try:
                save_fixes(path, self.shot_fixes)
            except OSError as exc:
                self.notify(f"Could not save your fix: {exc}", "danger")
        self.refresh_results()
        self._refresh_field_map_page()

    def export_analysis_csv(self, folder=None) -> list:
        """Save the shown analysis as CSV (shots and robots, with labels and team numbers)."""
        from control_vision.app.robots import export_csv
        result = self.shown_analysis()
        if not result:
            return []
        if folder is None:
            start = str((self.project_dir() or Path.home()) / "exports")
            folder = QFileDialog.getExistingDirectory(self, "Save the CSV files in", start)
            if not folder:
                return []
        try:
            paths = export_csv(result, folder)
        except OSError as exc:
            self.notify(f"Could not save the CSV files: {exc}", "danger")
            return []
        self.notify(f"Saved {paths[0].name} and {paths[1].name}.", "success")
        return paths

    def _refresh_field_map_page(self):
        result = self.shown_analysis()
        self.field_map_page.frame_for_calibration = self._shots_frame
        has_corners = len(self.corners or []) == 4
        source = (self.db.calibration_source(self.video_id) if has_corners and self.db is not None
                  and self.video_id is not None else None)
        self.field_map_page.download_offer = self._field_model_download_offer()
        self.field_map_page.set_auto_state(self._auto_states.get(self.video_id))
        self.field_map_page.set_calibration(self.corners if has_corners else None, source)
        self.field_map_page.set_shots(result, self._shots_frame() if result else None)
        if self.video_path is None or not self.db:
            self.field_map_page.set_match(None, {}, {}, {}, {}, 0.0)
            return
        _, tracks, alliances, labels = self._robots_and_tracks() if self.tabs.isTabEnabled(FIELD_MAP_TAB) else ([], {}, {}, {})
        self.field_map_page.set_match(self.match_label(), tracks, alliances, labels, self.zones, self.duration)

    def _field_corners_saved(self, corners: list):
        """The optional corners from Field map: saved as the video's calibration, the zones kept."""
        if not self.db or self.video_id is None:
            return
        self.corners = [[round(float(x), 2), round(float(y), 2)] for x, y in corners]
        adjusted = self.field_map_page.last_save_mode == "adjust"
        self.db.save_calibration(self.video_id, self.corners, self.zones,
                                 source={"source": "adjusted"} if adjusted else None)
        self.notify("Field corners adjusted." if adjusted else "Field corners saved. The shots are on the field now.",
                    "success")
        self._refresh_workflow()
        self._refresh_field_map_page()

    # ----- The field, found automatically (docs/FIELD_CALIBRATION.md) -----

    def field_model(self):
        """The field model (``analytics.field_model.FieldModel``) or None when its weights are not on this computer.
        Tests set ``_field_model`` to a stub."""
        if self._field_model is None:
            from control_vision.analytics.field_model import FieldModel
            from control_vision.app.model_finder import find_field_model
            path = find_field_model()
            if path:
                self._field_model = FieldModel(path)
        return self._field_model

    def _field_model_download_offer(self) -> str | None:
        """"Download the field finder (19 MB)" while the field model is missing and published, else None."""
        from control_vision.app import model_finder
        model = self.field_model()
        if model is not None and model.available:
            return None
        entry = model_finder.field_model_download()
        if not entry:
            return None
        size = int(entry.get("size") or 0)
        return f"Download the field finder ({size / 1e6:.0f} MB)" if size else "Download the field finder"

    def auto_calibrate(self, video_id: int | None = None) -> bool:
        """Find the field of ``video_id`` (default: the loaded video) with the field model, in the background, when
        it has no saved corners and was not tried yet this session. Returns whether a search started."""
        video_id = self.video_id if video_id is None else video_id
        if self.db is None or video_id is None or video_id in self._auto_states:
            return False
        if self.db.calibration_for(video_id) is not None:
            return False
        model = self.field_model()
        if model is None or not model.available:
            return False
        row = self.db.connection.execute("SELECT path FROM videos WHERE id=?", (video_id,)).fetchone()
        if row is None or not Path(row["path"]).is_file():
            return False
        from control_vision.app.auto_calibration import AutoCalibrationWorker
        self._auto_states[video_id] = "running"
        if video_id == self.video_id:
            self.field_map_page.set_auto_state("running")
        worker = AutoCalibrationWorker(video_id, row["path"], model)
        worker.done.connect(self._auto_calibration_done)
        worker.failed.connect(self._auto_calibration_failed)
        if self._auto_calibration_inline:
            worker.run()
            return True
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        self._auto_threads[video_id] = (thread, worker)
        thread.start()
        return True

    def _auto_calibration_failed(self, video_id: int, message: str):
        self._auto_calibration_done(video_id, None, message)

    def _auto_calibration_done(self, video_id: int, estimate, message: str | None = None):
        """Save an accepted estimate as the video's corners; an unsure one is not saved, Field map asks for clicks."""
        if self.db is None:
            return
        if self.db.calibration_for(video_id) is not None:
            self._auto_states[video_id] = "skipped"   # corners were saved by hand meanwhile: they win
            return
        if estimate is not None and estimate.accepted:
            zones = self.zones if video_id == self.video_id else {}
            self.db.save_calibration(video_id, estimate.corners, zones, source=estimate.to_json())
            self._auto_states[video_id] = "found"
            if video_id == self.video_id:
                self.corners = [list(point) for point in estimate.corners]
                self._show_status("Field found automatically. Field map shows the shots from above.", "success")
                self.log_view.addItem(f"{datetime.now():%H:%M:%S} Field found automatically "
                                      f"(confidence {estimate.confidence:.2f})")
        else:
            self._auto_states[video_id] = "unsure"
            detail = message or (f"confidence {estimate.confidence:.2f}" if estimate is not None else "no field seen")
            self.log_view.addItem(f"{datetime.now():%H:%M:%S} The field finder wasn't sure ({detail}); "
                                  "Field map asks for the 4 corners")
        if video_id == self.video_id:
            self._refresh_workflow()
            self._refresh_field_map_page()

    def start_field_model_download(self):
        """Download the published field model after "Download" on Field map, then find the field."""
        from control_vision.app import model_finder
        entry = model_finder.field_model_download()
        if entry is None or getattr(self, "_field_model_worker", None) is not None:
            return
        worker = self._field_model_worker = model_finder.ModelDownloadWorker(
            [("field_model", entry)], opener=getattr(self, "_model_opener", None))
        thread = self._field_model_thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.done.connect(self._field_model_downloaded)
        worker.failed.connect(self._field_model_download_failed)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        self.field_map_page.calibrate_prompt.setText("Downloading the field finder…")
        thread.start()

    def _field_model_download_over(self):
        thread = getattr(self, "_field_model_thread", None)
        if thread is not None:
            thread.quit()
            thread.wait(5000)
        self._field_model_worker = self._field_model_thread = None

    def _field_model_downloaded(self, paths: dict):
        self._field_model_download_over()
        from control_vision.analytics.field_model import FieldModel
        self._field_model = FieldModel(paths["field_model"])
        self.notify("The field finder is downloaded.", "success")
        self._auto_states.pop(self.video_id, None)
        self.auto_calibrate()
        self._refresh_field_map_page()

    def _field_model_download_failed(self, message: str):
        self._field_model_download_over()
        self.notify(message, "danger")
        self._refresh_field_map_page()

    # ----- Analyse video and Record: a video in, the analysis out -----

    def _sync_analysis_pages(self):
        has_project = self.db is not None and self.project_id is not None
        self.analyze_page.set_project(has_project)
        self.record_page.set_project(True)  # no project needed: one is made when the recording is saved
        self._show_analysis_video()

    def _show_analysis_video(self):
        if self.video_path is None:
            self.analyze_page.set_video(None, duration=None)
            self.analyze_page.set_last(None)
            return
        m = self.metadata or {}
        details = (f"{m.get('width', '?')}×{m.get('height', '?')} · {float(m.get('fps') or 0):.0f} fps · "
                   f"{clock(self.duration)} long")
        self.analyze_page.set_video(self.video_path.name, details, self.duration)
        r = self.analysis_result
        self.analyze_page.set_last(
            f"Analysed {r['created'][:16].replace('T', ' ')}: Red {r['score']['red']} · Blue {r['score']['blue']} · "
            f"{len(r['shots'])} shot{'' if len(r['shots']) == 1 else 's'}" if r else None)

    def _load_analysis(self):
        """The saved analysis of the loaded video, if any; it opens Field map even without a processed match."""
        folder = self.project_dir()
        self.analysis_result = (load_result(result_path(folder, self.video_id))
                                if folder is not None and self.video_id is not None else None)
        self._load_robot_info()
        self._shot_frame = None
        if self.analysis_result:
            self.tabs.setTabEnabled(FIELD_MAP_TAB, True)
            self._sync_nav()
        self._show_analysis_video()

    def _analysis_frame(self, t: float):
        return read_frame(self.video_path, t) if self.video_path is not None else None

    def _shots_frame(self):
        """A frame from the middle of the analysed part, under the shot paths (read once per video)."""
        if self._shot_frame is None and self.analysis_result and self.video_path is not None:
            start, end = self.analysis_result["window"]
            self._shot_frame = self._analysis_frame((start + end) / 2)
        return self._shot_frame

    def choose_analysis_video(self):
        if _video_switch_blocked(self):
            return
        selected, _ = QFileDialog.getOpenFileName(self, "Choose a video to analyse", "", VIDEO_FILTER)
        if selected:
            self.analyse_file(Path(selected))

    def analyse_file(self, path) -> int | None:
        """A chosen or dropped video: into the open project (one is made for it when none is open), then shown in
        the confirm row on Analyse video. Returns its id."""
        path = Path(path)
        if _video_switch_blocked(self):
            return None
        metadata = self._readable_video(path)   # before a project is made: none for a file that is not a video
        if metadata is None or not self.ensure_project(path.stem):
            self._go_to_tab(ANALYZE_TAB)
            return None
        self._go_to_tab(ANALYZE_TAB)
        return self.add_analysis_video(path, metadata)

    def _readable_video(self, path: Path) -> dict | None:
        """The video's metadata, or None after saying on Analyse video, in plain words, why it cannot be used."""
        try:
            return probe_video(path)
        except Exception as exc:
            self.analyze_page.show_error(unreadable_video_text(path, exc))
            return None

    @staticmethod
    def _project_name_for(title: str) -> str:
        """A project name from a video title or file name: readable, and safe as a folder name."""
        text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(title or "")).replace("_", " ")
        text = re.sub(r"\s+", " ", text).strip(" .")
        return (text[:60].rstrip(" .") or "My videos")

    def ensure_project(self, title: str) -> bool:
        """Make sure a project is open. With none open, make one named after the video (in the default folder under
        Documents) and say so; it can be renamed later. Returns whether a project is open."""
        if self.db is not None and self.project_id is not None:
            return True
        from control_vision.app.library import unique_name
        from control_vision.app.pages.wizard import ProjectSpec, create_project
        base = self._project_name_for(title)
        names = self._library_names()
        name = unique_name(base, names)
        folder = self._default_project_folder(name)
        number = 2
        while (folder / "control_vision.sqlite").exists():
            name = unique_name(f"{base} ({number})", names)
            folder = self._default_project_folder(name)
            number += 1
        spec = ProjectSpec(name=name, event_name="", event_code=None, event_date=datetime.now().date().isoformat(),
                           notes="", folder=folder)
        try:
            path = create_project(spec)
        except OSError as exc:
            self.analyze_page.show_error(f"Could not make a project folder for this video: {exc}")
            return False
        self.library.register(path)
        if not self.open_project_path(path):
            return False
        self.notify(f"Made a project for this video: {name}. Rename it any time in Projects.", "success")
        self.refresh_dashboard()
        return True

    def add_analysis_video(self, path: Path, metadata: dict | None = None) -> int | None:
        """Add a video file to the open project (once) and load it. Returns its id, or None when it cannot be read.
        ``metadata``: the file's ``probe_video`` result when the caller has it already."""
        if not self.db or self.project_id is None:
            return None
        row = self.db.connection.execute("SELECT id FROM videos WHERE project_id=? AND path=?",
                                         (self.project_id, str(path))).fetchone()
        if row is not None:
            video_id = int(row["id"])
        else:
            metadata = metadata or self._readable_video(path)
            if metadata is None:
                return None
            video_id = self.db.add_video(self.project_id, path, metadata)
        self.analyze_page.show_error(None)
        self.load_saved_video_id(video_id)
        self.refresh_queue()
        return video_id if self.video_id == video_id else None

    def start_analysis(self, models: dict | None = None, after_download: bool = False):
        """Analyse the loaded video in the background. `models` (tests) are stubs used instead of the weights."""
        if self._analysis_active or self.video_path is None or self.video_id is None:
            return
        models = models or self._analysis_models
        page = self.analyze_page
        problem = None if models else page.model_problem()
        if problem:
            if not page.found.detector:
                # Nothing found: the one row asks for the file, and this analysis starts once it is chosen.
                self._after_model = lambda: self.start_analysis(after_download=after_download)
                self._go_to_tab(ANALYZE_TAB)
                page.ask_for_model()
            else:
                page.show_error(problem)
            return
        try:
            start, end = page.time_window()
        except ValueError as exc:
            page.show_error(str(exc))
            return
        self._analysis_video_id = self.video_id
        saved = self.db.calibration_for(self.video_id) if self.db is not None else None   # the field, as Field map has it
        options = page.effective_settings().options(start, end, field_corners=saved[0] if saved else None)
        self._analysis_worker = AnalysisWorker(self.video_path, options, models)
        self._analysis_thread = QThread(self)
        self._analysis_worker.moveToThread(self._analysis_thread)
        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.progress.connect(self._analysis_progress)
        self._analysis_worker.frame.connect(page.set_live_frame)
        self._analysis_worker.done.connect(self._analysis_done)
        self._analysis_worker.failed.connect(self._analysis_failed)
        self._analysis_worker.done.connect(self._analysis_thread.quit)
        self._analysis_worker.failed.connect(self._analysis_thread.quit)
        self._analysis_active = True
        page.set_running(True, download=after_download)
        if after_download:
            page.set_progress(STAGE_DOWNLOAD, 1.0, "")
            page.set_progress(page.stage_names[1], 0.0, "")
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Analysing {self.video_path.name}")
        self._show_status(f"Analysing {self.video_path.name}…")
        self._analysis_thread.start()

    def start_model_download(self):
        """Download the published models that are not on this computer (only after Download is pressed), off the UI
        thread, into the models folder. ``self._model_opener`` (tests) replaces the network."""
        from control_vision.app import model_finder
        if getattr(self, "_model_worker", None) is not None:
            return
        page = self.analyze_page
        plan = model_finder.download_plan(page.found)
        if not plan:
            return
        worker = self._model_worker = model_finder.ModelDownloadWorker(plan, opener=getattr(self, "_model_opener",
                                                                                              None))
        thread = self._model_thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        # A bound method, not a lambda: the receiver lives on the UI thread, so Qt queues the call there. A lambda
        # runs in the thread of the object that emits (the worker, moved to its thread) and would touch widgets
        # from that thread: the crash in Qt6Gui.dll.
        worker.progress.connect(self._model_download_progress)
        worker.done.connect(self._models_downloaded)
        worker.failed.connect(self._model_download_failed)
        worker.done.connect(thread.quit)
        worker.failed.connect(thread.quit)
        page.set_model_download("running", 0, model_finder.plan_size(plan))
        thread.start()

    def _model_download_progress(self, done: int, total: int):
        self.analyze_page.set_model_download("running", done, total)

    def cancel_model_download(self):
        if getattr(self, "_model_worker", None) is not None:
            self._model_worker.cancel()

    def _model_download_finished(self):
        thread = getattr(self, "_model_thread", None)
        if thread is not None:
            thread.quit()
            thread.wait(5000)
        self._model_worker = self._model_thread = None

    def _models_downloaded(self, paths: dict):
        self._model_download_finished()
        self.notify("The detection models are downloaded.", "success")
        self.analyze_page.models_downloaded(paths)

    def _model_download_failed(self, message: str):
        self._model_download_finished()
        self.analyze_page.set_model_download("failed", message=message)

    def _model_ready(self):
        """A model was just chosen from the "needs its detection model" row: carry on with what was started."""
        self._refresh_top_bar()
        action, self._after_model = getattr(self, "_after_model", None), None
        if action is not None:
            self.analyze_page.show_error(None)
            action()

    def cancel_analysis(self):
        if self._download_worker is not None and self._download_active:
            self._download_worker.cancel()
            self.analyze_page.progress_detail.setText("Cancelling…")
            return
        if self._analysis_worker is not None and self._analysis_active:
            self._analysis_worker.cancel()
            self.analyze_page.progress_detail.setText("Cancelling…")

    def _analysis_progress(self, stage: str, fraction: float, detail: str):
        self.analyze_page.set_progress(stage, fraction, detail)
        self.status_progress.setValue(round(100 * fraction))

    def _analysis_done(self, result: dict):
        self.analyze_page.set_progress(ANALYSIS_STAGE_SAVE, 1.0, "")
        try:
            save_result(result, result_path(self.project_dir(), self._analysis_video_id))
        except OSError as exc:
            self._analysis_failed(f"The analysis finished but could not be saved: {exc}")
            return
        self._analysis_active = False
        self.analyze_page.finish()
        if self.video_id == self._analysis_video_id:
            self.analysis_result = result
            self._load_robot_info()   # kept from an earlier analysis of the same video
            self._shot_frame = None
            self.tabs.setTabEnabled(FIELD_MAP_TAB, True)
            self._sync_nav()
        self._show_analysis_video()
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Analysis done: {len(result['shots'])} shots, "
                              f"red {result['score']['red']}, blue {result['score']['blue']}")
        self._show_status(f"Analysis done: {len(result['shots'])} shots.", "success")
        if result.get("damaged_after_s") is not None:
            self.notify(f"{result['video_name']} is damaged after {clock(result['damaged_after_s'])}: the analysis "
                        "covers the part before it.", "pending")
        self.auto_calibrate(self._analysis_video_id)
        if self.video_id == self._analysis_video_id:
            self._go_to_tab(RESULTS_TAB)

    def _analysis_failed(self, message: str):
        self._analysis_active = False
        self.analyze_page.finish(message)
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Analysis stopped: {message}")
        self._show_status(message, "danger")

    def download_and_analyse(self, text: str, ydl_class=None):
        """A link pasted somewhere else (Import videos): shown in Analyse video's link box and downloaded there."""
        self._go_to_tab(ANALYZE_TAB)
        self.analyze_page.link_edit.setText(text)
        self.start_download(text, ydl_class)

    def start_download(self, text: str, ydl_class=None):
        """Download a pasted video link into the project's videos folder, then analyse it like a chosen file.
        `ydl_class` (tests) replaces yt_dlp.YoutubeDL."""
        page = self.analyze_page
        if self._download_active or self._analysis_active:
            return
        if _video_switch_blocked(self):
            return
        try:
            url = validate_url(text)
        except ValueError as exc:
            page.show_error(str(exc))
            return
        problem = None if self._analysis_models else page.model_problem()
        if problem:  # say so before a long download, not after it
            if not page.found.detector:
                self._after_model = lambda: self.start_download(text, ydl_class)
                page.ask_for_model()
            else:
                page.show_error(problem)
            return
        try:
            ffmpeg = ffmpeg_executable(self.ffmpeg_path_edit.text().strip() or None)
        except Exception:
            ffmpeg = None  # yt-dlp then looks on PATH; single-file formats still download
        self._download_url = url
        # Into the open project's videos folder; with none open, a shared downloads folder (the project is made
        # from the video's title once it is here).
        folder = (self.project_dir() / "videos" if self.db is not None and self.project_id is not None
                  else self._default_project_folder("Downloaded videos"))
        self._download_worker = DownloadWorker(url, folder, ffmpeg, ydl_class)
        self._download_thread = QThread(self)
        self._download_worker.moveToThread(self._download_thread)
        self._download_thread.started.connect(self._download_worker.run)
        self._download_worker.progress.connect(self._download_progress)  # bound method: runs on the UI thread
        self._download_worker.done.connect(self._download_done)
        self._download_worker.failed.connect(self._download_failed)
        self._download_worker.done.connect(self._download_thread.quit)
        self._download_worker.failed.connect(self._download_thread.quit)
        self._download_active = True
        page.set_running(True, download=True)
        page.progress_detail.setText(f"{STAGE_DOWNLOAD}: starting")
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Downloading {url}")
        self._show_status(f"Downloading {url}…")
        self._download_thread.start()

    def _download_progress(self, frac: float, text: str):
        self.analyze_page.set_progress(STAGE_DOWNLOAD, frac, text)

    def _download_done(self, info: dict):
        self._download_active = False
        self.analyze_page.set_running(False)
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Downloaded {Path(info['path']).name}")
        metadata = self._readable_video(Path(info["path"]))
        if metadata is None or not self.ensure_project(info.get("title") or Path(info["path"]).stem):
            return
        video_id = self.add_analysis_video(Path(info["path"]), metadata)
        if video_id is None:
            self.analyze_page.show_error(self.analyze_page.error.text() or "The downloaded video could not be read.")
            return
        self.db.set_video_source(video_id, info.get("url") or self._download_url, info.get("title"),
                                 info.get("uploader"))
        self.analyze_page.link_edit.clear()
        self.start_analysis(after_download=True)

    def _download_failed(self, message: str):
        self._download_active = False
        self.analyze_page.finish(message)
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Download stopped: {message}")
        self._show_status(message, "danger")

    def _recorded(self, path):
        """A finished recording: add it to the project (one is made when none is open), then analyse it when the
        Record page says so."""
        metadata = self._readable_video(Path(path))
        if metadata is None or not self.ensure_project(Path(path).stem):
            self._go_to_tab(ANALYZE_TAB)
            return
        video_id = self.add_analysis_video(Path(path), metadata)
        if video_id is None:
            self._go_to_tab(ANALYZE_TAB)
            return
        self.notify(f"Recording saved: {Path(path).name}")
        self._go_to_tab(ANALYZE_TAB)
        if self.record_page.analyse_after.isChecked():
            self.start_analysis()

    def _sync_gate(self, flagged: int):
        """The gate on Review queue and Score and export: locked while events wait for review (UI skill rule 4)."""
        match = self.match_label() or "this match"
        events = f"{flagged} event" + ("" if flagged == 1 else "s")
        text = f"Score and export opens when the queue is empty. {events} left in {match}."
        for gate in (self.review_gate, self.export_gate):
            gate.setText(text)
            gate.setVisible(bool(flagged))
        self.files_box.setEnabled(not flagged)
        self.files_box.setToolTip("Score and export opens when the queue is empty" if flagged else "")
        total = len(self.events)
        reviewed = total - flagged
        self.review_progress_label.setText(f"Reviewed {reviewed} of {total}" if total else "Nothing to review")
        self.review_progress.setValue(round(100 * reviewed / total) if total else 0)
        self.review_card.set_count(flagged if flagged else None)

    def select_next_review_event(self):
        """N: the next event waiting for review (the first one after the selected row, wrapping round)."""
        table = self.review_table
        if table.rowCount() == 0:
            return
        row = (table.currentRow() + 1) % table.rowCount()
        table.setCurrentCell(row, 0)
        table.selectRow(row)
        table.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _review_key(self, status: str):
        """C and X on the Review queue confirm or reject the selected event, as the buttons do."""
        if self.tabs.currentIndex() != 3 or self.review_table.currentRow() < 0:
            return
        if isinstance(QApplication.focusWidget(), (QLineEdit, QSpinBox, QComboBox)):
            return  # the key was typed into a field
        self.review_selected(status)

    def project_dir(self) -> Path | None:
        return self.db.path.parent if self.db else None

    def _build_ruling_box(self) -> VisionCard:
        """Match type and the reviewer-entered referee ruling (T601, 13.7, T705)."""
        self._loading_ruling = False
        self.team_dq_checks: dict[int, QCheckBox] = {}
        box = VisionCard(title="Match type and referee ruling")
        layout = box.body
        type_row = QHBoxLayout()
        self.match_type_combo = QComboBox()
        self.match_type_combo.addItem("Qualification", "qualification")
        self.match_type_combo.addItem("Playoff", "playoff")
        self.match_type_combo.setAccessibleName("Match type")
        type_label = QLabel("&Match type"); type_label.setBuddy(self.match_type_combo)
        type_row.addWidget(type_label); type_row.addWidget(self.match_type_combo); type_row.addStretch(1)
        layout.addLayout(type_row)

        self.qualification_panel = QWidget()
        qualification_layout = QVBoxLayout(self.qualification_panel); qualification_layout.setContentsMargins(0, 0, 0, 0)
        qualification_note = QLabel("Qualification DQ applies only to the disqualified team: it gets 0 match points and "
                                    "0 Ranking Points; its alliance partner is unaffected (T601). Enter only the Head Referee's ruling.")
        qualification_note.setWordWrap(True)
        qualification_layout.addWidget(qualification_note)
        self.team_dq_row = QHBoxLayout()
        self.team_dq_empty = QLabel("Seed robots to record a team DQ.")
        self.team_dq_row.addWidget(self.team_dq_empty); self.team_dq_row.addStretch(1)
        qualification_layout.addLayout(self.team_dq_row)
        layout.addWidget(self.qualification_panel)

        self.playoff_panel = QWidget()
        playoff_layout = QVBoxLayout(self.playoff_panel); playoff_layout.setContentsMargins(0, 0, 0, 0)
        playoff_note = QLabel("Playoff DQ applies to the whole alliance, which gets 0 match points. Playoffs award no "
                              "Ranking Points (13.7). If both alliances are DQ'd, enter the Head Referee's ruling (T705).")
        playoff_note.setWordWrap(True)
        playoff_layout.addWidget(playoff_note)
        alliance_row = QHBoxLayout()
        self.disq_red = QCheckBox("&Red alliance DQ"); self.disq_blue = QCheckBox("&Blue alliance DQ")
        self.disq_red.setAccessibleName("Red alliance disqualified (playoff)")
        self.disq_blue.setAccessibleName("Blue alliance disqualified (playoff)")
        self.match_final_check = QCheckBox("Match &final (all evidence reviewed)")
        self.match_final_check.setAccessibleName("Playoff match final")
        self.match_final_check.setToolTip("Mark the playoff match final once every event is reviewed so the reviewed score decides the winner or tie.")
        for widget in (self.disq_red, self.disq_blue, self.match_final_check): alliance_row.addWidget(widget)
        alliance_row.addStretch(1)
        playoff_layout.addLayout(alliance_row)
        ruling_row = QHBoxLayout()
        self.ruling_combo = QComboBox()
        self.ruling_combo.addItem("Pending referee ruling", None)
        self.ruling_combo.addItem("Red disqualified first (blue wins)", "red")
        self.ruling_combo.addItem("Blue disqualified first (red wins)", "blue")
        self.ruling_combo.addItem("Simultaneous DQ (tie; match replayed)", "simultaneous")
        self.ruling_combo.setAccessibleName("Referee ruling for a double disqualification")
        self.ruling_label = QLabel("Referee &decision for double DQ (T705)"); self.ruling_label.setBuddy(self.ruling_combo)
        ruling_row.addWidget(self.ruling_label); ruling_row.addWidget(self.ruling_combo); ruling_row.addStretch(1)
        playoff_layout.addLayout(ruling_row)
        layout.addWidget(self.playoff_panel)

        self.ruling_status = Callout("")
        self.ruling_status.setWordWrap(True)
        self.ruling_status.setAccessibleName("Match ruling status")
        layout.addWidget(self.ruling_status)
        self._sync_ruling_controls()
        return box

    def _selected_match_type(self) -> str:
        return str(self.match_type_combo.currentData() or "qualification")

    def _sync_ruling_controls(self):
        """Show only the controls that apply to the selected match type."""
        playoff = self._selected_match_type() == "playoff"
        self.qualification_panel.setVisible(not playoff)
        self.playoff_panel.setVisible(playoff)
        double_dq = self.disq_red.isChecked() and self.disq_blue.isChecked()
        self.ruling_combo.setEnabled(playoff and double_dq)
        self.ruling_label.setEnabled(playoff and double_dq)

    def _rebuild_team_dq_checks(self, robots, disqualified_ids: set[int]):
        for checkbox in self.team_dq_checks.values():
            self.team_dq_row.removeWidget(checkbox)
            checkbox.deleteLater()
        self.team_dq_checks = {}
        for index, robot in enumerate(robots):
            robot_id = int(robot["id"])
            checkbox = QCheckBox(f"Team {robot['team_number']} ({robot['alliance']}) DQ")
            checkbox.setAccessibleName(f"Team {robot['team_number']} {robot['alliance']} disqualified (qualification)")
            checkbox.setChecked(robot_id in disqualified_ids)
            checkbox.toggled.connect(self.save_match_ruling)
            self.team_dq_row.insertWidget(index, checkbox)
            self.team_dq_checks[robot_id] = checkbox
        self.team_dq_empty.setVisible(not robots)

    def load_match_ruling(self):
        """Show the stored match type and ruling; without a video, reset to a qualification match."""
        self._loading_ruling = True
        try:
            ruling = None
            robots = []
            if self.db and self.video_id is not None:
                ruling = self.db.match_ruling(self.video_id)
                robots = self.db.robots_for_video(self.video_id)
            match_type = ruling["match_type"] if ruling else "qualification"
            self.match_type_combo.setCurrentIndex(max(0, self.match_type_combo.findData(match_type)))
            alliances = ruling["playoff_disqualified"] if ruling else set()
            self.disq_red.setChecked("red" in alliances); self.disq_blue.setChecked("blue" in alliances)
            self.match_final_check.setChecked(bool(ruling and ruling["match_final"]))
            choice = None
            if ruling and ruling["simultaneous_disqualification"]:
                choice = "simultaneous"
            elif ruling:
                choice = ruling["first_disqualified"]
            self.ruling_combo.setCurrentIndex(max(0, self.ruling_combo.findData(choice)))
            self._rebuild_team_dq_checks(robots, ruling["qualification_disqualified_robot_ids"] if ruling else set())
        finally:
            self._loading_ruling = False
        self._sync_ruling_controls()

    def _ruling_from_controls(self) -> dict:
        if self._selected_match_type() == "qualification":
            return {"qualification_disqualified_robot_ids": sorted(
                robot_id for robot_id, checkbox in self.team_dq_checks.items() if checkbox.isChecked())}
        alliances = {alliance for alliance, checkbox in (("red", self.disq_red), ("blue", self.disq_blue))
                     if checkbox.isChecked()}
        choice = self.ruling_combo.currentData() if alliances == {"red", "blue"} else None
        return {"playoff_disqualified": alliances,
                "first_disqualified": choice if choice in {"red", "blue"} else None,
                "simultaneous_disqualification": choice == "simultaneous",
                "match_final": self.match_final_check.isChecked()}

    def save_match_ruling(self, *_):
        """Save the ruling shown in the controls; an invalid ruling is refused and the stored one shown."""
        if self._loading_ruling:
            return
        if not (self.disq_red.isChecked() and self.disq_blue.isChecked()) and self.ruling_combo.currentIndex() != 0:
            # A first-DQ or simultaneous ruling only exists for a double DQ.
            self._loading_ruling = True
            self.ruling_combo.setCurrentIndex(0)
            self._loading_ruling = False
        self._sync_ruling_controls()
        if not self.db or self.video_id is None:
            return
        try:
            self.db.set_match_ruling(self.video_id, self._selected_match_type(), **self._ruling_from_controls())
        except ValueError as exc:
            QMessageBox.warning(self, "Ruling not saved", str(exc))
            self.load_match_ruling()
        self.update_score_comparison()

    def match_type_changed(self, *_):
        if self._loading_ruling:
            return
        new_type = self._selected_match_type()
        if not self.db or self.video_id is None:
            self._sync_ruling_controls(); return
        ruling = self.db.match_ruling(self.video_id)
        if ruling["match_type"] == new_type:
            self._sync_ruling_controls(); return
        cleared = []
        if new_type == "playoff" and ruling["qualification_disqualified_robot_ids"]:
            teams = {int(robot["id"]): robot["team_number"] for robot in self.db.robots_for_video(self.video_id)}
            cleared.append("qualification team DQ for team " + ", ".join(
                str(teams[robot_id]) for robot_id in sorted(ruling["qualification_disqualified_robot_ids"])))
        if new_type == "qualification":
            if ruling["playoff_disqualified"]:
                cleared.append("playoff alliance DQ (" + ", ".join(sorted(ruling["playoff_disqualified"])) + ")")
            if ruling["first_disqualified"] or ruling["simultaneous_disqualification"]:
                cleared.append("double-DQ referee ruling")
            if ruling["match_final"]:
                cleared.append("playoff match final mark")
        if cleared:
            answer = QMessageBox.question(
                self, "Change match type",
                f"A {new_type} match cannot keep the " + "; ".join(cleared) +
                ". Change the match type and clear it?")
            if answer != QMessageBox.StandardButton.Yes:
                self.load_match_ruling()
                return
        try:
            self.db.set_match_type(self.video_id, new_type, clear_inapplicable=bool(cleared))
        except ValueError as exc:
            QMessageBox.warning(self, "Match type not changed", str(exc))
        self.load_match_ruling()
        self.update_score_comparison()

    def current_scoreboard(self, events, robots) -> dict:
        """The match board from the stored ruling and the thresholds shown in the Export tab."""
        if self.db is None or self.video_id is None:
            raise ValueError("Load a video before scoring a match.")
        video = dict(self.db.connection.execute("SELECT * FROM videos WHERE id=?", (self.video_id,)).fetchone())
        video.update(swarm_threshold=self.swarm_threshold.value(),
                     pollinator_1_threshold=self.pollinator_1_threshold.value(),
                     pollinator_2_threshold=self.pollinator_2_threshold.value())
        return match_scoreboard(video, [dict(robot) for robot in robots], [dict(event) for event in events])

    def _ruling_status_text(self, board: dict, flagged_count: int, robots) -> str:
        teams = {int(robot["id"]): robot["team_number"] for robot in robots}
        if board["match_type"] == "qualification":
            dq = board["ruling"]["qualification_disqualified_robot_ids"]
            if not dq:
                return "Qualification match: no team DQ recorded."
            return ("Qualification match: team " + ", ".join(str(teams[robot_id]) for robot_id in sorted(dq)) +
                    " DQ'd (0 match points, 0 Ranking Points); alliance partners keep their points (T601).")
        outcome = board["playoff_outcome"]
        if board["pending_referee_ruling"]:
            return ("PENDING REFEREE RULING: both alliances are DQ'd. Enter which alliance was disqualified first, "
                    "or a simultaneous DQ (T705). No winner is shown until then.")
        if outcome["resolved"] and outcome["tie"]:
            return "Playoff result: tie. The match is replayed (T705, 13.7.2)."
        if outcome["resolved"]:
            return f"Playoff result: {outcome['winner'].capitalize()} wins."
        if flagged_count:
            return f"Playoff result pending: {flagged_count} flagged event(s) need review, then mark the match final."
        return "Playoff result pending: mark the match final after reviewing all evidence."

    def build_rules_reference(self) -> str:
        resource_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
        reference = resource_root / "docs" / "BIOBUZZ_RULES.md"
        if reference.is_file():
            return reference.read_text(encoding="utf-8")
        return "# BIOBUZZ rules unavailable\n\nSee the official [Competition Manual TU09](https://ftc-resources.firstinspires.org/ftc/archive/2027/game/cm-html/BIOBUZZ%20Competition%20Manual%20-%20TU09.htm)."

    def save_settings(self):
        folder = self.project_dir()
        if not folder:
            QMessageBox.information(self, "Open a project", "Project settings are saved with the active project."); return
        settings = {"model_path": self.model_path_edit.text().strip(), "reid_model_path": self.reid_path_edit.text().strip(), "ffmpeg_path": self.ffmpeg_path_edit.text().strip(),
                    "confidence": self.confidence_spin.value(), "sample_fps": int(self.sample_rate.currentText()),
                    "tracking_mode": self.tracking_mode.currentData()}
        (folder / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        self.notify("Settings saved in this project.")

    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose local YOLO11n ONNX model", "", "ONNX model (*.onnx)")
        if path: self.model_path_edit.setText(path)

    def browse_reid(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose compatible local ReID model", "", "ReID model (*.onnx *.pt *.torchscript);;All files (*)")
        if path: self.reid_path_edit.setText(path)

    def browse_ffmpeg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose FFmpeg executable", "", "Executable (ffmpeg.exe);;All files (*)")
        if path: self.ffmpeg_path_edit.setText(path)

    def refresh_home(self):
        self.home_recent.clear()
        if not self.db or self.project_id is None:
            self._project_name = None
            self.home_project_label.setText("No project is open")
            self.home_project_path.setText("Create a project folder, or open an existing Control Vision project database.")
            self.home_empty.setText("Open a project to see its match videos.")
            self.home_empty.show()
            self._refresh_workflow()
            self._refresh_top_bar()
            self._sync_setup_pages()
            return
        project = self.db.connection.execute("SELECT name FROM projects WHERE id=?", (self.project_id,)).fetchone()
        self._project_name = project["name"]
        self.home_project_label.setText(project["name"])
        self.home_project_path.setText(str(self.db.path))
        for row in self.db.connection.execute("SELECT id,path,event_code,match_number,duration_s,analysis_status,is_holdout FROM videos WHERE project_id=? ORDER BY id DESC LIMIT 20", (self.project_id,)):
            state = {"ready": "Analysed", "unprocessed": "Not processed"}.get(row["analysis_status"], "Analysis did not finish")
            if load_result(result_path(self.project_dir(), int(row["id"]))) is not None:
                state = "Analysed"
            label = f"{Path(row['path']).name}  ·  {row['event_code'] or 'Practice'} {row['match_number'] or ''}  ·  {row['duration_s'] or 0:.0f}s  ·  {state}"
            if row["is_holdout"]:
                label += "  ·  ⚑ Holdout"
            item = QListWidgetItem(label); item.setData(Qt.ItemDataRole.UserRole, int(row['id'])); self.home_recent.addItem(item)
        self._sync_analysis_pages()
        self.home_empty.setText("No videos yet. Import a match video to start.")
        self.home_empty.setVisible(self.home_recent.count() == 0)
        self._refresh_workflow()
        self._refresh_top_bar()
        self._sync_setup_pages()

    def load_settings(self):
        folder = self.project_dir()
        if not folder: return
        path = folder / "settings.json"
        if not path.exists(): return
        try:
            settings = json.loads(path.read_text(encoding="utf-8"))
            self.model_path_edit.setText(settings.get("model_path", ""))
            mode_index = self.tracking_mode.findData(settings.get("tracking_mode", "yolo"))
            if mode_index >= 0: self.tracking_mode.setCurrentIndex(mode_index)
            self.reid_path_edit.setText(settings.get("reid_model_path", ""))
            self.ffmpeg_path_edit.setText(settings.get("ffmpeg_path", ""))
            self.confidence_spin.setValue(float(settings.get("confidence", 0.25)))
            self.sample_rate.setCurrentText(str(settings.get("sample_fps", 8)))
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            QMessageBox.warning(self, "Settings unavailable", f"Could not read this project's settings: {exc}")

    def start_zone_drawing(self):
        if self.video_id is None:
            QMessageBox.information(self, "Import a video", "Import or load a video before drawing zones."); return
        self._drawing_zone = True; self.field_map.draft = []; self.field_map.update()
        self.notify(f"Draw a {self.zone_type.currentText()} zone: click at least three vertices on the map, then double-click to finish.")

    def start_roi_drawing(self):
        if self.video_id is None:
            QMessageBox.information(self, "Import a video", "Import or load a video before drawing a scoring-element ROI."); return
        self._mode = "roi"; self.canvas.roi_points = []
        if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
        self.notify("Draw an image-space polygon around a HIVE CELL, FLOWER, or GARDEN; double-click to finish.")

    def start_named_roi_drawing(self, name: str):
        if self.video_id is None:
            QMessageBox.information(self, "Import a video", "Import or load a video before drawing scoreboard ROIs."); return
        self._mode = name; self.canvas.roi_points = []
        if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
        alliance = "red" if "red" in name else "blue"
        self.notify(f"On the final results screen, outline only the {alliance} score digits. Click at least three corners, then double-click to save.")

    def finish_roi(self):
        if self._mode not in {"roi", "scoreboard_red_roi", "scoreboard_blue_roi"}: return
        name = "goal_roi" if self._mode == "roi" else self._mode
        if len(self.canvas.roi_points) < 3:
            self.notify("The selected ROI needs at least three vertices."); return
        self.zones[name] = {"type": name, "points": self.canvas.roi_points.copy()}
        self.canvas.named_rois[name] = self.canvas.roi_points.copy()
        if name not in [self.zone_remove_combo.itemText(i) for i in range(self.zone_remove_combo.count())]:
            self.zone_remove_combo.addItem(name)
        self.db.save_calibration(self.video_id, self.corners, self.zones)
        self._mode = None
        if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
        message = "Scoring-element ROI saved. Ball-count changes remain flagged for human review." if name == "goal_roi" else f"{name.replace('_', ' ').title()} saved for local multi-frame OCR."
        self.notify(message)
        self._refresh_workflow()

    def remove_selected_zone(self):
        name = self.zone_remove_combo.currentText()
        if not name or name not in self.zones: return
        del self.zones[name]
        if name.endswith("_roi"):
            self.canvas.named_rois.pop(name, None)
            if name == "goal_roi": self.canvas.roi_points = []
        self.field_map.zones = self.zones; self.field_map.update()
        self.db.save_calibration(self.video_id, self.corners, self.zones)
        self.zone_remove_combo.removeItem(self.zone_remove_combo.currentIndex())
        self._refresh_workflow()

    def zone_map_click(self, x: float, y: float):
        if not self._drawing_zone: return
        self.field_map.draft.append([round(x, 3), round(y, 3)]); self.field_map.update()

    def finish_zone(self):
        if not self._drawing_zone: return
        if len(self.field_map.draft) < 3:
            self.notify("A zone needs at least three vertices."); return
        name, ok = QInputDialog.getText(self, "Name zone", f"Name this {self.zone_type.currentText()} zone")
        if not ok or not name.strip():
            self.field_map.draft = []; self.field_map.update(); self._drawing_zone = False; return
        clean_name = name.strip()
        if clean_name in self.zones:
            QMessageBox.warning(self, "Zone name already used", "Choose a unique zone name."); return
        if clean_name.endswith("_roi"):
            # Names ending in _roi are reserved for image-space ROIs.
            QMessageBox.warning(self, "Zone name reserved", "Field zone names cannot end in \"_roi\". Choose another name."); return
        self.zones[clean_name] = {"type": self.zone_type.currentText(), "points": self.field_map.draft.copy()}
        self.zone_remove_combo.addItem(clean_name)
        self.field_map.zones = self.zones; self.field_map.draft = []; self._drawing_zone = False
        self.db.save_calibration(self.video_id, self.corners, self.zones)
        self.field_map.update(); self.notify(f"Saved zone '{clean_name}'.")
        self._refresh_workflow()

    def reuse_calibration(self):
        if self.video_id is None or self.metadata is None:
            QMessageBox.information(self, "Import a video", "Import a video before reusing calibration."); return
        rows = self.db.connection.execute("SELECT v.id,v.path,v.width,v.height,c.corners_json,c.zones_json FROM videos v JOIN calibrations c ON c.video_id=v.id WHERE v.project_id=? AND v.id<>? ORDER BY v.id DESC",
                                          (self.project_id, self.video_id)).fetchall()
        if not rows:
            QMessageBox.information(self, "No saved calibration", "This project has no other calibrated video yet."); return
        labels = [f"{Path(row['path']).name} ({row['width']}×{row['height']})" for row in rows]
        choice, ok = QInputDialog.getItem(self, "Reuse calibration", "Choose a camera setup", labels, 0, False)
        if not ok: return
        source = rows[labels.index(choice)]
        corners = json.loads(source["corners_json"])
        sx, sy = self.metadata["width"] / source["width"], self.metadata["height"] / source["height"]
        self.corners = [[round(x * sx, 2), round(y * sy, 2)] for x, y in corners]
        self.zones = json.loads(source["zones_json"] or "{}")
        for roi_name, roi in self.zones.items():
            if roi_name.endswith("_roi"):
                roi["points"] = [[round(x * sx, 2), round(y * sy, 2)] for x, y in roi.get("points", [])]
        self.zone_remove_combo.clear(); self.zone_remove_combo.addItems(self.zones.keys())
        self.db.save_calibration(self.video_id, self.corners, self.zones)
        self.field_map.zones = self.zones; self.canvas.named_rois = {key: val.get("points", []) for key, val in self.zones.items() if key.endswith("_roi")}; self.canvas.roi_points = self.zones.get("goal_roi", {}).get("points", []); self.field_map.update()
        if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
        self.notify("Corners and user-drawn zones copied. Confirm they align with this camera view before processing.")
        self._refresh_workflow()

    def new_project(self):
        if _video_switch_blocked(self): return
        if not MainWindow.setup_edits_allow_leaving(self): return
        folder = QFileDialog.getExistingDirectory(self, "Choose project folder")
        if not folder:
            return
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "New project", "Project name")
        if not ok or not name.strip():
            return
        try:
            if self.db: self.db.close()
            self.db = ProjectDatabase(Path(folder) / "control_vision.sqlite")
            self.project_id = self.db.add_project(name.strip())
            self.reset_video_state()
            (Path(folder) / "run_logs").mkdir(exist_ok=True)
            self.load_settings()
            self.notify(f"Project ready: {name.strip()}")
            self.refresh_home()
            self._remember_project()
        except Exception as exc:
            # The previous database is already closed; never keep using it.
            if self.db: self.db.close()
            self.db, self.project_id = None, None
            self._clear_closed_project(f"Could not create project: {exc}")
            QMessageBox.critical(self, "Could not create project", str(exc))

    def open_project(self):
        if _video_switch_blocked(self): return
        if not MainWindow.setup_edits_allow_leaving(self): return
        selected, _ = QFileDialog.getOpenFileName(self, "Open Control Vision project", "", "Control Vision project (*.sqlite *.db)")
        if not selected:
            return
        self._open_project_file(Path(selected))

    def open_project_path(self, path) -> bool:
        """Open a project from the library; returns whether it opened."""
        if path is None or _video_switch_blocked(self): return False
        if not self.setup_edits_allow_leaving(): return False
        if not Path(path).is_file():
            # Opening a missing path would create an empty database there.
            self._show_status(f"Project file missing: {path}. Locate it from Projects.", "danger")
            self.refresh_dashboard()
            return False
        return self._open_project_file(Path(path))

    def open_library_project(self, path) -> bool:
        """Open a project picked on Home or Projects and show its newest match: its results when it was analysed,
        else Analyse video. Returns whether the project opened."""
        if not self.open_project_path(path):
            return False
        folder = self.project_dir()
        rows = self.db.connection.execute("SELECT id, analysis_status FROM videos WHERE project_id=? ORDER BY id DESC",
                                          (self.project_id,)).fetchall()
        # a result file that cannot be read (damaged, another version) is not an analysis
        analysed = [int(r["id"]) for r in rows
                    if folder is not None and load_result(result_path(folder, int(r["id"]))) is not None]
        video_id = analysed[0] if analysed else (int(rows[0]["id"]) if rows else None)
        if video_id is not None:
            self.load_saved_video_id(video_id)
        if video_id is not None and self.video_id == video_id:
            self._load_analysis()
        self._go_to_tab(RESULTS_TAB if self.analysis_result else ANALYZE_TAB)
        return True

    def _open_project_file(self, path: Path) -> bool:
        try:
            if self.db: self.db.close()
            self.db = ProjectDatabase(Path(path))
            project = self.db.connection.execute("SELECT id,name FROM projects ORDER BY id LIMIT 1").fetchone()
            if project is None:
                raise ValueError("This database does not contain a Control Vision project.")
            self.project_id = project["id"]
            self.reset_video_state()
            self.load_settings()
            (self.project_dir() / "run_logs").mkdir(exist_ok=True)
            self.notify(f"Project opened: {project['name']}")
            self.refresh_home()
        except Exception as exc:
            self.db = None
            self.project_id = None
            self._clear_closed_project(f"Could not open project: {exc}")
            QMessageBox.critical(self, "Could not open project", str(exc))
            return False
        self._remember_project()
        return True

    def _clear_closed_project(self, message: str):
        """After a failed project switch the previous project is closed: show no project or video."""
        self.reset_video_state()
        self._show_status(message, "danger")

    def reset_video_state(self):
        """Clear match-specific UI state when switching projects."""
        if self.capture:
            self.capture.release()
        self.capture = None
        self.video_id = self.video_path = self.metadata = None
        self.analysis_result = None
        self.robot_info: dict = {}   # the user's robot alliances and team numbers for the loaded analysis
        self.shot_fixes: dict = {}   # the user's fixes to its shots (app/shot_fixes.py)
        self._shot_frame = None
        self.scoreboard_ocr = None
        self.corners = []
        self.zones = {}
        self.seed_points = []
        self.robot_labels = []
        self.tracks = {}
        self.cycles = []
        self.events = []
        self.photo_rows = []
        self.current_time = self.duration = 0.0
        self.canvas.roi_points = []
        self.canvas.named_rois = {}
        self.canvas.show_placeholder()
        self.field_map.zones = {}
        self.field_map.tracks = {}
        self.field_map.current_time = 0.0
        self.field_map.update()
        self.zone_remove_combo.clear()
        self.official_red.clear()
        self.official_blue.clear()
        self.show_scoreboard_ocr(None)
        self.load_match_ruling()
        self.swarm_threshold.setValue(16); self.pollinator_1_threshold.setValue(4); self.pollinator_2_threshold.setValue(7)
        self.cycles_table.setRowCount(0)
        self.stats_table.setRowCount(0)
        self.review_table.setRowCount(0)
        self.scoring_table.setRowCount(0)
        self.clip_list.clear()
        self._set_results_enabled(False)
        self._show_status("Project opened. Load or import a match video to begin.")
        self.slider.setValue(0)
        self.refresh_result_tables()
        self.refresh_home()

    def _set_results_enabled(self, enabled: bool):
        """Hide saved analysis while a rerun is active or has failed."""
        if not enabled:
            self.tracks = {}
            self.cycles = []
            self.events = []
            self.photo_rows = []
            self.field_map.tracks = {}
            self.field_map.update()
            self.cycles_table.setRowCount(0)
            self.stats_table.setRowCount(0)
            self.review_table.setRowCount(0)
            self.scoring_table.setRowCount(0)
            self.clip_list.clear()
            if self.tabs.currentIndex() in RESULT_TABS:
                self.tabs.setCurrentIndex(QUEUE_TAB)
            self._set_review_badge(0)
            self._sync_gate(0)
        for index in RESULT_TABS:
            self.tabs.setTabEnabled(index, enabled)
        self._sync_nav()

    def _results_current(self) -> bool:
        if not self.db or self.video_id is None:
            return False
        row = self.db.connection.execute(
            "SELECT analysis_status FROM videos WHERE id=?", (self.video_id,)).fetchone()
        if row and row["analysis_status"] == "ready":
            return True
        message = ("Process this video before reviewing or exporting results."
                   if row and row["analysis_status"] == "unprocessed"
                   else "The last analysis did not finish. Process this video successfully before reviewing or exporting results.")
        QMessageBox.warning(self, "Analysis unavailable", message)
        return False

    def import_video(self):
        if _video_switch_blocked(self): return
        if not self.db or self.project_id is None:
            QMessageBox.information(self, "Create a project", "Create or open a project before importing a video.")
            return
        selected, _ = QFileDialog.getOpenFileName(self, "Import match video", "", "Videos (*.mp4 *.mov *.mkv)")
        if not selected:
            return
        path = Path(selected)
        try:
            metadata = probe_video(path)
            video_warnings = list(metadata.get("warnings", []))
            if video_warnings:
                QMessageBox.warning(self, "Video quality warning", "\n".join(video_warnings) + "\n\nYou can still import this video.")
            event_code, ok = QInputDialog.getText(self, "Match details", "Event code (optional)")
            if not ok: return
            match_number, ok = QInputDialog.getText(self, "Match details", "Match number (optional, e.g. Q12)")
            if not ok: return
            cap = cv2.VideoCapture(str(path)); ok, frame = cap.read(); cap.release()
            if not ok:
                raise VideoError(f"Could not read the first frame from {path.name}.")
            video_id = self.db.add_video(self.project_id, path, metadata, event_code.strip() or None, match_number.strip() or None)
        except Exception as exc:
            QMessageBox.critical(self, "Video import failed", str(exc)); return
        if self.capture: self.capture.release()
        self.video_id, self.video_path, self.metadata = video_id, path, metadata
        self.scoreboard_ocr = None
        self.corners.clear(); self.seed_points.clear(); self.robot_labels.clear(); self.tracks.clear(); self.zones.clear(); self.cycles.clear(); self.events = []
        self.zone_remove_combo.clear(); self.official_red.clear(); self.official_blue.clear()
        self.show_scoreboard_ocr(None)
        self.load_match_ruling()
        self.swarm_threshold.setValue(int(self.scoring_config["ranking_points"]["thresholds_by_event_type"]["standard"]["swarm_leave_park_points"]))
        self.pollinator_1_threshold.setValue(int(self.scoring_config["ranking_points"]["thresholds_by_event_type"]["standard"]["pollinator_1_hive_tips"]))
        self.pollinator_2_threshold.setValue(int(self.scoring_config["ranking_points"]["thresholds_by_event_type"]["standard"]["pollinator_2_hive_tips"]))
        self.canvas.roi_points = []
        self.canvas.named_rois = {}
        self.field_map.zones = {}; self.field_map.tracks = {}; self.field_map.update()
        self._set_results_enabled(False)
        self.duration = float(metadata["duration_s"])
        self.capture = cv2.VideoCapture(str(path))
        self.canvas.show_frame(frame)
        self.slider.setValue(0)
        message = f"{path.name}: {metadata['width']}×{metadata['height']}, {metadata['fps']:.2f} fps, {self.duration:.1f} s"
        if video_warnings: message += " — warning: " + " ".join(video_warnings)
        self._show_status(message, "pending" if video_warnings else "info")
        self.notify("Video imported. Select the field corners in this order: top-left, top-right, bottom-right, bottom-left.")
        self.refresh_home()

    def load_saved_video(self):
        if _video_switch_blocked(self): return
        if not self.db or self.project_id is None:
            QMessageBox.information(self, "Open a project", "Open a project before loading one of its saved videos.")
            return
        videos = self.db.connection.execute(
            "SELECT id,path,duration_s,width,height,official_red,official_blue,red_disqualified,blue_disqualified,swarm_threshold,pollinator_1_threshold,pollinator_2_threshold,scoreboard_ocr_json,tracking_mode FROM videos WHERE project_id=? ORDER BY id DESC", (self.project_id,)
        ).fetchall()
        if not videos:
            QMessageBox.information(self, "No videos", "This project has no imported videos yet.")
            return
        choices = [f"#{row['id']} {Path(row['path']).name} — {row['duration_s'] or 0:.1f}s" for row in videos]
        from PySide6.QtWidgets import QInputDialog
        choice, ok = QInputDialog.getItem(self, "Load saved video", "Video", choices, 0, False)
        if not ok: return
        video = videos[choices.index(choice)]
        self.load_saved_video_id(int(video["id"]))

    def load_saved_video_id(self, video_id: int | None):
        if _video_switch_blocked(self): return
        if not self.db or self.project_id is None or video_id is None: return
        video = self.db.connection.execute(
            "SELECT id,path,duration_s,width,height,official_red,official_blue,red_disqualified,blue_disqualified,swarm_threshold,pollinator_1_threshold,pollinator_2_threshold,scoreboard_ocr_json,tracking_mode,analysis_status FROM videos WHERE project_id=? AND id=?",
            (self.project_id, int(video_id)),
        ).fetchone()
        if video is None: return
        mode_index = self.tracking_mode.findData(video["tracking_mode"] or "yolo")
        if mode_index >= 0: self.tracking_mode.setCurrentIndex(mode_index)
        path = Path(video["path"])
        if not path.is_file():
            QMessageBox.warning(self, "Video unavailable", f"The saved video path no longer exists: {path}")
            return
        try:
            metadata = probe_video(path)
            cap = cv2.VideoCapture(str(path)); read_ok, frame = cap.read()
            if not read_ok:
                cap.release(); raise VideoError(f"Could not read the first frame from {path.name}.")
        except Exception as exc:
            QMessageBox.critical(self, "Could not load video", str(exc)); return
        if self.capture: self.capture.release()
        self.capture = cap
        self.video_id, self.video_path, self.metadata = video["id"], path, metadata
        results_available = video["analysis_status"] == "ready"
        self._set_results_enabled(results_available)
        self.duration = float(metadata["duration_s"]); self.current_time = 0
        self.official_red.setText(str(video["official_red"]) if video["official_red"] is not None else "")
        self.official_blue.setText(str(video["official_blue"]) if video["official_blue"] is not None else "")
        self.load_match_ruling()
        self.swarm_threshold.setValue(int(video["swarm_threshold"])); self.pollinator_1_threshold.setValue(int(video["pollinator_1_threshold"])); self.pollinator_2_threshold.setValue(int(video["pollinator_2_threshold"]))
        calibration = self.db.connection.execute("SELECT corners_json FROM calibrations WHERE video_id=?", (self.video_id,)).fetchone()
        self.corners = json.loads(calibration["corners_json"]) if calibration else []
        zones_row = self.db.connection.execute("SELECT zones_json FROM calibrations WHERE video_id=?", (self.video_id,)).fetchone()
        self.zones = json.loads(zones_row["zones_json"] or "{}") if zones_row else {}
        self.field_map.zones = self.zones
        self.canvas.roi_points = self.zones.get("goal_roi", {}).get("points", [])
        self.canvas.named_rois = {key: val.get("points", []) for key, val in self.zones.items() if key.endswith("_roi")}
        self.scoreboard_ocr = json.loads(video["scoreboard_ocr_json"]) if video["scoreboard_ocr_json"] else None
        self.show_scoreboard_ocr(self.scoreboard_ocr)
        self.zone_remove_combo.clear(); self.zone_remove_combo.addItems(self.zones.keys())
        self.events = self.db.events_for_video(self.video_id) if results_available else []
        self.photo_rows = self.db.photos_for_video(self.video_id) if results_available else []
        robots = self.db.connection.execute("SELECT id,team_number,alliance,seed_x,seed_y FROM robots WHERE video_id=? ORDER BY id", (self.video_id,)).fetchall()
        self.seed_points = [(row["id"], row["seed_x"], row["seed_y"]) for row in robots if row["seed_x"] is not None and row["seed_y"] is not None]
        self.robot_labels = [f"{row['team_number']} ({row['alliance']})" for row in robots]
        self.canvas.show_frame(frame, [(int(x), int(y), str(index + 1)) for index, (x, y) in enumerate(self.corners)])
        self.refresh_home()
        warning_note = (" Warning: " + " ".join(metadata["warnings"])) if metadata.get("warnings") else ""
        self._show_status(f"Loaded {path.name}. Corners: {len(self.corners)}/4; seeded identities: {len(self.seed_points)}.{warning_note}", "pending" if warning_note else "info")
        rows = self.db.connection.execute("SELECT robot_id,t_s,x_ft,y_ft FROM tracks WHERE robot_id IN (SELECT id FROM robots WHERE video_id=?) ORDER BY frame", (self.video_id,)).fetchall() if results_available else []
        self.field_map.current_time = 0
        self._show_trails() if results_available else self._clear_trails()
        self.refresh_result_tables()
        self._load_analysis()
        if self.analysis_result and not results_available and video["analysis_status"] == "unprocessed":
            self._show_status(f"Loaded {path.name}: its saved analysis is in Results.{warning_note}",
                              "pending" if warning_note else "info")
        elif not results_available:
            unprocessed = video["analysis_status"] == "unprocessed"
            # A run that did not finish is an error, like the Process step's failed state.
            tone = "danger" if not unprocessed else ("pending" if warning_note else "info")
            self._show_status((
                "This video has not been analysed yet. Press Analyse to get the results."
                if unprocessed
                else "The last analysis did not finish. Saved results are hidden until this video is processed successfully."
            ) + warning_note, tone)
        self.auto_calibrate()

    def select_corner(self):
        if self.video_path is None: return
        self._mode = "corner"
        self.notify(f"Click corner {len(self.corners) % 4 + 1} of 4 in order (top-left, top-right, bottom-right, bottom-left).")

    def seed_robot(self):
        if self.video_path is None: return
        if len(self.seed_points) >= 4:
            QMessageBox.information(self, "Robot limit", "Up to four robots can be seeded for a match."); return
        self._mode = "robot"
        self.notify("Click a robot near its ground-contact point to assign its team and alliance.")

    def canvas_click(self, x, y):
        if self._mode == "corner":
            if len(self.corners) >= 4:
                # Selecting corners again starts a new calibration.
                self.corners.clear()
            self.corners.append([x, y]); self._mode = None
            annotations = [(int(cx), int(cy), f"{i+1}") for i, (cx, cy) in enumerate(self.corners)]
            if self.video_path:
                cap = cv2.VideoCapture(str(self.video_path)); ok, frame = cap.read(); cap.release()
                if ok: self.canvas.show_frame(frame, annotations)
            if len(self.corners) == 4:
                try:
                    from control_vision.pipeline.homography import matrix_from_corners, reprojection_error_px
                    matrix_from_corners(self.corners)
                    self.db.save_calibration(self.video_id, self.corners, self.zones)
                    self.field_map.update()
                    self._show_status(f"Calibration saved. Four-corner interpolation residual: {reprojection_error_px(self.corners):.2f} px (this is not an independent accuracy check).")
                except Exception as exc:
                    self.corners.clear()
                    self._show_status(f"Calibration not saved: {exc} Use Calibrate to select the 4 corners again.", "danger")
                    if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
                    QMessageBox.warning(self, "Invalid calibration", str(exc))
        elif self._mode == "robot":
            dialog = IdentityDialog(self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                robot_id = self.db.add_robot(self.video_id, dialog.team.value(), dialog.alliance.currentText(), x, y)
                self.seed_points.append((robot_id, x, y))
                self.robot_labels.append(f"{dialog.team.value()} ({dialog.alliance.currentText()})")
                self._show_status("Robot identities: " + ", ".join(self.robot_labels))
                if self.capture:
                    self.capture.set(cv2.CAP_PROP_POS_MSEC, 0); ok, frame = self.capture.read()
                    if ok: self.canvas.show_frame(frame, [(sx, sy, label) for (_, sx, sy), label in zip(self.seed_points, self.robot_labels)])
            self._mode = None
        elif self._mode == "roi" or self._mode in {"scoreboard_red_roi", "scoreboard_blue_roi"}:
            self.canvas.roi_points.append([x, y])
            if hasattr(self.canvas, "_last_frame"): self.canvas.show_frame(self.canvas._last_frame)
        self._refresh_workflow()

    def process(self):
        if not self.db or not self.video_path or len(self.corners) != 4 or not self.seed_points:
            QMessageBox.information(self, "Setup incomplete", "Create a project, import a video, select four corners, and seed at least one robot first.")
            return
        mode = self.tracking_mode.currentData()
        model_path = self.model_path_edit.text().strip()
        if mode == "yolo":
            if not model_path:
                model_path, _ = QFileDialog.getOpenFileName(self, "Select local YOLO11n ONNX model", "models", "ONNX model (*.onnx)")
                if not model_path: return
                self.model_path_edit.setText(model_path)
            if not Path(model_path).is_file():
                QMessageBox.warning(self, "Model not found", f"No model file exists at {model_path}. Choose Seeded optical flow for model-free tracking or select a trained local YOLO model in Settings.")
                return
        settings_path = self.project_dir() / "settings.json"
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
        except (OSError, json.JSONDecodeError):
            settings = {}
        log_dir = Path(self.db.path).parent / "run_logs"
        log_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.logger = logging.getLogger(f"control_vision.{stamp}"); self.logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_dir / f"run-{stamp}.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s")); self.logger.addHandler(handler)
        self.logger.info("Video probed: %s; %s", self.video_path, self.metadata)
        self.logger.info("Zones: %s; sample fps: %s; confidence threshold: %s; tracking mode: %s", self.zones, self.sample_rate.currentText(), self.confidence_spin.value(), mode)
        self.db.set_analysis_status(self.video_id, "running")
        self._set_results_enabled(False)
        self.process_btn.setEnabled(False)
        photos_dir = self.project_dir() / "photos"
        alliances = {row["id"]: row["alliance"] for row in self.db.robots_for_video(self.video_id)}
        seeded = {seed[0] for seed in self.seed_points}
        # Mid-match clicks for robots that are not seeded this run are left out (track_video rejects them).
        reseeds = [(row["robot_id"], row["t_s"], row["x_px"], row["y_px"])
                   for row in self.db.reseeds_for_video(self.video_id) if row["robot_id"] in seeded]
        if reseeds:
            self.logger.info("Applying %d reviewer re-seed(s): %s", len(reseeds), reseeds)
        self._worker = ProcessingWorker((self.video_path, Path(model_path), self.corners.copy(), self.seed_points.copy(),
                                         float(self.sample_rate.currentText()), self.logger, photos_dir, self.confidence_spin.value(),
                                         self.zones.get("goal_roi", {}).get("points"), self.reid_path_edit.text().strip(), mode, alliances,
                                         reseeds))
        self._thread = QThread(self); self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.show_progress)
        self._worker.done.connect(self.processing_done)
        self._worker.failed.connect(self.processing_failed)
        self._worker.done.connect(self._thread.quit); self._worker.failed.connect(self._thread.quit)
        self._processing_active = True
        self._progress = ("Starting", 0.0)
        self._stage_started = time.monotonic()
        self._stages = [[STAGE_PREPARE, "done", "0:00"], [STAGE_SAVE, "pending", "—"]]
        self.stage_list.set_stages(self._stages)
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} Processing {self.video_path.name} "
                              f"({self.sample_rate.currentText()} fps, {mode})")
        self._show_status("Starting analysis…")
        self.status_progress.setValue(0); self._show_processing(True)
        self.steps_scroll.ensureWidgetVisible(self._process_step)
        self._refresh_workflow()
        try:
            self._thread.start()
        except Exception as exc:
            self.processing_failed(f"Could not start analysis: {exc}")

    def show_progress(self, stage, percent, detail):
        self._show_status(f"{stage} — {percent:.0f}% — {detail}")
        self.status_progress.setValue(max(0, min(100, round(percent))))
        self._step_widgets["process"][1].setText(f"{stage} — {percent:.0f}%")
        self._progress = (stage, float(percent))
        self._advance_stage(stage, f"{percent:.0f}%")
        self.refresh_queue()

    @staticmethod
    def _clock(seconds: float) -> str:
        return f"{int(seconds // 60)}:{int(seconds % 60):02d}"

    def _advance_stage(self, stage: str | None, detail: str = "", state: str = "current"):
        """Move the stage list on: ``stage`` becomes current (inserted before the last stage when it is new); the
        stage that was current is done, with how long it took. ``stage`` None finishes or fails the current one."""
        stages = getattr(self, "_stages", None)
        if not stages:
            return
        now = time.monotonic()
        current = next((entry for entry in stages if entry[1] == "current"), None)
        if stage is not None and current is not None and current[0] == stage:
            current[2] = detail
        else:
            if current is None and stage is None and state == "failed":
                # Failed before the tracker reported: the first stage still to run is the one that failed.
                current = next((entry for entry in stages if entry[1] == "pending"), None)
            if current is not None:
                current[1] = state if stage is None else "done"
                if current[1] == "done":
                    current[2] = self._clock(now - self._stage_started)
            if stage is not None:
                entry = next((entry for entry in stages if entry[0] == stage), None)
                if entry is None:
                    entry = [stage, "pending", "—"]
                    stages.insert(len(stages) - 1, entry)
                entry[1], entry[2] = "current", detail
                self._stage_started = now
        self.stage_list.set_stages(stages)

    def processing_done(self, rows):
        (track_rows, _, _), tracking_mode = rows
        if not track_rows:
            # The seeded preview suspends uncertain tracks and may record
            # nothing; an empty run must not be presented as an analysis.
            method = "The seeded preview" if tracking_mode == "seeded_optical_flow" else "Tracking"
            self.processing_failed(
                f"{method} did not record a confident position for any seeded robot, so no results were saved "
                "and this video is not analysed. Seed each robot on a clear frame where it is fully visible, "
                "or use a trained YOLO model.")
            return
        try:
            self._store_processing_results(rows)
        except Exception as exc:
            logger = getattr(self, "logger", None)
            if logger: logger.exception("Saving analysis results failed")
            self.processing_failed(f"Could not save the analysis results: {exc}")
            return
        if self.capture: self.timer.start()
        self._processing_active = False
        self._show_processing(False)
        self._refresh_workflow()

    def _store_processing_results(self, rows):
        (track_rows, photos, roi_events), tracking_mode = rows
        self._advance_stage(STAGE_SAVE, "")
        self.db.set_tracking_mode(self.video_id, tracking_mode)
        robot_ids = [seed[0] for seed in self.seed_points]
        self.db.replace_tracks(track_rows, robot_ids)
        self.db.replace_photos(robot_ids, photos)
        self.photo_rows = photos
        saved_mode = self.db.connection.execute("SELECT tracking_mode FROM videos WHERE id=?", (self.video_id,)).fetchone()
        preview_only = bool(saved_mode and saved_mode["tracking_mode"] == "seeded_optical_flow")
        cycles, cycle_events = ([], []) if preview_only else count_zone_cycles(track_rows, self.zones)
        self.db.replace_analysis(robot_ids, cycles, cycle_events + roi_events)
        self.db.set_analysis_status(self.video_id, "ready")
        self._set_results_enabled(True)
        self.cycles = self.db.cycles_for_video(self.video_id)
        self.events = self.db.events_for_video(self.video_id)
        by_id = {}
        for robot_id, frame, t_s, x, y, conf in track_rows:
            by_id.setdefault(robot_id, []).append((t_s, x, y))
        self._show_trails()
        self._advance_stage(None, state="done")
        tracking_method = "seeded optical flow" if tracking_mode == "seeded_optical_flow" else "YOLO tracking"
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} {tracking_method} complete: {len(track_rows):,} mapped robot samples; {len(self.cycles)} zone-trip cycles; {len(photos)} robot photos")
        if tracking_mode == "seeded_optical_flow":
            self.log_view.addItem("Accuracy note: optical-flow is a trail preview only. Cycle counts and movement statistics are omitted; verify every identity and position before any use as evidence.")
        message = f"Analysis complete. Samples: {len(track_rows):,}; cycle/event candidates: {len(self.events)}. Review points and statuses before reporting scores."
        missing = missing_robot_labels(self.db.robots_for_video(self.video_id), robot_ids, track_rows)
        if missing:
            note = ("No confident position was recorded for " + ", ".join(missing) +
                    "; their trails and statistics are empty.")
            self.log_view.addItem(note)
            message += " " + note
        self._show_status(message, "pending" if missing else "info")
        self.refresh_result_tables()

    def refresh_result_tables(self):
        if not self.db or self.video_id is None: return
        status = self.db.connection.execute(
            "SELECT analysis_status FROM videos WHERE id=?", (self.video_id,)).fetchone()
        if status and status["analysis_status"] != "ready":
            self._set_results_enabled(False)
            return
        self.cycles = self.db.cycles_for_video(self.video_id)
        self.events = self.db.events_for_video(self.video_id)
        robots = self.db.robots_for_video(self.video_id)
        self.review_robot.clear()
        self.review_robot.addItem("Unassigned — choose a robot only if the video supports it", None)
        for robot in robots:
            self.review_robot.addItem(f"{robot['team_number']} ({robot['alliance']})", robot["id"])
        self.cycles_table.setRowCount(len(self.cycles))
        for row_index, cycle in enumerate(self.cycles):
            values = [cycle["team_number"], cycle["alliance"], f"{cycle['start_t_s']:.2f}", f"{cycle['end_t_s']:.2f}", cycle["pickup_zone"], cycle["scoring_zone"]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value)); self.cycles_table.setItem(row_index, col, item)
            self.cycles_table.item(row_index, 0).setData(Qt.ItemDataRole.UserRole, cycle["start_t_s"])
        track_rows = [tuple(row) for row in self.db.tracks_for_video(self.video_id)]
        saved_mode = self.db.connection.execute(
            "SELECT tracking_mode FROM videos WHERE id=?", (self.video_id,)).fetchone()
        preview_only = bool(saved_mode and saved_mode["tracking_mode"] == "seeded_optical_flow")
        stats = {} if preview_only else robot_statistics(track_rows, [dict(row) for row in self.cycles], self.zones)
        self.load_match_ruling()
        self.stats_table.setRowCount(len(robots))
        for row_index, robot in enumerate(robots):
            values = stats.get(robot["id"], {"cycles": "Preview only" if preview_only else 0,
                                                "cycle_time_avg_s": None if preview_only else 0,
                                                "top_speed_ft_s": None if preview_only else 0,
                                                "distance_ft": None if preview_only else 0})
            zone_seconds = values.get("zone_time_s", {})
            zone_summary = "Unavailable in preview mode" if preview_only else ", ".join(f"{name}: {seconds:.1f}" for name, seconds in zone_seconds.items())
            display = [robot["team_number"], robot["alliance"], values["cycles"], "—" if preview_only else f"{values['cycle_time_avg_s']:.2f}", "—" if preview_only else f"{values['top_speed_ft_s']:.2f}", "—" if preview_only else f"{values['distance_ft']:.2f}", zone_summary, "", ""]  # points columns: update_score_comparison
            for col, value in enumerate(display): self.stats_table.setItem(row_index, col, QTableWidgetItem(str(value)))
        flagged = [event for event in self.events if event["status"] == "flagged"]
        self.review_table.setRowCount(len(flagged))
        # The review controls describe one event; require a fresh selection
        # after every rebuild so stale values are never applied to another row.
        self.review_table.setCurrentCell(-1, -1)
        clips_by_event = {row["scoring_event_id"]: row for row in self.db.clips_for_video(self.video_id)}
        for row_index, event in enumerate(flagged):
            clip = clips_by_event.get(event["id"])
            event_label = self.event_types.get(event["event_type"], {}).get("label", "Unclassified / other")
            phase, remaining = classify_match_time(float(event["t_s"]), self.scoring_config["match_periods_s"])
            values = [f"{event['t_s']:.2f}s {phase} ({remaining:.0f}s left)", event["team_number"], event["alliance"], event["event_alliance"], event_label, event["points"], theme.confidence_label(event["confidence"]), theme.status_label(event["status"]), Path(clip["path"]).name if clip else "Not generated"]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value)); self.review_table.setItem(row_index, col, item)
            self.review_table.item(row_index, 0).setData(Qt.ItemDataRole.UserRole, event["id"])
            self.review_table.item(row_index, 7).setData(STATUS_ROLE, event["status"])
            self._paint_event_row(self.review_table, row_index, event["status"], event["confidence"])
        self._set_review_badge(len(flagged))
        self._sync_gate(len(flagged))
        self.scoring_table.setRowCount(len(self.events))
        for row_index, event in enumerate(self.events):
            event_label = self.event_types.get(event["event_type"], {}).get("label", "Unclassified / other")
            phase, remaining = classify_match_time(float(event["t_s"]), self.scoring_config["match_periods_s"])
            values = [f"{event['t_s']:.2f}s {phase} ({remaining:.0f}s left)", event["team_number"], event["alliance"], event["event_alliance"], event_label, event["points"], theme.confidence_label(event["confidence"]), theme.status_label(event["status"])]
            for col, value in enumerate(values): self.scoring_table.setItem(row_index, col, QTableWidgetItem(str(value)))
            self.scoring_table.item(row_index, 0).setData(Qt.ItemDataRole.UserRole, event["t_s"])
            self.scoring_table.item(row_index, 7).setData(STATUS_ROLE, event["status"])
            self._paint_event_row(self.scoring_table, row_index, event["status"], event["confidence"])
        self.refresh_clips()
        self.update_score_comparison()
        self.refresh_queue()
        if self.tabs.currentIndex() == RESULTS_TAB:
            self.refresh_results()

    def jump_to_cycle(self, row: int, column: int):
        item = self.cycles_table.item(row, 0)
        if item: self.seek(round(float(item.data(Qt.ItemDataRole.UserRole)) / max(self.duration, 0.001) * 1000))

    def jump_to_event(self, row: int, column: int):
        item = self.scoring_table.item(row, 0)
        if item: self.seek(round(float(item.data(Qt.ItemDataRole.UserRole)) / max(self.duration, 0.001) * 1000))

    def add_manual_event(self):
        if not self.db or self.video_id is None or self.review_robot.count() <= 1:
            QMessageBox.information(self, "Set up robot identities", "Seed at least one robot before adding a scoring event."); return
        if self.review_robot.currentData() is None:
            QMessageBox.information(self, "Choose a robot", "Choose the attributed robot in Review before adding an event at the current video time."); return
        self.db.add_scoring_event(int(self.review_robot.currentData()), self.current_time)
        self.refresh_result_tables()
        self.notify(f"Added a flagged scoring candidate at {self.current_time:.2f}s. Classify it after reviewing the video.")

    def review_selected(self, status: str):
        row = self.review_table.currentRow()
        if row < 0 or not self.db: return
        event_id = self.review_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        robot_id = self.review_robot.currentData()
        try:
            self.db.review_event(event_id, status, self.review_points.value(), robot_id, self.review_type.currentData(), self.review_confidence.currentText(), self.review_alliance.currentData())
        except ValueError as exc:
            QMessageBox.warning(self, "Review not saved", str(exc)); return
        self.refresh_result_tables()

    def review_type_changed(self, index: int):
        event_type = self.review_type.currentData()
        if event_type in self.event_types:
            self.review_points.setValue(int(self.event_types[event_type]["points"]))
            robot_id = self.review_robot.currentData()
            robot = self.db.connection.execute("SELECT alliance FROM robots WHERE id=?", (robot_id,)).fetchone() if self.db and robot_id is not None else None
            if robot and self.event_types[event_type].get("recipient") == "opponent":
                recipient = "blue" if robot["alliance"] == "red" else "red"
                self.review_alliance.setCurrentIndex(self.review_alliance.findData(recipient))
            selected = self.review_table.currentRow()
            event = None
            if 0 <= selected < self.review_table.rowCount():
                event_id = self.review_table.item(selected, 0).data(Qt.ItemDataRole.UserRole)
                event = next((entry for entry in self.events if entry["id"] == event_id), None)
            if event and event_type.startswith("flower_") and float(event["t_s"]) < float(self.scoring_config["match_periods_s"]["flower_unlock_elapsed_s"]):
                self.review_rule_hint.setText("TU09 G410: FLOWER scoring starts with 60 seconds left in TELEOP. This early achievement can still score, but each early NECTAR may receive a 20-point Major Foul; verify the official call and add the penalty separately if recorded.")
            elif event_type in {"minor_foul", "major_foul"}:
                self.review_rule_hint.setText("Foul credits are awarded to the opponent alliance. Preserve the offending robot attribution and set the recipient alliance separately. Only record referee-assessed fouls.")
            else:
                self.review_rule_hint.setText("Scoring recipient can differ from the attributed robot. Confirm achievement evidence and receiver from the rule criteria before marking confirmed.")

    def load_review_selection(self, row: int, column: int, previous_row: int, previous_column: int):
        if row < 0 or row >= self.review_table.rowCount(): return
        item = self.review_table.item(row, 0)
        if not item: return
        event_id = item.data(Qt.ItemDataRole.UserRole)
        event = next((entry for entry in self.events if entry["id"] == event_id), None)
        if not event: return
        self.review_type.blockSignals(True)
        index = self.review_type.findData(event["event_type"])
        self.review_type.setCurrentIndex(index if index >= 0 else 0)
        self.review_type.blockSignals(False)
        robot_index = 0 if event["robot_id"] is None else self.review_robot.findData(event["robot_id"])
        self.review_robot.setCurrentIndex(robot_index if robot_index >= 0 else 0)
        self.review_points.setValue(int(event["points"]))
        self.review_confidence.setCurrentText(event["confidence"])
        alliance_index = self.review_alliance.findData(event["scoring_alliance"])
        self.review_alliance.setCurrentIndex(alliance_index if alliance_index >= 0 else 0)

    def update_score_comparison(self, *_):
        if not self.db or self.video_id is None:
            self.score_compare.setText("Video totals include confirmed events only.")
            self.score_compare.set_tone("info")
            self.ruling_status.setText(""); self.ruling_status.set_tone(None); return
        events = self.db.events_for_video(self.video_id)
        robots = [dict(row) for row in self.db.robots_for_video(self.video_id)]
        try:
            board = self.current_scoreboard(events, robots)
        except ValueError as exc:
            self.score_compare.setText(f"Score unavailable: {exc}")
            self.score_compare.set_tone("danger")
            self.ruling_status.setText(str(exc)); self.ruling_status.set_tone("danger"); return
        flagged_count = sum(event["status"] == "flagged" for event in events)
        self.ruling_status.setText(self._ruling_status_text(board, flagged_count, robots))
        self.ruling_status.set_tone("pending" if board["pending_referee_ruling"] else None)
        has_tracks = self.db.connection.execute("SELECT 1 FROM tracks WHERE robot_id IN (SELECT id FROM robots WHERE video_id=?) LIMIT 1", (self.video_id,)).fetchone()
        if not events and not has_tracks:
            self.score_compare.setText("No analysis has run for this video yet.")
            self.score_compare.set_tone("info"); return
        self.score_compare.set_tone("pending" if flagged_count else "info")
        totals = board["alliance_points"]
        playoff = board["match_type"] == "playoff"
        dq_ids = board["ruling"]["qualification_disqualified_robot_ids"]
        dq_alliances = board["ruling"]["playoff_disqualified"]
        if self.stats_table.rowCount() == len(robots):
            for row_index, robot in enumerate(robots):
                robot_id = int(robot["id"])
                points = str(board["team_points"].get(robot_id, 0))
                if robot_id in dq_ids or robot["alliance"] in dq_alliances:
                    points += " (DQ)"
                ranking = "— (playoff)" if playoff else str(board["team_ranking_points"].get(robot_id, 0))
                self.stats_table.setItem(row_index, 7, QTableWidgetItem(points))
                self.stats_table.setItem(row_index, 8, QTableWidgetItem(ranking))
        if playoff:
            state = ("UNREVIEWED — final score pending" if flagged_count else
                     "Marked final" if board["match_resolved"] else "Not marked final")
        else:
            state = ("UNREVIEWED — final score pending" if flagged_count else
                     "Reviewed" if board["match_resolved"] else "No scoring events reviewed")
        parts = [f"{state}. Video total — red {totals['red']}, blue {totals['blue']}, match {sum(totals.values())}; flagged events: {flagged_count}."]
        for alliance, edit in (("red", self.official_red), ("blue", self.official_blue)):
            raw = edit.text().strip()
            if raw.isdigit(): parts.append(f"{alliance.capitalize()} official {int(raw)}; difference {totals[alliance] - int(raw):+d}")
        self.score_compare.setText("  ".join(parts))
        if playoff:
            self.ranking_summary.setText("Playoff match: teams do not earn Ranking Points (13.7); "
                                         "the winner advances in the bracket.")
            return
        rp = board["ranking_points"]
        self.ranking_summary.setText(
            f"Ranking Points per team (standard thresholds: SWARM ≥{board['swarm_threshold']} Leave+Park points; "
            f"POLLINATOR 1 ≥{board['pollinator_thresholds'][0]} HIVE TIPS; POLLINATOR 2 ≥{board['pollinator_thresholds'][1]}): "
            f"Red {rp['red']['total']} [SWARM {rp['red']['SWARM']}, P1 {rp['red']['POLLINATOR_1']}, P2 {rp['red']['POLLINATOR_2']}, Win/Tie {rp['red']['WIN_TIE']}]; "
            f"Blue {rp['blue']['total']} [SWARM {rp['blue']['SWARM']}, P1 {rp['blue']['POLLINATOR_1']}, P2 {rp['blue']['POLLINATOR_2']}, Win/Tie {rp['blue']['WIN_TIE']}].")

    def save_official_scores(self):
        if not self.db or self.video_id is None: return
        red, blue = self.official_red.text().strip(), self.official_blue.text().strip()
        if (red and not red.isdigit()) or (blue and not blue.isdigit()):
            QMessageBox.warning(self, "Invalid official score", "Enter whole-number red and blue totals, or leave a field blank."); return
        # The DQ ruling is saved separately by save_match_ruling; None keeps it.
        self.db.set_official_scores(self.video_id, int(red) if red else None, int(blue) if blue else None,
                                    None, self.swarm_threshold.value(), self.pollinator_1_threshold.value(), self.pollinator_2_threshold.value())
        self.update_score_comparison()

    def start_scoreboard_ocr(self):
        if not self.video_path or not self.video_id:
            QMessageBox.information(self, "Load a video", "Import or load a video before reading its scoreboard."); return
        red = self.zones.get("scoreboard_red_roi", {}).get("points")
        blue = self.zones.get("scoreboard_blue_roi", {}).get("points")
        if not red or not blue:
            QMessageBox.information(self, "Set scoreboard ROIs", "Draw the red and blue scoreboard ROIs on the video frame first."); return
        self.read_scoreboard_btn.setEnabled(False)
        self.use_ocr_btn.setEnabled(False)
        self._ocr_worker = ScoreboardOcrWorker(self.video_path, red, blue)
        self._ocr_thread = QThread(self)
        self._ocr_worker.moveToThread(self._ocr_thread)
        self._ocr_thread.started.connect(self._ocr_worker.run)
        self._ocr_worker.progress.connect(self.show_ocr_progress)
        self._ocr_worker.done.connect(self.scoreboard_ocr_done)
        self._ocr_worker.failed.connect(self.scoreboard_ocr_failed)
        self._ocr_worker.done.connect(self._ocr_thread.quit)
        self._ocr_worker.failed.connect(self._ocr_thread.quit)
        self._ocr_thread.finished.connect(self._ocr_thread.deleteLater)
        self._ocr_active = True
        self._ocr_thread.start()

    def show_ocr_progress(self, percent: float, detail: str):
        self.scoreboard_ocr_status.set_tone("info")
        self.scoreboard_ocr_status.setText(f"Reading scoreboard frames — {percent:.0f}% — {detail}")

    def show_scoreboard_ocr(self, result: dict | None):
        if not result:
            self.scoreboard_ocr_status.set_tone("info")
            self.scoreboard_ocr_status.setText("Seek to the final results screen, then draw tight red and blue score ROIs in the Processing queue. OCR proposes a multi-frame reading for your review.")
            self.use_ocr_btn.setEnabled(False)
            return
        # An OCR reading is a proposal: it keeps the pending tone for the reviewer to check.
        self.scoreboard_ocr_status.set_tone("pending")
        red, blue = result.get("red", {}), result.get("blue", {})
        total_frames = result.get("frames_sampled", 0)
        def describe(alliance, value):
            score = value.get("value")
            if score is None: return f"{alliance}: no readable score"
            note = "; later OCR read lower—verify the video" if value.get("later_lower_reading") else ""
            if value.get("uncorroborated_prior_high"):
                note += f"; higher reading {max(value.get('outvoted_values') or [score])} was outvoted—verify the video"
            if value.get("flagged"):
                note += "; low confidence—check the final score on the video"
            return f"{alliance}: {score} (evidence {value.get('confidence', 0):.0%}; OCR recognition {value.get('recognition_confidence', 0):.0%}; agreement {value.get('agreement', 0):.0%}; {value.get('samples', 0)}/{total_frames} readable frames{note})"
        self.scoreboard_ocr_status.setText(
            "OCR proposal from final scoreboard window — " + describe("Red", red) + "; " + describe("Blue", blue) +
            ". These are video readings; review them before using the score comparison.")
        self.use_ocr_btn.setEnabled(red.get("value") is not None and blue.get("value") is not None)

    def scoreboard_ocr_done(self, result: dict):
        self.scoreboard_ocr = result
        if self.db and self.video_id is not None:
            self.db.set_scoreboard_ocr(self.video_id, result)
        self.read_scoreboard_btn.setEnabled(True)
        self.show_scoreboard_ocr(result)
        self._ocr_active = False

    def scoreboard_ocr_failed(self, message: str):
        self.read_scoreboard_btn.setEnabled(True)
        self.scoreboard_ocr_status.set_tone("danger")
        self.scoreboard_ocr_status.setText(f"Scoreboard OCR did not finish: {message}")
        self._ocr_active = False

    def start_live_score(self):
        if not self._results_current(): return
        if not self.db or not self.video_path or self.video_id is None:
            QMessageBox.information(self, "Load a video", "Import or load a video before reading its live score overlay."); return
        self.read_live_score_btn.setEnabled(False)
        self._live_video_id = self.video_id
        self._live_worker = LiveScoreWorker(self.video_path)
        self._live_thread = QThread(self)
        self._live_worker.moveToThread(self._live_thread)
        self._live_thread.started.connect(self._live_worker.run)
        self._live_worker.progress.connect(self.show_live_score_progress)
        self._live_worker.done.connect(self.live_score_done)
        self._live_worker.failed.connect(self.live_score_failed)
        self._live_worker.done.connect(self._live_thread.quit)
        self._live_worker.failed.connect(self._live_thread.quit)
        self._live_thread.finished.connect(self._live_thread.deleteLater)
        self._live_active = True
        self._live_thread.start()

    def show_live_score_progress(self, percent: float, detail: str):
        self.live_score_status.set_tone("info")
        self.live_score_status.setText(f"Reading the live score overlay — {percent:.0f}% — {detail}")

    def live_score_done(self, result: dict):
        self._live_active = False
        self.read_live_score_btn.setEnabled(True)
        # Switching videos is blocked while reading, but never write one
        # video's events into another.
        if not self.db or self.video_id is None or self.video_id != self._live_video_id:
            self.live_score_status.set_tone("danger")
            self.live_score_status.setText("The live score overlay was read for a video that is no longer loaded, "
                                           "so nothing was added to Review. Read it again for this video.")
            return
        try:
            # A read that stopped early replaces proposals only up to where it read.
            until = None if result.get("complete", True) else result.get("read_until_s")
            counts = self.db.replace_live_overlay_events(self.video_id, result["events"], until)
        except (ValueError, sqlite3.Error) as exc:
            self.live_score_failed(f"the events could not be saved ({exc})"); return
        self.refresh_result_tables()
        events = result["events"]
        tips = sum(1 for event in events if event["event_type"].startswith("hive_tip"))
        fouls = sum(1 for event in events if event["event_type"].endswith("_foul"))
        message = (f"Live overlay read: {len(events)} proposed events ({tips} HIVE TIPS, {fouls} foul credits, "
                   f"{len(events) - tips - fouls} other score changes); {counts['added']} added to Review, "
                   f"{counts['kept']} already reviewed or clipped kept. Check each one against the video.")
        tone = "pending"
        if not result.get("complete", True):
            message += (f" The read stopped early ({result.get('stopped_early')}), so events after "
                        f"{result.get('read_until_s', 0):.0f} s are missing.")
            tone = "danger"
        self.live_score_status.set_tone(tone)
        self.live_score_status.setText(message)

    def live_score_failed(self, message: str):
        self._live_active = False
        self.read_live_score_btn.setEnabled(True)
        self.live_score_status.set_tone("danger")
        self.live_score_status.setText(f"Reading the live score overlay did not finish: {message}")

    def apply_scoreboard_ocr(self):
        if not self.scoreboard_ocr:
            return
        red = self.scoreboard_ocr.get("red", {}).get("value")
        blue = self.scoreboard_ocr.get("blue", {}).get("value")
        if red is None or blue is None:
            return
        self.official_red.setText(str(red))
        self.official_blue.setText(str(blue))
        self.save_official_scores()

    def preview_review_event(self, row: int, column: int):
        item = self.review_table.item(row, 0)
        if not item: return
        event_id = item.data(Qt.ItemDataRole.UserRole)
        clip = next((c for c in self.db.clips_for_video(self.video_id) if c["scoring_event_id"] == event_id), None)
        if clip and Path(clip["path"]).is_file():
            PreviewDialog(Path(clip["path"]), self).exec()
        else:
            event = next((e for e in self.events if e["id"] == event_id), None)
            if event: self.seek(round(event["t_s"] / max(self.duration, 0.001) * 1000))

    def generate_clips(self):
        if not self._results_current(): return
        if not self.db or not self.video_path or not self.events:
            QMessageBox.information(self, "No events", "Process the video and review candidate events first."); return
        ffmpeg = self.ffmpeg_path_edit.text().strip() or None
        folder = self.project_dir() / "clips"; folder.mkdir(exist_ok=True)
        existing = {row["scoring_event_id"] for row in self.db.connection.execute("SELECT c.scoring_event_id FROM clips c JOIN scoring_events e ON e.id=c.scoring_event_id WHERE e.video_id=?", (self.video_id,))}
        made, errors = 0, []
        for event in self.events:
            if event["status"] == "rejected" or event["id"] in existing: continue
            path = folder / f"event-{event['id']}.mp4"
            try:
                start, end = create_highlight(self.video_path, path, event["t_s"], ffmpeg, duration_s=self.duration)
                self.db.add_clip(event["id"], path, start, end); made += 1
            except Exception as exc: errors.append(str(exc))
        self.refresh_clips()
        if errors: QMessageBox.warning(self, "Some clips failed", "\n".join(errors[:5]))
        else: QMessageBox.information(self, "Highlights ready", f"Created {made} highlight clip(s).")

    def refresh_clips(self):
        self.clip_list.clear()
        if not self.db or self.video_id is None: return
        for clip in self.db.clips_for_video(self.video_id):
            item = QListWidgetItem(f"{clip['t_s']:.2f}s — Team {clip['team_number']} — {Path(clip['path']).name}")
            item.setData(Qt.ItemDataRole.UserRole, clip["path"]); self.clip_list.addItem(item)
            frame = thumbnail(Path(clip["path"]))
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); h, w, channels = rgb.shape
                image = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
                item.setIcon(QIcon(QPixmap.fromImage(image).scaled(120, 68, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)))

    def preview_selected_clip(self, *_):
        item = self.clip_list.currentItem()
        if not item: return
        path = Path(item.data(Qt.ItemDataRole.UserRole))
        if path.is_file(): PreviewDialog(path, self).exec()
        else: QMessageBox.warning(self, "Clip unavailable", f"The clip file is missing: {path}")

    def export_selected_clip(self):
        if not self._results_current(): return
        item = self.clip_list.currentItem()
        if not item: return
        source = Path(item.data(Qt.ItemDataRole.UserRole))
        target, _ = QFileDialog.getSaveFileName(self, "Export highlight clip", source.name, "MP4 video (*.mp4)")
        if target:
            shutil.copy2(source, target)

    def export_csv(self):
        if not self._results_current(): return
        if not self.db or self.video_id is None: return
        target, _ = QFileDialog.getSaveFileName(self, "Export statistics", "control-vision-stats.csv", "CSV (*.csv)")
        if not target: return
        video = dict(self.db.connection.execute("SELECT * FROM videos WHERE id=?", (self.video_id,)).fetchone())
        export_stats_csv(Path(target), self.db.robots_for_video(self.video_id),
                         [tuple(row) for row in self.db.tracks_for_video(self.video_id)],
                         [dict(row) for row in self.db.cycles_for_video(self.video_id)], self.zones,
                         events=[dict(row) for row in self.db.events_for_video(self.video_id)], video=video)
        self._mark_exported()
        QMessageBox.information(self, "Export complete", f"Saved {target}")

    def export_json(self):
        if not self._results_current(): return
        if not self.db or self.video_id is None: return
        target, _ = QFileDialog.getSaveFileName(self, "Export Scout JSON", "control-vision-match.json", "JSON (*.json)")
        if not target: return
        video = dict(self.db.connection.execute("SELECT * FROM videos WHERE id=?", (self.video_id,)).fetchone())
        export_scout_json(Path(target), video, self.db.robots_for_video(self.video_id),
                          [tuple(row) for row in self.db.tracks_for_video(self.video_id)],
                          [dict(row) for row in self.db.cycles_for_video(self.video_id)],
                          [dict(row) for row in self.db.events_for_video(self.video_id)],
                          [dict(row) for row in self.db.clips_for_video(self.video_id)],
                          [dict(row) for row in self.db.photos_for_video(self.video_id)], self.zones,
                          {"red": int(self.official_red.text()) if self.official_red.text().isdigit() else None,
                           "blue": int(self.official_blue.text()) if self.official_blue.text().isdigit() else None})
        self._mark_exported()
        QMessageBox.information(self, "Export complete", f"Saved {target}")

    def export_photos(self):
        if not self._results_current(): return
        if not self.db or self.video_id is None: return
        folder = QFileDialog.getExistingDirectory(self, "Choose robot photo export folder")
        if not folder: return
        rows = self.db.photos_for_video(self.video_id); copied = 0
        for row in rows:
            src = Path(row["path"])
            if src.is_file():
                shutil.copy2(src, Path(folder) / f"team-{row['team_number']}.png"); copied += 1
        QMessageBox.information(self, "Photos exported", f"Exported {copied} robot photo(s). Photos below 200×200 pixels are skipped and listed in the run log.")

    def processing_failed(self, message):
        try:
            if self.db and self.video_id is not None:
                self.db.set_analysis_status(self.video_id, "failed")
        except Exception as exc:
            message += f" The failed status could not be saved either: {exc}"
        self._set_results_enabled(False)
        self._show_status(message, "danger")
        self.log_view.addItem(f"{datetime.now():%H:%M:%S} {message}")
        self._advance_stage(None, state="failed")
        self._processing_active = False
        self._show_processing(False)
        self._refresh_workflow()

    def cancel_process(self):
        if self._worker: self._worker.cancel(); self.notify("Cancelling after the current frame…")

    def seek(self, value):
        self.current_time = self.duration * value / 1000 if self.duration else 0
        if self.capture and (self._thread is None or not self._thread.isRunning()):
            self.capture.set(cv2.CAP_PROP_POS_MSEC, self.current_time * 1000)
            self.refresh_video()

    def _show_trails(self):
        """The loaded match's trails on the preview map, named and coloured by robot."""
        _, self.tracks, alliances, labels = self._robots_and_tracks()
        self.field_map.tracks, self.field_map.alliances, self.field_map.labels = self.tracks, alliances, labels
        self.field_map.update()

    def _clear_trails(self):
        self.tracks = {}
        self.field_map.tracks, self.field_map.alliances, self.field_map.labels = {}, {}, {}
        self.field_map.update()

    def refresh_video(self):
        if not self.capture: return
        if self.timer.isActive(): self.current_time = min(self.duration, self.current_time + 0.1)
        self.capture.set(cv2.CAP_PROP_POS_MSEC, self.current_time * 1000)
        ok, frame = self.capture.read()
        if ok:
            self.canvas.show_frame(frame)
            self.field_map.current_time = self.current_time
            self.field_map.update()
            if self.duration: self.slider.blockSignals(True); self.slider.setValue(round(1000 * self.current_time / self.duration)); self.slider.blockSignals(False)
            self.time_label.setText(f"{self._clock(self.current_time)}.{int(self.current_time * 10) % 10} / "
                                    f"{self._clock(self.duration)}.{int(self.duration * 10) % 10}")
        if self.current_time >= self.duration: self.timer.stop()

    def closeEvent(self, event):
        if not MainWindow.setup_edits_allow_leaving(self):
            event.ignore()
            return
        for thread, _worker in list(getattr(self, "_auto_threads", {}).values()):
            thread.quit()
            thread.wait(15000)   # the field model is a few frames: it finishes quickly
        for worker, thread, done_slot, failed_slot in (
            (self._worker, self._thread, self.processing_done, self.processing_failed),
            (self._ocr_worker, self._ocr_thread, self.scoreboard_ocr_done, self.scoreboard_ocr_failed),
            (self._live_worker, self._live_thread, self.live_score_done, self.live_score_failed),
            (getattr(self, "_analysis_worker", None), getattr(self, "_analysis_thread", None),
             getattr(self, "_analysis_done", None), getattr(self, "_analysis_failed", None)),
            (getattr(self, "_download_worker", None), getattr(self, "_download_thread", None),
             getattr(self, "_download_done", None), getattr(self, "_download_failed", None)),
            (getattr(self, "_model_worker", None), getattr(self, "_model_thread", None),
             getattr(self, "_models_downloaded", None), getattr(self, "_model_download_failed", None)),
        ):
            if worker:
                worker.cancel()
                for signal, slot in ((worker.done, done_slot), (worker.failed, failed_slot)):
                    try:
                        signal.disconnect(slot)
                    except (RuntimeError, TypeError):
                        pass
            try:
                running = thread is not None and thread.isRunning()
            except RuntimeError:  # Qt already deleted a finished thread.
                running = False
            if running:
                thread.quit()
                if not thread.wait(30000):
                    # The window stays open, so the worker's completion must
                    # still clear its busy state when it finally finishes.
                    if worker:
                        worker.done.connect(done_slot)
                        worker.failed.connect(failed_slot)
                    self.notify("Still cancelling processing; close again after it finishes.")
                    event.ignore()
                    return
        if self.capture: self.capture.release()
        splitter = getattr(self, "splitter_page", None)
        if splitter is not None:
            splitter.stop_clips()  # Finish adding cut clips while the database is still open.
            splitter.close_source()
        if self.db: self.db.close()
        event.accept()


def _log_crashes():
    """Write a native crash (faulthandler: every thread's Python stack) and any uncaught Python error to
    crash.log in the app's settings folder, so a crash that closes the window can be traced."""
    import faulthandler
    import traceback
    from control_vision.app.analysis import config_dir
    try:
        folder = config_dir()
        folder.mkdir(parents=True, exist_ok=True)
        log = open(folder / "crash.log", "a", encoding="utf-8", buffering=1)
    except OSError:
        return
    log.write(f"\n=== Control Vision started {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
    faulthandler.enable(log, all_threads=True)

    def hook(kind, value, tb):
        log.write(f"--- uncaught error {datetime.now():%H:%M:%S}\n" + "".join(traceback.format_exception(kind, value, tb)))
        sys.__excepthook__(kind, value, tb)
    sys.excepthook = hook
    run._crash_log = log   # keep the file open for faulthandler


def run():
    _log_crashes()
    app = QApplication(sys.argv)
    app.setWindowIcon(brand.app_icon())
    window = MainWindow(); window.show()
    window.maybe_show_welcome()
    sys.exit(app.exec())
