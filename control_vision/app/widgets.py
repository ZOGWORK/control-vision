"""Small shared widgets for the Control Vision pages.

Every page is built from these so buttons, cards, badges and empty states look
and behave the same everywhere: buttons always have a border or a fill, status
always has words next to its colour, and a list with nothing in it always says
why and offers one action.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from control_vision.ui import components
from control_vision.ui.states import EmptyStateCard


def card(interactive: bool = False) -> QFrame:
    frame = QFrame()
    frame.setProperty("card", True)
    if interactive:
        frame.setProperty("interactive", True)
        frame.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        frame.setCursor(Qt.CursorShape.PointingHandCursor)
    return frame


class ClickableCard(QFrame):
    """A card that acts like a button: click it, or focus it and press Enter or Space."""

    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setProperty("card", True)
        self.setProperty("interactive", True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


def label(text: str = "", role: str | None = None, tone: str | None = None, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    if role:
        widget.setProperty("role", role)
    if tone:
        widget.setProperty("tone", tone)
    widget.setWordWrap(wrap)
    return widget


def section_label(text: str) -> QLabel:
    """Small faint sentence-case label, for section labels only (no capitals, no letter spacing)."""
    return label(text, role="label")


# widgets.button's variants on the component buttons (docs/DESIGN.md "Buttons"). Status colour never fills a
# control, so the old green "success" button is an outline, and "danger-outline" is the danger button.
BUTTON_VARIANTS = {None: "outline", "outline": "outline", "primary": "primary", "plain": "plain", "danger": "danger",
                   "danger-outline": "danger", "success": "outline", "link": "link"}


def button(text: str, variant: str | None = None, tooltip: str | None = None,
           on_click: Callable | None = None, size: str = "md") -> QPushButton:
    """A component button (``control_vision.ui.components``): outline unless ``variant`` says otherwise."""
    if variant not in BUTTON_VARIANTS:
        raise ValueError(f"Unknown button variant: {variant}")
    widget = components.make_button(text, BUTTON_VARIANTS[variant], size=size)
    if tooltip:
        widget.setToolTip(tooltip)
    if on_click is not None:
        widget.clicked.connect(lambda *_: on_click())
    return widget


def callout(text: str = "", tone: str | None = None, wrap: bool = True) -> components.Callout:
    """A status line or message in a tone (``info``, ``pending``, ``success``, ``danger`` or None for plain text).

    Change it later with ``callout.set_tone(tone)`` and ``callout.setText(text)``."""
    return components.Callout(text, tone, wrap=wrap)


# Project statuses (library.ProjectSummary.status) as tokens.STATUS keys.
PROJECT_STATUS = {
    "Not processed": "queued",
    "Processing": "running",
    "Ready to review": "needs_review",
    "Reviewed": "done",
    "Exported": "done",
}


def badge(status: str, text: str | None = None) -> components.StatusPill:
    """A status pill: a ``tokens.STATUS`` key and, optionally, the words to show instead of its own label."""
    return components.StatusPill(status, text)


def status_badge(status: str) -> components.StatusPill:
    """The pill for a project status ("Ready to review" ...); an unknown status is shown as stored, neutral."""
    return components.StatusPill(PROJECT_STATUS.get(status, "paused"), status)


def disable_with_reason(widget: QWidget, enabled: bool, reason: str) -> None:
    """Disable a control and say why on hover; restore the tooltip when enabled."""
    if widget.property("enabled_tooltip") is None:
        widget.setProperty("enabled_tooltip", widget.toolTip())
    widget.setEnabled(enabled)
    widget.setToolTip(widget.property("enabled_tooltip") if enabled else reason)


class StatCard(components.KpiTile):
    """A KPI tile (docs/DESIGN.md "KPI tiles"): label, value, a faint hint. ``set(value, note)`` updates it."""

    def __init__(self, title: str, value: str = "0", note: str = "", icon=None, accent: bool = False):
        super().__init__(title, value, note, icon=icon, accent=accent)

    def set(self, value: str, note: str = "") -> None:
        super().set(value, note)


class EmptyState(QWidget):
    """The empty-state card at the top of the area it stands in for, the rest of the area left empty below it
    (never a full-page centred box). ``title``, ``text`` and ``action`` are the card's."""

    def __init__(self, title: str, text: str = "", action_text: str | None = None,
                 on_action: Callable | None = None, primary: bool = True):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.card = EmptyStateCard(title, text, action_text, on_action, primary=primary)
        layout.addWidget(self.card)
        layout.addStretch(1)
        self.title, self.text, self.action = self.card.title, self.card.text, self.card.action


class Thumbnail(QLabel):
    """16:9 still: a frame from a video, or black with white text when there is none."""

    def __init__(self, width: int = 288):
        super().__init__()
        self.setObjectName("Thumbnail")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setFixedSize(QSize(width, round(width * 9 / 16)))

    def show_placeholder(self, text: str) -> None:
        self.clear()
        self.setText(text)

    def show_image(self, image: QImage) -> None:
        self.setText("")
        pixmap = QPixmap.fromImage(image).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(pixmap)


def video_still(path: Path | None, at_fraction: float = 0.1) -> QImage | None:
    """One frame from a video as a QImage, or None if it cannot be read."""
    if path is None or not Path(path).is_file():
        return None
    capture = cv2.VideoCapture(str(path))
    try:
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if count > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(count * at_fraction))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        return None
    frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    return QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()


class PlannedPage(QWidget):
    """A page from the UI report whose feature is not built yet.

    It says what the page will do, why it is not available, and offers the
    nearest thing that works today, so the page is never blank.
    """

    def __init__(self, title: str, purpose: str, status: str, action_text: str | None = None,
                 on_action: Callable | None = None):
        super().__init__()
        self.setObjectName("Page")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.empty = EmptyState(title, purpose, action_text, on_action, primary=False)
        self.status = callout(status, "pending")
        self.empty.card.body.addWidget(self.status)
        layout.addWidget(self.empty)


class FlowGrid(QWidget):
    """A fixed-column grid that rebuilds from a list of widgets."""

    def __init__(self, columns: int = 3):
        super().__init__()
        self.columns = columns
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(16)
        self.grid.setVerticalSpacing(16)

    def set_widgets(self, widgets: list[QWidget]) -> None:
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        for index, widget in enumerate(widgets):
            self.grid.addWidget(widget, index // self.columns, index % self.columns)
        for column in range(self.columns):
            self.grid.setColumnStretch(column, 1)
