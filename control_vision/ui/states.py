"""Empty, loading and error states (docs/DESIGN.md "Empty, loading and error states").

One pattern, never a full-page centred box: a small card at the top of the real layout, so the rest of the page
keeps its structure and nothing jumps when data arrives.

- ``EmptyStateCard``: a 20px faint icon, one body-strong line saying what is missing, one muted line saying what
  happens next, and one button.
- ``SkeletonBlock`` / ``LoadingState``: ink 6% blocks with a slow 1.6 s shimmer (none under reduced motion), shown
  only once a wait has lasted 150 ms.
- ``error_callout``: a danger callout that says what failed and offers the recovery.
"""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEasingCurve, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QLinearGradient, QPainter
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

from control_vision.ui import theme, tokens
from control_vision.ui.components import Callout, Glyph, TokenLabel, VisionCard, make_button, qcolor
from control_vision.ui.icons import VisionIcon

SHIMMER_MS = 1600
LOADING_DELAY_MS = 150


class EmptyStateCard(VisionCard):
    """What's missing, in the project's own words, what happens next, and the one action that fixes it.

    ``title`` and ``text`` are the two lines, ``action`` is the button (None when there is no action)."""

    def __init__(self, title: str, text: str = "", action_text: str | None = None,
                 on_action: Callable[[], None] | None = None, *, icon: VisionIcon = VisionIcon.INBOX,
                 primary: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.icon = Glyph(icon, 20, "text_faint")
        row.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        column = QVBoxLayout()
        column.setSpacing(2)
        self.title = TokenLabel(title, "body_strong", "text", wrap=True)
        self.text = TokenLabel(text, "body", "text_muted", wrap=True)
        self.text.setVisible(bool(text))
        column.addWidget(self.title)
        column.addWidget(self.text)
        self.action = None
        if action_text:
            self.action = make_button(action_text, "primary" if primary else "outline")
            if on_action is not None:
                self.action.clicked.connect(lambda *_: on_action())
            column.addSpacing(10)
            buttons = QHBoxLayout()
            buttons.addWidget(self.action)
            buttons.addStretch(1)
            column.addLayout(buttons)
        row.addLayout(column, 1)
        self.body.addLayout(row)
        self.setAccessibleName(title)

    def set_text(self, title: str, text: str = "") -> None:
        self.title.setText(title)
        self.text.setText(text)
        self.text.setVisible(bool(text))


def reduces_motion() -> bool:
    app = QApplication.instance()
    return bool(app is not None and app.property("control_vision_reduce_motion"))


class SkeletonBlock(QWidget):
    """A placeholder block in ink 6% with a 6px radius, and a slow shimmer unless motion is reduced."""

    def __init__(self, height: int = tokens.SIZE["row"] - 12, width: int | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(height)
        if width is not None:
            self.setFixedWidth(width)
        self._phase = 0.0
        self.animation = QVariantAnimation(self)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setDuration(SHIMMER_MS)
        self.animation.setLoopCount(-1)
        self.animation.setEasingCurve(QEasingCurve.Type.Linear)
        self.animation.valueChanged.connect(self._tick)

    def shimmering(self) -> bool:
        return self.animation.state() == QVariantAnimation.State.Running

    def _tick(self, value):
        self._phase = float(value)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if not reduces_motion():
            self.animation.start()

    def hideEvent(self, event):
        self.animation.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        rect = QRectF(self.rect())
        radius = tokens.RADIUS["control"]
        painter.setBrush(qcolor(t.ink, 0.06))
        painter.drawRoundedRect(rect, radius, radius)
        if self.shimmering():
            band = rect.width() * 0.4
            x = -band + (rect.width() + band) * self._phase
            gradient = QLinearGradient(x, 0, x + band, 0)
            clear = qcolor(t.ink, 0.0)
            gradient.setColorAt(0.0, clear)
            gradient.setColorAt(0.5, qcolor(t.ink, 0.05))
            gradient.setColorAt(1.0, clear)
            painter.setBrush(gradient)
            painter.drawRoundedRect(rect, radius, radius)


class LoadingState(QWidget):
    """Skeleton rows that appear only once a wait has lasted 150 ms (shorter waits show nothing at all)."""

    def __init__(self, rows: int = 3, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.blocks = []
        for index in range(rows):
            block = SkeletonBlock()
            if index == rows - 1 and rows > 1:
                block.setMaximumWidth(240)
            layout.addWidget(block)
            self.blocks.append(block)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._reveal)
        self._set_blocks_visible(False)

    def _set_blocks_visible(self, visible: bool):
        for block in self.blocks:
            block.setVisible(visible)

    def _reveal(self):
        self._set_blocks_visible(True)

    def start(self, delay_ms: int = LOADING_DELAY_MS):
        self._set_blocks_visible(False)
        self._timer.start(delay_ms)

    def stop(self):
        self._timer.stop()
        self._set_blocks_visible(False)

    def showing(self) -> bool:
        return any(not block.isHidden() for block in self.blocks)


def error_callout(text: str, action_text: str | None = None, on_action: Callable[[], None] | None = None) -> Callout:
    """A danger callout: what failed in plain words, and the recovery ("Frames stop at 0:05. The file may be cut
    short." → Retry)."""
    callout = Callout(text, "danger")
    if action_text and on_action is not None:
        callout.set_action(action_text, on_action)
    return callout

