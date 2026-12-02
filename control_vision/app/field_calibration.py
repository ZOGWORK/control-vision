"""Marking the field's four corners, made easy (docs/DESIGN.md "Simple flow").

Analysis never needs it: shots, scores and tips come from the video alone. The corners only add the top-down field
on Field map. So the page offers it, and this panel makes it quick:

1. Normally the field model has already found the corners (``analytics.field_model``, run when the video is added or
   analysed). "Adjust" opens this panel with them in place (``start_adjust``), so a corner that is off is dragged,
   not clicked again from scratch.
2. Without the field model it tries the older outline finder (``analytics.field_corners``) and shows what it found
   for a one-click "Looks right".
3. When the model was not sure, or nothing was found, it asks for four clicks (``start_manual`` says why), in an
   order a big example drawing shows, with the next corner named. Points can be dragged, the last one undone, or all
   of them reset.

``FieldCalibration.saved`` carries the four corners (video pixels, top-left, top-right, bottom-right, bottom-left);
``homography()`` turns them into the image-to-field matrix the rest of the app uses.
"""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from control_vision.analytics.field_corners import detect_field_corners
from control_vision.pipeline.homography import matrix_from_corners
from control_vision.ui import theme
from control_vision.ui.components import TokenLabel, VisionCard, make_button, qcolor
from control_vision.ui.icons import VisionIcon
from control_vision.ui.responsive import FlowLayout, ReflowLayout, holder

CORNER_NAMES = ("the far left corner", "the far right corner", "the near right corner", "the near left corner")


class CornerGuide(QWidget):
    """A drawing of the field seen from the stands with its corners numbered 1 to 4; the next one is highlighted."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.current = 0
        self.setMinimumSize(220, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setAccessibleName("Which corner is which: 1 far left, 2 far right, 3 near right, 4 near left")

    def set_current(self, index: int) -> None:
        self.current = index
        self.update()

    def sizeHint(self):  # noqa: N802 (Qt name)
        from PySide6.QtCore import QSize
        return QSize(280, 180)

    def corners(self) -> list[QPointF]:
        w, h = self.width(), self.height()
        return [QPointF(w * 0.28, h * 0.22), QPointF(w * 0.72, h * 0.22), QPointF(w * 0.92, h * 0.82),
                QPointF(w * 0.08, h * 0.82)]

    def paintEvent(self, event):  # noqa: N802 (Qt name)
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        points = self.corners()
        painter.setPen(QPen(qcolor(t.line_strong), 2))
        painter.setBrush(qcolor(t.surface_2))
        painter.drawPolygon(QPolygonF(points))
        # Tiles, so it reads as the field.
        painter.setPen(QPen(qcolor(t.line), 1))
        for k in range(1, 6):
            f = k / 6
            a = points[0] + (points[1] - points[0]) * f
            b = points[3] + (points[2] - points[3]) * f
            painter.drawLine(a, b)
            c = points[0] + (points[3] - points[0]) * f
            d = points[1] + (points[2] - points[1]) * f
            painter.drawLine(c, d)
        font = QFont(painter.font())
        font.setBold(True)
        font.setPixelSize(13)
        painter.setFont(font)
        for index, point in enumerate(points):
            active = index == self.current
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(t.accent if active else t.surface_3))
            radius = 13 if active else 11
            painter.drawEllipse(point, radius, radius)
            painter.setPen(QPen(qcolor(t.accent_ink if active else t.text)))
            painter.drawText(QRectF(point.x() - radius, point.y() - radius, 2 * radius, 2 * radius),
                             Qt.AlignmentFlag.AlignCenter, str(index + 1))
        painter.setPen(QPen(qcolor(t.text_faint)))
        small = QFont(font)
        small.setBold(False)
        small.setPixelSize(11)
        painter.setFont(small)
        painter.drawText(QRectF(0, self.height() - 18, self.width(), 18), Qt.AlignmentFlag.AlignCenter,
                         "the stands (where the camera is)")


class FieldCalibration(QWidget):
    """Find or click the field's four corners on a frame; ``saved`` emits them, ``cancelled`` gives up."""

    saved = Signal(list)
    cancelled = Signal()

    def __init__(self, detector: Callable[[np.ndarray], list | None] = detect_field_corners,
                 parent: QWidget | None = None):
        super().__init__(parent)
        from control_vision.app.pages.calibrate import CornerCanvas  # the setup page's canvas: click and drag
        self.detector = detector
        self.mode = "manual"
        self.reason: str | None = None   # why the panel asks for clicks (the field model was not sure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.card = VisionCard(title="Mark the 4 field corners")
        layout.addWidget(self.card)
        row = ReflowLayout(spacing=16, row_align=Qt.AlignmentFlag.AlignTop)
        self.canvas = CornerCanvas()
        self.canvas.setAccessibleName("Video frame: the field's corners")
        self.canvas.setMinimumSize(400, 225)
        self.canvas.changed.connect(self._changed)
        row.add(self.canvas, 3)
        side = QVBoxLayout()
        side.setSpacing(10)
        self.guide = CornerGuide()
        side.addWidget(self.guide)
        self.step = TokenLabel("", "body", "text", weight=600, wrap=True)
        self.step.setAccessibleName("What to do next")
        side.addWidget(self.step)
        self.hint = TokenLabel("", "caption", "text_muted", wrap=True)
        side.addWidget(self.hint)
        buttons = FlowLayout(spacing=8)
        self.save_btn = make_button("Looks right", "primary", icon=VisionIcon.CHECK)
        self.save_btn.clicked.connect(lambda *_: self.save())
        self.manual_btn = make_button("Mark them myself", "outline")
        self.manual_btn.clicked.connect(lambda *_: self.reset())
        self.undo_btn = make_button("Undo", "outline", icon=VisionIcon.UNDO)
        self.undo_btn.clicked.connect(lambda *_: self.undo())
        self.reset_btn = make_button("Start over", "plain", icon=VisionIcon.ROTATE_CCW)
        self.reset_btn.clicked.connect(lambda *_: self.reset())
        self.cancel_btn = make_button("Cancel", "plain")
        self.cancel_btn.clicked.connect(lambda *_: self.cancelled.emit())
        for button in (self.save_btn, self.manual_btn, self.undo_btn, self.reset_btn, self.cancel_btn):
            buttons.addWidget(button)
        side.addWidget(holder(buttons))
        side.addStretch(1)
        side_box = holder(side)
        side_box.setMinimumWidth(240)
        row.add(side_box, 2)
        self.card.body.addWidget(holder(row))

    # ---- flow
    def start_adjust(self, frame: np.ndarray | None, corners: list) -> None:
        """Show ``frame`` with the corners found automatically already in place, to nudge."""
        self.canvas.set_frame(frame)
        self.reason = None
        self.canvas.corners = [[float(x), float(y)] for x, y in corners]
        self.mode = "adjust"
        self._changed()

    def start_manual(self, frame: np.ndarray | None, reason: str | None = None) -> None:
        """Ask for four clicks straight away; ``reason`` says why (shown under the next step)."""
        self.canvas.set_frame(frame)
        self.reason = reason
        self.canvas.corners = []
        self.mode = "manual"
        self._changed()

    def start(self, frame: np.ndarray | None) -> bool:
        """Show ``frame`` and try to find the corners. Returns whether they were found."""
        self.reason = None
        self.canvas.set_frame(frame)
        found = None
        if frame is not None and self.detector is not None:
            try:
                found = self.detector(frame)
            except Exception:  # a detector that breaks is a detector that found nothing
                found = None
        if found:
            try:
                matrix_from_corners(found)
            except ValueError:
                found = None
        self.canvas.corners = [list(map(float, point)) for point in found] if found else []
        self.mode = "auto" if found else "manual"
        self._changed()
        return bool(found)

    def corners(self) -> list[list[float]]:
        return [list(point) for point in self.canvas.corners]

    def homography(self) -> np.ndarray:
        """The image-to-field matrix (feet) for the marked corners; ValueError when they don't outline a field."""
        return matrix_from_corners(self.corners())

    def undo(self) -> None:
        if self.canvas.corners:
            self.canvas.corners.pop()
        self.mode = "manual"
        self._changed()

    def reset(self) -> None:
        self.reason = None
        self.canvas.corners = []
        self.mode = "manual"
        self._changed()

    def save(self) -> bool:
        try:
            self.homography()
        except ValueError as exc:
            self.hint.setText(str(exc))
            return False
        self.saved.emit(self.corners())
        return True

    def _changed(self) -> None:
        count = len(self.canvas.corners)
        self.guide.set_current(count if count < 4 else -1)
        problem = None
        if count == 4:
            try:
                self.homography()
            except ValueError as exc:
                problem = str(exc)
        if self.mode == "adjust" and count == 4:
            self.step.setText("Found automatically. Drag any dot that is off its corner.")
            self.hint.setText(problem or "The dots go on the floor corners, inside the wall. Then press Save.")
            self.save_btn.setText("Save corners")
        elif self.mode == "auto" and count == 4:
            self.step.setText("We found the field. Do the four dots sit on its corners?")
            self.hint.setText(problem or "If one is off, drag it into place. Then press Looks right.")
            self.save_btn.setText("Looks right")
        elif count < 4:
            self.step.setText(f"Click corner {count + 1} of 4: {CORNER_NAMES[count]}")
            if count == 0 and self.mode == "manual" and self.reason:
                self.hint.setText(f"{self.reason} Click the corners in the order the drawing shows. A corner hidden "
                                  "behind someone? Click where it would be.")
            elif count == 0 and self.mode == "manual" and self.detector is not None:
                self.hint.setText("We couldn't find the corners by ourselves, so click them in the order the drawing "
                                  "shows. A corner hidden behind someone? Click where it would be.")
            else:
                self.hint.setText("Drag a dot to move it.")
            self.save_btn.setText("Save corners")
        else:
            self.step.setText("All four corners marked.")
            self.hint.setText(problem or "Drag a dot to fine-tune it, then save.")
            self.save_btn.setText("Save corners")
        self.save_btn.setEnabled(count == 4 and problem is None)
        self.manual_btn.setVisible(self.mode in ("auto", "adjust"))
        self.undo_btn.setVisible(self.mode == "manual")
        self.undo_btn.setEnabled(count > 0)
        self.reset_btn.setVisible(self.mode == "manual")
        self.reset_btn.setEnabled(count > 0)


def project_landings(result: dict, corners: list, point: str = "launch") -> list[tuple[float, float, str, str]]:
    """Where each shot was taken from (``point="launch"``, the default) or came down (``"end"``) on the field in
    feet, y up as ``FieldMap`` draws it (the far side at the top): (x, y, alliance, outcome). The floor plane is
    mapped, so a point high above the floor (a ball near a raised goal) can fall off the field; those are left out."""
    matrix = matrix_from_corners(corners)
    width, height = (result.get("size") or [0, 0])[:2]
    landings = []
    for shot in result.get("shots", []):
        where = shot.get(point)
        if not where:
            continue
        x, y = float(where[0]), float(where[1])
        if width and height and (x > 1.5 * width or y > 1.5 * height):
            continue
        fx, fy = cv2.perspectiveTransform(np.asarray([[[x, y]]], dtype=np.float32), matrix)[0, 0]
        if -1.0 <= fx <= 13.0 and -1.0 <= fy <= 13.0:
            landings.append((float(fx), 12.0 - float(fy), shot.get("alliance") or "",
                             shot.get("outcome") or "unknown"))
    return landings


__all__ = ["CORNER_NAMES", "CornerGuide", "FieldCalibration", "project_landings"]
