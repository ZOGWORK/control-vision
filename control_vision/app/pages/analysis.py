"""Analyse video: pick a video (match, practice, phone or screen recording), run the shot pipeline on it, see results.

`AnalyzeVideoPage` is the input side: the video, the part of it to analyse, the models and the run's progress.
`AnalysisResultsView` is what Match results shows for an analysed video: the score and how it grew, every shot (click
one to see its flight on the video), tips and the per-robot table. `ShotView` draws shot paths and landing spots on a
video frame; the Field map page uses it for the whole video.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QHeaderView, QLineEdit, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QVBoxLayout,
                               QWidget)
from qfluentwidgets import ProgressBar

from control_vision.analytics.run import STAGE_DETECT, STAGE_MODELS, STAGE_SCORE, describe_device, summary
from control_vision.app import model_finder
from control_vision.app.analysis import SPEEDS, AnalysisSettings
from control_vision.ui import theme
from control_vision.ui.responsive import FlowLayout, GridFlowLayout, ReflowLayout, holder
from control_vision.ui.components import (MISSING, Callout, Dot, Glyph, KpiTile, StageList, TokenLabel, VisionCard,
                                          make_button, qcolor)
from control_vision.ui.icons import VisionIcon
from control_vision.ui.table import STATUS_ROLE, style_table

STAGE_SAVE = "Saving results"
STAGE_DOWNLOAD = "Downloading video"
STAGES = (STAGE_MODELS, STAGE_DETECT, STAGE_SCORE, STAGE_SAVE)
SHOT_COLUMNS = ("Time", "Robot", "Alliance", "Ball", "Result")
ROBOT_COLUMNS = ("Robot", "Alliance", "Shots", "Made", "Missed", "Accuracy", "Tips", "Intakes")
TIP_COLUMNS = ("Time", "Alliance", "Robot", "Shots since last tip")
BALL_NAMES = {"pollen": "Pollen", "red_nectar": "Red nectar", "blue_nectar": "Blue nectar"}


def clock(seconds: float | None) -> str:
    if seconds is None:
        return MISSING
    whole, tenths = divmod(int(round(max(0.0, float(seconds)) * 10)), 10)  # rounded: 83.3 is 1:23.3, not 1:23.2
    h, rem = divmod(whole, 3600)
    m, s = divmod(rem, 60)
    return (f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}") + (f".{tenths}" if tenths else "")


def parse_time(text: str) -> float | None:
    """'1:23', '83', '1:02:03' or '83.5' -> seconds; '' -> None. ValueError on anything else."""
    text = text.strip()
    if not text:
        return None
    parts = text.split(":")
    if len(parts) > 3 or any(not p.strip() for p in parts):
        raise ValueError(f"not a time: {text!r}")
    total = 0.0
    for part in parts:
        total = total * 60 + float(part)
    if total < 0:
        raise ValueError(f"not a time: {text!r}")
    return total


def alliance_name(alliance: str | None) -> str:
    return {"red": "Red", "blue": "Blue"}.get(alliance or "", "Unknown")


def score_caption(result: dict) -> str:
    if result.get("score_source") == "overlay":
        return "Score read from the match's score overlay."
    return ("Estimated: 2 points per made shot and 20 per HIVE tip seen. The video has no score overlay, so LEAVE, "
            "PARK, end-game elements and fouls are not counted.")


def _bgr_to_qimage(frame: np.ndarray | None) -> QImage | None:
    if frame is None or frame.ndim != 3:
        return None
    rgb = np.ascontiguousarray(frame[..., ::-1])
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def _table(columns, numeric=()) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(list(columns))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    style_table(table, numeric_columns=numeric)
    return table


MAX_CARD_MIN = 640


class _ColumnFitter(QObject):
    """Keeps a table's columns at their measured needs, sharing any spare width in proportion, instead of the
    header's Stretch mode, which gives a four-letter column as much as "Shots since last tip"."""

    def __init__(self, table: QTableWidget):
        super().__init__(table)
        self.table = table
        self.needs: list[int] = []
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        table.horizontalHeader().setStretchLastSection(False)
        table.viewport().installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self.apply()
        return False

    def apply(self) -> None:
        shown = [c for c in range(len(self.needs)) if not self.table.isColumnHidden(c)]
        total = sum(self.needs[c] for c in shown)
        if not total:
            return
        extra = max(0, self.table.viewport().width() - total)   # spare width, shared in proportion to need
        given = 0
        for i, c in enumerate(shown):
            share = extra - given if i == len(shown) - 1 else extra * self.needs[c] // total
            given += share
            self.table.setColumnWidth(c, self.needs[c] + share)


def fit_card_to_table(card: QWidget, table: QTableWidget, floor: int) -> int:
    """Size ``table``'s columns to their contents and give ``card`` the minimum width that shows every header and
    cell whole (at least ``floor``), so a ReflowLayout stacks the cards on a narrow window instead of squeezing
    columns down to "…". Returns that width."""
    fitter = table.findChild(_ColumnFitter) or _ColumnFitter(table)
    metrics = table.horizontalHeader().fontMetrics()   # the body font: a little wider than the header's label size
    needs = []
    for c in range(table.columnCount()):
        label = table.horizontalHeaderItem(c).text() if table.horizontalHeaderItem(c) else ""
        # Header cells pad 12 px a side (app/theme.py QHeaderView::section); a cell's hint includes its padding.
        needs.append(max(metrics.horizontalAdvance(label) + 24, table.sizeHintForColumn(c)))
    fitter.needs = needs
    fitter.apply()
    need = sum(n for c, n in enumerate(needs) if not table.isColumnHidden(c))
    # At most MAX_CARD_MIN, which fits the page column of the smallest window (800 x 600): a table that needs more
    # (the largest text size) scrolls sideways inside its card rather than pushing the page off the window.
    width = min(MAX_CARD_MIN, max(floor, need + 2 * table.frameWidth() + 4))
    card.setMinimumWidth(width)
    return width


def _item(text, status: str | None = None) -> QTableWidgetItem:
    item = QTableWidgetItem(str(text))
    if status:
        item.setData(STATUS_ROLE, status)
    return item


# ------------------------------------------------------------------------------------------------- painted widgets
class ScoreTimeline(QWidget):
    """Each alliance's points over the analysed window as a step line in its colour, with a row of shot marks under
    it (filled = made, ring = missed). Click anywhere to seek there."""

    seek = Signal(float)
    PAD_L, PAD_R, PAD_T, RUG = 36, 12, 12, 28

    def __init__(self):
        super().__init__()
        self.timeline: dict[str, list] = {"red": [], "blue": []}
        self.shots: list[dict] = []
        self.window = (0.0, 1.0)
        self.cursor: float | None = None
        self.setMinimumHeight(180)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("Score over time")

    def set_result(self, result: dict | None) -> None:
        if not result:
            self.timeline, self.shots, self.window = {"red": [], "blue": []}, [], (0.0, 1.0)
        else:
            self.timeline = {a: [tuple(p) for p in result["timeline"].get(a, [])] for a in ("red", "blue")}
            self.shots = result["shots"]
            start, end = result["window"]
            self.window = (float(start), max(float(end), float(start) + 1.0))
        final = {a: (self.timeline[a][-1][1] if self.timeline[a] else 0) for a in ("red", "blue")}
        self.setAccessibleName(f"Score over time: red ends at {final['red']}, blue at {final['blue']}")
        self.update()

    def set_cursor(self, t: float | None) -> None:
        self.cursor = t
        self.update()

    def _plot(self) -> QRectF:
        return QRectF(self.PAD_L, self.PAD_T, max(1.0, self.width() - self.PAD_L - self.PAD_R),
                      max(1.0, self.height() - self.PAD_T - self.RUG - 18))

    def x_of(self, t: float) -> float:
        plot = self._plot()
        start, end = self.window
        return plot.left() + plot.width() * (min(max(t, start), end) - start) / (end - start)

    def t_of(self, x: float) -> float:
        plot = self._plot()
        start, end = self.window
        return start + (end - start) * min(max((x - plot.left()) / plot.width(), 0.0), 1.0)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.seek.emit(round(self.t_of(event.position().x()), 2))

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self._plot()
        top = max([v for a in ("red", "blue") for _, v in self.timeline[a]] + [10])
        top = int(np.ceil(top / 10.0) * 10)
        y_of = lambda v: plot.bottom() - plot.height() * v / top  # noqa: E731
        painter.setFont(theme.caption())
        for v in (0, top // 2, top):
            y = y_of(v)
            painter.setPen(QPen(qcolor(t.line), 1))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(qcolor(t.text_faint))
            painter.drawText(QRectF(0, y - 8, self.PAD_L - 6, 16),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(v))
        start, end = self.window
        painter.setPen(qcolor(t.text_faint))
        base = self.height() - 16
        painter.drawText(QRectF(plot.left(), base, 80, 16), Qt.AlignmentFlag.AlignLeft, clock(start))
        painter.drawText(QRectF(plot.right() - 80, base, 80, 16), Qt.AlignmentFlag.AlignRight, clock(end))
        for alliance in ("red", "blue"):
            colour = qcolor(getattr(t, alliance))
            path = QPainterPath(QPointF(plot.left(), y_of(0)))
            last = 0
            for when, value in self.timeline[alliance]:
                x = self.x_of(when)
                path.lineTo(QPointF(x, y_of(last)))
                path.lineTo(QPointF(x, y_of(value)))
                last = value
            path.lineTo(QPointF(plot.right(), y_of(last)))
            painter.setPen(QPen(colour, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        rug = plot.bottom() + 8
        for row, alliance in enumerate(("red", "blue")):
            y = rug + row * 9 + 3
            colour = qcolor(getattr(t, alliance))
            for shot in self.shots:
                if shot["alliance"] != alliance:
                    continue
                x = self.x_of(shot["t_end"])
                if shot["outcome"] == "made":
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(colour)
                else:
                    painter.setPen(QPen(colour, 1.2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(x, y), 3, 3)
        if self.cursor is not None:
            x = self.x_of(self.cursor)
            painter.setPen(QPen(qcolor(t.accent), 1.5))
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, rug + 14))


class LiveTrackingView(QWidget):
    """The live tracking picture while an analysis runs (analytics/live_view.py draws it), letterboxed 16:9."""

    def __init__(self, minimum: int = 200):
        super().__init__()
        self.image: QImage | None = None
        self.setMinimumHeight(minimum)
        self.setAccessibleName("Live tracking")
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return max(self.minimumHeight(), min(540, round(width * 9 / 16)))

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.update()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(t.canvas))
        painter.drawRoundedRect(QRectF(self.rect()), 8, 8)
        if self.image is None or self.image.isNull():
            return
        iw, ih = self.image.width(), self.image.height()
        k = min(self.width() / iw, self.height() / ih)
        w, h = iw * k, ih * k
        painter.drawImage(QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), self.image)


class ShotView(QWidget):
    """A video frame (letterboxed on the black canvas) with shot flights over it: each path in its alliance colour,
    landing spot a filled dot for a made shot and a cross for a miss. With a shot selected, only that one is drawn
    strong. Click near a landing spot to select its shot."""

    shot_clicked = Signal(int)

    def __init__(self, minimum: int = 220):
        super().__init__()
        self.image: QImage | None = None
        self.frame_size = (1280, 720)
        self.shots: list[dict] = []
        self.selected: int | None = None
        self.only_selected = False
        self.field_outline: list | None = None   # the field's four corners (video pixels), drawn dashed when known
        self.setMinimumHeight(minimum)
        self.setAccessibleName("Shot paths")

    def set_frame(self, frame) -> None:
        self.image = frame if isinstance(frame, QImage) or frame is None else _bgr_to_qimage(frame)
        self.update()

    def set_shots(self, shots: list[dict], frame_size, selected: int | None = None, only_selected: bool = False):
        self.shots = shots
        self.frame_size = (int(frame_size[0]) or 1, int(frame_size[1]) or 1)
        self.selected, self.only_selected = selected, only_selected
        made = sum(s["outcome"] == "made" for s in shots)
        self.setAccessibleName(f"Shot paths: {len(shots)} shots, {made} made")
        self.update()

    def select(self, index: int | None) -> None:
        self.selected = index
        self.update()

    def _rect(self) -> QRectF:
        w, h = self.frame_size
        avail = QRectF(self.rect())
        scale = min(avail.width() / w, avail.height() / h)
        rw, rh = w * scale, h * scale
        return QRectF(avail.left() + (avail.width() - rw) / 2, avail.top() + (avail.height() - rh) / 2, rw, rh)

    def to_widget(self, x: float, y: float) -> QPointF:
        r = self._rect()
        return QPointF(r.left() + x * r.width() / self.frame_size[0], r.top() + y * r.height() / self.frame_size[1])

    def mousePressEvent(self, event):
        pos = event.position()
        best, bd = None, 14.0
        for i, shot in enumerate(self.shots):
            p = self.to_widget(*shot["end"])
            d = ((p.x() - pos.x()) ** 2 + (p.y() - pos.y()) ** 2) ** 0.5
            if d < bd:
                best, bd = i, d
        if best is not None:
            self.shot_clicked.emit(best)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(t.canvas))
        painter.drawRoundedRect(QRectF(self.rect()), 8, 8)
        rect = self._rect()
        if self.image is not None:
            painter.drawImage(rect, self.image)
            painter.fillRect(rect, qcolor(t.canvas, 0.25))  # dim the frame so the paths read
        if self.field_outline and len(self.field_outline) == 4:
            outline = QPolygonF([self.to_widget(float(x), float(y)) for x, y in self.field_outline])
            painter.save()
            painter.setClipRect(rect)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(qcolor(t.accent, 0.9), 2, Qt.PenStyle.DashLine))
            painter.drawPolygon(outline)
            painter.restore()
        for i, shot in enumerate(self.shots):
            chosen = i == self.selected
            if self.only_selected and not chosen:
                continue
            colour = qcolor({"red": t.red, "blue": t.blue}.get(shot["alliance"], t.text_muted))
            if self.selected is not None and not chosen:
                colour.setAlphaF(0.35)
            pts = [self.to_widget(p[1], p[2]) for p in shot["path"]] or [self.to_widget(*shot["launch"]),
                                                                          self.to_widget(*shot["end"])]
            painter.setPen(QPen(colour, 3 if chosen else 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                                Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath(pts[0])
            for p in pts[1:]:
                path.lineTo(p)
            painter.drawPath(path)
            end = self.to_widget(*shot["end"])
            r = 6 if chosen else 4.5
            if shot["outcome"] == "made":
                painter.setPen(QPen(qcolor(t.canvas), 1.5))
                painter.setBrush(colour)
                painter.drawEllipse(end, r, r)
            else:
                painter.setPen(QPen(colour, 2.2 if chosen else 1.8))
                painter.drawLine(QPointF(end.x() - r, end.y() - r), QPointF(end.x() + r, end.y() + r))
                painter.drawLine(QPointF(end.x() - r, end.y() + r), QPointF(end.x() + r, end.y() - r))
            # where it was shot from: every release point, bigger for the chosen shot
            painter.setPen(QPen(qcolor(t.canvas), 1))
            painter.setBrush(colour)
            painter.drawEllipse(pts[0], 4.5 if chosen else 3, 4.5 if chosen else 3)


# ---------------------------------------------------------------------------------------------------- results view
class _AllianceTotal(QWidget):
    def __init__(self, alliance: str):
        super().__init__()
        self.alliance = alliance
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(Dot(alliance, 8), 0, Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(TokenLabel(alliance.title(), "label", "text", weight=600))
        head.addStretch(1)
        layout.addLayout(head)
        line = QHBoxLayout()
        line.setSpacing(12)
        self.score = TokenLabel(MISSING, "score", f"{alliance}_text")
        line.addWidget(self.score, 0, Qt.AlignmentFlag.AlignBaseline)
        self.detail = TokenLabel("", "body", "text_muted", wrap=True)
        line.addWidget(self.detail, 1, Qt.AlignmentFlag.AlignBaseline)
        layout.addLayout(line)

    def set(self, score: int | None, made: int, shots: int, tips: int, estimate: bool) -> None:
        self.score.setText(MISSING if score is None else str(score))
        tip_text = f"{tips} tip" + ("" if tips == 1 else "s")
        self.detail.setText(f"{made} of {shots} shots made · {tip_text}" + (" · estimate" if estimate else ""))
        self.setAccessibleName(f"{self.alliance} {self.score.text()} points, {self.detail.text()}")


class AnalysisResultsView(QWidget):
    """Match results for an analysed video. `frame_at(t)` (set by the window) returns the video frame at t seconds,
    for the shot preview; `seek` is emitted with a time when a shot, tip or the timeline is clicked."""

    seek = Signal(float)
    robot_info_changed = Signal(dict)   # a robot's alliance fixed or team number typed on its card
    export_csv = Signal()
    # A shot fixed by the user: its index and the change, {"outcome": "made"|"missed"} or {"robot": slot or ""};
    # {} undoes every fix to it (app/shot_fixes.py).
    shot_fix = Signal(int, dict)

    def __init__(self):
        super().__init__()
        self.result: dict | None = None
        self.frame_at: Callable[[float], np.ndarray | None] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.score_card = VisionCard()
        scores = QHBoxLayout()
        scores.setSpacing(24)
        self.red = _AllianceTotal("red")
        self.blue = _AllianceTotal("blue")
        scores.addWidget(self.red, 1)
        scores.addWidget(self.blue, 1)
        self.score_card.body.addLayout(scores)
        self.source_note = TokenLabel("", "caption", "text_faint", wrap=True)
        self.score_card.body.addWidget(self.source_note)
        layout.addWidget(self.score_card)

        kpis = GridFlowLayout(spacing=12, min_tile=180, columns=(4, 2, 1))
        self.kpis = holder(kpis)
        self.kpi_shots = KpiTile("Shots", icon=VisionIcon.TARGET)
        self.kpi_made = KpiTile("Made", icon=VisionIcon.CHECK)
        self.kpi_missed = KpiTile("Missed", icon=VisionIcon.X)
        self.kpi_tips = KpiTile("Hive tips", icon=VisionIcon.TROPHY)
        for tile in (self.kpi_shots, self.kpi_made, self.kpi_missed, self.kpi_tips):
            kpis.addWidget(tile)
        layout.addWidget(self.kpis)

        from control_vision.app.pages.robot_cards import RobotCards
        self.robot_cards = RobotCards()
        self.robot_cards.changed.connect(self.robot_info_changed)
        self.robot_cards.export.connect(self.export_csv)
        layout.addWidget(self.robot_cards)

        self.timeline_card = VisionCard(title="Score over time")
        self.timeline = ScoreTimeline()
        self.timeline.seek.connect(self._seek)
        self.timeline_card.body.addWidget(self.timeline)
        layout.addWidget(self.timeline_card)

        # Side by side while each card has room; stacked on a narrow window.
        middle = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignTop)
        self.shots_card = VisionCard(title="Shots")
        self.shots_table = _table(SHOT_COLUMNS)
        self.shots_table.setAccessibleName("Shots")
        self.shots_table.setMinimumHeight(260)
        self.shots_table.itemSelectionChanged.connect(self._shot_selected)
        self.shots_card.body.setContentsMargins(0, 0, 0, 0)
        self.shots_card.body.addWidget(self.shots_table)
        self.shots_card.setMinimumWidth(340)
        middle.add(self.shots_card, 1)
        self.preview_card = VisionCard(title="Shot on video")
        self.preview = ShotView(minimum=240)
        self.preview.only_selected = True
        self.preview_card.body.addWidget(self.preview, 1)
        self.preview_caption = TokenLabel("Choose a shot to see its flight on the video.", "caption", "text_faint",
                                          wrap=True)
        self.preview_card.body.addWidget(self.preview_caption)
        self.fix_row = self._build_fix_row()
        self.preview_card.body.addWidget(self.fix_row)
        self.preview_card.setMinimumWidth(300)
        self._selected: int | None = None
        # Keys on the shots table: M made, X missed, U undo (each also has a button under the preview). An event
        # filter, so the table's type-to-search doesn't take the letters first.
        self.shots_table.installEventFilter(self)
        middle.add(self.preview_card, 1)
        layout.addWidget(holder(middle))

        lower = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignTop)
        self.robots_card = VisionCard(title="By robot")
        self.robots_table = _table(ROBOT_COLUMNS, numeric=range(2, len(ROBOT_COLUMNS)))
        self.robots_table.setAccessibleName("By robot")
        # Columns are sized to their contents by fit_card_to_table when the table fills.
        self.robots_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.robots_card.body.setContentsMargins(0, 0, 0, 0)
        self.robots_card.body.addWidget(self.robots_table)
        self.robots_note = TokenLabel("Robots are named by alliance from their bumpers (Red 1, Red 2, Blue 1, "
                                      "Blue 2), with the team number when one is typed on its card. Shots with no "
                                      "robot seen launching them count for the "
                                      "alliance only.", "caption", "text_faint", wrap=True)
        self.robots_card.body.addWidget(self.robots_note)
        self.robots_card.setMinimumWidth(380)
        lower.add(self.robots_card, 3)
        self.tips_card = VisionCard(title="Hive tips")
        self.tips_table = _table(TIP_COLUMNS, numeric=(3,))
        self.tips_table.setAccessibleName("Hive tips")
        self.tips_table.itemSelectionChanged.connect(self._tip_selected)
        self.tips_card.body.setContentsMargins(0, 0, 0, 0)
        self.tips_card.body.addWidget(self.tips_table)
        self.tips_note = TokenLabel("", "caption", "text_faint", wrap=True)
        self.tips_card.body.addWidget(self.tips_note)
        self.tips_card.setMinimumWidth(280)
        lower.add(self.tips_card, 2)
        layout.addWidget(holder(lower))

    def _build_fix_row(self) -> QWidget:
        """Under the preview: is the shot right? Made / Missed, who shot it, and Undo when it was changed."""
        row = FlowLayout(spacing=8)
        self.fix_label = TokenLabel("Wrong?", "label", "text_muted")
        row.addWidget(self.fix_label)
        self.fix_made = make_button("Made", "outline", icon=VisionIcon.CHECK, size="sm")
        self.fix_made.setToolTip("This shot went in (M)")
        self.fix_made.clicked.connect(lambda *_: self._fix({"outcome": "made"}))
        row.addWidget(self.fix_made)
        self.fix_missed = make_button("Missed", "outline", icon=VisionIcon.X, size="sm")
        self.fix_missed.setToolTip("This shot missed (X)")
        self.fix_missed.clicked.connect(lambda *_: self._fix({"outcome": "missed"}))
        row.addWidget(self.fix_missed)
        self.fix_robot = QComboBox()
        self.fix_robot.setAccessibleName("Shot by")
        self.fix_robot.setToolTip("Which robot launched this shot")
        self.fix_robot.activated.connect(self._robot_chosen)
        row.addWidget(self.fix_robot)
        self.fix_undo = make_button("Undo my fix", "link", size="sm")
        self.fix_undo.setToolTip("Back to what the analysis found (U)")
        self.fix_undo.clicked.connect(lambda *_: self._fix({}))
        row.addWidget(self.fix_undo)
        box = holder(row)
        box.hide()
        return box

    FIX_KEYS = {Qt.Key.Key_M: {"outcome": "made"}, Qt.Key.Key_X: {"outcome": "missed"}, Qt.Key.Key_U: {}}

    def eventFilter(self, watched, event):
        if (watched is self.shots_table and event.type() == QEvent.Type.KeyPress
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
                and event.key() in self.FIX_KEYS):
            self._fix(self.FIX_KEYS[event.key()])
            return True
        return super().eventFilter(watched, event)

    def _fix(self, change: dict) -> None:
        if self.result is None or self._selected is None or not 0 <= self._selected < len(self.result["shots"]):
            return
        shot = self.result["shots"][self._selected]
        if change.get("outcome") and change["outcome"] == shot["outcome"]:
            return   # already that
        if not change and not shot.get("fixed"):
            return   # nothing to undo
        self.shot_fix.emit(self._selected, change)

    def _robot_chosen(self, index: int) -> None:
        name = self.fix_robot.itemData(index)
        if self.result is None or self._selected is None or name is None:
            return
        if (self.result["shots"][self._selected].get("robot") or "") != name:
            self._fix({"robot": name})

    def _sync_fix_row(self, shot: dict | None) -> None:
        self.fix_row.setVisible(shot is not None)
        if shot is None:
            return
        self.fix_made.setEnabled(shot["outcome"] != "made")
        self.fix_missed.setEnabled(shot["outcome"] != "missed")
        from control_vision.app.robots import seen_robots
        self.fix_robot.blockSignals(True)
        self.fix_robot.clear()
        self.fix_robot.addItem("Robot not seen", "")
        for name in seen_robots(self.result or {}):
            self.fix_robot.addItem(f"Shot by {self._label(name)}", name)
        current = self.fix_robot.findData(shot.get("robot") or "")
        self.fix_robot.setCurrentIndex(max(0, current))
        self.fix_robot.blockSignals(False)
        self.fix_undo.setVisible(bool(shot.get("fixed")))
        self.fix_label.setText("Fixed by you." if shot.get("fixed") else "Wrong?")

    # ---- data
    def show_result(self, result: dict | None) -> None:
        keep = self._selected if result and self.result and result.get("video") == self.result.get("video") else None
        self.result = result
        if not result:
            return
        s = summary(result)
        estimate = result.get("score_source") != "overlay"
        for alliance, widget in (("red", self.red), ("blue", self.blue)):
            widget.set(result["score"].get(alliance), s[alliance]["made"], s[alliance]["shots"],
                       s[alliance]["tips"], estimate)
        start, end = result["window"]
        note = score_caption(result) + f" Analysed {clock(start)} to {clock(end)} of {result['video_name']}."
        if result.get("damaged_after_s") is not None:
            note += " The video is damaged after that point, so the rest could not be analysed."
        source = result.get("source")
        if source:
            by = f" by {source['uploader']}" if source.get("uploader") else ""
            note += f" Downloaded from “{source.get('title') or source['url']}”{by}: {source['url']}"
        fixed = result.get("shots_fixed") or 0
        if fixed:
            note += f" You fixed {fixed} shot{'' if fixed == 1 else 's'}; the counts{'' if not estimate else ' and score'} include your fixes."
        self.source_note.setText(note)
        total = s["total"]
        unknown = s["unknown"]["shots"]
        self.kpi_shots.set(str(total["shots"]), f"{unknown} with no alliance" if unknown else "")
        rate = f"{round(100 * total['made'] / total['shots'])}% of shots" if total["shots"] else ""
        self.kpi_made.set(str(total["made"]), rate)
        known = total["made"] + total["missed"]
        self.kpi_missed.set(str(total["missed"]), f"{total['shots'] - known} unsure" if total["shots"] > known else "")
        self.kpi_tips.set(str(total["tips"]), "from the score overlay" if result.get("overlay_present")
                          else "needs the score overlay")
        self.timeline.set_result(result)
        self.timeline_card.count_label.setText("Score overlay" if not estimate else "Estimate")
        self.robot_cards.show_result(result, result.get("robot_info") or {})
        self._fill_shots(result)
        self._fill_robots(result)
        self._fill_tips(result)
        self.preview.set_shots(result["shots"], result["size"], None, only_selected=True)
        self._selected = None
        if keep is not None and 0 <= keep < len(result["shots"]):
            self.shots_table.blockSignals(True)
            self.shots_table.selectRow(keep)
            self.shots_table.blockSignals(False)
            self.select_shot(keep, seek=False)
            return
        self.preview.set_frame(None)
        self.preview_caption.setText("Choose a shot to see its flight on the video.")
        self._sync_fix_row(None)

    def _fill_shots(self, result):
        shots = result["shots"]
        table = self.shots_table
        table.blockSignals(True)
        table.setRowCount(len(shots))
        for row, shot in enumerate(shots):
            table.setItem(row, 0, _item(clock(shot["t"])))
            table.setItem(row, 1, _item(self._label(shot["robot"]) or MISSING))
            table.setItem(row, 2, _item(alliance_name(shot["alliance"])))
            table.setItem(row, 3, _item(BALL_NAMES.get(shot["ball"], shot["ball"])))
            outcome = shot["outcome"]
            text = {"made": "Made", "missed": "Missed"}.get(outcome, "Unsure")
            item = _item(text + (" · fixed" if shot.get("fixed") else ""),
                         outcome if outcome in ("made", "missed") else None)
            if shot.get("fixed"):
                found = shot.get("found") or {}
                item.setToolTip("You fixed this shot. The analysis found: "
                                f"{ {'made': 'made', 'missed': 'missed'}.get(found.get('outcome'), 'outcome unsure') }, "
                                f"{self._label(found.get('robot')) or 'robot not seen'}.")
            table.setItem(row, 4, item)
        table.blockSignals(False)
        self.shots_card.set_count(len(shots))
        fit_card_to_table(self.shots_card, table, 340)

    def _label(self, name: str | None) -> str:
        """A robot slot's label as shown (Red 1 · 27305), or "" for none."""
        if not name:
            return ""
        return ((self.result or {}).get("robot_labels") or {}).get(name, name)

    def _fill_robots(self, result):
        from control_vision.app.robots import seen_robots
        seen = set(seen_robots(result))
        robots = sorted(((n, r) for n, r in result["robots"].items() if n in seen),
                        key=lambda kv: (kv[1]["alliance"] != "red", self._label(kv[0])))
        table = self.robots_table
        table.setRowCount(len(robots))
        for row, (name, r) in enumerate(robots):
            acc = r.get("accuracy")
            values = (self._label(name), alliance_name(r["alliance"]), r["shots"], r["made"], r["missed"],
                      MISSING if acc is None else f"{round(100 * acc)}%", r["tips"], r["intakes"])
            for col, value in enumerate(values):
                table.setItem(row, col, _item(value))
        table.setFixedHeight(32 + 40 * max(1, len(robots)) + 4)
        self.robots_card.set_count(len(robots))
        fit_card_to_table(self.robots_card, table, 380)

    def _fill_tips(self, result):
        tips = result["tips"]
        table = self.tips_table
        table.blockSignals(True)
        table.setRowCount(len(tips))
        for row, tip in enumerate(tips):
            for col, value in enumerate((clock(tip["t"]), alliance_name(tip["alliance"]),
                                         self._label(tip["robot"]) or MISSING,
                                         tip["shots_since_prev_tip"])):
                table.setItem(row, col, _item(value))
        table.blockSignals(False)
        self.tips_card.set_count(len(tips))
        fit_card_to_table(self.tips_card, table, 280)
        untimed = summary(result)["total"]["tips"] - len(tips)
        if result.get("overlay_present"):
            self.tips_note.setText("Tip times come from the score overlay; each is credited to the robot with the "
                                   "most made shots just before it." +
                                   (f" The overlay also shows {untimed} tip{'s' if untimed != 1 else ''} whose time "
                                    "could not be read." if untimed > 0 else ""))
        else:
            self.tips_note.setText("Tips are read from the score overlay, and this video has none, so no tips are "
                                   "listed.")

    # ---- interaction
    def _seek(self, t: float):
        """Show the video at t (a click on the timeline or a tip): no shot is drawn."""
        self.preview.select(None)
        self._selected = None
        self._sync_fix_row(None)
        self.preview.set_frame(self.frame_at(t) if self.frame_at else None)
        self.preview_caption.setText(f"The video at {clock(t)}.")
        self.timeline.set_cursor(t)
        self.seek.emit(t)

    def select_shot(self, index: int, seek: bool = True) -> None:
        """Show one shot: the frame where it lands, with its flight drawn over it, and the row to fix it."""
        if self.result is None or not 0 <= index < len(self.result["shots"]):
            return
        shot = self.result["shots"][index]
        self._selected = index
        self._sync_fix_row(shot)
        self.preview.select(index)
        self.preview.set_frame(self.frame_at(shot["t_end"]) if self.frame_at else None)
        speed = f" · launched at {shot['speed_fps']:.0f} ft/s on screen" if shot.get("speed_fps") else ""
        outcome = {"made": "made", "missed": "missed"}.get(shot["outcome"], "outcome unsure")
        self.preview_caption.setText(
            f"{clock(shot['t'])} · {self._label(shot['robot']) or 'robot not seen'} · "
            f"{alliance_name(shot['alliance'])} · "
            f"{BALL_NAMES.get(shot['ball'], shot['ball'])} · {outcome}{speed}")
        self.timeline.set_cursor(float(shot["t"]))
        if seek:
            self.seek.emit(float(shot["t"]))

    def _shot_selected(self):
        rows = self.shots_table.selectionModel().selectedRows()
        if rows:
            self.select_shot(rows[0].row())

    def _tip_selected(self):
        rows = self.tips_table.selectionModel().selectedRows()
        if rows and self.result:
            self._seek(float(self.result["tips"][rows[0].row()]["t"]))


# ------------------------------------------------------------------------------------------------------- input page
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


class _ChoiceCard(VisionCard):
    """One of the three ways in: a large icon, a title, one line, then its control."""

    def __init__(self, icon: VisionIcon, title: str, text: str):
        super().__init__()
        self.body.setContentsMargins(20, 20, 20, 20)
        self.body.setSpacing(10)
        self.body.addWidget(Glyph(icon, 28, "accent"))
        self.title_text = TokenLabel(title, "title", "text")
        self.body.addWidget(self.title_text)
        note = TokenLabel(text, "body", "text_muted", wrap=True)
        self.body.addWidget(note)
        self.body.addStretch(1)
        self.setMinimumWidth(220)


class AnalyzeVideoPage(QWidget):
    """Three ways in (a file, a link, the camera), one confirm row, then progress. Drop a video file anywhere on
    the page to choose it (``file_dropped``)."""

    choose_video = Signal()
    analyze = Signal()
    cancel = Signal()
    open_projects = Signal()
    open_results = Signal()
    record = Signal()
    download = Signal(str)   # a pasted video link
    file_dropped = Signal(object)   # a Path dropped on the page
    model_ready = Signal()          # a model file was chosen from the "needs its detection model" row
    model_changed = Signal()        # any model file was chosen (that row or Change)
    download_models = Signal()      # Download pressed on the "needs its detection models" row
    cancel_model_download = Signal()

    def __init__(self, settings: AnalysisSettings | None = None):
        super().__init__()
        self.setObjectName("Page")
        self.settings = settings or AnalysisSettings.load()   # what the user chose (Analysis settings)
        self.found = model_finder.FoundModels()                 # what the analysis will use (model_finder)
        self.duration: float | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setObjectName("PageScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        content = QWidget()
        content.setObjectName("Page")
        scroll.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Header actions (the window puts them in the page header): only Cancel, while a run is going.
        actions = FlowLayout(spacing=8, align=Qt.AlignmentFlag.AlignRight)
        self.actions = holder(actions)
        self.cancel_btn = make_button("Cancel", "plain")
        self.cancel_btn.clicked.connect(lambda *_: self.cancel.emit())
        self.cancel_btn.hide()
        actions.addWidget(self.cancel_btn)

        self.last = Callout("", "success")
        self.last.set_action("Open results", self.open_results.emit)
        self.last.hide()
        layout.addWidget(self.last)

        self.error = Callout("", "danger")
        self.error.hide()
        layout.addWidget(self.error)

        # Three equal ways in, side by side (stacked on a narrow window). No project needed first: the window makes
        # one when the first video arrives (docs/DESIGN.md "Simple flow").
        choices = GridFlowLayout(spacing=12, min_tile=220, columns=(3, 1))
        self.file_card = _ChoiceCard(VisionIcon.FILE_VIDEO, "Choose a file",
                                     "A match, practice or phone video. Or drop it anywhere on this page.")
        self.choose_btn = make_button("Choose a file", "outline", icon=VisionIcon.FILE_VIDEO)
        self.choose_btn.clicked.connect(lambda *_: self.choose_video.emit())
        self.file_card.body.addWidget(self.choose_btn)
        self.link_card = _ChoiceCard(VisionIcon.LINK, "Paste a link", "YouTube or any uploaded video. We download it, "
                                     "then analyse it.")
        self.link_edit = QLineEdit()
        self.link_edit.setPlaceholderText("https://…")
        self.link_edit.setAccessibleName("Video link")
        self.link_edit.returnPressed.connect(self._download_clicked)
        self.link_edit.textChanged.connect(lambda *_: self._sync_buttons())
        self.link_card.body.addWidget(self.link_edit)
        self.download_btn = make_button("Download and analyse", "outline")
        self.download_btn.clicked.connect(lambda *_: self._download_clicked())
        self.link_card.body.addWidget(self.download_btn)
        self.record_card = _ChoiceCard(VisionIcon.VIDEO, "Record", "Film with a webcam, a phone used as a webcam or "
                                       "a capture card. It is analysed when you stop.")
        self.record_btn = make_button("Record", "outline", icon=VisionIcon.VIDEO)
        self.record_btn.clicked.connect(lambda *_: self.record.emit())
        self.record_card.body.addWidget(self.record_btn)
        for card in (self.file_card, self.link_card, self.record_card):
            choices.addWidget(card)
        self.inputs = holder(choices)
        layout.addWidget(self.inputs)

        # The one confirm row: the video, an optional part of it, and Analyse.
        self.video_card = VisionCard()
        confirm = ReflowLayout(spacing=16, stack_spacing=10)
        about = QVBoxLayout()
        about.setSpacing(2)
        self.video_name = TokenLabel("No video chosen", "body", "text", weight=600, elide=True)
        self.video_name.setAccessibleName("Video")
        self.video_details = TokenLabel("", "caption", "text_muted", wrap=True)
        about.addWidget(self.video_name)
        about.addWidget(self.video_details)
        about_box = holder(about)
        about_box.setMinimumWidth(200)
        confirm.add(about_box, 1)
        self.part = QCheckBox("Only part of it")
        self.part.setAccessibleName("Analyse only part of the video")
        self.part.toggled.connect(self._sync_window)
        window = QHBoxLayout()
        window.setSpacing(8)
        self.start_edit = QLineEdit()
        self.start_edit.setPlaceholderText("0:00")
        self.start_edit.setAccessibleName("Start time")
        self.start_edit.setFixedWidth(72)
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("end")
        self.end_edit.setAccessibleName("End time")
        self.end_edit.setFixedWidth(72)
        window.addWidget(TokenLabel("From", "label", "text_muted"))
        window.addWidget(self.start_edit)
        window.addWidget(TokenLabel("to", "label", "text_muted"))
        window.addWidget(self.end_edit)
        self.window_row = holder(window)
        part = QHBoxLayout()
        part.setSpacing(12)
        part.addWidget(self.part)
        part.addWidget(self.window_row)
        confirm.add(holder(part), whole=True)
        self.analyze_btn = make_button("Analyse", "primary", icon=VisionIcon.PLAY)
        self.analyze_btn.clicked.connect(lambda *_: self.analyze.emit())
        confirm.add(self.analyze_btn, whole=True)
        self.video_card.body.addWidget(holder(confirm))
        self.video_card.hide()
        layout.addWidget(self.video_card)

        # No model found on this computer: one row, instead of the settings card. Download fetches the published
        # models (config/model_download.json) only when pressed, with progress and Cancel; "Choose my own…" copies a
        # file into the models folder. Either way the analysis the user started carries on.
        self.need_model = Callout("", "info", icon=VisionIcon.BOX)
        self.need_model.setAccessibleName("Control Vision needs its detection models")
        self.model_progress = ProgressBar()
        self.model_progress.setRange(0, 1000)
        self.model_progress.setFixedWidth(160)
        self.model_progress.setAccessibleName("Model download progress")
        self.need_model.add_widget(self.model_progress)
        self.download_model_btn = self.need_model.add_widget(make_button("Download", "outline"))
        self.download_model_btn.clicked.connect(lambda *_: self.download_models.emit())
        self.cancel_download_btn = self.need_model.add_widget(make_button("Cancel", "plain"))
        self.cancel_download_btn.clicked.connect(lambda *_: self.cancel_model_download.emit())
        self.choose_own_btn = self.need_model.add_widget(make_button("Choose my own…", "plain"))
        self.choose_own_btn.clicked.connect(lambda *_: self._choose_model_file())
        self._model_download = "idle"   # idle | running | failed
        self.need_model.hide()
        layout.addWidget(self.need_model)

        # The model in use, with Change; the rest of the settings fold away under "Analysis settings".
        self.model_status = TokenLabel("", "caption", "text_muted", elide=True)
        self.model_status.setAccessibleName("Model in use")
        self.change_model_btn = make_button("Change", "plain")
        self.change_model_btn.setAccessibleName("Change the model")
        self.change_model_btn.clicked.connect(lambda *_: self._choose_model_file(continue_after=False))
        self.settings_btn = make_button("Analysis settings", "plain", icon=VisionIcon.CHEVRON_DOWN)
        self.settings_btn.setAccessibleName("Show or hide the analysis settings")
        self.settings_btn.clicked.connect(lambda *_: self.models_card.setVisible(self.models_card.isHidden()))
        settings_row = QHBoxLayout()
        settings_row.addWidget(self.model_status, 1)
        settings_row.addStretch(0)  # keeps the buttons at the right while the status is hidden
        settings_row.addWidget(self.change_model_btn)
        settings_row.addWidget(self.settings_btn)
        layout.addWidget(holder(settings_row))
        self.models_card = VisionCard()  # the "Analysis settings" button above names it
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.addWidget(TokenLabel("Ball and robot model", "label", "text_muted"), 0, 0)
        self.detector_label = TokenLabel("", "body", "text", wrap=True)
        grid.addWidget(self.detector_label, 0, 1)
        self.detector_btn = make_button("Choose", "outline")
        self.detector_btn.clicked.connect(lambda *_: self._choose_model("detector"))
        grid.addWidget(self.detector_btn, 0, 2)
        grid.addWidget(TokenLabel("Made-or-missed model", "label", "text_muted"), 1, 0)
        self.cell_label = TokenLabel("", "body", "text", wrap=True)
        grid.addWidget(self.cell_label, 1, 1)
        self.cell_btn = make_button("Choose", "outline")
        self.cell_btn.clicked.connect(lambda *_: self._choose_model("cell_model"))
        grid.addWidget(self.cell_btn, 1, 2)
        grid.addWidget(TokenLabel("Speed", "label", "text_muted"), 2, 0)
        self.speed = QComboBox()
        self.speed.setAccessibleName("Analysis speed")
        for value, text, _ in SPEEDS:
            self.speed.addItem(text, value)
        self.speed.currentIndexChanged.connect(self._speed_changed)
        grid.addWidget(self.speed, 2, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        self.models_card.body.addLayout(grid)
        self.device_label = TokenLabel("", "label", "text_muted")
        self.device_label.setAccessibleName("Analysis device")
        self.models_card.body.addWidget(self.device_label)
        self.models_note = TokenLabel("Set once for the app. Without a made-or-missed model, made and missed come "
                                      "from where each flight ends.", "caption", "text_faint", wrap=True)
        self.models_card.body.addWidget(self.models_note)
        self.models_card.hide()
        layout.addWidget(self.models_card)

        self.live_card = VisionCard(title="Live tracking")
        self.live_view = LiveTrackingView()
        self.live_card.body.addWidget(self.live_view)
        self.live_note = TokenLabel("What the model sees as it goes: robots boxed in their alliance colour, each ball it "
                                    "is following with its trail. Robot names are settled after the video, when the "
                                    "robots are matched up across the whole match.", "caption", "text_faint", wrap=True)
        self.live_card.body.addWidget(self.live_note)
        self.live_card.hide()

        self.progress_card = VisionCard(title="Progress")
        self.progress_bar = ProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setAccessibleName("Analysis progress")
        self.progress_card.body.addWidget(self.progress_bar)
        self.progress_detail = TokenLabel("", "caption", "text_muted")
        self.progress_card.body.addWidget(self.progress_detail)
        self.stage_list = StageList()
        self.progress_card.body.addWidget(self.stage_list)
        self.progress_card.hide()
        # While a run goes, its progress and the live picture come first, above the ways in.
        at = layout.indexOf(self.inputs)
        layout.insertWidget(at, self.progress_card)
        layout.insertWidget(at, self.live_card)
        layout.addStretch(1)
        self._running = False
        self.setAcceptDrops(True)
        self.show_settings()
        self._sync_window()
        self.set_project(False)

    # ---- state
    def showEvent(self, event):
        super().showEvent(event)
        if not self.device_label.text():
            # Asking torch about the GPU takes a moment the first time: after the page has painted.
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self.show_device)

    def show_device(self) -> str:
        """Say what the analysis will run on ("Using GPU: <name>" or "Using CPU (slower)")."""
        text = describe_device()
        self.device_label.setText(text)
        self.device_label.setToolTip("" if text.startswith("Using GPU") else
                                     "This copy of the app has no GPU support. docs/USER_GUIDE.md says how to run it "
                                     "with the GPU.")
        return text

    def show_settings(self) -> None:
        s = self.settings
        found = self.found = model_finder.find_models(s.detector, s.cell_model)
        auto = " (found automatically)"
        self.detector_label.setText(model_finder.display_name(found.detector)
                                    + ("" if found.detector_source == model_finder.CHOSEN else auto)
                                    if found.detector else "Not chosen")
        self.cell_label.setText(model_finder.display_name(found.cell_model)
                                + ("" if found.cell_source == model_finder.CHOSEN else auto)
                                if found.cell_model else "None (outcome from flight ends)")
        self.detector_label.setToolTip(found.detector)
        self.cell_label.setToolTip(found.cell_model)
        if found.detector:
            self.model_status.setText(f"Using model: {model_finder.display_name(found.detector)}"
                                      + ("" if found.detector_source == model_finder.CHOSEN else auto))
            self.model_status.setToolTip(found.detector)
        self.model_status.setVisible(bool(found.detector))
        self.change_model_btn.setVisible(bool(found.detector))
        self.need_model.setVisible(not found.detector)
        if not found.detector and self._model_download != "running":
            self._show_need_model()
        index = self.speed.findData(s.speed)
        self.speed.blockSignals(True)
        self.speed.setCurrentIndex(index if index >= 0 else 0)
        self.speed.blockSignals(False)
        self._sync_buttons()

    def _speed_changed(self, *_):
        self.settings.speed = str(self.speed.currentData() or SPEEDS[0][0])
        self._save_settings()

    def _save_settings(self):
        try:
            self.settings.save()
        except OSError:
            pass  # still used for this session

    def _choose_model(self, key: str) -> None:
        title = "Choose the ball and robot model" if key == "detector" else "Choose the CELL model"
        path, _ = QFileDialog.getOpenFileName(self, title, "", "YOLO weights (*.pt);;All files (*)")
        if path:
            self.set_model(key, path)

    def set_model(self, key: str, path: str) -> None:
        setattr(self.settings, key, path)
        self._save_settings()
        self.show_settings()

    def effective_settings(self) -> AnalysisSettings:
        """The settings the analysis runs with: the stored ones with the models found on this computer."""
        s = self.settings
        return AnalysisSettings(detector=self.found.detector, cell_model=self.found.cell_model, imgsz=s.imgsz,
                                speed=s.speed)

    def model_problem(self) -> str | None:
        """Why an analysis cannot start for want of a model, or None."""
        self.show_settings()  # a model may have been added since
        if not self.found.detector:
            return "Control Vision needs its detection model."
        return self.effective_settings().problem()

    def ask_for_model(self) -> None:
        """Nothing found: point at the one row that fixes it."""
        self.show_settings()
        self.need_model.show()

    def _show_need_model(self, message: str | None = None) -> None:
        """The row at rest: what is needed and how big the download is, or why the last download stopped."""
        plan = model_finder.download_plan(self.found)
        size = model_finder.plan_size(plan)
        if plan:
            text = (f"Control Vision needs its detection models ({max(1, round(size / 1e6))} MB, one-time "
                    "download).")
        else:
            text = "Control Vision needs its detection model. Choose the model file."
        self.need_model.set_tone("danger" if message else "info")
        self.need_model.setText(f"{message} {text}" if message else text)
        self.model_progress.hide()
        self.cancel_download_btn.hide()
        self.download_model_btn.setVisible(bool(plan))
        self.download_model_btn.setText("Try again" if message and plan else "Download")
        self.choose_own_btn.show()

    def set_model_download(self, state: str, done: int = 0, total: int = 0, message: str = "") -> None:
        """The download on the row: "running" with bytes done of total, or "failed" with why (a cancel too)."""
        self._model_download = state
        if state == "running":
            self.need_model.set_tone("info")
            mb = f"{done / 1e6:.1f} of {total / 1e6:.1f} MB" if total else f"{done / 1e6:.1f} MB"
            self.need_model.setText(f"Downloading the detection models… {mb}")
            self.model_progress.setValue(round(1000 * done / total) if total else 0)
            self.model_progress.show()
            self.cancel_download_btn.show()
            self.download_model_btn.hide()
            self.choose_own_btn.hide()
        else:
            self._show_need_model(message or None)

    def models_downloaded(self, paths: dict) -> None:
        """The downloaded models are in the models folder: use them and carry on."""
        self._model_download = "idle"
        for key, path in paths.items():
            setattr(self.settings, key, path)
        self._save_settings()
        self.show_settings()
        self.model_changed.emit()
        self.model_ready.emit()

    def _choose_model_file(self, continue_after: bool = True) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose the detection model", "",
                                              "YOLO weights (*.pt);;All files (*)")
        if path:
            self.install_model(path, continue_after)

    def install_model(self, path: str, continue_after: bool = True) -> str:
        """Copy the chosen model into the models folder (found next time), use it, and say it is ready."""
        try:
            installed = str(model_finder.install_model(path))
        except OSError:
            installed = str(path)  # still used for this session
        self.set_model("detector", installed)
        self.model_changed.emit()
        if continue_after:
            self.model_ready.emit()
        return installed

    def set_project(self, has_project: bool) -> None:
        """Whether a project is open. Nothing waits for one: the first video makes one."""
        self.has_project = has_project
        self._sync_buttons()

    # ---- drag and drop: a video file dropped anywhere on the page
    @staticmethod
    def _dropped_video(event) -> Path | None:
        for url in event.mimeData().urls() if event.mimeData().hasUrls() else []:
            path = Path(url.toLocalFile())
            if path.suffix.lower() in VIDEO_SUFFIXES:
                return path
        return None

    def dragEnterEvent(self, event):  # noqa: N802 (Qt name)
        if not self._running and self._dropped_video(event) is not None:
            event.acceptProposedAction()

    def dragMoveEvent(self, event):  # noqa: N802 (Qt name)
        if not self._running and self._dropped_video(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802 (Qt name)
        path = self._dropped_video(event)
        if path is not None and not self._running:
            event.acceptProposedAction()
            self.file_dropped.emit(path)

    def set_video(self, name: str | None, details: str = "", duration: float | None = None) -> None:
        self.duration = duration
        self.video_name.setText(name or "No video chosen")
        self.video_name.setToolTip(name or "")
        self.video_details.setText(details if name else "")
        self.end_edit.setPlaceholderText(clock(duration) if duration else "end")
        self.video_card.setVisible(bool(name))
        self._sync_buttons()

    def set_last(self, text: str | None) -> None:
        self.last.setText(text or "")
        self.last.setVisible(bool(text) and not self._running)

    def show_error(self, text: str | None) -> None:
        self.error.setText(text or "")
        self.error.setVisible(bool(text))

    def _sync_window(self, *_):
        self.window_row.setVisible(self.part.isChecked())

    def _sync_buttons(self):
        ready = self.video_name.text() != "No video chosen" and not self._running
        self.analyze_btn.setEnabled(bool(ready))
        self.analyze_btn.setToolTip("" if ready else "Choose a video first")
        for widget in (self.choose_btn, self.detector_btn, self.cell_btn, self.speed, self.part, self.start_edit,
                       self.end_edit, self.link_edit, self.record_btn, self.change_model_btn):
            widget.setEnabled(not self._running)
        self.download_btn.setEnabled(not self._running and bool(self.link_edit.text().strip()))

    def _download_clicked(self):
        if self.download_btn.isEnabled():
            self.download.emit(self.link_edit.text().strip())

    def time_window(self) -> tuple[float, float | None]:
        """(start, end) seconds to analyse; ValueError with a message for the user when the times do not make
        sense."""
        if not self.part.isChecked():
            return 0.0, None
        try:
            start = parse_time(self.start_edit.text()) or 0.0
            end = parse_time(self.end_edit.text())
        except ValueError:
            raise ValueError("Write the start and end as minutes:seconds, for example 1:05.") from None
        if self.duration and start >= self.duration:
            raise ValueError(f"The start is after the end of the video ({clock(self.duration)}).")
        if end is not None and end <= start:
            raise ValueError("The end must be after the start.")
        return start, end

    def set_running(self, running: bool, download: bool = False) -> None:
        """Show a run starting (`download`: a link is downloaded first) or ended."""
        self._running = running
        if running:
            self.stage_names = ([STAGE_DOWNLOAD] if download else []) + list(STAGES)
        self.cancel_btn.setVisible(running)
        if running:
            self.show_error(None)
            self.last.hide()
            self.progress_card.show()
            self.live_view.set_image(None)
            self.live_card.hide()   # shown with the first picture
            self.progress_bar.setValue(0)
            self.progress_detail.setText("Starting")
            self.stage_list.set_stages([(name, "current" if i == 0 else "pending", "")
                                        for i, name in enumerate(self.stage_names)])
        self._sync_buttons()

    def set_progress(self, stage: str, fraction: float | None, detail: str) -> None:
        names = getattr(self, "stage_names", list(STAGES))
        k = names.index(stage) if stage in names else 0
        rows = []
        for i, name in enumerate(names):
            state = "done" if i < k else "current" if i == k else "pending"
            show = i == k and name in (STAGE_DETECT, STAGE_DOWNLOAD) and fraction is not None
            rows.append((name, state, f"{round(100 * fraction)}%" if show else ""))
        self.stage_list.set_stages(rows)
        if stage == STAGE_DOWNLOAD:  # the bar follows the download, then the analysis
            overall = fraction or 0.0
        else:
            f = fraction or 0.0
            overall = {STAGE_MODELS: 0.0, STAGE_DETECT: 0.02 + 0.93 * f, STAGE_SCORE: 0.96,
                       STAGE_SAVE: 0.99}.get(stage, 0.0)
        self.progress_bar.setValue(round(100 * overall))
        self.progress_detail.setText(f"{stage}: {detail}" if detail else stage)

    def set_live_frame(self, image: QImage) -> None:
        """A new live tracking picture from the running analysis."""
        if not self._running:
            return
        self.live_view.set_image(image)
        if self.live_card.isHidden():
            self.live_card.show()

    def finish(self, failed: str | None = None) -> None:
        if failed:
            rows = [(name, state, detail) for name, state, detail in self.stage_list.stages()]
            rows = [(n, "failed" if s == "current" else s, d) for n, s, d in rows]
            self.stage_list.set_stages(rows)
            self.show_error(failed)
        else:
            self.stage_list.set_stages([(name, "done", "") for name in getattr(self, "stage_names", STAGES)])
            self.progress_bar.setValue(100)
            self.progress_detail.setText("Done")
        self.set_running(False)
