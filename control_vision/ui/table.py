"""Tables (docs/DESIGN.md "Tables" and "Progress"): one delegate draws every cell, so tables look the same everywhere.

``style_table(view)`` puts a ``QTableView`` / ``QTableWidget`` (Fluent's ``TableView`` too) on the spec: a 30px sticky
header on ``surface_1`` with faint sentence-case labels (the sorted column turns ``text`` and shows a 12px chevron),
32px rows (28 compact, 52 with a second line), 12px cell padding, a hairline between rows, no vertical grid, no
zebra stripes, ink 3% hover, ``accent_soft`` selection with no side bar.

``VisionTableDelegate`` reads a few item data roles to know what a cell is:

- ``KIND_ROLE``: ``"name"`` (column 0 by default: text 500, an optional JetBrains Mono ``CODE_ROLE`` before it and a
  small faint ``SECONDARY_ROLE`` line under it), ``"text"`` (muted), ``"number"`` (text, tabular, right-aligned,
  with a faint ``DENOMINATOR_ROLE``; numeric text is detected), ``"status"`` (``STATUS_ROLE``: a ``tokens.STATUS``
  key, drawn as icon + word in the status colour) or ``"progress"`` (``PROGRESS_ROLE``).
- ``PROGRESS_ROLE``: ``{"value": 0-100 or None, "state": a STATUS key, "eta": "about 2 min left"}``. A 140 x 4 bar
  (ink 8% track, full radius) filled in the accent while running, or in ``success`` / ``review`` / ``danger`` when
  done / needs review / failed, so a column of bars reads as a status column too; the value right of it (36px,
  tabular), then the ETA in small faint. "—" until a run starts; a paused run keeps its bar and says "Paused".

An item's ``ForegroundRole`` and ``BackgroundRole`` are honoured (a rejected row in muted, a row needing review on
the review tint), and checkable cells draw a token check box where Qt expects it.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QModelIndex, QObject, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QStyle, QStyleOptionViewItem, QTableView
from qfluentwidgets.components.widgets.table_view import TableItemDelegate

from control_vision.ui import theme, tokens
from control_vision.ui.components import MISSING, TONE_MARK, TONE_TEXT, qcolor, resolve
from control_vision.ui.icons import VisionIcon, status_icon

KIND_ROLE = Qt.ItemDataRole.UserRole + 100
SECONDARY_ROLE = Qt.ItemDataRole.UserRole + 101
CODE_ROLE = Qt.ItemDataRole.UserRole + 102
DENOMINATOR_ROLE = Qt.ItemDataRole.UserRole + 103
STATUS_ROLE = Qt.ItemDataRole.UserRole + 104
PROGRESS_ROLE = Qt.ItemDataRole.UserRole + 105
KINDS = ("name", "text", "number", "status", "progress")

ROW = tokens.SIZE["row"]
ROW_COMPACT = tokens.SIZE["row_compact"]
ROW_TWO_LINES = 52
HEADER = tokens.SIZE["row_header"]
PAD = 12
PROGRESS_WIDTH = 140
PROGRESS_VALUE = 36
NUMBER = re.compile(r"^[-+−]?[\d,]+(\.\d+)?\s*(%|s|ms)?$")
PROGRESS_FILL = {"done": "success", "confirmed": "success", "needs_review": "review", "flagged": "review",
                 "failed": "danger", "cancelled": "text_faint"}


def is_number(text: str) -> bool:
    return bool(NUMBER.match(text.strip()))


def progress_text(progress: dict | None) -> str:
    """The value beside a progress bar: "42%", "Paused", or "—" before a run starts."""
    if not progress or progress.get("value") is None:
        return MISSING
    if progress.get("state") == "paused":
        return "Paused"
    return f"{round(float(progress['value']))}%"


class VisionTableDelegate(TableItemDelegate):
    """Draws every cell of a Vision table (see the module docstring for the roles it reads)."""

    def __init__(self, view: QTableView, numeric_columns=()):
        super().__init__(view)
        self.view = view
        self.numeric_columns = set(numeric_columns)

    # ---- what a cell is
    def kind(self, index: QModelIndex) -> str:
        kind = index.data(KIND_ROLE)
        if kind in KINDS:
            return kind
        if index.data(PROGRESS_ROLE) is not None:
            return "progress"
        if index.data(STATUS_ROLE) is not None:
            return "status"
        if index.column() in self.numeric_columns:
            return "number"
        text = index.data(Qt.ItemDataRole.DisplayRole)
        if index.column() == 0:
            return "name"
        if isinstance(text, (int, float)) or (isinstance(text, str) and text and is_number(text)):
            return "number"
        return "text"

    def sizeHint(self, option, index):  # noqa: N802 (Qt name)
        size = super().sizeHint(option, index)
        height = ROW_TWO_LINES if index.data(SECONDARY_ROLE) else ROW
        return QSize(size.width() + 2 * PAD, height)

    # ---- painting
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex):
        t = theme.TOKENS
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        rect = QRectF(option.rect)
        row = index.row()
        selected = bool(option.state & QStyle.StateFlag.State_Selected) or row in self.selectedRows
        hovered = row == self.hoverRow
        background = index.data(Qt.ItemDataRole.BackgroundRole)
        if selected:
            painter.fillRect(rect, qcolor(t.accent_soft))
        elif isinstance(background, QBrush) and background.style() != Qt.BrushStyle.NoBrush:
            painter.fillRect(rect, background)
        if hovered and not selected:
            painter.fillRect(rect, qcolor(t.ink, 0.03))
        painter.setPen(QPen(qcolor(t.line), 1))
        painter.drawLine(QPointF(rect.left(), rect.bottom() + 0.5), QPointF(rect.right() + 1, rect.bottom() + 0.5))

        content = rect.adjusted(PAD, 0, -PAD, 0)
        if index.flags() & Qt.ItemFlag.ItemIsUserCheckable and index.data(Qt.ItemDataRole.CheckStateRole) is not None:
            content = self._draw_check(painter, option, index, content)
        foreground = index.data(Qt.ItemDataRole.ForegroundRole)
        override = foreground.color() if isinstance(foreground, QBrush) and foreground.style() != Qt.BrushStyle.NoBrush \
            else None
        kind = self.kind(index)
        if kind == "progress":
            self._draw_progress(painter, content, index.data(PROGRESS_ROLE) or {})
        elif kind == "status":
            self._draw_status(painter, content, str(index.data(STATUS_ROLE)), index.data(Qt.ItemDataRole.DisplayRole))
        elif kind == "number":
            self._draw_number(painter, content, index, override)
        elif kind == "name":
            self._draw_name(painter, content, index, override)
        else:
            text = index.data(Qt.ItemDataRole.DisplayRole)
            painter.setFont(theme.body())
            painter.setPen(override or qcolor(t.text_muted))
            self._draw_text(painter, content, "" if text is None else str(text), self._alignment(index))
        painter.restore()

    def _alignment(self, index: QModelIndex, default=Qt.AlignmentFlag.AlignLeft):
        value = index.data(Qt.ItemDataRole.TextAlignmentRole)
        horizontal = Qt.AlignmentFlag(int(value)) & Qt.AlignmentFlag.AlignHorizontal_Mask if value is not None else default
        return horizontal | Qt.AlignmentFlag.AlignVCenter

    @staticmethod
    def _draw_text(painter, rect: QRectF, text: str, alignment):
        elided = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(rect.width())))
        painter.drawText(rect, alignment, elided)

    def _draw_name(self, painter, rect: QRectF, index: QModelIndex, override):
        t = theme.TOKENS
        text = index.data(Qt.ItemDataRole.DisplayRole)
        text = "" if text is None else str(text)
        secondary = index.data(SECONDARY_ROLE)
        code = index.data(CODE_ROLE)
        line = QRectF(rect)
        if secondary:
            line = QRectF(rect.left(), rect.top() + 8, rect.width(), 18)
        x = line.left()
        if code:
            painter.setFont(theme.code())
            painter.setPen(override or qcolor(t.text))
            width = painter.fontMetrics().horizontalAdvance(str(code))
            painter.drawText(QRectF(x, line.top(), width + 1, line.height()), Qt.AlignmentFlag.AlignVCenter, str(code))
            x += width + 8
        painter.setFont(theme.body_strong())
        painter.setPen(override or qcolor(t.text))
        self._draw_text(painter, QRectF(x, line.top(), line.right() - x, line.height()), text,
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if secondary:
            painter.setFont(theme.small())
            painter.setPen(qcolor(t.text_faint))
            self._draw_text(painter, QRectF(rect.left(), line.bottom() + 2, rect.width(), 16), str(secondary),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def _draw_number(self, painter, rect: QRectF, index: QModelIndex, override):
        t = theme.TOKENS
        text = index.data(Qt.ItemDataRole.DisplayRole)
        text = MISSING if text is None or text == "" else (f"{text:,}" if isinstance(text, int) else str(text))
        denominator = index.data(DENOMINATOR_ROLE)
        painter.setFont(theme.number())
        right = rect.right()
        if denominator is not None:
            tail = f" / {denominator:,}" if isinstance(denominator, int) else f" / {denominator}"
            width = painter.fontMetrics().horizontalAdvance(tail)
            painter.setPen(qcolor(t.text_faint))
            painter.drawText(QRectF(right - width, rect.top(), width + 1, rect.height()),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tail)
            right -= width
        painter.setPen(override or qcolor(t.text_faint if text == MISSING else t.text))
        painter.drawText(QRectF(rect.left(), rect.top(), right - rect.left(), rect.height()),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, text)

    def _draw_status(self, painter, rect: QRectF, status: str, text):
        spec = tokens.STATUS.get(status)
        if spec is None:
            painter.setFont(theme.body())
            painter.setPen(qcolor(theme.TOKENS.text_muted))
            self._draw_text(painter, rect, str(text or status), Qt.AlignmentFlag.AlignVCenter)
            return
        icon = 14
        status_icon(spec.icon).render(painter, QRectF(rect.left(), rect.center().y() - icon / 2, icon, icon),
                                      stroke=resolve(TONE_MARK[spec.tone]))
        painter.setFont(theme.label())
        painter.setPen(qcolor(resolve(TONE_TEXT[spec.tone])))
        self._draw_text(painter, rect.adjusted(icon + 6, 0, 0, 0), str(text) if text else spec.label,
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def _draw_progress(self, painter, rect: QRectF, progress: dict):
        t = theme.TOKENS
        value = progress.get("value")
        state = progress.get("state", "running")
        height = tokens.SIZE["progress_inline"]
        width = min(PROGRESS_WIDTH, max(40.0, rect.width() - PROGRESS_VALUE - 8))
        track = QRectF(rect.left(), rect.center().y() - height / 2, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(t.ink, 0.08))
        painter.drawRoundedRect(track, height / 2, height / 2)
        if value is not None:
            fraction = max(0.0, min(1.0, float(value) / 100))
            if fraction > 0:
                painter.setBrush(qcolor(resolve(PROGRESS_FILL.get(state, "accent"))))
                painter.drawRoundedRect(QRectF(track.left(), track.top(), max(height, width * fraction), height),
                                        height / 2, height / 2)
        x = track.right() + 8
        label = progress_text(progress)
        if label == "Paused":
            VisionIcon.PAUSE.render(painter, QRectF(x, rect.center().y() - 6, 12, 12), stroke=t.text_muted)
            x += 12 + 4
        painter.setFont(theme.number())
        painter.setPen(qcolor(t.text_muted if label in (MISSING, "Paused") else t.text))
        label_width = max(PROGRESS_VALUE, painter.fontMetrics().horizontalAdvance(label) + 2)
        painter.drawText(QRectF(x, rect.top(), label_width, rect.height()),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
        eta = progress.get("eta")
        if eta:
            x += label_width + 8
            painter.setFont(theme.small())
            painter.setPen(qcolor(t.text_faint))
            self._draw_text(painter, QRectF(x, rect.top(), max(0.0, rect.right() - x), rect.height()), str(eta),
                            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def _check_rect(self, option, index) -> QRect:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = option.widget
        style = widget.style() if widget is not None else None
        if style is None:
            return QRect(option.rect.left() + PAD, option.rect.center().y() - 8, 16, 16)
        return style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, widget)

    def _draw_check(self, painter, option, index, content: QRectF) -> QRectF:
        t = theme.TOKENS
        box = QRectF(self._check_rect(option, index))
        side = 16.0
        box = QRectF(box.center().x() - side / 2, box.center().y() - side / 2, side, side)
        checked = index.data(Qt.ItemDataRole.CheckStateRole) in (Qt.CheckState.Checked, Qt.CheckState.Checked.value, 2)
        if checked:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(t.accent))
            painter.drawRoundedRect(box, 4, 4)
            VisionIcon.CHECK.render(painter, box.adjusted(2, 2, -2, -2), stroke=t.accent_ink)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(qcolor(t.line_strong), 1))
            painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        return QRectF(max(content.left(), box.right() + 8), content.top(), content.right() - box.right() - 8,
                      content.height())


class VisionHeaderView(QHeaderView):
    """The 30px header: ``surface_1``, label role in ``text_faint``, a hairline below. Text columns align left,
    numeric columns right (``numeric_columns``). The sorted column turns ``text`` and shows a 12px chevron."""

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None, numeric_columns=()):
        super().__init__(orientation, parent)
        self.numeric_columns = set(numeric_columns)
        self.setFixedHeight(HEADER)
        self.setHighlightSections(False)
        self.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

    def paintSection(self, painter: QPainter, rect: QRect, logical: int):  # noqa: N802 (Qt name)
        if not rect.isValid():
            return
        t = theme.TOKENS
        painter.save()
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        area = QRectF(rect)
        painter.fillRect(area, qcolor(t.surface_1))
        painter.setPen(QPen(qcolor(t.line), 1))
        painter.drawLine(QPointF(area.left(), area.bottom() + 0.5), QPointF(area.right() + 1, area.bottom() + 0.5))
        model = self.model()
        text = model.headerData(logical, self.orientation(), Qt.ItemDataRole.DisplayRole) if model is not None else ""
        text = "" if text is None else str(text)
        sorted_here = self.isSortIndicatorShown() and self.sortIndicatorSection() == logical
        right = logical in self.numeric_columns
        content = area.adjusted(PAD, 0, -PAD, 0)
        painter.setFont(theme.label())
        painter.setPen(qcolor(t.text if sorted_here else t.text_faint))
        width = min(QFontMetrics(painter.font()).horizontalAdvance(text), int(content.width()))
        chevron = 12
        if sorted_here:
            icon = VisionIcon.CHEVRON_UP if self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder \
                else VisionIcon.CHEVRON_DOWN
            if right:
                icon_x = content.right() - width - 4 - chevron
            else:
                icon_x = content.left() + width + 4
            icon.render(painter, QRectF(icon_x, area.center().y() - chevron / 2, chevron, chevron), stroke=t.text)
        alignment = (Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter
        elided = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(content.width()))
        painter.drawText(content, alignment, elided)
        painter.restore()

    def sectionSizeFromContents(self, logical: int) -> QSize:  # noqa: N802 (Qt name)
        size = super().sectionSizeFromContents(logical)
        return QSize(size.width() + PAD + 12, HEADER)


class _HoverTracker(QObject):
    """Clears the hovered row when the pointer leaves the table."""

    def __init__(self, view: QTableView, delegate: VisionTableDelegate):
        super().__init__(view)
        self.view, self.delegate = view, delegate

    def eventFilter(self, watched, event):  # noqa: N802 (Qt name)
        if event.type() == QEvent.Type.Leave:
            self.delegate.setHoverRow(-1)
            self.view.viewport().update()
        return False


def style_table(view: QTableView, numeric_columns=(), compact: bool = False) -> VisionTableDelegate:
    """Put ``view`` on the Vision table spec and return its delegate. Header settings already made (resize modes,
    section sizes, sorting, hidden sections) are kept."""
    delegate = VisionTableDelegate(view, numeric_columns)
    old = view.horizontalHeader()
    header = VisionHeaderView(Qt.Orientation.Horizontal, view, numeric_columns)
    count = old.count()
    modes = [old.sectionResizeMode(i) for i in range(count)]
    sizes = [old.sectionSize(i) for i in range(count)]
    hidden = [old.isSectionHidden(i) for i in range(count)]
    stretch_last = old.stretchLastSection()
    sort_shown, sort_section, sort_order = old.isSortIndicatorShown(), old.sortIndicatorSection(), old.sortIndicatorOrder()
    clickable = old.sectionsClickable()
    minimum = old.minimumSectionSize()
    view.setHorizontalHeader(header)
    header.setStretchLastSection(stretch_last)
    header.setMinimumSectionSize(minimum)
    header.setSectionsClickable(clickable)
    for i in range(count):
        if modes[i] == QHeaderView.ResizeMode.Interactive:
            header.resizeSection(i, sizes[i])
        header.setSectionResizeMode(i, modes[i])
        header.setSectionHidden(i, hidden[i])
    header.setSortIndicatorShown(sort_shown)
    if sort_shown:
        header.setSortIndicator(sort_section, sort_order)
    view.setItemDelegate(delegate)
    view.setShowGrid(False)
    view.setAlternatingRowColors(False)
    view.setMouseTracking(True)
    view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    view.verticalHeader().setVisible(False)
    view.verticalHeader().setDefaultSectionSize(ROW_COMPACT if compact else ROW)
    view.setProperty("visionTable", True)
    view.entered.connect(lambda index: (delegate.setHoverRow(index.row()), view.viewport().update()))
    view.viewport().installEventFilter(_HoverTracker(view, delegate))
    return delegate
