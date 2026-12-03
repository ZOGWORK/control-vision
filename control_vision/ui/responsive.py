"""Layouts that fit the window instead of clipping it (docs/DESIGN.md "Responsive").

The window can be as small as ``MINIMUM_WINDOW``. Nothing on a page may truncate, overlap or scroll sideways
there, so rows that would not fit change shape instead:

- ``FlowLayout``: items (buttons, filters, pills) in a row at their natural width, wrapping to a new line when the
  row is full. A button is never narrower than its text.
- ``ReflowLayout``: items side by side while they fit at their minimum widths, stacked one above the other when
  they don't (a heading and its filters, a header line and its buttons, a video and its side panel).
- ``GridFlowLayout``: equal tiles in as many columns as fit, from a list of allowed column counts (KPI tiles go
  4, 2, 1; project cards go as many as fit).
- ``ElidedLabel``: one line of text that ends in "…" with the full text in a tooltip, instead of clipping mid-word.

All three layouts report ``heightForWidth``, so a scroll area or a box layout above them gives them the height the
wrapped shape needs.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QLabel, QLayout, QLayoutItem, QSizePolicy, QWidget

_MAX = 16777215


def _height(item: QLayoutItem, width: int) -> int:
    """The height ``item`` wants at ``width`` (its height-for-width when it has one)."""
    if item.hasHeightForWidth():
        return max(item.heightForWidth(width), item.minimumSize().height())
    return max(item.sizeHint().height(), item.minimumSize().height())


def _natural_width(item: QLayoutItem) -> int:
    """A wrapped item's width: its size hint, never below its minimum (so a button keeps all of its text)."""
    return max(item.sizeHint().width(), item.minimumSize().width())


def _expands(item: QLayoutItem, orientation: Qt.Orientation) -> bool:
    return bool(item.expandingDirections() & orientation)


class _ItemsLayout(QLayout):
    """The item list the three layouts share."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 8):
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._stretch: list[int] = []
        self._alignment: list[Qt.AlignmentFlag] = []
        self._whole: list[bool] = []
        self._row_fixed: list[int | None] = []
        self.setContentsMargins(0, 0, 0, 0)
        self._spacing = spacing

    # QLayout's item interface -----------------------------------------------------------------------------------
    def addItem(self, item: QLayoutItem):  # noqa: N802 (Qt name)
        self._items.append(item)
        self._stretch.append(0)
        self._alignment.append(Qt.AlignmentFlag(0))
        self._whole.append(False)
        self._row_fixed.append(None)

    def add(self, widget: QWidget, stretch: int = 0, alignment: Qt.AlignmentFlag = Qt.AlignmentFlag(0), *,
            whole: bool = False, row_width: int | None = None) -> QWidget:
        """Add ``widget``; ``stretch`` > 0 takes the spare width in a row (and the full width when stacked).

        ``whole`` (``ReflowLayout``): the row needs this item at its natural width, so a group of buttons or
        filters moves under the others in one piece instead of wrapping beside them. ``row_width``: exactly this
        wide in a row (a side panel), the full width when stacked."""
        self.addWidget(widget)
        self._stretch[-1] = stretch
        self._alignment[-1] = alignment
        self._whole[-1] = whole
        self._row_fixed[-1] = row_width
        return widget

    def add_layout(self, layout: QLayout, stretch: int = 0) -> QLayout:
        """Add a sub-layout (it needs a parent widget first, so it is wrapped in one)."""
        holder = QWidget()
        holder.setLayout(layout)
        holder.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.add(holder, stretch)
        return layout

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 (Qt name)
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802 (Qt name)
        if 0 <= index < len(self._items):
            self._stretch.pop(index)
            self._alignment.pop(index)
            self._whole.pop(index)
            self._row_fixed.pop(index)
            return self._items.pop(index)
        return None

    def spacing(self) -> int:
        return self._spacing

    def setSpacing(self, spacing: int):  # noqa: N802 (Qt name)
        self._spacing = spacing
        self.invalidate()

    def expandingDirections(self):  # noqa: N802 (Qt name)
        return Qt.Orientation.Horizontal

    def hasHeightForWidth(self) -> bool:  # noqa: N802 (Qt name)
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 (Qt name)
        margins = self.contentsMargins()
        inner = max(0, width - margins.left() - margins.right())
        return self._arrange(QRect(0, 0, inner, 0), apply=False) + margins.top() + margins.bottom()

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        return self.minimumSize()

    def setGeometry(self, rect: QRect):  # noqa: N802 (Qt name)
        super().setGeometry(rect)
        self._arrange(self.contentsRect(), apply=True)

    # Helpers ----------------------------------------------------------------------------------------------------
    def _visible(self) -> list[int]:
        return [i for i, item in enumerate(self._items) if not item.isEmpty()]

    def _margins(self, size: QSize) -> QSize:
        m = self.contentsMargins()
        return QSize(size.width() + m.left() + m.right(), size.height() + m.top() + m.bottom())

    def _arrange(self, rect: QRect, apply: bool) -> int:  # pragma: no cover - each layout has its own
        raise NotImplementedError


class FlowLayout(_ItemsLayout):
    """Items in a row at their natural width, wrapping onto the next line when the row is full.

    ``align`` is the row's horizontal alignment (``AlignRight`` for a page header's buttons, primary rightmost)."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 8, align=Qt.AlignmentFlag.AlignLeft):
        super().__init__(parent, spacing)
        self._align = align

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt name)
        width = height = 0
        for i in self._visible():
            item = self._items[i]
            width = max(width, _natural_width(item))
            height = max(height, _height(item, _natural_width(item)))
        return self._margins(QSize(width, height))

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        visible = self._visible()
        width = sum(_natural_width(self._items[i]) for i in visible) + self._spacing * max(0, len(visible) - 1)
        height = max((_height(self._items[i], _natural_width(self._items[i])) for i in visible), default=0)
        return self._margins(QSize(width, height))

    def _rows(self, width: int) -> list[list[int]]:
        rows: list[list[int]] = [[]]
        used = 0
        for i in self._visible():
            w = min(width, _natural_width(self._items[i]))
            if rows[-1] and used + self._spacing + w > width:
                rows.append([])
                used = 0
            used += (self._spacing if rows[-1] else 0) + w
            rows[-1].append(i)
        return [row for row in rows if row]

    def _arrange(self, rect: QRect, apply: bool) -> int:
        y = rect.y()
        for row in self._rows(rect.width()):
            widths = [min(rect.width(), _natural_width(self._items[i])) for i in row]
            height = max(_height(self._items[i], w) for i, w in zip(row, widths))
            used = sum(widths) + self._spacing * (len(row) - 1)
            x = rect.x()
            if self._align & Qt.AlignmentFlag.AlignRight:
                x = rect.right() + 1 - used
            elif self._align & Qt.AlignmentFlag.AlignHCenter:
                x = rect.x() + (rect.width() - used) // 2
            if apply:
                for i, w in zip(row, widths):
                    h = min(height, _height(self._items[i], w))
                    self._items[i].setGeometry(QRect(x, y + (height - h) // 2, w, h))
                    x += w + self._spacing
            y += height + self._spacing
        return max(0, y - rect.y() - self._spacing)


class ReflowLayout(_ItemsLayout):
    """Items side by side while they all fit at their minimum widths, else stacked top to bottom.

    In a row, each item starts at its minimum width; items with a stretch share the spare width and the others grow
    to their size hint. ``row_align`` places shorter items vertically in the row (``AlignBottom`` lines a page
    header's buttons up with its sentence). Stacked, stretch items (and items that expand sideways) take the full
    width and the others keep their natural width, aligned by ``stack_align``."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 12, *,
                 row_align=Qt.AlignmentFlag.AlignVCenter, stack_align=Qt.AlignmentFlag.AlignLeft,
                 stack_spacing: int | None = None):
        super().__init__(parent, spacing)
        self._row_align = row_align
        self._stack_align = stack_align
        self._stack_spacing = spacing if stack_spacing is None else stack_spacing

    def _row_min(self, i: int) -> int:
        item = self._items[i]
        if self._row_fixed[i] is not None:
            return self._row_fixed[i]
        return _natural_width(item) if self._whole[i] else item.minimumSize().width()

    def row_width(self) -> int:
        """The width the items need side by side."""
        visible = self._visible()
        return sum(self._row_min(i) for i in visible) + self._spacing * max(0, len(visible) - 1)

    def is_row(self, width: int | None = None) -> bool:
        """Whether the items sit side by side at ``width`` (the current width when omitted)."""
        if width is None:
            width = self.contentsRect().width() if self.geometry().width() else self.row_width()
        return width >= self.row_width()

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt name)
        visible = self._visible()
        width = max((self._items[i].minimumSize().width() for i in visible), default=0)
        # The shortest shape is the row; heightForWidth gives the stacked height when the width is narrower.
        height = max((self._items[i].minimumSize().height() for i in visible), default=0)
        return self._margins(QSize(width, height))

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        visible = self._visible()
        width = (sum(_natural_width(self._items[i]) for i in visible)
                 + self._spacing * max(0, len(visible) - 1))
        height = max((_height(self._items[i], _natural_width(self._items[i])) for i in visible), default=0)
        return self._margins(QSize(width, height))

    def expandingDirections(self):  # noqa: N802 (Qt name)
        directions = Qt.Orientation.Horizontal
        for i in self._visible():
            if _expands(self._items[i], Qt.Orientation.Vertical):
                directions |= Qt.Orientation.Vertical
        return directions

    def _row_widths(self, visible: list[int], width: int) -> list[int]:
        widths = [self._row_min(i) for i in visible]
        spare = width - sum(widths) - self._spacing * max(0, len(visible) - 1)
        # Non-stretch items grow to their size hint first (a label to its text, a button to its own width).
        for n, i in enumerate(visible):
            if spare <= 0:
                break
            if not self._stretch[i] and self._row_fixed[i] is None:
                grow = min(spare, max(0, _natural_width(self._items[i]) - widths[n]))
                widths[n] += grow
                spare -= grow
        stretches = [self._stretch[i] for i in visible]
        total = sum(stretches)
        if spare > 0 and total:
            for n, s in enumerate(stretches):
                if s:
                    share = spare * s // total
                    widths[n] += share
            widths[max(range(len(visible)), key=lambda n: stretches[n])] += spare - sum(
                spare * s // total for s in stretches if s)
        for n, i in enumerate(visible):
            widths[n] = min(widths[n], self._items[i].maximumSize().width())
        return widths

    def _arrange(self, rect: QRect, apply: bool) -> int:
        visible = self._visible()
        if not visible:
            return 0
        if rect.width() >= self.row_width():
            widths = self._row_widths(visible, rect.width())
            heights = [_height(self._items[i], w) for i, w in zip(visible, widths)]
            row_height = max(heights)
            if apply:
                row_height = max(row_height, rect.height())
                used = sum(widths) + self._spacing * (len(visible) - 1)
                x = rect.x()
                if not any(self._stretch[i] for i in visible) and self._row_align & Qt.AlignmentFlag.AlignRight:
                    x = rect.right() + 1 - used
                for i, w, h in zip(visible, widths, heights):
                    align = self._alignment[i] or self._row_align
                    if _expands(self._items[i], Qt.Orientation.Vertical) and not self._alignment[i]:
                        h = row_height
                    h = min(h, row_height, self._items[i].maximumSize().height())
                    if align & Qt.AlignmentFlag.AlignBottom:
                        y = rect.y() + row_height - h
                    elif align & Qt.AlignmentFlag.AlignTop:
                        y = rect.y()
                    else:
                        y = rect.y() + (row_height - h) // 2
                    self._items[i].setGeometry(QRect(x, y, w, h))
                    x += w + self._spacing
            return max(heights)
        # Stacked.
        widths = []
        for i in visible:
            item = self._items[i]
            if self._stretch[i] or self._row_fixed[i] is not None or _expands(item, Qt.Orientation.Horizontal):
                w = rect.width()
            else:
                w = min(rect.width(), _natural_width(item))
            widths.append(min(w, item.maximumSize().width()))
        heights = [_height(self._items[i], w) for i, w in zip(visible, widths)]
        needed = sum(heights) + self._stack_spacing * (len(visible) - 1)
        if apply:
            spare = max(0, rect.height() - needed)
            growers = [n for n, i in enumerate(visible) if _expands(self._items[i], Qt.Orientation.Vertical)]
            for n in growers:
                heights[n] += spare // len(growers)
            y = rect.y()
            for i, w, h in zip(visible, widths, heights):
                x = rect.x()
                if self._stack_align & Qt.AlignmentFlag.AlignRight:
                    x = rect.right() + 1 - w
                self._items[i].setGeometry(QRect(x, y, w, h))
                y += h + self._stack_spacing
        return needed


class GridFlowLayout(_ItemsLayout):
    """Equal-width tiles in as many columns as fit, choosing from ``columns`` (largest first).

    ``min_tile`` is the narrowest a tile may be; with ``columns=None`` any count from ``max_columns`` down fits.
    Rows are as tall as their tallest tile."""

    def __init__(self, parent: QWidget | None = None, spacing: int = 16, *, min_tile: int = 200,
                 columns: tuple[int, ...] | None = (4, 2, 1), max_columns: int = 4):
        super().__init__(parent, spacing)
        self.min_tile = min_tile
        self._columns = columns
        self._max_columns = max_columns

    def columns_for(self, width: int) -> int:
        options = self._columns or tuple(range(self._max_columns, 0, -1))
        for columns in options:  # by width alone, so one card is as wide as one of many
            if columns * self._tile_min() + self._spacing * (columns - 1) <= width:
                return columns
        return 1

    def _tile_min(self) -> int:
        return max([self.min_tile] + [self._items[i].minimumSize().width() for i in self._visible()])

    def minimumSize(self) -> QSize:  # noqa: N802 (Qt name)
        height = max((self._items[i].minimumSize().height() for i in self._visible()), default=0)
        return self._margins(QSize(self._tile_min(), height))

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        visible = self._visible()
        columns = (self._columns or (self._max_columns,))[0]
        columns = min(columns, max(1, len(visible))) if self._columns is None else columns
        width = columns * max(self._tile_min(), max((_natural_width(self._items[i]) for i in visible), default=0))
        width += self._spacing * (columns - 1)
        return self._margins(QSize(width, self.heightForWidth(width)))

    def _arrange(self, rect: QRect, apply: bool) -> int:
        visible = self._visible()
        if not visible:
            return 0
        columns = self.columns_for(rect.width())
        tile = (rect.width() - self._spacing * (columns - 1)) // columns
        y = rect.y()
        for start in range(0, len(visible), columns):
            row = visible[start:start + columns]
            height = max(_height(self._items[i], tile) for i in row)
            if apply:
                for n, i in enumerate(row):
                    x = rect.x() + n * (tile + self._spacing)
                    self._items[i].setGeometry(QRect(x, y, tile, height))
            y += height + self._spacing
        return y - rect.y() - self._spacing


class ElidedLabel(QLabel):
    """One line that ends in "…" when it does not fit, with the full text as its tooltip (only while elided).

    Its minimum width is small, so a row can squeeze it; it never clips a word in half."""

    def __init__(self, text: str = "", parent: QWidget | None = None, *, min_chars: int = 6):
        super().__init__(parent)
        self._full = ""
        self._min_chars = min_chars
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setText(text)

    def full_text(self) -> str:
        return self._full

    def setText(self, text: str):  # noqa: N802 (Qt name)
        self._full = text or ""
        if not self.accessibleName():
            self.setAccessibleName(self._full)
        self._elide()
        self.updateGeometry()

    def text(self) -> str:  # noqa: D102 - the full text, as QLabel's callers expect
        return self._full

    def is_elided(self) -> bool:
        return super().text() != self._full

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        metrics = QFontMetrics(self.font())
        margins = self.contentsMargins()
        return QSize(metrics.horizontalAdvance(self._full) + 2 + margins.left() + margins.right(),
                     metrics.height() + margins.top() + margins.bottom())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        metrics = QFontMetrics(self.font())
        width = min(metrics.horizontalAdvance(self._full), metrics.horizontalAdvance("M" * self._min_chars)
                    + metrics.horizontalAdvance("…"))
        return QSize(width + 2, metrics.height())

    def resizeEvent(self, event):  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event):  # noqa: N802 (Qt name)
        super().changeEvent(event)
        self._elide()

    def _elide(self):
        width = self.contentsRect().width()
        shown = self._full
        if width > 0 and QFontMetrics(self.font()).horizontalAdvance(self._full) > width:
            shown = QFontMetrics(self.font()).elidedText(self._full, Qt.TextElideMode.ElideRight, width)
        if super().text() != shown:
            super().setText(shown)
        self.setToolTip(self._full if shown != self._full else "")


def holder(layout: QLayout, parent: QWidget | None = None) -> QWidget:
    """A transparent widget that owns ``layout`` (for adding a flow to a box layout as one item)."""
    widget = QWidget(parent)
    widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    layout.setContentsMargins(0, 0, 0, 0)
    widget.setLayout(layout)
    policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    policy.setHeightForWidth(True)
    widget.setSizePolicy(policy)
    return widget


def text_is_elided(widget: QWidget) -> bool:
    """Whether a button's or label's own text is cut short by its width (tests: nothing may truncate)."""
    text = widget.text() if hasattr(widget, "text") and callable(widget.text) else ""
    if not text or not widget.isVisible():
        return False
    if isinstance(widget, ElidedLabel):
        return False  # elides on purpose, with the full text in its tooltip
    needed = widget.sizeHint().width()
    return widget.width() + 1 < needed


__all__ = ["ElidedLabel", "FlowLayout", "GridFlowLayout", "ReflowLayout", "holder", "text_is_elided"]
