"""The component gallery: every component in every state, in Dark, Dim and Light (docs/DESIGN.md, phase 3).

Run it with ``python -m control_vision --gallery``. It is a development view, like a Storybook page: nothing in it
touches a project. Hover and pressed states are shown with a ``demo`` property that the components' style sheets and
painters treat exactly like the real pointer state, so all states sit side by side in one screenshot.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QApplication, QGridLayout, QHBoxLayout, QScrollArea, QSpinBox, QVBoxLayout, QWidget
from qfluentwidgets import ComboBox, LineEdit, SearchLineEdit, SegmentedWidget, TableView

from control_vision.ui import brand, states, table, theme, tokens
from control_vision.ui import components as c
from control_vision.ui.icons import VisionIcon

THEME_LABELS = (("dark", "Dark"), ("dim", "Dim"), ("light", "Light"))
STATES = ("Rest", "Hover", "Pressed", "Focus", "Disabled")


def _demo(widget, state: str):
    """Put ``widget`` in a gallery state: hover / pressed via the ``demo`` property, focus via ``focusVisible``."""
    if state == "Hover":
        widget.setProperty("demo", "hover")
    elif state == "Pressed":
        widget.setProperty("demo", "pressed")
    elif state == "Focus":
        widget.setProperty("focusVisible", True)
    elif state == "Disabled":
        widget.setEnabled(False)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    return widget


class MarkSample(QWidget):
    """The mark at one size, in the active theme's ink (white on Dark and Dim, near-black on Light)."""

    def __init__(self, size: int):
        super().__init__()
        self._size = size
        self.setFixedSize(size, size)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        brand.paint_mark(painter, QRectF(0, 0, self._size, self._size), brand.mark_colour(theme.TOKENS.name))
        painter.end()


class Gallery(QWidget):
    """The gallery page: a theme switch, then one card per component family."""

    def __init__(self, apply_mode=None):
        super().__init__()
        self.setObjectName("Page")
        self._apply_mode = apply_mode
        outer = QVBoxLayout(self)
        outer.setContentsMargins(tokens.SIZE["page_pad_x"], tokens.SIZE["page_pad_top"], tokens.SIZE["page_pad_x"], 0)
        outer.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(c.page_header("Components", "Every component in every state. Switch the theme to check all three."), 1)
        self.theme_switch = SegmentedWidget()
        for key, label in THEME_LABELS:
            self.theme_switch.addItem(key, label, onClick=lambda *_, mode=key: self.set_mode(mode))
        self.theme_switch.setCurrentItem("dark")
        top.addWidget(self.theme_switch, 0, Qt.AlignmentFlag.AlignBottom)
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setObjectName("PageScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        content.setObjectName("Page")
        self.body = QGridLayout(content)
        self.body.setContentsMargins(0, 0, 0, 32)
        self.body.setHorizontalSpacing(12)
        self.body.setVerticalSpacing(12)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        self.body.addWidget(self._buttons(), 0, 0, 1, 2)
        self.body.addWidget(self._chips_and_pills(), 1, 0)
        self.body.addWidget(self._inputs(), 1, 1)
        self.body.addWidget(self._cards_and_kpis(), 2, 0, 1, 2)
        self.body.addWidget(self._table(), 3, 0, 1, 2)
        self.body.addWidget(self._callouts(), 4, 0)
        self.body.addWidget(self._states(), 4, 1)
        self.body.addWidget(self._mark(), 5, 0, 1, 2)
        self.body.setColumnStretch(0, 1)
        self.body.setColumnStretch(1, 1)

    def set_mode(self, mode: str):
        self.theme_switch.setCurrentItem(mode)
        if self._apply_mode is not None:
            self._apply_mode(mode)

    # ---- sections
    def _buttons(self) -> QWidget:
        card = c.VisionCard(title="Buttons", count=len(c.BUTTON_VARIANTS) + 1)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        for column, state in enumerate(STATES, start=1):
            grid.addWidget(c.TokenLabel(state, "label", "text_faint"), 0, column)
        rows = (("Primary", "primary", "Process 3 queued"), ("Outline", "outline", "Add videos"),
                ("Plain", "plain", "Shortcuts"), ("Danger", "danger", "Delete 3 clips"), ("Link", "link", "Open log"))
        for row, (name, variant, text) in enumerate(rows, start=1):
            grid.addWidget(c.TokenLabel(name, "label", "text_muted"), row, 0)
            for column, state in enumerate(STATES, start=1):
                grid.addWidget(_demo(c.make_button(text, variant), state), row, column, Qt.AlignmentFlag.AlignLeft)
        row = len(rows) + 1
        grid.addWidget(c.TokenLabel("Danger, in a dialog", "label", "text_muted"), row, 0)
        for column, state in enumerate(STATES, start=1):
            grid.addWidget(_demo(c.VisionDestructiveButton("Delete 3 clips", filled=True), state), row, column,
                           Qt.AlignmentFlag.AlignLeft)
        row += 1
        grid.addWidget(c.TokenLabel("Icon", "label", "text_muted"), row, 0)
        for column, state in enumerate(STATES, start=1):
            grid.addWidget(_demo(c.VisionIconButton(VisionIcon.SETTINGS, "Settings"), state), row, column,
                           Qt.AlignmentFlag.AlignLeft)
        row += 1
        grid.addWidget(c.TokenLabel("Sizes and icons", "label", "text_muted"), row, 0)
        sizes = QHBoxLayout()
        sizes.setSpacing(8)
        sizes.addWidget(c.make_button("Small", "outline", size="sm"))
        sizes.addWidget(c.make_button("Default", "outline"))
        sizes.addWidget(c.make_button("Large", "primary", size="lg"))
        sizes.addWidget(c.make_button("Add videos", "outline", icon=VisionIcon.PLUS))
        sizes.addWidget(c.make_button("Process match", "primary", icon=VisionIcon.LIST_VIDEO))
        sizes.addWidget(c.VisionIconButton(VisionIcon.PAUSE, "Pause", size="sm"))
        sizes.addStretch(1)
        grid.addLayout(sizes, row, 1, 1, len(STATES))
        grid.setColumnStretch(len(STATES) + 1, 1)
        card.body.addLayout(grid)
        return card

    def _chips_and_pills(self) -> QWidget:
        card = c.VisionCard(title="Chips, status pills, kbd")
        chips = QHBoxLayout()
        chips.setSpacing(8)
        chips.addWidget(c.FilterChip("All", 15))
        selected = c.FilterChip("Needs review", 11, "needs_review")
        selected.setChecked(True)
        chips.addWidget(selected)
        chips.addWidget(_demo(c.FilterChip("Confirmed", 4, "confirmed"), "Hover"))
        chips.addWidget(_demo(c.FilterChip("Rejected", 0, "rejected"), "Focus"))
        chips.addWidget(_demo(c.FilterChip("Failed", 0, "failed"), "Disabled"))
        chips.addStretch(1)
        card.body.addWidget(c.TokenLabel("Filter chips: rest, selected, hover, focus, disabled", "label", "text_faint"))
        card.body.addLayout(chips)
        card.body.addWidget(c.TokenLabel("Status pills", "label", "text_faint"))
        for bare in (False, True):
            row = QHBoxLayout()
            row.setSpacing(8)
            for status in ("queued", "running", "paused", "needs_review", "done", "rejected", "failed", "cancelled", "live",
                           "made", "missed"):
                row.addWidget(c.StatusPill(status, bare=bare))
            row.addStretch(1)
            card.body.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(c.StatusPill("needs_review", "Needs review · 11"))
        row.addWidget(c.TokenLabel("Keyboard hints", "label", "text_faint"))
        for keys in ("Ctrl K", "J", "K", "L", "Ctrl 8"):
            row.addWidget(c.Kbd(keys))
        row.addStretch(1)
        card.body.addLayout(row)
        card.body.addStretch(1)
        return card

    def _inputs(self) -> QWidget:
        card = c.VisionCard(title="Inputs")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        line = c.style_input(LineEdit())
        line.setPlaceholderText("Event name")
        focus = c.style_input(LineEdit())
        focus.setText("Worlds practice")
        _demo(focus, "Focus")
        disabled = c.style_input(LineEdit())
        disabled.setText("Locked while processing")
        disabled.setEnabled(False)
        search = c.style_input(SearchLineEdit())
        search.setPlaceholderText("Search projects")
        combo = c.style_input(ComboBox())
        combo.addItems(["Qualification", "Playoff"])
        # The pages use Qt's QSpinBox under the app style sheet (Fluent's SpinBox lays its text field out 1px wide
        # offscreen, so the gallery shows the one the app uses).
        spin = QSpinBox()
        spin.setFixedHeight(tokens.SIZE["control"])
        spin.setValue(12)
        fields = (("Rest", line), ("Keyboard focus", focus), ("Disabled", disabled), ("Search", search),
                  ("Combo box", combo), ("Spin box", spin))
        for index, (label, widget) in enumerate(fields):
            r, col = divmod(index, 2)
            grid.addWidget(c.TokenLabel(label, "label", "text_muted"), r * 2, col)
            grid.addWidget(widget, r * 2 + 1, col)
        card.body.addLayout(grid)
        card.body.addWidget(c.TokenLabel("An error replaces the help text and says how to fix it.", "small",
                                         "danger_text"))
        card.body.addStretch(1)
        return card

    def _cards_and_kpis(self) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        header = c.VisionCard(title="Card with a header", count=3)
        header.add_action(c.VisionPlainButton("Show all", size="sm"))
        header.body.addWidget(c.TokenLabel("Body text sits 16px in. Cards never nest; inside a card, group with "
                                           "hairlines and spacing.", "body", "text_muted", wrap=True))
        header.body.addStretch(1)
        row.addWidget(header, 2)
        tile = c.VisionCard(interactive=True)
        tile.body.addWidget(c.TokenLabel("Interactive card", "body_strong", "text"))
        tile.body.addWidget(c.TokenLabel("Hover: ink 3%", "small", "text_faint"))
        tile.body.addStretch(1)
        _demo(tile, "Hover")
        row.addWidget(tile, 1)
        row.addWidget(c.KpiTile("Matches", "12", "3 need review", icon=VisionIcon.LIST_VIDEO), 1)
        row.addWidget(c.KpiTile("Auto", "38", "average points", phase="auto"), 1)
        row.addWidget(c.KpiTile("Score", "142", "the number this page is about", icon=VisionIcon.TROPHY, accent=True), 1)
        return holder

    def _table(self) -> QWidget:
        card = c.VisionCard(title="Table", count=5)
        view = TableView()
        model = QStandardItemModel(0, 5, view)
        model.setHorizontalHeaderLabels(["Match", "Status", "Progress", "Frames", "Events"])
        rows = (
            ("Q-12", "qual-12.mp4", "running", {"value": 42, "state": "running", "eta": "about 2 min left"}, 6065, 9480, 31),
            ("Q-13", "qual-13.mp4", "needs_review", {"value": 100, "state": "needs_review"}, 9480, 9480, 15),
            ("Q-14", "qual-14.mp4", "done", {"value": 100, "state": "done"}, 9480, 9480, 22),
            ("Q-15", "Frames stop at 0:05. The file may be cut short.", "failed", {"value": 18, "state": "failed"}, 1706, 9480, None),
            ("Q-16", "qual-16.mp4", "paused", {"value": 63, "state": "paused"}, 5972, 9480, 9),
            ("Q-17", "qual-17.mp4", "queued", None, None, None, None),
        )
        for code, name, status, progress, frames, total, events in rows:
            first = QStandardItem(name)
            first.setData(code, table.CODE_ROLE)
            if status == "failed":
                first.setData(name, table.SECONDARY_ROLE)
                first.setText("qual-15.mp4")
            status_item = QStandardItem(tokens.STATUS[status].label)
            status_item.setData(status, table.STATUS_ROLE)
            progress_item = QStandardItem()
            progress_item.setData(progress or {"value": None}, table.PROGRESS_ROLE)
            frames_item = QStandardItem("" if frames is None else f"{frames:,}")
            frames_item.setData("number", table.KIND_ROLE)
            if total is not None:
                frames_item.setData(total, table.DENOMINATOR_ROLE)
            events_item = QStandardItem("" if events is None else str(events))
            events_item.setData("number", table.KIND_ROLE)
            model.appendRow([first, status_item, progress_item, frames_item, events_item])
        view.setModel(model)
        delegate = table.style_table(view, numeric_columns=(3, 4))
        header = view.horizontalHeader()
        header.setStretchLastSection(True)
        header.resizeSection(0, 280)
        header.resizeSection(1, 150)
        header.resizeSection(2, 360)
        header.resizeSection(3, 160)
        header.setSortIndicatorShown(True)
        header.setSortIndicator(4, Qt.SortOrder.DescendingOrder)
        view.verticalHeader().resizeSection(3, table.ROW_TWO_LINES)
        view.selectRow(2)
        delegate.setHoverRow(1)
        view.setFixedHeight(table.HEADER + 5 * table.ROW + table.ROW_TWO_LINES + 4)
        card.body.setContentsMargins(0, 0, 0, 0)
        card.body.addWidget(view)
        self.table_view = view
        # The stage list (docs/DESIGN.md "Progress", Stages): one of each state.
        stages = c.StageList()
        stages.set_stages([("Read video and settings", "done", "0:04"), ("Detect and track", "current", "64%"),
                           ("Count cycles and propose events", "pending", None),
                           ("Read the final scoreboard", "failed", "0:12")])
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(16, 8, 16, 12)
        holder_layout.addWidget(stages)
        card.body.addWidget(holder)
        self.stage_list = stages
        return card

    def _callouts(self) -> QWidget:
        card = c.VisionCard(title="Callouts and toasts")
        card.body.addWidget(c.Callout("Video totals include confirmed events only.", "info"))
        gate = c.Callout("Score and export opens when the queue is empty. 11 events left in Q-13.", "pending",
                         icon=VisionIcon.LOCK)
        gate.set_action("Next event 3", lambda: None)
        card.body.addWidget(gate)
        card.body.addWidget(c.Callout("Calibration saved for qual-12.mp4.", "success"))
        card.body.addWidget(states.error_callout("Frames stop at 0:05. The file may be cut short.", "Retry", lambda: None))
        card.body.addWidget(c.Callout("A plain status line has no fill and no icon.", None))
        toast_row = QHBoxLayout()
        toast_row.addWidget(c.make_button("Show a toast", "outline", size="sm"))
        toast_row.itemAt(0).widget().clicked.connect(lambda: c.toast(self.window(), "Exported Q-13 for Scout.", "success"))
        toast_row.addWidget(c.make_button("Show an error toast", "outline", size="sm"))
        toast_row.itemAt(1).widget().clicked.connect(
            lambda: c.toast(self.window(), "Could not open qual-15.mp4. Open log to see why.", "danger"))
        toast_row.addStretch(1)
        card.body.addLayout(toast_row)
        return card

    def _mark(self) -> QWidget:
        card = c.VisionCard(title="Mark")
        row = QHBoxLayout()
        row.setSpacing(24)
        for size in (16, 22, 32, 48, 96):
            cell = QVBoxLayout()
            cell.setSpacing(6)
            cell.addStretch(1)
            cell.addWidget(MarkSample(size), 0, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)
            cell.addWidget(c.TokenLabel(f"{size} px", "label", "text_faint"), 0, Qt.AlignmentFlag.AlignHCenter)
            row.addLayout(cell)
        row.addStretch(1)
        card.body.addLayout(row)
        card.body.addStretch(1)
        return card

    def _states(self) -> QWidget:
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(12)
        column.addWidget(states.EmptyStateCard("The queue is empty.", "Add match videos to process them one after another.",
                                               "Add videos", lambda: None))
        loading = c.VisionCard(title="Loading")
        skeleton = states.LoadingState(3)
        skeleton.start(0)
        loading.body.addWidget(skeleton)
        column.addWidget(loading)
        column.addStretch(1)
        return holder


class GalleryWindow(QWidget):
    """A plain window around the gallery page, styled like the app."""

    def __init__(self, app: QApplication, mode: str = "dark"):
        super().__init__()
        from control_vision.app import theme as app_theme
        self._app, self._app_theme = app, app_theme
        # Style the app before any Fluent button exists: a Fluent button keeps a pointer to the style it was
        # built under, and the first apply_theme replaces the application style.
        app_theme.apply_theme(app, mode)
        self.setWindowTitle("Control Vision — Components")
        self.resize(1440, 900)
        self.setObjectName("Page")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.gallery = Gallery(self.apply_mode)
        layout.addWidget(self.gallery)
        self.apply_mode(mode)

    def apply_mode(self, mode: str):
        self._app_theme.apply_theme(self._app, mode)
        self.gallery.theme_switch.setCurrentItem(mode)
        self.update()


def run(argv: list[str] | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    mode = "dark"
    for key, _label in THEME_LABELS:
        if f"--{key}" in (argv or []):
            mode = key
    window = GalleryWindow(app, mode)
    window.show()
    return app.exec()


