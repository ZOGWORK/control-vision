"""The Processing queue's table (docs/DESIGN.md "Set up and process → Processing queue").

Every match video in the open project, one row each: the match code and file, its length, what setup it still
needs, an inline progress bar, its status (icon and word) and how many events wait for review. Filter chips with
counts sit above it. Matches are processed one at a time on this computer; the row being processed shows its stage
and percentage live. The table is a model (``QueueModel``) drawn by ``VisionTableDelegate``.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSortFilterProxyModel, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QSizePolicy, QTableView, QVBoxLayout,
                               QWidget)

from control_vision.ui.responsive import FlowLayout, holder
from control_vision.ui.components import MISSING, FilterChip, VisionCard
from control_vision.ui.states import EmptyStateCard
from control_vision.ui.table import CODE_ROLE, DENOMINATOR_ROLE, KIND_ROLE, PROGRESS_ROLE, STATUS_ROLE, style_table

COLUMNS = ("Match", "Length", "Setup", "Progress", "Status", "To review")
VIDEO_ROLE = Qt.ItemDataRole.UserRole + 1
# Filter chips: (key, label, status for the chip's dot). "all" shows every row.
FILTERS = (("all", "All", None), ("running", "Processing", "running"), ("queued", "Not processed", "queued"),
           ("needs_review", "Needs review", "needs_review"), ("done", "Done", "done"), ("failed", "Failed", "failed"))


def _clock(seconds) -> str:
    if not seconds:
        return MISSING
    seconds = float(seconds)
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def queue_rows(db, project_id, *, active_video_id=None, processing: bool = False,
               progress: tuple[str, float] | None = None) -> list[dict]:
    """One dict per video in the project, oldest first: what the queue table shows. Nothing is invented: a value the
    project does not have is "—"."""
    if db is None or project_id is None:
        return []
    try:
        videos = db.connection.execute(
            "SELECT v.id, v.path, v.match_number, v.event_code, v.duration_s, v.analysis_status, "
            "(SELECT COUNT(*) FROM calibrations c WHERE c.video_id=v.id) AS calibrated, "
            "(SELECT COUNT(*) FROM robots r WHERE r.video_id=v.id) AS robots, "
            "(SELECT COUNT(*) FROM scoring_events e WHERE e.video_id=v.id AND e.status='flagged') AS flagged, "
            "(SELECT COUNT(*) FROM scoring_events e WHERE e.video_id=v.id) AS events "
            "FROM videos v WHERE v.project_id=? ORDER BY v.id", (project_id,)).fetchall()
    except (sqlite3.Error, AttributeError):
        return []
    rows = []
    for video in videos:
        video_id = int(video["id"])
        path = Path(video["path"])
        status = video["analysis_status"]
        active = processing and active_video_id is not None and int(active_video_id) == video_id
        flagged = int(video["flagged"] or 0)
        events = int(video["events"] or 0)
        if not video["calibrated"]:
            setup = "Needs calibration"
        elif not video["robots"]:
            setup = "Needs robots"
        else:
            setup = "Ready"
        if active:
            stage, percent = progress or ("Starting", 0.0)
            key, text = "running", "Processing"
            bar = {"value": percent, "state": "running", "eta": stage}
        elif not path.is_file():
            key, text, bar = "failed", "File missing", {"value": None, "state": "failed"}
        elif status == "ready" and flagged:
            key, text, bar = "needs_review", f"Needs review · {flagged}", {"value": 100, "state": "needs_review"}
        elif status == "ready":
            key, text, bar = "done", "Done", {"value": 100, "state": "done"}
        elif status in ("failed", "running"):
            key, text, bar = "failed", "Did not finish", {"value": None, "state": "failed"}
        else:
            key, text, bar = "queued", "Not processed", {"value": None, "state": "queued"}
        rows.append({"id": video_id, "code": video["match_number"] or MISSING, "file": path.name,
                     "length": _clock(video["duration_s"]), "setup": setup, "progress": bar, "status": key,
                     "status_text": text, "flagged": flagged if status == "ready" else None,
                     "events": events if status == "ready" else None})
    return rows


def filter_counts(rows: list[dict]) -> dict[str, int]:
    counts = {key: 0 for key, _, _ in FILTERS}
    counts["all"] = len(rows)
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return counts


class QueueModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[dict] = []

    def set_rows(self, rows: list[dict]) -> None:
        if [row["id"] for row in rows] == [row["id"] for row in self.rows]:
            self.rows = rows
            if rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(COLUMNS) - 1))
            return
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: N802 (Qt name)
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):  # noqa: N802 (Qt name)
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802 (Qt name)
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, column = self.rows[index.row()], index.column()
        if role == VIDEO_ROLE:
            return row["id"]
        if role == Qt.ItemDataRole.ToolTipRole and column == 0:
            return row["file"]
        if column == 0:
            return {Qt.ItemDataRole.DisplayRole: row["file"], CODE_ROLE: row["code"], KIND_ROLE: "name"}.get(role)
        if column == 1:
            return {Qt.ItemDataRole.DisplayRole: row["length"], KIND_ROLE: "number"}.get(role)
        if column == 2:
            return {Qt.ItemDataRole.DisplayRole: row["setup"], KIND_ROLE: "text"}.get(role)
        if column == 3:
            return {PROGRESS_ROLE: row["progress"], KIND_ROLE: "progress"}.get(role)
        if column == 4:
            return {Qt.ItemDataRole.DisplayRole: row["status_text"], STATUS_ROLE: row["status"],
                    KIND_ROLE: "status"}.get(role)
        if column == 5:
            if role == Qt.ItemDataRole.DisplayRole:
                return row["flagged"] if row["flagged"] is not None else MISSING
            if role == DENOMINATOR_ROLE:
                return row["events"]
            if role == KIND_ROLE:
                return "number"
        return None


class _StatusFilter(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.status = "all"

    def set_status(self, status: str) -> None:
        self.status = status
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row, source_parent):  # noqa: N802 (Qt name)
        if self.status == "all":
            return True
        return self.sourceModel().rows[source_row]["status"] == self.status


class ProcessingQueue(QWidget):
    """Filter chips, then the queue card (the table, or the empty-state card in its place)."""

    match_chosen = Signal(int)
    add_videos = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        chips = FlowLayout(spacing=8)  # the chips wrap on a narrow window
        self.chips: dict[str, FilterChip] = {}
        for key, label, status in FILTERS:
            chip = FilterChip(label, 0, status)
            chip.setCheckable(True)
            chip.setChecked(key == "all")
            chip.clicked.connect(lambda *_, k=key: self.set_filter(k))
            chips.addWidget(chip)
            self.chips[key] = chip
        layout.addWidget(holder(chips))
        self.empty = EmptyStateCard("The queue is empty", "Add match videos to process them one after another.",
                                    "Add videos", self.add_videos.emit)
        self.empty.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        layout.addWidget(self.empty)
        self.card = VisionCard()
        self.card.body.setContentsMargins(0, 0, 0, 0)
        self.model = QueueModel(self)
        self.proxy = _StatusFilter(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setAccessibleName("Processing queue")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        style_table(self.table, numeric_columns=(1, 5))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 72), (2, 136), (3, 196), (4, 168), (5, 92)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            header.resizeSection(column, width)
        header.setMinimumSectionSize(64)
        self.table.clicked.connect(self._chosen)
        self.table.activated.connect(self._chosen)
        self.card.body.addWidget(self.table)
        layout.addWidget(self.card, 1)
        self._current: int | None = None
        self.set_rows([], has_project=False)

    def set_filter(self, key: str) -> None:
        for name, chip in self.chips.items():
            chip.setChecked(name == key)
        self.proxy.set_status(key)
        self._select_current()

    def filter(self) -> str:
        return self.proxy.status

    def rows(self) -> list[dict]:
        return list(self.model.rows)

    def set_rows(self, rows: list[dict], *, has_project: bool, current: int | None = None) -> None:
        self._current = current
        self.model.set_rows(rows)
        counts = filter_counts(rows)
        for key, chip in self.chips.items():
            chip.set_count(counts.get(key, 0))
        if not has_project:
            self.empty.set_text("No project open", "Open or create a project, then add its match videos here.")
        else:
            self.empty.set_text("The queue is empty", "Add match videos to process them one after another.")
        self.empty.setVisible(not rows)
        self.card.setVisible(bool(rows))
        for chip in self.chips.values():
            chip.setEnabled(bool(rows))
        self._select_current()

    def _select_current(self):
        selection = self.table.selectionModel()
        selection.clearSelection()
        if self._current is None:
            return
        for row in range(self.proxy.rowCount()):
            index = self.proxy.index(row, 0)
            if index.data(VIDEO_ROLE) == self._current:
                self.table.selectRow(row)
                return

    def _chosen(self, index):
        video_id = index.data(VIDEO_ROLE)
        if video_id is not None and video_id != self._current:
            self.match_chosen.emit(int(video_id))
