"""Match results (docs/DESIGN.md "Match results"): one match's score from video, the official score beside it (never
merged), points by phase, cycles per robot and the field map.

Everything shown is counted from the project database: confirmed events only, "—" where a value is missing, and the
KPI row only once there is something to count (never a row of zeros). While events still wait for review, the gate
callout says so and Score and export stays locked (UI skill rule 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QScrollArea, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from control_vision.app.fieldmap import FieldMap
from control_vision.app.pages.analysis import AnalysisResultsView
from control_vision.game.scoreboard import classify_match_time
from control_vision.ui import theme
from control_vision.ui.components import MISSING, Callout, Dot, KpiTile, TokenLabel, VisionCard, make_button, qcolor
from control_vision.ui.responsive import GridFlowLayout, ReflowLayout, holder
from control_vision.ui.icons import VisionIcon
from control_vision.ui.states import EmptyStateCard
from control_vision.ui.table import style_table

PHASE_COLUMNS = ("auto", "teleop", "fouls", "other")
PHASE_HEADERS = ("Alliance", "Auto", "TeleOp", "Fouls", "Other", "Total")
FOUL_TYPES = {"minor_foul", "major_foul"}
OTHER_TYPES = {"manual_adjustment"}


def _field(row, name: str):
    try:
        return row[name]
    except (KeyError, IndexError):
        return None


def event_alliance(event, robots_by_id: dict) -> str | None:
    """Who an event's points go to, as the scoreboard decides it: the recipient set in review, else the robot's."""
    alliance = _field(event, "scoring_alliance") or _field(event, "event_alliance")
    if alliance in ("red", "blue"):
        return alliance
    robot = robots_by_id.get(_field(event, "robot_id"))
    return robot["alliance"] if robot else None


def points_by_phase(events, robots, periods: dict) -> dict[str, dict[str, int]]:
    """Confirmed points per alliance, split by when they happened (Auto, TeleOp) and by kind (fouls, manual
    adjustments). Rejected and flagged events count nowhere."""
    robots_by_id = {int(robot["id"]): robot for robot in robots}
    split = {alliance: dict.fromkeys(PHASE_COLUMNS, 0) for alliance in ("red", "blue")}
    for event in events:
        if event["status"] != "confirmed":
            continue
        alliance = event_alliance(event, robots_by_id)
        if alliance not in split:
            continue
        kind = _field(event, "event_type") or "unclassified"
        if kind in FOUL_TYPES:
            column = "fouls"
        elif kind in OTHER_TYPES:
            column = "other"
        else:
            phase, _ = classify_match_time(float(event["t_s"]), periods)
            column = "auto" if phase in ("AUTO", "TRANSITION") else "teleop"
        split[alliance][column] += int(event["points"])
    return split


def difference_text(ours: int | None, official: int | None) -> str:
    """How the official score compares with ours, in words."""
    if official is None or ours is None:
        return "no official score entered"
    difference = official - ours
    if difference == 0:
        return "matches"
    return f"{abs(difference)} {'more' if difference > 0 else 'fewer'} than ours"


@dataclass
class AllianceResult:
    score: int | None = None
    official: int | None = None
    teams: list[str] = field(default_factory=list)
    disqualified: bool = False


@dataclass
class MatchResults:
    """What the page shows for one match. ``state``: "no_project", "no_match", "not_processed", "processing",
    "failed" or "ready"."""

    state: str
    match: str | None = None
    red: AllianceResult = field(default_factory=AllianceResult)
    blue: AllianceResult = field(default_factory=AllianceResult)
    phases: dict[str, dict[str, int]] | None = None
    confirmed: int = 0
    rejected: int = 0
    flagged: int = 0
    hive_tips: dict[str, int] = field(default_factory=dict)
    cycles: list[tuple[str, str, int]] = field(default_factory=list)   # (label, alliance, count) per robot
    tracks: dict = field(default_factory=dict)
    track_alliances: dict = field(default_factory=dict)
    track_labels: dict = field(default_factory=dict)
    zones: dict = field(default_factory=dict)
    preview_only: bool = False

    @property
    def has_data(self) -> bool:
        return bool(self.confirmed or self.rejected or self.flagged or any(count for _, _, count in self.cycles))


class RobotBars(QWidget):
    """Cycles per robot as zero-based horizontal bars in the robot's alliance colour (12px thick, 4px rounded data
    end), each labelled with its team and its value: direct labels, one shared zero."""

    BAR = 12
    ROW = 28

    def __init__(self):
        super().__init__()
        self.rows: list[tuple[str, str, int]] = []
        self.setMinimumHeight(self.ROW)

    def set_rows(self, rows: list[tuple[str, str, int]]) -> None:
        self.rows = rows
        self.setMinimumHeight(max(1, len(rows)) * self.ROW)
        self.setAccessibleName("Cycles by robot: " + "; ".join(f"{label} {value}" for label, _, value in rows))
        self.update()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(theme.label())
        metrics = painter.fontMetrics()
        label_width = max([metrics.horizontalAdvance(label) for label, _, _ in self.rows] + [40]) + 20
        value_width = 36
        top = max([value for _, _, value in self.rows] + [1])
        track = max(1.0, self.width() - label_width - value_width - 8)
        for row, (label, alliance, value) in enumerate(self.rows):
            y = row * self.ROW
            colour = {"red": t.red, "blue": t.blue}.get(alliance, t.text_muted)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(colour))
            painter.drawEllipse(QRectF(0, y + self.ROW / 2 - 3, 6, 6))
            painter.setPen(qcolor(t.text))
            painter.setFont(theme.label())
            painter.drawText(QRectF(12, y, label_width - 12, self.ROW), Qt.AlignmentFlag.AlignVCenter, label)
            width = track * value / top
            if width > 0:
                rect = QRectF(label_width, y + (self.ROW - self.BAR) / 2, width, self.BAR)
                radius = min(4.0, width / 2)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(colour))
                painter.drawRoundedRect(rect, radius, radius)
                # Only the data end is rounded: square the start (the zero line) back off.
                painter.drawRect(QRectF(rect.left(), rect.top(), radius, rect.height()))
            painter.setPen(qcolor(t.text))
            painter.setFont(theme.number())
            painter.drawText(QRectF(self.width() - value_width, y, value_width, self.ROW),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(value))
        painter.setPen(qcolor(t.line))
        painter.drawLine(QPointF(label_width, 0), QPointF(label_width, len(self.rows) * self.ROW))


class AllianceScore(QWidget):
    """One alliance: dot, name and teams, our score in its colour, the official score and how they compare."""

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
        self.teams = TokenLabel("", "label", "text_muted")
        head.addWidget(self.teams)
        head.addStretch(1)
        layout.addLayout(head)
        line = QHBoxLayout()
        line.setSpacing(12)
        self.score = TokenLabel(MISSING, "score", f"{alliance}_text")
        line.addWidget(self.score, 0, Qt.AlignmentFlag.AlignBaseline)
        self.official = TokenLabel("", "body", "text_muted", wrap=True)
        line.addWidget(self.official, 1, Qt.AlignmentFlag.AlignBaseline)
        layout.addLayout(line)

    def set(self, result: AllianceResult) -> None:
        self.teams.setText(" · ".join(result.teams) if result.teams else "no robots set")
        self.score.setText(MISSING if result.score is None else str(result.score))
        official = MISSING if result.official is None else str(result.official)
        note = difference_text(result.score, result.official)
        dq = " · DQ" if result.disqualified else ""
        self.official.setText(f"Official {official} · {note}{dq}")
        self.setAccessibleName(f"{self.alliance} score {self.score.text()}, official {official}, {note}{dq}")


class MatchResultsPage(QWidget):
    open_queue = Signal()
    open_review = Signal()
    open_timeline = Signal()
    export_scout = Signal()
    open_projects = Signal()
    open_analyse = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("Page")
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

        # Header actions (the window puts them in the page header): plain-then-outline-then-primary order.
        self.actions = QWidget()
        actions = QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        self.timeline_btn = make_button("Open timeline", "outline", icon=VisionIcon.CHART_GANTT)
        self.timeline_btn.clicked.connect(lambda *_: self.open_timeline.emit())
        self.export_btn = make_button("Export for Scout", "primary", icon=VisionIcon.FILE_OUTPUT)
        self.export_btn.clicked.connect(lambda *_: self.export_scout.emit())
        actions.addWidget(self.timeline_btn)
        actions.addWidget(self.export_btn)

        self.empty = EmptyStateCard("No results yet", "", "Analyse a video", self._empty_action)
        layout.addWidget(self.empty)
        self.gate = Callout("", "pending", icon=VisionIcon.LOCK)
        self.gate.setAccessibleName("Score and export gate")
        self.gate.set_action("Open review queue", self.open_review.emit)
        layout.addWidget(self.gate)

        # An analysed video (Analyse video / Record) shows its own results in place of the review-based ones.
        self.analysis = AnalysisResultsView()
        self.analysis.hide()
        layout.addWidget(self.analysis)

        self.score_card = VisionCard()
        scores = QHBoxLayout()
        scores.setSpacing(24)
        self.red = AllianceScore("red")
        self.blue = AllianceScore("blue")
        scores.addWidget(self.red, 1)
        scores.addWidget(self.blue, 1)
        self.score_card.body.addLayout(scores)
        self.score_note = TokenLabel("Ours counts confirmed events only. The official score is entered in Score and "
                                     "export, or read from the final scoreboard.", "caption", "text_faint", wrap=True)
        self.score_card.body.addWidget(self.score_note)
        layout.addWidget(self.score_card)

        # Four across, two by two, or one column, as the width allows (docs/DESIGN.md "Responsive").
        kpi_row = GridFlowLayout(spacing=12, min_tile=180, columns=(4, 2, 1))
        self.kpis = holder(kpi_row)
        self.kpi_confirmed = KpiTile("Confirmed events", icon=VisionIcon.CHECK)
        self.kpi_review = KpiTile("Needs review", icon=VisionIcon.FLAG)
        self.kpi_tips = KpiTile("Hive tips", icon=VisionIcon.TROPHY)
        self.kpi_cycles = KpiTile("Cycles", icon=VisionIcon.REPEAT)
        for tile in (self.kpi_confirmed, self.kpi_review, self.kpi_tips, self.kpi_cycles):
            kpi_row.addWidget(tile)
        layout.addWidget(self.kpis)

        # The tables beside the map while both fit at a readable width; the map moves under them on a narrow window.
        lower = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignTop)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.phase_card = VisionCard(title="Points by phase")
        self.phase_card.count_label.setText("Confirmed events")
        self.phase_table = QTableWidget(2, len(PHASE_HEADERS))
        self.phase_table.setHorizontalHeaderLabels(PHASE_HEADERS)
        self.phase_table.setAccessibleName("Points by phase")
        self.phase_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.phase_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.phase_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.phase_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.phase_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        style_table(self.phase_table, numeric_columns=range(1, len(PHASE_HEADERS)))
        self.phase_table.setFixedHeight(30 + 2 * 32 + 2)
        self.phase_card.body.setContentsMargins(0, 0, 0, 0)
        self.phase_card.body.addWidget(self.phase_table)
        left.addWidget(self.phase_card)
        self.cycles_card = VisionCard(title="Cycles by robot")
        self.cycles_card.count_label.setText("Zone trips")
        self.bars = RobotBars()
        self.cycles_card.body.addWidget(self.bars)
        self.cycles_note = TokenLabel("", "caption", "text_faint", wrap=True)
        self.cycles_card.body.addWidget(self.cycles_note)
        self.cycles_card.body.addStretch(1)
        left.addWidget(self.cycles_card, 1)
        left_column = holder(left)
        left_column.setMinimumWidth(420)
        lower.add(left_column, 3)
        self.map_card = VisionCard(title="Field map")
        self.map_card.count_label.setText("Whole match")
        self.map = FieldMap(legend=True, minimum=240)
        self.map.trail_s = None
        self.map_card.body.addWidget(self.map, 1)
        self.map_card.setMinimumWidth(288)
        lower.add(self.map_card, 2)
        self.lower = holder(lower)
        layout.addWidget(self.lower, 1)
        layout.addStretch(0)
        self._results = MatchResults("no_project")
        self.show_results(self._results)

    def _empty_action(self):
        """Every empty state leads to Analyse video, except a match still processing (its queue)."""
        if self._results.state == "processing":
            self.open_queue.emit()
        else:
            self.open_analyse.emit()

    def results(self) -> MatchResults:
        return self._results

    def showing_analysis(self) -> bool:
        return not self.analysis.isHidden()

    def show_analysis(self, result: dict) -> None:
        """Show an analysed video's results (shots, score, tips) instead of the review-based results."""
        for widget in (self.empty, self.gate, self.score_card, self.kpis, self.lower):
            widget.hide()
        self.analysis.show()
        self.analysis.show_result(result)

    def show_results(self, results: MatchResults) -> None:
        self._results = results
        self.analysis.hide()
        match = results.match or MISSING
        empty = {
            "no_project": ("No project open", "Analyse a video to see its score here, or open a project.",
                           "Analyse a video"),
            "no_match": ("No match loaded", "Analyse a video to see its score here.", "Analyse a video"),
            "not_processed": (f"No results yet for {match}", "Analyse this match to see its score.",
                              "Analyse a video"),
            "processing": (f"{match} is processing", "Results appear here when processing finishes.",
                           "Processing queue"),
            "failed": (f"No results for {match}", "The last run did not finish. Analyse this match again.",
                       "Analyse a video"),
        }.get(results.state)
        ready = results.state == "ready"
        self.empty.setVisible(not ready)
        if empty is not None:
            self.empty.set_text(empty[0], empty[1])
            self.empty.action.setText(empty[2])
            self.empty.setAccessibleName(empty[0])
        for widget in (self.score_card, self.lower):
            widget.setVisible(ready)
        self.kpis.setVisible(ready and results.has_data)
        gated = ready and results.flagged > 0
        self.gate.setVisible(gated)
        if gated:
            events = f"{results.flagged} event" + ("" if results.flagged == 1 else "s")
            self.gate.setText(f"Score and export opens when the queue is empty. {events} left in {match}.")
        self.export_btn.setEnabled(ready and not gated)
        self.export_btn.setToolTip("Score and export opens when the queue is empty" if gated else
                                   ("Save this match as Scout JSON" if ready else "Process this match first"))
        self.timeline_btn.setEnabled(ready)
        if not ready:
            return
        self.red.set(results.red)
        self.blue.set(results.blue)
        self._show_kpis(results)
        self._show_phases(results)
        self._show_cycles(results)
        self.map.tracks, self.map.alliances, self.map.labels = (results.tracks, results.track_alliances,
                                                                results.track_labels)
        self.map.zones = results.zones
        self.map.update()

    def _show_kpis(self, r: MatchResults) -> None:
        self.kpi_confirmed.set(str(r.confirmed), f"{r.rejected} rejected")
        self.kpi_review.set(str(r.flagged), "Waiting in the review queue" if r.flagged else "Queue is empty")
        red, blue = r.hive_tips.get("red"), r.hive_tips.get("blue")
        if red is None and blue is None:
            self.kpi_tips.set(MISSING, "No confirmed tips")
        else:
            self.kpi_tips.set(str((red or 0) + (blue or 0)), f"Red {red or 0} · Blue {blue or 0}")
        total = sum(count for _, _, count in r.cycles)
        robots = sum(1 for _, _, count in r.cycles if count)
        if r.preview_only:
            self.kpi_cycles.set(MISSING, "Not counted in a preview run")
        else:
            self.kpi_cycles.set(str(total), f"Zone trips, {robots} robot" + ("" if robots == 1 else "s"))

    def _show_phases(self, r: MatchResults) -> None:
        table = self.phase_table
        for row, (alliance, result) in enumerate((("red", r.red), ("blue", r.blue))):
            name = QTableWidgetItem(alliance.title())
            table.setItem(row, 0, name)
            split = (r.phases or {}).get(alliance)
            for column, key in enumerate(PHASE_COLUMNS, start=1):
                value = MISSING if split is None or not r.confirmed else str(split[key])
                table.setItem(row, column, QTableWidgetItem(value))
            total = MISSING if result.score is None else str(result.score)
            if result.disqualified:
                total += " (DQ)"
            table.setItem(row, len(PHASE_HEADERS) - 1, QTableWidgetItem(total))

    def _show_cycles(self, r: MatchResults) -> None:
        self.bars.set_rows([] if r.preview_only else r.cycles)
        self.bars.setVisible(bool(r.cycles) and not r.preview_only)
        if r.preview_only:
            self.cycles_note.setText("This match was processed as a seeded preview: cycles are not counted.")
        elif not r.cycles:
            self.cycles_note.setText("No robots set for this match.")
        elif not any(count for _, _, count in r.cycles):
            self.cycles_note.setText("No zone trips counted. Cycles need pickup and scoring zones on the field map.")
        else:
            self.cycles_note.setText("Pickup-to-scoring zone trips. Medium confidence until scoring-element "
                                     "detection is available.")
