"""Page 1 — Home dashboard: what is recent, what needs attention, where to start."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from control_vision.app import widgets
from control_vision.app.library import PROJECT_STATUSES, HomeStats, ModelVersion, ProjectSummary
from control_vision.ui.components import Glyph, make_button
from control_vision.ui.icons import VisionIcon
from control_vision.ui.responsive import ElidedLabel, FlowLayout, GridFlowLayout, ReflowLayout, holder


def greeting_line(today: datetime, stats: HomeStats) -> str:
    """For example "Sunday, Nov 15 — 3 projects, 2 ready to review"."""
    day = f"{today:%A}, {today:%b} {today.day}"
    projects = f"{stats.projects} project" + ("" if stats.projects == 1 else "s")
    return f"{day} — {projects}, {stats.ready_to_review} ready to review"


def has_stats(stats: HomeStats) -> bool:
    """Whether there is anything to count yet. The KPI row is never a row of zeros (docs/DESIGN.md "KPI tiles")."""
    return bool(stats.matches_analysed or stats.cycles or stats.hours_processed)


def model_stat(model: ModelVersion | None) -> tuple[str, str]:
    """Model accuracy is the active model's mAP50 (0-1), with the version named; never invented. Plain words on
    Home: the measure's name is in Models, under Advanced."""
    if model is None:
        return "—", "No model yet. Add one under Advanced › Models."
    if model.map50 is None:
        return "—", f"{model.name}: not measured yet"
    return f"{model.map50:.2f}", f"{model.name}, on test videos"


class ProjectCard(QWidget):
    clicked = Signal(object)

    def __init__(self, summary: ProjectSummary, still=None):
        super().__init__()
        self.summary = summary
        frame = widgets.ClickableCard()
        frame.setAccessibleName(f"Open project {summary.display_name}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)
        self.thumbnail = widgets.Thumbnail(272)
        placeholder = summary.event_name or summary.display_name
        if summary.missing:
            self.thumbnail.show_placeholder(f"{placeholder}\nFile missing")
        elif summary.unreadable:
            self.thumbnail.show_placeholder(f"{placeholder}\nCannot read this file")
        elif still is not None:
            self.thumbnail.show_image(still)
        else:
            self.thumbnail.show_placeholder(placeholder)
        layout.addWidget(self.thumbnail)
        title = widgets.label(summary.display_name, role="section")
        title.setWordWrap(True)
        layout.addWidget(title)
        event = " · ".join(part for part in (summary.event_name, summary.event_code, summary.event_date) if part)
        self.event_line = ElidedLabel(event or "No event details")
        self.event_line.setProperty("role", "muted")
        layout.addWidget(self.event_line)
        row = QHBoxLayout()
        if summary.missing:
            status = widgets.badge("failed", "Missing file")
        elif summary.unreadable:
            status = widgets.badge("failed", "Cannot read")
            status.setToolTip(summary.unreadable)
        else:
            status = widgets.status_badge(summary.status)
        row.addWidget(status)
        row.addStretch(1)
        layout.addLayout(row)
        matches = f"{summary.matches} match" + ("" if summary.matches == 1 else "es")
        self.detail_line = ElidedLabel(f"{matches} · model {summary.model_name or '—'}")
        self.detail_line.setProperty("role", "muted")
        layout.addWidget(self.detail_line)
        frame.clicked.connect(lambda: self.clicked.emit(summary.path))
        self.frame = frame


class HomePage(QWidget):
    new_project = Signal()
    analyse = Signal()
    resume = Signal()
    open_project = Signal(object)
    open_processing = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("Page")
        self._stills: dict[tuple[str, float], object] = {}
        self._summaries: list[ProjectSummary] = []
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(16)

        # The one primary is "Analyse a video" (rightmost): a video in, the analysis out, no setup first
        # (docs/DESIGN.md "Simple flow"). New project is an outline beside it.
        # On a narrow window the buttons move under the date line as a group, and the line wraps rather than clip.
        top = ReflowLayout(spacing=12, row_align=Qt.AlignmentFlag.AlignVCenter, stack_spacing=8)
        self.greeting = widgets.label("", role="title", wrap=True)
        self.greeting.setAccessibleName("Today")
        top.add(self.greeting, 1)
        self.new_btn = make_button("New project", "outline", icon=VisionIcon.PLUS)
        self.new_btn.clicked.connect(lambda *_: self.new_project.emit())
        self.analyse_btn = make_button("Analyse a video", "primary", icon=VisionIcon.SCAN_SEARCH)
        self.analyse_btn.setAccessibleName("Analyse a video")
        self.analyse_btn.clicked.connect(lambda *_: self.analyse.emit())
        buttons = FlowLayout(spacing=8, align=Qt.AlignmentFlag.AlignRight)
        for control in (self.new_btn, self.analyse_btn):
            buttons.addWidget(control)
        top.add(holder(buttons), whole=True)
        self.top_row = holder(top)
        outer.addWidget(self.top_row)

        # Shown only once there is something to count.
        # Four across when they fit, then two by two, then one column (docs/DESIGN.md "Responsive").
        stats = GridFlowLayout(spacing=16, min_tile=200, columns=(4, 2, 1))
        self.stats_row = holder(stats)
        # Matches analysed is the number Home is about, so it alone takes the accent (docs/DESIGN.md "The accent").
        self.stat_matches = widgets.StatCard("Matches analysed", "0", "Processed match videos",
                                             icon=VisionIcon.LIST_VIDEO, accent=True)
        self.stat_cycles = widgets.StatCard("Cycles counted", "0", "Zone-trip cycles in analysed matches",
                                            icon=VisionIcon.REPEAT)
        self.stat_map = widgets.StatCard("Model accuracy", "—", "No model yet", icon=VisionIcon.BOX)
        self.stat_hours = widgets.StatCard("Hours processed", "0.0", "Of match video", icon=VisionIcon.CLOCK)
        for card in (self.stat_matches, self.stat_cycles, self.stat_map, self.stat_hours):
            stats.addWidget(card)
        outer.addWidget(self.stats_row)

        self.activity = widgets.ClickableCard()
        self.activity.setAccessibleName("Open Processing")
        activity_layout = QHBoxLayout(self.activity)
        activity_layout.setContentsMargins(16, 10, 16, 10)
        activity_layout.setSpacing(8)
        activity_layout.addWidget(Glyph(VisionIcon.LOADER_CIRCLE, 16, "accent"))
        self.activity_text = widgets.label("", wrap=True)
        activity_layout.addWidget(self.activity_text, 1)
        activity_layout.addWidget(widgets.label("Open Processing ›", role="muted"))
        self.activity.clicked.connect(self.open_processing.emit)
        self.activity.hide()
        outer.addWidget(self.activity)

        # The heading on the left and the filters on the right; on a narrow window the filters move under it.
        filters_row = ReflowLayout(spacing=12, stack_spacing=8)
        filters_row.add(widgets.label("Recent projects", role="section"), 1)
        filters = FlowLayout(spacing=8, align=Qt.AlignmentFlag.AlignRight)
        # Reopening the last project is a plain action on the recent-projects row, not a third header button.
        self.resume_btn = make_button("Resume last project", "plain", icon=VisionIcon.FOLDER_OPEN)
        self.resume_btn.clicked.connect(lambda *_: self.resume.emit())
        filters.addWidget(self.resume_btn)
        self.season_filter = QComboBox()
        self.season_filter.addItem("All seasons", None)
        self.season_filter.addItem("BIOBUZZ 2026-27", "BIOBUZZ 2026-27")
        self.season_filter.setAccessibleName("Filter recent projects by season")
        self.status_filter = QComboBox()
        self.status_filter.addItem("All statuses", None)
        for status in PROJECT_STATUSES:
            self.status_filter.addItem(status, status)
        self.status_filter.setAccessibleName("Filter recent projects by status")
        season_label = QLabel("&Season"); season_label.setBuddy(self.season_filter)
        status_label = QLabel("S&tatus"); status_label.setBuddy(self.status_filter)
        for label, combo in ((season_label, self.season_filter), (status_label, self.status_filter)):
            pair = QHBoxLayout()
            pair.setContentsMargins(0, 0, 0, 0)
            pair.setSpacing(8)
            pair.addWidget(label)
            pair.addWidget(combo)
            filters.addWidget(holder(pair))
        filters_row.add(holder(filters), whole=True)
        self.filters_row = holder(filters_row)
        outer.addWidget(self.filters_row)
        self.season_filter.currentIndexChanged.connect(self._render)
        self.status_filter.currentIndexChanged.connect(self._render)

        # The cards reflow into as many columns as fit; the page itself scrolls when they run past the window.
        self.grid = widgets.FlowGrid(3)
        self.grid_holder = QWidget()
        holder_layout = QVBoxLayout(self.grid_holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addWidget(self.grid)
        holder_layout.addStretch(1)
        self.scroll = self.grid_holder
        outer.addWidget(self.grid_holder, 1)

        self.empty = widgets.EmptyState(
            "No projects yet",
            "Analyse a video and a project is made for it. Or start an empty project for an event.",
            "New project", self.new_project.emit, primary=False)
        outer.addWidget(self.empty, 1)
        self.no_match = widgets.label("No projects match that filter.", role="muted")
        self.no_match.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.no_match)

    def refresh(self, summaries: list[ProjectSummary], stats: HomeStats, active_model: ModelVersion | None,
                last_project: Path | None, processing: str | None = None, today: datetime | None = None) -> None:
        self._summaries = summaries
        self.greeting.setText(greeting_line(today or datetime.now(), stats))
        self.stat_matches.set(str(stats.matches_analysed), "Processed match videos")
        self.stat_cycles.set(str(stats.cycles), "Zone-trip cycles in analysed matches")
        self.stat_map.set(*model_stat(active_model))
        hours = stats.hours_processed
        self.stat_hours.set(f"{hours:.1f}" if hours >= 1 or hours == 0 else f"{hours:.2f}",
                            f"{hours * 60:.0f} minutes of match video" if 0 < hours < 1 else "Of match video")
        resumable = last_project is not None and Path(last_project).is_file()
        widgets.disable_with_reason(self.resume_btn, resumable, "No recent project")
        self.stats_row.setVisible(has_stats(stats))
        if processing:
            self.activity_text.setText(processing)
        self.activity.setVisible(bool(processing))
        self._render()

    def visible_summaries(self) -> list[ProjectSummary]:
        season = self.season_filter.currentData()
        status = self.status_filter.currentData()
        return [summary for summary in self._summaries
                if not summary.archived
                and (season is None or summary.season == season)
                and (status is None or (not summary.missing and not summary.unreadable and summary.status == status))]

    def _still(self, summary: ProjectSummary):
        path = summary.thumbnail_video
        if path is None:
            return None
        try:
            key = (str(path), Path(path).stat().st_mtime)
        except OSError:
            return None
        if key not in self._stills:
            self._stills[key] = widgets.video_still(path)
        return self._stills[key]

    def _render(self, *_):
        any_projects = any(not summary.archived for summary in self._summaries)
        visible = self.visible_summaries()
        cards = []
        for summary in visible:
            card = ProjectCard(summary, None if summary.missing or summary.unreadable else self._still(summary))
            card.clicked.connect(self.open_project.emit)
            cards.append(card)
        self.grid.set_widgets(cards)
        self.empty.setVisible(not any_projects)
        self.scroll.setVisible(any_projects)
        self.no_match.setVisible(any_projects and not visible)
        self.season_filter.setEnabled(any_projects)
        self.status_filter.setEnabled(any_projects)
