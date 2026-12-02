"""Phase 4 of docs/DESIGN.md: the Processing queue, Match results and Field map pages, the gate, the stage list, the
800 x 600 window, Home's one primary and no-zeros rules, and canvas colours from tokens.DARK."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from control_vision.storage.database import ProjectDatabase

META = {"duration_s": 158.0, "fps": 30.0, "width": 1280, "height": 720}
PERIODS = {"auto": 30, "transition": 8, "teleop": 120}


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def close_window(window):
    from PySide6.QtCore import QCoreApplication, QEvent
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class ProjectFixture(unittest.TestCase):
    """A project with one match of each queue state."""

    def setUp(self):
        self.app = qt_app()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.db = ProjectDatabase(self.folder / "project.sqlite")
        self.addCleanup(self.db.close)
        self.project = self.db.add_project("Worlds practice")
        self.videos = {}
        for code in ("Q-11", "Q-12", "Q-13", "Q-14", "Q-15"):
            path = self.folder / f"{code}.mp4"
            if code != "Q-15":
                path.write_bytes(b"")
            self.videos[code] = self.db.add_video(self.project, path, META, "EV", code)
        self.db.save_calibration(self.videos["Q-12"], [[0, 0], [1, 0], [1, 1], [0, 1]])
        self.db.save_calibration(self.videos["Q-13"], [[0, 0], [1, 0], [1, 1], [0, 1]])
        self.red = self.db.add_robot(self.videos["Q-12"], 1001, "red", 10, 10)
        self.blue = self.db.add_robot(self.videos["Q-12"], 2001, "blue", 20, 10)
        self.db.add_robot(self.videos["Q-13"], 1001, "red", 10, 10)
        self.db.set_analysis_status(self.videos["Q-12"], "ready")
        self.db.set_analysis_status(self.videos["Q-14"], "failed")
        self.flagged = self.db.add_scoring_event(self.red, 40.0)
        confirmed = self.db.add_scoring_event(self.blue, 12.0)
        self.db.review_event(confirmed, "confirmed", 20, self.blue, "hive_tip_auto", "high", "blue")


class QueueRowsTests(ProjectFixture):
    def test_each_match_gets_its_status_setup_and_review_count(self):
        from control_vision.app.pages.queue import filter_counts, queue_rows
        rows = {row["code"]: row for row in queue_rows(self.db, self.project)}
        self.assertEqual(list(rows), ["Q-11", "Q-12", "Q-13", "Q-14", "Q-15"])
        self.assertEqual((rows["Q-11"]["status"], rows["Q-11"]["status_text"], rows["Q-11"]["setup"]),
                         ("queued", "Not processed", "Needs calibration"))
        self.assertEqual((rows["Q-12"]["status"], rows["Q-12"]["status_text"]), ("needs_review", "Needs review · 1"))
        self.assertEqual((rows["Q-12"]["flagged"], rows["Q-12"]["events"]), (1, 2))
        self.assertEqual(rows["Q-12"]["progress"], {"value": 100, "state": "needs_review"})
        self.assertEqual(rows["Q-13"]["setup"], "Ready")
        self.assertEqual((rows["Q-14"]["status"], rows["Q-14"]["status_text"]), ("failed", "Did not finish"))
        self.assertEqual((rows["Q-15"]["status"], rows["Q-15"]["status_text"]), ("failed", "File missing"))
        # Nothing is invented: an unprocessed match has no review count and no progress value.
        self.assertIsNone(rows["Q-11"]["flagged"])
        self.assertIsNone(rows["Q-11"]["progress"]["value"])
        self.assertEqual(rows["Q-11"]["length"], "2:38")
        self.assertEqual(filter_counts(list(rows.values())),
                         {"all": 5, "running": 0, "queued": 2, "needs_review": 1, "done": 0, "failed": 2})

    def test_the_match_being_processed_shows_its_stage_and_percent(self):
        from control_vision.app.pages.queue import queue_rows
        rows = queue_rows(self.db, self.project, active_video_id=self.videos["Q-13"], processing=True,
                          progress=("Detect and track", 64.0))
        row = next(row for row in rows if row["code"] == "Q-13")
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["progress"], {"value": 64.0, "state": "running", "eta": "Detect and track"})
        # Without a run, the same match is just not processed.
        row = next(row for row in queue_rows(self.db, self.project, active_video_id=self.videos["Q-13"])
                   if row["code"] == "Q-13")
        self.assertEqual(row["status"], "queued")

    def test_no_project_means_no_rows(self):
        from control_vision.app.pages.queue import queue_rows
        self.assertEqual(queue_rows(None, None), [])

    def test_queue_widget_filters_counts_and_chooses_a_match(self):
        from control_vision.app.pages.queue import VIDEO_ROLE, ProcessingQueue, queue_rows
        from control_vision.ui.table import VisionTableDelegate
        widget = ProcessingQueue()
        self.assertFalse(widget.empty.isHidden())
        self.assertEqual(widget.empty.title.text(), "No project open")
        rows = queue_rows(self.db, self.project)
        widget.set_rows(rows, has_project=True, current=self.videos["Q-12"])
        self.assertTrue(widget.empty.isHidden())
        self.assertIsInstance(widget.table.itemDelegate(), VisionTableDelegate)
        self.assertEqual(widget.chips["failed"].count(), 2)
        self.assertEqual(widget.chips["all"].count(), 5)
        selected = widget.table.selectionModel().selectedRows()
        self.assertEqual([index.data(VIDEO_ROLE) for index in selected], [self.videos["Q-12"]])
        widget.set_filter("failed")
        self.assertEqual(widget.proxy.rowCount(), 2)
        self.assertTrue(widget.chips["failed"].isChecked())
        self.assertFalse(widget.chips["all"].isChecked())
        chosen = []
        widget.match_chosen.connect(chosen.append)
        widget._chosen(widget.proxy.index(0, 0))
        self.assertEqual(chosen, [self.videos["Q-11"] if False else widget.proxy.index(0, 0).data(VIDEO_ROLE)])
        widget.set_rows([], has_project=True)
        self.assertEqual(widget.empty.title.text(), "The queue is empty")
        self.assertEqual(widget.empty.action.text(), "Add videos")


class ResultsLogicTests(unittest.TestCase):
    def test_points_split_by_phase_and_kind_from_confirmed_events_only(self):
        from control_vision.app.pages.results import points_by_phase
        robots = [{"id": 1, "alliance": "red"}, {"id": 2, "alliance": "blue"}]
        events = [
            {"status": "confirmed", "robot_id": 1, "t_s": 10.0, "points": 20, "event_type": "hive_tip_auto"},
            {"status": "confirmed", "robot_id": 1, "t_s": 33.0, "points": 3, "event_type": "leave_auto"},  # transition
            {"status": "confirmed", "robot_id": 2, "t_s": 90.0, "points": 20, "event_type": "hive_tip_teleop"},
            {"status": "confirmed", "robot_id": 2, "t_s": 95.0, "points": 5, "event_type": "minor_foul",
             "scoring_alliance": "red"},
            {"status": "confirmed", "robot_id": None, "t_s": 100.0, "points": 4, "event_type": "manual_adjustment",
             "scoring_alliance": "blue"},
            {"status": "flagged", "robot_id": 1, "t_s": 50.0, "points": 20, "event_type": "hive_tip_teleop"},
            {"status": "rejected", "robot_id": 2, "t_s": 60.0, "points": 20, "event_type": "hive_tip_teleop"},
        ]
        split = points_by_phase(events, robots, PERIODS)
        self.assertEqual(split["red"], {"auto": 23, "teleop": 0, "fouls": 5, "other": 0})
        self.assertEqual(split["blue"], {"auto": 0, "teleop": 20, "fouls": 0, "other": 4})

    def test_official_score_is_compared_in_words(self):
        from control_vision.app.pages.results import difference_text
        self.assertEqual(difference_text(69, 74), "5 more than ours")
        self.assertEqual(difference_text(86, 86), "matches")
        self.assertEqual(difference_text(90, 86), "4 fewer than ours")
        self.assertEqual(difference_text(86, None), "no official score entered")


class MatchResultsPageTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_states_say_what_is_missing_in_the_match_s_own_words(self):
        from control_vision.app.pages.results import MatchResults, MatchResultsPage
        page = MatchResultsPage()
        self.assertEqual(page.empty.title.text(), "No project open")
        page.show_results(MatchResults("not_processed", "Q-12"))
        # UI skill rule 5: with a project open it never says "Open a project".
        self.assertEqual(page.empty.title.text(), "No results yet for Q-12")
        self.assertIn("Analyse this match", page.empty.text.text())
        self.assertEqual(page.empty.action.text(), "Analyse a video")
        self.assertNotIn("Open a project", page.empty.title.text() + page.empty.text.text())
        opened = []
        page.open_analyse.connect(lambda: opened.append(True))
        page.empty.action.click()
        self.assertEqual(opened, [True])
        self.assertTrue(page.score_card.isHidden())
        self.assertFalse(page.export_btn.isEnabled())

    def test_ready_results_show_scores_kpis_and_the_gate(self):
        from control_vision.app.pages.results import AllianceResult, MatchResults, MatchResultsPage
        page = MatchResultsPage()
        results = MatchResults("ready", "Q-12", red=AllianceResult(86, 86, ["1001", "1002"]),
                               blue=AllianceResult(69, 74, ["2001"]),
                               phases={"red": {"auto": 26, "teleop": 60, "fouls": 0, "other": 0},
                                       "blue": {"auto": 23, "teleop": 46, "fouls": 0, "other": 0}},
                               confirmed=31, rejected=2, flagged=3, hive_tips={"red": 3, "blue": 2},
                               cycles=[("1001", "red", 9), ("2001", "blue", 8)])
        page.show_results(results)
        self.assertTrue(page.empty.isHidden())
        self.assertEqual(page.red.score.text(), "86")
        self.assertIn("matches", page.red.official.text())
        self.assertIn("Official 74 · 5 more than ours", page.blue.official.text())
        self.assertFalse(page.kpis.isHidden())
        self.assertEqual(page.kpi_confirmed.value.text(), "31")
        self.assertEqual(page.kpi_tips.value.text(), "5")
        self.assertEqual(page.kpi_cycles.value.text(), "17")
        self.assertEqual(page.phase_table.item(0, 1).text(), "26")
        self.assertEqual(page.phase_table.item(1, 5).text(), "69")
        # The gate: 3 events wait for review, so Score and export is locked and the page says so.
        self.assertFalse(page.gate.isHidden())
        self.assertIn("3 events left in Q-12", page.gate.text())
        self.assertFalse(page.export_btn.isEnabled())
        self.assertIn("queue is empty", page.export_btn.toolTip())
        results.flagged = 0
        page.show_results(results)
        self.assertTrue(page.gate.isHidden())
        self.assertTrue(page.export_btn.isEnabled())
        self.assertEqual([row[2] for row in page.bars.rows], [9, 8])

    def test_no_kpi_row_of_zeros_and_missing_is_a_dash(self):
        from control_vision.app.pages.results import AllianceResult, MatchResults, MatchResultsPage
        page = MatchResultsPage()
        page.show_results(MatchResults("ready", "Q-12", red=AllianceResult(0, None), blue=AllianceResult(0, None),
                                       phases={"red": dict.fromkeys(("auto", "teleop", "fouls", "other"), 0),
                                               "blue": dict.fromkeys(("auto", "teleop", "fouls", "other"), 0)},
                                       cycles=[("1001", "red", 0)]))
        self.assertTrue(page.kpis.isHidden())
        self.assertIn("Official —", page.red.official.text())
        self.assertEqual(page.phase_table.item(0, 1).text(), "—")


class FieldMapTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_trails_are_named_alliance_coloured_and_the_second_robot_lighter(self):
        from control_vision.app.fieldmap import FieldMap
        field = FieldMap()
        field.tracks = {0: [(0.0, 1, 1), (5.0, 2, 2)], 1: [(0.0, 3, 3)], 2: [(0.0, 4, 4)], 3: [(1.0, 5, 5)]}
        field.alliances = {0: "blue", 1: "red", 2: "red", 3: "blue"}
        field.labels = {0: "2001", 1: "1001", 2: "1002", 3: "2002"}
        self.assertEqual([(label, alliance, opacity) for _, label, alliance, opacity in field.legend_entries()],
                         [("1001", "red", 0.9), ("1002", "red", 0.55), ("2001", "blue", 0.9), ("2002", "blue", 0.55)])
        field.current_time = 20.0
        self.assertEqual(field.visible_points(0), [])  # older than the 8 s trail
        field.trail_s = None
        self.assertEqual(len(field.visible_points(0)), 2)
        field.resize(300, 330)
        self.assertFalse(field.grab().isNull())

    def test_field_map_page_switches_between_the_whole_match_and_a_moment(self):
        from control_vision.app.fieldmap import FieldMapPage
        page = FieldMapPage()
        self.assertFalse(page.empty.isHidden())
        page.set_match("Q-12", {0: [(10.0, 1, 1), (100.0, 2, 2)]}, {0: "red"}, {0: "1001"}, {}, 158.0)
        self.assertTrue(page.empty.isHidden())
        self.assertIsNone(page.map.trail_s)
        self.assertEqual(page.time.text(), "0:00 – 2:38")
        page.whole.setChecked(False)
        self.assertEqual(page.map.trail_s, 8.0)
        page.slider.setValue(500)
        self.assertEqual(page.map.current_time, 79.0)
        self.assertEqual(page.time.text(), "1:19 / 2:38")
        page.set_match("Q-13", {}, {}, {}, {}, 158.0)
        self.assertEqual(page.empty.title.text(), "Nothing to show yet for Q-13")


class StageListTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_states_show_their_icon_and_detail(self):
        from control_vision.ui.components import StageList
        from control_vision.ui.icons import VisionIcon
        stages = StageList()
        stages.set_stages([("Read video", "done", "0:04"), ("Track", "current", "64%"), ("Save", "pending", None),
                           ("Odd", "nonsense", "x")])
        self.assertEqual(stages.stages()[2], ("Save", "pending", "—"))
        self.assertEqual(stages.stages()[3][1], "pending")  # an unknown state is shown as pending
        rows = [row for row in stages._rows if not row.isHidden()]
        self.assertEqual([row.glyph.icon() for row in rows[:3]],
                         [VisionIcon.CHECK, VisionIcon.LOADER_CIRCLE, VisionIcon.CIRCLE])
        self.assertEqual(rows[1].detail.text(), "64%")
        stages.set_stages([("Only", "failed", "0:12")])
        self.assertEqual(len([row for row in stages._rows if not row.isHidden()]), 1)
        self.assertIs(stages._rows[0].glyph.icon(), VisionIcon.CIRCLE_ALERT)


class HomeRulesTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_one_primary_button_and_no_kpi_row_before_data(self):
        from control_vision.app import library
        from control_vision.app.pages.home import HomePage, has_stats
        from control_vision.ui.components import VisionPrimaryButton
        page = HomePage()
        page.refresh([], library.HomeStats(), None, None)
        self.assertFalse(has_stats(library.HomeStats()))
        self.assertTrue(page.stats_row.isHidden())
        # The one primary is Analyse a video (docs/DESIGN.md "Simple flow"); New project is never a second one.
        visible_primary = [button for button in page.findChildren(VisionPrimaryButton) if not button.isHidden()
                           and button.isVisibleTo(page)]
        self.assertEqual([button.text() for button in visible_primary], ["Analyse a video"])
        stats = library.HomeStats()
        stats.matches_analysed = 1
        self.assertTrue(has_stats(stats))
        page.refresh([], stats, None, None)
        self.assertFalse(page.stats_row.isHidden())


class CanvasColourTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_canvas_overlays_take_the_dark_palette_in_every_theme(self):
        from control_vision.app import frameview
        from control_vision.app.main_window import FrameCanvas
        from control_vision.ui import tokens
        self.assertIs(frameview.tokens(), tokens.DARK)
        self.assertEqual(FrameCanvas.annotation_colour(0, "1001 (red)"), tokens.DARK.red)
        self.assertEqual(FrameCanvas.annotation_colour(1, "2001 (blue)"), tokens.DARK.blue)
        self.assertEqual(FrameCanvas.annotation_colour(2, "3"), tokens.DARK.accent)
        self.assertEqual(FrameCanvas.roi_colour("goal_roi"), tokens.DARK.review)
        self.assertEqual(FrameCanvas.roi_colour("scoreboard_red_roi"), tokens.DARK.red)
        canvas = FrameCanvas()
        canvas.resize(320, 400)
        rect = canvas.canvas_rect()
        self.assertAlmostEqual(rect.width() / rect.height(), 16 / 9, places=2)  # 16:9 before a frame is shown


class ImportTablesTests(ProjectFixture):
    def test_both_import_tables_use_the_delegate_and_status_icons(self):
        from control_vision.app.pages.import_page import ImportPage
        from control_vision.ui.table import STATUS_ROLE, VisionTableDelegate
        page = ImportPage()
        page.set_project(self.db, self.project)
        for table in (page.table, page.project_table):
            self.assertIsInstance(table.itemDelegate(), VisionTableDelegate)
        statuses = [page.project_table.item(row, 6).data(STATUS_ROLE) for row in range(page.project_table.rowCount())]
        self.assertIn("needs_review", statuses)   # Needs calibration
        self.assertIn("failed", statuses)         # File missing
        texts = [page.project_table.item(row, 6).text() for row in range(page.project_table.rowCount())]
        self.assertFalse(any(glyph in text for text in texts for glyph in "✓⚑✕○◐"))


class WindowTests(ProjectFixture):
    def setUp(self):
        super().setUp()
        from control_vision.app import main_window as mw
        self.mw = mw
        self.window = mw.MainWindow()
        self.addCleanup(lambda: (setattr(self.window, "db", None), close_window(self.window)))

    def attach(self, code="Q-12"):
        self.window.db, self.window.project_id = self.db, self.project
        self.window.video_id = self.videos[code]
        self.window.video_path = self.folder / f"{code}.mp4"
        self.window._project_name = "Worlds practice"

    def test_minimum_window_is_800_by_600_and_the_setup_column_reflows(self):
        from PySide6.QtTest import QTest
        mw, window = self.mw, self.window
        self.assertEqual((window.minimumWidth(), window.minimumHeight()), (800, 600))
        # With the expanded sidebar (1100px and up) the 296px setup column sits beside the preview...
        wide = 1100 - window.navigationInterface.panel.expandWidth - 2 * 24
        self.assertTrue(window.queue_lower.is_row(wide))
        # ...and at the 800px minimum (compact sidebar) the preview moves under it.
        narrow = 800 - 48 - 2 * 24
        self.assertFalse(window.queue_lower.is_row(narrow))
        window.resize(1360, 860)
        window.show()
        window.tabs.setCurrentIndex(mw.QUEUE_TAB)
        QTest.qWait(50)
        self.assertEqual(window.setup_card.width(), mw.SETUP_WIDTH)

    def test_sidebar_has_the_new_pages_in_spec_order(self):
        mw = self.mw
        workflow = [text for key, text, _ in mw.NAV_ENTRIES if key in
                    (mw.QUEUE_TAB, 3, mw.RESULTS_TAB, 4, mw.FIELD_MAP_TAB, 2, 5, 6)]
        self.assertEqual(workflow, ["Match results", "Field map", "Processing queue", "Review queue",
                                    "Scoring timeline", "Cycles and stats", "Highlights", "Score and export"])
        self.assertEqual(self.window.nav_items[mw.RESULTS_TAB].toolTip(), "Match results (Ctrl+3)")
        self.assertEqual(self.window.nav_items[mw.ANALYZE_TAB].toolTip(), "Analyse video (Ctrl+2)")

    def test_match_results_is_open_without_a_processed_match_and_explains_why(self):
        mw, window = self.mw, self.window
        window._set_results_enabled(False)
        self.assertTrue(window.tabs.isTabEnabled(mw.RESULTS_TAB))
        self.assertFalse(window.tabs.isTabEnabled(mw.FIELD_MAP_TAB))
        window._go_to_tab(mw.RESULTS_TAB)
        self.assertEqual(window.results_page.empty.title.text(), "No project open")
        self.attach("Q-13")
        window.refresh_results()
        self.assertEqual(window.results_page.empty.title.text(), "No results yet for Q-13")
        self.assertTrue(window.results_page.actions.isHidden())

    def test_ready_match_results_come_from_the_one_store_with_the_gate(self):
        mw, window = self.mw, self.window
        self.db.set_official_scores(self.videos["Q-12"], 25, 20, None, 16, 4, 7)
        self.attach("Q-12")
        window._set_results_enabled(True)
        results = window.match_results()
        self.assertEqual(results.state, "ready")
        self.assertEqual(results.match, "Q-12")
        self.assertEqual((results.red.score, results.blue.score), (0, 20))
        self.assertEqual((results.red.official, results.blue.official), (25, 20))
        self.assertEqual((results.confirmed, results.flagged), (1, 1))
        self.assertEqual(results.phases["blue"]["auto"], 20)
        self.assertEqual(results.red.teams, ["1001"])
        window._go_to_tab(mw.RESULTS_TAB)
        self.assertFalse(window.results_page.gate.isHidden())
        self.assertFalse(window.results_page.actions.isHidden())
        self.assertFalse(window.results_page.export_btn.isEnabled())

    def test_the_gate_locks_score_and_export_until_the_review_queue_is_empty(self):
        window = self.window
        self.attach("Q-12")
        window._set_results_enabled(True)
        window.refresh_result_tables()
        self.assertFalse(window.review_gate.isHidden())
        self.assertIn("1 event left in Q-12", window.review_gate.text())
        self.assertFalse(window.export_gate.isHidden())
        self.assertFalse(window.files_box.isEnabled())
        self.assertEqual(window.review_progress_label.text(), "Reviewed 1 of 2")
        self.assertEqual(window.review_progress.value(), 50)
        self.db.review_event(self.flagged, "rejected", 0)
        window.refresh_result_tables()
        self.assertTrue(window.review_gate.isHidden())
        self.assertTrue(window.files_box.isEnabled())
        self.assertEqual(window.review_progress_label.text(), "Reviewed 2 of 2")

    def test_review_keys_confirm_reject_and_move_to_the_next_event(self):
        window = self.window
        second = self.db.add_scoring_event(self.blue, 80.0)
        self.attach("Q-12")
        window._set_results_enabled(True)
        window.refresh_result_tables()
        window._go_to_tab(3)
        self.assertEqual(window.review_table.rowCount(), 2)
        window.select_next_review_event()
        self.assertEqual(window.review_table.currentRow(), 0)
        window.select_next_review_event()
        self.assertEqual(window.review_table.currentRow(), 1)
        with patch.object(window, "review_selected") as review:
            window._review_key("rejected")
        review.assert_called_once_with("rejected")
        window._review_key("confirmed")
        statuses = {event["id"]: event["status"] for event in self.db.events_for_video(self.videos["Q-12"])}
        self.assertEqual(statuses[second], "confirmed")

    def test_processing_moves_the_stage_list_and_the_queue_row(self):
        mw, window = self.mw, self.window
        self.attach("Q-12")
        window.corners = [[0, 0], [100, 0], [100, 100], [0, 100]]
        window.seed_points = [(self.red, 10, 10)]
        window.tracking_mode.setCurrentIndex(window.tracking_mode.findData("seeded_optical_flow"))
        with patch.object(mw, "ProcessingWorker"), patch.object(mw, "QThread"):
            window.process()
        self.addCleanup(lambda: [handler.close() for handler in window.logger.handlers])
        self.assertFalse(window.cancel_btn.isHidden())
        self.assertFalse(window.process_btn.isEnabled())
        self.assertEqual([state for _, state, _ in window.stage_list.stages()], ["done", "pending"])
        window.show_progress("Seeded optical-flow tracking", 42.0, "frame 10")
        self.assertEqual(window.stage_list.stages()[1], ("Seeded optical-flow tracking", "current", "42%"))
        row = next(row for row in window.queue.rows() if row["id"] == self.videos["Q-12"])
        self.assertEqual((row["status"], row["progress"]["value"]), ("running", 42.0))
        window.processing_failed("Processing was cancelled.")
        self.assertEqual(window.stage_list.stages()[1][1], "failed")
        self.assertTrue(window.cancel_btn.isHidden())
        self.assertIn("Processing was cancelled.", window.log_view.item(window.log_view.count() - 1).text())

    def test_page_header_has_a_sentence_and_the_page_s_own_actions(self):
        mw, window = self.mw, self.window
        window._go_to_tab(mw.QUEUE_TAB)
        self.assertIn("one match at a time", window.page_context.text())
        self.assertFalse(window.queue_actions.isHidden())
        self.assertEqual(window.process_btn.variant(), "primary")
        self.assertEqual(window.cancel_btn.variant(), "plain")
        window._go_to_tab(mw.HOME_TAB)
        self.assertTrue(window.queue_actions.isHidden())
        layout = window.page_column.parentWidget().layout()  # the page area around the brand pass column
        self.assertEqual(layout.contentsMargins().bottom(), 32)

    def test_main_window_builds_no_bare_qpushbuttons(self):
        from PySide6.QtWidgets import QPushButton
        from control_vision.ui.components import _VisionButtonMixin
        window = self.window
        own = [button for button in window.findChildren(QPushButton)
               if not isinstance(button, _VisionButtonMixin) and type(button) is QPushButton]
        self.assertEqual([button.text() for button in own], [])

    def test_queue_lists_the_project_and_choosing_a_row_loads_it(self):
        mw, window = self.mw, self.window
        window.db, window.project_id = self.db, self.project
        window.refresh_queue()
        self.assertEqual(len(window.queue.rows()), 5)
        with patch.object(window, "load_saved_video_id") as load:
            window.queue.match_chosen.emit(self.videos["Q-13"])
        load.assert_called_once_with(self.videos["Q-13"])
        window.db = None
        window.project_id = None
        with patch.object(window, "show_new_project_wizard") as wizard:
            window._add_videos()
        wizard.assert_called_once()

    def test_field_map_page_shows_the_loaded_match_s_trails(self):
        mw, window = self.mw, self.window
        self.db.replace_tracks([(self.red, 0, 0.0, 1.0, 1.0, 0.9), (self.red, 1, 1.0, 2.0, 2.0, 0.9)], [self.red])
        self.attach("Q-12")
        window.duration = 158.0
        window._set_results_enabled(True)
        window._go_to_tab(mw.FIELD_MAP_TAB)
        page = window.field_map_page
        self.assertEqual(page.map.labels, {0: "1001"})
        self.assertEqual(page.map.alliances, {0: "red"})
        self.assertTrue(page.empty.isHidden())


if __name__ == "__main__":
    unittest.main()
