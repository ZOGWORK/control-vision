"""The themed shell: the Fluent window, sidebar navigation, title bar, workflow steps and the pending-review look."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from control_vision.storage.database import ProjectDatabase

META = {"duration_s": 150.0, "fps": 30.0, "width": 1280, "height": 720}


def close_window(window):
    """Close and delete a test window now. Every live window is restyled on each theme change, so windows left
    over from earlier tests would make later ones slower and slower."""
    from PySide6.QtCore import QCoreApplication, QEvent
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class ThemeTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        from control_vision.app import theme
        cls.theme = theme

    def test_pending_tone_is_distinct_from_the_accent_in_every_theme(self):
        for tokens in (self.theme.LIGHT, self.theme.DIM, self.theme.DARK):
            colours = {tokens.accent.lower(), tokens.accent_hover.lower(), self.theme.ui_theme.selection(tokens)}
            self.assertNotIn(self.theme.review_tint(tokens), colours)
            self.assertNotIn(tokens.review_text.lower(), colours)
            self.assertNotIn(tokens.review.lower(), colours)

    def test_rows_needing_review_use_the_pending_tone(self):
        tokens = self.theme.LIGHT
        pending = (self.theme.review_tint(tokens), tokens.review_text)
        self.assertEqual(self.theme.row_colours(tokens, "flagged", "high"), pending)
        self.assertEqual(self.theme.row_colours(tokens, "confirmed", "low"), pending)
        self.assertEqual(self.theme.row_colours(tokens, "confirmed", "high"), (None, None))
        self.assertEqual(self.theme.row_colours(tokens, "rejected", "low"), (None, tokens.text_muted))

    def test_status_and_confidence_labels(self):
        self.assertIn("Needs review", self.theme.status_label("flagged"))
        self.assertIn("Confirmed", self.theme.status_label("confirmed"))
        self.assertIn("Rejected", self.theme.status_label("rejected"))
        self.assertEqual(self.theme.status_label("something-new"), "something-new")
        self.assertIn("low", self.theme.confidence_label("low"))
        self.assertNotEqual(self.theme.confidence_label("low"), "low")
        self.assertEqual(self.theme.confidence_label("high"), "high")

    def test_modes_resolve_and_the_stylesheet_uses_the_tokens(self):
        self.assertIs(self.theme.resolve_tokens("light"), self.theme.LIGHT)
        self.assertIs(self.theme.resolve_tokens("dim"), self.theme.DIM)
        self.assertIs(self.theme.resolve_tokens("dark"), self.theme.DARK)
        self.assertIn(self.theme.resolve_tokens("system"), (self.theme.LIGHT, self.theme.DARK))
        self.assertIn(self.theme.resolve_tokens("neon"), (self.theme.LIGHT, self.theme.DARK))
        self.assertEqual(self.theme.THEME_MODES, ("system", "light", "dim", "dark"))
        sheet = self.theme.build_stylesheet(self.theme.DARK)
        self.assertIn(self.theme.DARK.accent, sheet)
        self.assertIn(self.theme.tint(self.theme.DARK, self.theme.DARK.success), sheet)
        # Callouts and status pills are components now; the sheet no longer styles QLabel tones or badges.
        self.assertNotIn('QLabel[tone=', sheet)
        self.assertNotIn('QLabel[badge', sheet)
        with self.assertRaises(ValueError):
            self.theme.save_mode("neon")

    def test_every_theme_text_size_and_motion_setting_applies(self):
        from control_vision.ui import theme as ui_theme
        # Each apply repolishes every live widget, so cover each theme and both ends of the text-size scale
        # without the full cross product.
        cases = (("light", "s", 0.9, "reduce"), ("dim", "xl", 1.2, "full"), ("dark", "m", 1.0, "full"))
        for mode, size, scale, motion in cases:
            tokens = self.theme.apply_theme(self.app, mode, size, motion)
            self.assertEqual(tokens.name, mode)
            self.assertEqual(self.app.property("control_vision_theme"), mode)
            self.assertEqual(self.app.property("control_vision_reduce_motion"), motion == "reduce")
            self.assertEqual(self.app.font().pixelSize(), round(13 * scale))
            self.assertEqual(self.app.palette().window().color().name(), tokens.bg)
            # The main window is a FluentWindow that paints bg itself (setCustomBackgroundColor); only dialogs
            # still take it from the stylesheet.
            self.assertIn(f"QDialog {{ background: {tokens.bg}; }}", self.app.styleSheet())
            self.assertNotIn("QMainWindow", self.app.styleSheet())
            self.assertIn(f"font-size: {round(20 * scale)}px", self.app.styleSheet())
            self.assertEqual(ui_theme.ACCENT, tokens.accent)
        self.assertIsInstance(self.theme.reduces_motion("system"), bool)
        for bad in (lambda: self.theme.save_text_size("huge"), lambda: self.theme.save_motion("wobbly")):
            with self.assertRaises(ValueError):
                bad()

    def test_tones_are_validated(self):
        from control_vision.ui.components import Callout
        label = Callout("Saved")
        label.set_tone("pending")
        self.assertEqual(label.property("tone"), "pending")
        label.set_tone(None)
        self.assertIsNone(label.property("tone"))
        with self.assertRaises(ValueError):
            label.set_tone("loud")
        self.assertFalse(hasattr(self.theme, "set_tone"))
        self.assertFalse(hasattr(self.theme, "set_badge"))


class WorkflowStepTests(unittest.TestCase):
    def steps(self, **overrides):
        from control_vision.app.main_window import workflow_steps
        values = dict(project_open=True, video_name="Q1.mp4", corners=4, field_zones=2, rois=1,
                      robots=4, analysis_status="ready", processing=False)
        values.update(overrides)
        return {step["key"]: step for step in workflow_steps(**values)}

    def test_order_follows_the_workflow(self):
        from control_vision.app.main_window import workflow_steps
        keys = [step["key"] for step in workflow_steps(project_open=False, video_name=None, corners=0, field_zones=0,
                                                       rois=0, robots=0, analysis_status=None, processing=False)]
        self.assertEqual(keys, ["video", "calibrate", "zones", "robots", "process"])

    def test_without_a_project_only_the_video_step_is_current(self):
        steps = self.steps(project_open=False, video_name=None, corners=0, field_zones=0, rois=0, robots=0,
                           analysis_status=None)
        self.assertEqual(steps["video"]["state"], "current")
        self.assertIn("project", steps["video"]["detail"].lower())
        self.assertEqual({steps[key]["state"] for key in ("calibrate", "robots", "process")}, {"todo"})

    def test_first_missing_required_step_is_current_and_zones_are_optional(self):
        steps = self.steps(corners=2, field_zones=0, rois=0, robots=0, analysis_status="unprocessed")
        self.assertEqual(steps["video"]["state"], "done")
        self.assertEqual(steps["calibrate"]["state"], "current")
        self.assertIn("2/4", steps["calibrate"]["detail"])
        self.assertEqual(steps["zones"]["state"], "optional")
        self.assertEqual(steps["robots"]["state"], "todo")

    def test_processing_failure_and_ready_states(self):
        self.assertEqual(self.steps(processing=True, analysis_status="running")["process"]["state"], "running")
        self.assertEqual(self.steps(analysis_status="failed")["process"]["state"], "failed")
        # A run interrupted before it could record "failed" is not shown as ready.
        self.assertEqual(self.steps(analysis_status="running")["process"]["state"], "failed")
        ready = self.steps()
        self.assertEqual({step["state"] for step in ready.values()}, {"done"})


class ShellWindowTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        from control_vision.app.main_window import MainWindow
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = ProjectDatabase(Path(folder.name) / "project.sqlite")
        self.project = self.db.add_project("event")
        self.video = self.db.add_video(self.project, Path("Q1.mp4"), META, "EV", "Q1")
        self.robot = self.db.add_robot(self.video, 1001, "red", 10, 10)
        self.window = MainWindow()

    def tearDown(self):
        self.window.db = None
        close_window(self.window)
        self.db.close()

    def attach(self):
        self.window.db, self.window.project_id, self.window.video_id = self.db, self.project, self.video

    def test_sidebar_replaces_the_tab_bar_and_mirrors_disabled_tabs(self):
        from control_vision.app import main_window as mw
        window = self.window
        self.assertTrue(window.tabs.tabBar().isHidden())
        self.assertEqual(window.tabs.tabText(2), "Cycles && Stats")
        window._set_results_enabled(False)
        self.assertFalse(window.nav_items[3].isEnabled())
        self.assertTrue(window.nav_items[1].isEnabled())
        window._set_results_enabled(True)
        self.assertTrue(window.nav_items[3].isEnabled())
        window.nav_items[6].click()
        self.assertEqual(window.tabs.currentIndex(), 6)
        self.assertEqual(window.current_nav_key(), 6)
        self.assertEqual(window.page_title.text(), "Score and export")
        window.tabs.setCurrentIndex(1)
        self.assertEqual(window.current_nav_key(), 1)
        # The current project's page has no row of its own: it is under Projects, and the breadcrumb names it.
        window.tabs.setCurrentIndex(0)
        self.assertEqual(window.current_nav_key(), mw.PROJECTS_TAB)
        self.assertEqual(window.page_title.text(), "Current project")

    def test_results_screens_are_unavailable_before_any_video_is_processed(self):
        window = self.window
        for index in range(2, 7):
            self.assertFalse(window.tabs.isTabEnabled(index), index)
        window._go_to_tab(4)
        self.assertNotEqual(window.tabs.currentIndex(), 4)

    def test_sidebar_tooltips_follow_availability(self):
        window = self.window
        self.assertIn("process the video", window.nav_items[4].toolTip())
        window._set_results_enabled(True)
        # Ctrl+1-9 go to the first nine pages: the main path, then Import videos and Livestream splitter.
        self.assertEqual(window.nav_items[4].toolTip(), "Scoring timeline")
        self.assertEqual(window.nav_items[1].toolTip(), "Processing queue")
        self.assertEqual(window.nav_items[15].toolTip(), "Livestream splitter (Ctrl+9)")
        self.assertEqual(window.nav_items[2].toolTip(), "Cycles and stats")
        window._set_review_badge(2)
        window._sync_nav()
        self.assertIn("2 event(s) need review", window.nav_items[3].toolTip())
        window._set_review_badge(0)
        self.assertEqual(window.nav_items[3].toolTip(), "Review queue")

    def test_minimum_window_width_fits_every_panel(self):
        # Fixed and minimum widths only, so the check does not depend on installed fonts.
        from PySide6.QtWidgets import QSplitter
        from control_vision.app import main_window as mw
        window = self.window
        # The 800px minimum is below 1100, where the sidebar goes compact (48px); docs/DESIGN.md "Responsive".
        self.assertLess(window.minimumWidth(), mw.SIDEBAR_COMPACT_BELOW)
        content = window.minimumWidth() - 48 - 2 * 24
        splitter = next(s for s in window.findChildren(QSplitter) if s.indexOf(window.canvas) >= 0)
        preview = window.canvas.minimumWidth() + splitter.handleWidth() + window.field_map.minimumWidth() + 2 * 16
        # At the minimum the setup checklist and the preview stack, each at the full width.
        self.assertLessEqual(max(mw.SETUP_WIDTH, preview), content)
        self.assertLessEqual(window.minimumWidth(), window.width())

    def test_navigation_to_a_disabled_tab_is_refused(self):
        window = self.window
        window.tabs.setCurrentIndex(1)
        window._set_results_enabled(False)
        window._go_to_tab(3)
        self.assertEqual(window.tabs.currentIndex(), 1)
        # A disabled row takes no clicks; even a programmatic click is refused and the selection stays put.
        self.assertFalse(window.nav_items[3].isEnabled())
        window.nav_items[3].click()
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertEqual(window.current_nav_key(), 1)

    def test_flagged_events_are_counted_and_tinted_as_pending(self):
        from control_vision.app import theme
        event = self.db.add_scoring_event(self.robot, 40.0)
        self.db.set_analysis_status(self.video, "ready")
        self.attach()
        self.window._set_results_enabled(True)
        self.window.refresh_result_tables()
        self.assertEqual(self.window.review_table.rowCount(), 1)
        self.assertEqual(self.window.review_table.item(0, 0).data(0x0100), event)
        # The count is an amber pill on a normal row; the row's label stays "Review queue".
        self.assertEqual(self.window.nav_badge_text(3), "1")
        self.assertEqual(self.window.nav_items[3].text(), "Review queue")
        status = self.window.review_table.item(0, 7)
        self.assertIn("Needs review", status.text())
        tokens = self.window._tokens
        self.assertEqual(status.background().color().name().lower(), theme.review_tint(tokens))
        # Switching theme re-tints the rows without rebuilding them.
        with patch.object(theme, "save_mode") as saved:
            other = "dark" if tokens is theme.LIGHT else "light"
            self.window.theme_combo.setCurrentIndex(self.window.theme_combo.findData(other))
        saved.assert_called_once_with(other)
        self.assertEqual(status.background().color().name().lower(),
                         theme.review_tint(theme.resolve_tokens(other)))
        self.assertEqual(self.app.property("control_vision_theme"), other)

    def test_review_controls_keep_labels_mnemonics_and_accessible_names(self):
        from PySide6.QtWidgets import QLabel
        window = self.window
        buddies = {label.buddy(): label.text() for label in window.findChildren(QLabel) if label.buddy() is not None}
        for widget in (window.review_type, window.review_robot, window.review_points, window.review_alliance,
                       window.review_confidence, window.match_type_combo, window.ruling_combo, window.theme_combo):
            self.assertIn("&", buddies.get(widget, ""), widget.accessibleName())
            self.assertTrue(widget.accessibleName())
        self.assertEqual(window.match_type_combo.accessibleName(), "Match type")

    def test_workflow_panel_follows_setup_progress(self):
        window = self.window
        number, state = window._step_widgets["calibrate"]
        self.assertEqual(number.property("state"), "todo")
        self.attach()
        window.video_path = Path("Q1.mp4")
        window.corners = [[0, 0], [1, 0]]
        window.refresh_home()
        self.assertEqual(number.property("state"), "current")
        self.assertIn("2/4", state.text())
        self.assertEqual(window.breadcrumb_parts()[:2], ["event", "Q1"])

    def test_pending_referee_ruling_and_ocr_proposal_use_the_pending_tone(self):
        self.db.set_match_type(self.video, "playoff")
        self.db.set_match_ruling(self.video, "playoff", playoff_disqualified={"red", "blue"})
        self.db.set_analysis_status(self.video, "ready")
        self.attach()
        self.window._set_results_enabled(True)
        self.window.load_match_ruling()
        self.window.update_score_comparison()
        self.assertIn("PENDING REFEREE RULING", self.window.ruling_status.text())
        self.assertEqual(self.window.ruling_status.property("tone"), "pending")
        with patch.object(self.window, "current_scoreboard", side_effect=ValueError("invalid stored ruling")):
            self.window.update_score_comparison()
        self.assertEqual(self.window.ruling_status.text(), "invalid stored ruling")
        self.assertEqual(self.window.ruling_status.property("tone"), "danger")
        self.window.show_scoreboard_ocr({"frames_sampled": 5, "red": {"value": 40, "confidence": 0.9},
                                         "blue": {"value": 30, "confidence": 0.9}})
        self.assertEqual(self.window.scoreboard_ocr_status.property("tone"), "pending")
        self.assertTrue(self.window.use_ocr_btn.isEnabled())
        self.window.show_scoreboard_ocr(None)
        self.assertEqual(self.window.scoreboard_ocr_status.property("tone"), "info")
        self.assertFalse(self.window.use_ocr_btn.isEnabled())

    def test_setup_messages_after_a_failure_do_not_keep_the_failure_tone(self):
        window = self.window
        window.processing_failed("model failed")
        self.assertEqual(window.progress_label.property("tone"), "danger")
        self.attach()
        window.video_path = Path("Q1.mp4")
        window._mode = "corner"
        window.corners = [[0, 0], [100, 0], [100, 100]]
        with patch("control_vision.app.main_window.cv2.VideoCapture") as capture:
            capture.return_value.read.return_value = (False, None)
            window.canvas_click(0, 100)
        self.assertIn("Calibration saved", window.progress_label.text())
        self.assertEqual(window.progress_label.property("tone"), "info")
        window._mode = "corner"
        window.corners = [[0, 0], [1, 0], [2, 0]]
        with patch("control_vision.app.main_window.cv2.VideoCapture") as capture, \
                patch("control_vision.app.main_window.QMessageBox.warning"):
            capture.return_value.read.return_value = (False, None)
            window.canvas_click(3, 0)
        self.assertIn("Calibration not saved", window.progress_label.text())
        self.assertEqual(window.progress_label.property("tone"), "danger")

    def test_failed_project_switch_shows_no_project_or_video(self):
        from control_vision.app import main_window as mw
        window = self.window
        self.attach()
        window.video_path = Path("Q1.mp4")
        window.refresh_home()
        self.assertEqual(window.breadcrumb_parts()[0], "event")
        window.db = ProjectDatabase(self.db.path)  # the window closes its own handle
        with patch.object(mw.QFileDialog, "getOpenFileName", return_value=("missing.sqlite", "")), \
                patch.object(mw, "ProjectDatabase", side_effect=OSError("disk unavailable")), \
                patch.object(mw.QMessageBox, "critical") as critical:
            window.open_project()
        critical.assert_called_once()
        self.assertIsNone(window.db)
        self.assertIsNone(window.project_id)
        self.assertIsNone(window.video_path)
        self.assertEqual(window.breadcrumb_parts()[0], "No project open")
        self.assertEqual(len(window.breadcrumb_parts()), 2)  # no match part either
        self.assertEqual(window._step_widgets["video"][0].property("state"), "current")
        self.assertIn("Could not open project", window.progress_label.text())
        self.assertEqual(window.progress_label.property("tone"), "danger")

    def test_loading_a_video_whose_analysis_did_not_finish_shows_an_error(self):
        from control_vision.app import main_window as mw
        import numpy as np
        window = self.window
        self.attach()
        Path(self.db.path.parent / "Q1.mp4").write_bytes(b"")
        self.db.connection.execute("UPDATE videos SET path=? WHERE id=?", (str(self.db.path.parent / "Q1.mp4"), self.video))
        self.db.connection.commit()
        frame = np.zeros((72, 128, 3), dtype=np.uint8)
        for status, tone in (("failed", "danger"), ("running", "danger"), ("unprocessed", "info")):
            self.db.set_analysis_status(self.video, status)
            with patch.object(mw, "probe_video", return_value=dict(META, warnings=[])), \
                    patch.object(mw.cv2, "VideoCapture") as capture:
                capture.return_value.read.return_value = (True, frame)
                window.load_saved_video_id(self.video)
            self.assertEqual(window.progress_label.property("tone"), tone, status)

    def test_progress_bar_shows_only_while_processing(self):
        from control_vision.app import main_window as mw
        window = self.window
        self.assertTrue(window.status_progress.isHidden())
        self.assertIsNone(window.nav_badge_text(1))
        self.attach()
        window.video_path = Path("Q1.mp4")
        window.corners = [[0, 0], [100, 0], [100, 100], [0, 100]]
        window.seed_points = [(self.robot, 10, 10)]
        window.tracking_mode.setCurrentIndex(window.tracking_mode.findData("seeded_optical_flow"))
        # Start a run without a real worker thread; process() itself must show the bar.
        with patch.object(mw, "ProcessingWorker"), patch.object(mw, "QThread") as thread:
            window.process()
        self.addCleanup(lambda: [handler.close() for handler in window.logger.handlers])
        thread.return_value.start.assert_called_once()
        self.assertFalse(window.status_progress.isHidden())
        self.assertIs(window.status_progress.parent(), window.titleBar)  # no status bar: it is in the title bar
        self.assertEqual(window.status_progress.value(), 0)
        self.assertEqual(window.nav_badge_text(1), "1")  # the neutral count pill on Set up and process
        self.assertEqual(window._step_widgets["process"][0].property("state"), "running")
        window.show_progress("Tracking", 42.4, "frame 10")
        self.assertEqual(window.status_progress.value(), 42)
        self.assertIn("42%", window._step_widgets["process"][1].text())
        window.processing_failed("Processing was cancelled.")
        self.assertTrue(window.status_progress.isHidden())
        self.assertIsNone(window.nav_badge_text(1))
        self.assertEqual(window.progress_label.property("tone"), "danger")


class FluentShellTests(unittest.TestCase):
    """Phase 2 of docs/DESIGN.md: FluentWindow, NavigationInterface with groups and Lucide icons, the title bar."""

    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        from control_vision.app import main_window as mw
        self.mw = mw
        self.window = mw.MainWindow()

    def tearDown(self):
        self.window.db = None
        close_window(self.window)

    def test_the_window_is_a_fluent_window_with_no_status_bar(self):
        from qfluentwidgets import FluentWindow
        from control_vision.ui import tokens
        from control_vision.ui.shell import VisionTitleBar
        window = self.window
        self.assertIsInstance(window, FluentWindow)
        self.assertFalse(hasattr(window, "statusBar"))
        self.assertIsInstance(window.titleBar, VisionTitleBar)
        self.assertEqual(window.titleBar.height(), tokens.SIZE["title_bar"])
        self.assertFalse(window.isMicaEffectEnabled())
        # The window paints bg itself: Light's bg, and the active dark palette's bg (Dark or Dim).
        self.assertEqual(window._lightBackgroundColor.name(), tokens.LIGHT.bg)
        self.assertIn(window._darkBackgroundColor.name(), (tokens.DARK.bg, tokens.DIM.bg))

    def test_sidebar_groups_items_and_icons_follow_the_spec(self):
        from control_vision.ui import tokens
        from control_vision.ui.icons import VisionIcon
        window, mw = self.window, self.mw
        # The main path, then one "Advanced" row that opens the expert pages (docs/DESIGN.md "Simple flow").
        self.assertEqual(window.nav_headers, [])
        self.assertEqual(window.advanced_toggle.text(), "Advanced")
        labels = [text for key, text, _ in mw.NAV_ENTRIES if key != "advanced"]
        self.assertEqual(labels[:7], ["Home", "Analyse video", "Match results", "Field map", "Record", "Projects",
                                      "BIOBUZZ rules"])
        self.assertEqual([item.text() for item in window.nav_items.values()], labels)
        self.assertNotIn("Current project", labels)  # it moved into the breadcrumb
        expected_icons = {mw.HOME_TAB: VisionIcon.HOUSE, mw.PROJECTS_TAB: VisionIcon.FOLDER_OPEN,
                          mw.IMPORT_TAB: VisionIcon.FILE_VIDEO, mw.SPLITTER_TAB: VisionIcon.SCISSORS,
                          mw.CALIBRATE_TAB: VisionIcon.SCAN, mw.IDENTITY_TAB: VisionIcon.BOT,
                          3: VisionIcon.FLAG, 4: VisionIcon.CHART_GANTT, 2: VisionIcon.REPEAT,
                          5: VisionIcon.CLAPPERBOARD, 6: VisionIcon.FILE_OUTPUT, mw.DATASETS_TAB: VisionIcon.DATABASE,
                          mw.MODELS_TAB: VisionIcon.BOX, mw.RULES_TAB: VisionIcon.BOOK_OPEN,
                          mw.ANALYZE_TAB: VisionIcon.SCAN_SEARCH, mw.RECORD_TAB: VisionIcon.VIDEO}
        for key, icon in expected_icons.items():
            self.assertIs(window.nav_items[key]._icon, icon, key)
        panel = window.navigationInterface.panel
        self.assertEqual(panel.expandWidth, tokens.SIZE["sidebar"])
        self.assertEqual(panel.minimumExpandWidth, mw.SIDEBAR_COMPACT_BELOW)
        self.assertFalse(panel.isCollapsed())  # expanded at the default window size
        self.assertFalse(panel.menuButton.isVisible() or panel.returnButton.isVisible())
        for item in window.nav_items.values():
            self.assertEqual(item.height(), tokens.SIZE["nav_item"])

    def test_ctrl_number_shortcuts_follow_the_sidebar_order(self):
        from PySide6.QtGui import QKeySequence, QShortcut
        window, mw = self.window, self.mw
        window._set_results_enabled(True)
        shortcuts = {shortcut.key().toString(QKeySequence.SequenceFormat.PortableText): shortcut
                     for shortcut in window.findChildren(QShortcut)}
        first_nine = [key for key, _, _ in mw.NAV_ENTRIES if key != "advanced"][:9]
        for number, key in enumerate(first_nine, start=1):
            shortcuts[f"Ctrl+{number}"].activated.emit()
            self.assertEqual(window.tabs.currentIndex(), key, number)
            self.assertEqual(window.current_nav_key(), key)
            self.assertIn(f"(Ctrl+{number})", window.nav_items[key].toolTip())
        for keys in ("Ctrl+K", "Ctrl+N", "Ctrl+O", "Ctrl+,", "F1"):
            self.assertIn(keys, shortcuts)

    def test_review_count_is_a_review_pill_not_a_recoloured_row(self):
        window = self.window
        window.events = [{"status": "flagged"} for _ in range(11)]  # a theme change recounts from the events
        window._set_review_badge(11)
        badge = window._nav_badges[3]
        self.assertEqual(badge.text(), "11")
        self.assertEqual(badge.property("tone"), "review")
        self.assertEqual(window.nav_items[3].text(), "Review queue")
        self.assertEqual(window.nav_items[3].accessibleName(), "Review queue, 11 waiting")
        # Re-styled from the palette on a theme change, still a review pill.
        window._theme_mode = "light"
        window._apply_theme()
        self.assertEqual(window._nav_badges[3].property("tone"), "review")
        self.assertIn(window._tokens.review_text, window._nav_badges[3].property("lightCustomQss"))
        window._set_review_badge(0)
        self.assertIsNone(window.nav_badge_text(3))
        self.assertEqual(window.nav_items[3].accessibleName(), "Review queue")

    def test_breadcrumb_names_project_match_and_page(self):
        window, mw = self.window, self.mw
        self.assertEqual(window.breadcrumb_parts(), ["No project open", "Home"])
        window._go_to_tab(mw.PROJECTS_TAB)
        self.assertEqual(window.breadcrumb_parts(), ["No project open", "Projects"])
        # With no project open, the project part goes Home; the parts after it come back.
        window.breadcrumb.setCurrentItem("project")
        self.assertEqual(window.tabs.currentIndex(), mw.HOME_TAB)
        self.assertEqual(window.breadcrumb_parts(), ["No project open", "Home"])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        db = ProjectDatabase(Path(folder.name) / "project.sqlite")
        self.addCleanup(db.close)
        window.db, window.project_id = db, db.add_project("Salk Meet")
        window._project_name = "Salk Meet"
        window.video_path = Path("Q-12.mp4")
        window._refresh_workflow()
        self.assertEqual(window.breadcrumb_parts(), ["Salk Meet", "Q-12", "Home"])
        window.breadcrumb.setCurrentItem("project")
        self.assertEqual(window.tabs.currentIndex(), 0)
        self.assertEqual(window.breadcrumb_parts(), ["Salk Meet", "Q-12", "Current project"])
        window.breadcrumb.setCurrentItem("match")
        self.assertEqual(window.tabs.currentIndex(), 1)

    def test_title_bar_pills_search_and_settings(self):
        from qfluentwidgets import SearchLineEdit, TransparentToolButton
        window, mw = self.window, self.mw
        self.assertEqual((window.top_model.label(), window.top_model.dot()), ("No model", "review"))
        window._refresh_top_bar()
        with patch.object(window, "db", create=True), patch.object(window, "project_id", 1):
            window.db.project_details.return_value = {"model_name": "cells-v6"}
            window.db.path = "x/control_vision.sqlite"
            window._refresh_top_bar()
        self.assertEqual((window.top_model.label(), window.top_model.value(), window.top_model.dot()),
                         ("Model", "cells-v6", "success"))
        window.top_model.clicked.emit()
        self.assertEqual(window.tabs.currentIndex(), mw.MODELS_TAB)
        self.assertEqual(window.top_scout.toolTip(), "Nothing leaves this computer")
        self.assertIsInstance(window.top_search, SearchLineEdit)
        self.assertEqual(window.top_search.width(), 240)
        self.assertEqual(window.top_search_hint.text(), "Ctrl K")
        window.top_search.setText("salk")
        self.assertTrue(window.top_search_hint.isHidden())
        window._search_projects()
        self.assertEqual(window.tabs.currentIndex(), mw.PROJECTS_TAB)
        self.assertEqual(window.projects_page.search.text(), "salk")
        self.assertIsInstance(window.settings_btn, TransparentToolButton)
        window.settings_btn.click()
        self.assertTrue(window.settings_dialog.isVisible())
        window.settings_dialog.reject()
        # Every title-bar widget lives in the title bar; Rules moved to the sidebar's Reference group.
        for widget in (window.breadcrumb, window.top_model, window.top_scout, window.top_search,
                       window.settings_btn, window.status_progress):
            self.assertIs(widget.window(), window)
            self.assertTrue(window.titleBar.isAncestorOf(widget))
        self.assertIn(mw.RULES_TAB, window.nav_items)

    def test_messages_go_to_a_toast_not_a_status_bar(self):
        from qfluentwidgets import InfoBar
        window = self.window
        window.notify("Saved zone 'pickup'.")
        self.assertEqual(window.last_message, "Saved zone 'pickup'.")
        self.assertIsNone(window._toast)  # nothing is shown on a hidden window
        window.show()
        window.notify("Click corner 1 of 4", "info")
        self.assertIsInstance(window._toast, InfoBar)
        self.assertEqual(window._toast.duration, 4000)
        window.notify("Could not save.", "danger")
        self.assertEqual(window._toast.duration, -1)  # errors stay until dismissed

    def test_sidebar_goes_compact_below_1100px(self):
        # Hand the sidebar the resize it would see below 1100px (the window itself can go down to 800).
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QResizeEvent
        from PySide6.QtTest import QTest
        window, mw = self.window, self.mw
        window.show()
        QTest.qWait(50)
        panel = window.navigationInterface.panel
        self.assertFalse(panel.isCollapsed())
        panel.eventFilter(window, QResizeEvent(QSize(mw.SIDEBAR_COMPACT_BELOW - 1, 800), window.size()))
        QTest.qWait(400)
        self.assertTrue(panel.isCollapsed())
        self.assertTrue(all(item.width() == 40 for item in window.nav_items.values()))
        panel.eventFilter(window, QResizeEvent(QSize(mw.SIDEBAR_COMPACT_BELOW, 800), window.size()))
        QTest.qWait(400)
        self.assertFalse(panel.isCollapsed())


if __name__ == "__main__":
    unittest.main()
