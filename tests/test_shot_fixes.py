"""Fixing a shot on Match results (docs/DESIGN.md "Shot fixes"): made or missed, or another robot, kept with the
video, counted everywhere (KPIs, by-robot table, estimated score, CSV), and undone."""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_robots  # noqa: E402
from test_robots import qt_app, result_with  # noqa: E402


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self.result = result_with({"R1": "red", "B1": "blue"}, [("R1", "made"), ("R1", "missed"), ("B1", "unknown")])

    def test_no_fixes_changes_nothing(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        self.assertIs(apply_shot_fixes(self.result, {}), self.result)
        self.assertIsNone(apply_shot_fixes(None, {"1.00": {"outcome": "made"}}))

    def test_an_outcome_fix_recounts_the_robot_and_the_estimate(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        shown = apply_shot_fixes(self.result, {"2.00": {"outcome": "made"}})
        shot = shown["shots"][1]
        self.assertEqual(shot["outcome"], "made")
        self.assertTrue(shot["fixed"])
        self.assertEqual(shot["found"], {"outcome": "missed", "robot": "R1"})
        self.assertEqual((shown["robots"]["R1"]["made"], shown["robots"]["R1"]["missed"]), (2, 0))
        self.assertEqual(shown["robots"]["R1"]["accuracy"], 1.0)
        self.assertEqual(shown["score"]["red"], 4)          # 2 made shots, 2 points each
        self.assertEqual(shown["shots_fixed"], 1)
        self.assertEqual(self.result["shots"][1]["outcome"], "missed")   # the saved result is untouched

    def test_a_robot_fix_moves_the_shot_to_the_other_alliance(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        shown = apply_shot_fixes(self.result, {"1.00": {"robot": "B1"}})
        self.assertEqual((shown["shots"][0]["robot"], shown["shots"][0]["alliance"]), ("B1", "blue"))
        self.assertEqual((shown["score"]["red"], shown["score"]["blue"]), (0, 2))
        self.assertEqual(shown["robots"]["B1"]["shots"], 2)
        self.assertEqual(shown["robots"]["R1"]["shots"], 1)

    def test_robot_not_seen_and_unknown_robots(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        shown = apply_shot_fixes(self.result, {"1.00": {"robot": ""}, "2.00": {"robot": "Z9"}})
        self.assertIsNone(shown["shots"][0]["robot"])
        self.assertEqual(shown["shots"][0]["alliance"], "red")   # an alliance-only shot keeps its alliance
        self.assertEqual(shown["shots"][1]["robot"], "R1")        # a slot the result doesn't have is ignored
        self.assertNotIn("fixed", shown["shots"][1])

    def test_an_overlay_score_stays_as_read(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        result = result_with({"R1": "red"}, [("R1", "missed")], source="overlay")
        result["score"] = {"red": 31, "blue": 6}
        shown = apply_shot_fixes(result, {"1.00": {"outcome": "made"}})
        self.assertEqual(shown["score"], {"red": 31, "blue": 6})
        self.assertEqual(shown["robots"]["R1"]["made"], 1)

    def test_set_fix_drops_what_matches_the_analysis(self):
        from control_vision.app.shot_fixes import set_fix
        shot = self.result["shots"][1]
        fixes = set_fix({}, shot, shot, outcome="made")
        self.assertEqual(fixes, {"2.00": {"outcome": "made"}})
        fixes = set_fix(fixes, shot, shot, robot="B1")
        self.assertEqual(fixes, {"2.00": {"outcome": "made", "robot": "B1"}})
        fixes = set_fix(fixes, shot, shot, outcome="missed", robot="R1")   # both back to what was found
        self.assertEqual(fixes, {})

    def test_saved_and_loaded_and_bad_files(self):
        from control_vision.app.shot_fixes import fixes_path, load_fixes, save_fixes
        with tempfile.TemporaryDirectory() as folder:
            result_file = Path(folder) / "analysis" / "video-3.json"
            self.assertEqual(load_fixes(result_file), {})
            save_fixes(result_file, {"2.00": {"outcome": "made", "robot": "B1", "extra": 1}})
            self.assertEqual(fixes_path(result_file).name, "video-3-shots.json")
            self.assertEqual(load_fixes(result_file), {"2.00": {"outcome": "made", "robot": "B1"}})
            fixes_path(result_file).write_text('{"shots": {"1.00": {"outcome": "sideways"}}}', encoding="utf-8")
            self.assertEqual(load_fixes(result_file), {})
            fixes_path(result_file).write_text("not json", encoding="utf-8")
            self.assertEqual(load_fixes(result_file), {})


class ViewTests(unittest.TestCase):
    def setUp(self):
        qt_app()
        from control_vision.app.pages.analysis import AnalysisResultsView
        self.view = AnalysisResultsView()
        self.result = result_with({"R1": "red", "B1": "blue"}, [("R1", "made"), ("R1", "missed")])
        self.view.show_result(dict(self.result, robot_labels={"R1": "Red 1", "B1": "Blue 1"}))
        self.fixes = []
        self.view.shot_fix.connect(lambda i, change: self.fixes.append((i, change)))

    def test_the_fix_row_shows_for_a_chosen_shot(self):
        view = self.view
        self.assertTrue(view.fix_row.isHidden())
        view.shots_table.selectRow(1)
        self.assertFalse(view.fix_row.isHidden())
        self.assertTrue(view.fix_made.isEnabled())
        self.assertFalse(view.fix_missed.isEnabled())   # it is already a miss
        self.assertEqual(view.fix_robot.currentText(), "Shot by Red 1")
        self.assertEqual([view.fix_robot.itemText(i) for i in range(view.fix_robot.count())],
                         ["Robot not seen", "Shot by Red 1", "Shot by Blue 1"])
        self.assertTrue(view.fix_undo.isHidden())
        view.fix_made.click()
        view.fix_robot.setCurrentIndex(2)
        view.fix_robot.activated.emit(2)
        self.assertEqual(self.fixes, [(1, {"outcome": "made"}), (1, {"robot": "B1"})])

    def test_keys_on_the_shots_table(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        view = self.view
        view.resize(1200, 900)
        view.show()
        view.shots_table.setFocus()
        view.shots_table.selectRow(0)
        QTest.keyClick(view.shots_table, Qt.Key.Key_X)
        QTest.keyClick(view.shots_table, Qt.Key.Key_M)   # already made: nothing to send
        QTest.keyClick(view.shots_table, Qt.Key.Key_U)   # not fixed: nothing to undo
        self.assertEqual(self.fixes, [(0, {"outcome": "missed"})])

    def test_a_fixed_shot_is_marked_and_stays_chosen(self):
        from control_vision.app.shot_fixes import apply_shot_fixes
        view = self.view
        view.shots_table.selectRow(1)
        shown = apply_shot_fixes(self.result, {"2.00": {"outcome": "made"}})
        view.show_result(dict(shown, robot_labels={"R1": "Red 1", "B1": "Blue 1"}))
        self.assertEqual(view.shots_table.item(1, 4).text(), "Made · fixed")
        self.assertIn("The analysis found: missed, Red 1", view.shots_table.item(1, 4).toolTip())
        self.assertEqual(view._selected, 1)                 # the same shot stays chosen after the refresh
        self.assertFalse(view.fix_undo.isHidden())
        self.assertEqual(view.fix_label.text(), "Fixed by you.")
        self.assertEqual(view.kpi_made.value.text(), "2")
        self.assertIn("You fixed 1 shot", view.source_note.text())


class WindowTests(test_robots.RobotCardWindowTests):
    """The whole path in the window: fix, saved with the video, counted, exported, reloaded, undone."""

    def test_a_team_number_is_saved_reloaded_and_shown_everywhere(self):   # covered in test_robots
        pass

    def test_the_alliance_toggle_on_a_card_moves_the_shots(self):          # covered in test_robots
        pass

    def test_a_fix_is_saved_counted_exported_reloaded_and_undone(self):
        window = self.window
        video_id = window.add_analysis_video(self.video)
        self.analyse()                                       # the stub's one shot: R1, missed
        view = window.results_page.analysis
        self.assertEqual(view.shots_table.item(0, 4).text(), "Missed")
        view.shots_table.selectRow(0)
        view.fix_made.click()
        saved = self.folder / "analysis" / f"video-{video_id}-shots.json"
        self.assertTrue(saved.is_file())
        self.assertEqual(view.shots_table.item(0, 4).text(), "Made · fixed")
        self.assertEqual(view.robots_table.item(0, 3).text(), "1")   # Made
        shown = window.shown_analysis()
        self.assertEqual(shown["score"]["red"], 2)
        shots_csv, _ = window.export_analysis_csv(self.folder / "exports")
        with open(shots_csv, encoding="utf-8") as f:
            self.assertEqual(list(csv.DictReader(f))[0]["result"], "made")
        # Reloaded later, and kept when the same video is analysed again.
        window.reset_video_state()
        self.assertEqual(window.shot_fixes, {})
        window.load_saved_video_id(video_id)
        self.assertEqual(len(window.shot_fixes), 1)
        self.analyse()
        view = window.results_page.analysis
        self.assertEqual(view.shots_table.item(0, 4).text(), "Made · fixed")
        # Undo: back to what the analysis found.
        view.shots_table.selectRow(0)
        view.fix_undo.click()
        self.assertEqual(window.shot_fixes, {})
        self.assertEqual(view.shots_table.item(0, 4).text(), "Missed")
        self.assertEqual(window.shown_analysis()["score"]["red"], 0)


if __name__ == "__main__":
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    unittest.main()
