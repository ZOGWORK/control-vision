"""Robots by alliance, team numbers optional (docs/DESIGN.md "Robots"): labels from the bumper alliance, the user's
alliance fix and team numbers kept with the video, shown in the tables, Field map and the CSV export."""
import csv
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubCells, StubDetector, write_video  # noqa: E402


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def result_with(robots: dict, shots=(), source="estimate") -> dict:
    """A minimal analysis result: ``robots`` {slot: alliance}; ``shots`` [(slot, outcome)]."""
    shot_list = [{"t": 1.0 + i, "t_end": 1.5 + i, "robot": slot, "alliance": robots.get(slot), "ball": "pollen",
                  "outcome": outcome, "launch": [10, 10], "end": [20, 5], "path": [[1.0 + i, 10, 10]]}
                 for i, (slot, outcome) in enumerate(shots)]
    stats = {slot: {"alliance": a, "seen_s": 5.0, "shots": sum(1 for s, _ in shots if s == slot),
                    "made": sum(1 for s, o in shots if s == slot and o == "made"),
                    "missed": sum(1 for s, o in shots if s == slot and o == "missed"), "tips": 0, "intakes": 0,
                    "accuracy": None} for slot, a in robots.items()}
    for slot in ("R1", "R2", "B1", "B2"):   # slots the video never filled
        stats.setdefault(slot, {"alliance": "red" if slot[0] == "R" else "blue", "seen_s": 0.0, "shots": 0,
                                "made": 0, "missed": 0, "tips": 0, "intakes": 0, "accuracy": None})
    from control_vision.analytics.run import estimate_points
    timeline = {a: estimate_points(shot_list, [], a) for a in ("red", "blue")}
    return {"version": 1, "video_name": "match.mp4", "shots": shot_list, "tips": [], "robots": stats,
            "score_source": source, "timeline": timeline,
            "score": {a: (timeline[a][-1][1] if timeline[a] else 0) for a in ("red", "blue")},
            "window": [0, 10], "size": [320, 180]}


class LabelTests(unittest.TestCase):
    def test_labels_come_from_the_alliance(self):
        from control_vision.app import robots
        result = result_with({"R1": "red", "R2": "red", "B1": "blue", "B2": "blue"})
        self.assertEqual(robots.labels(result), {"R1": "Red 1", "R2": "Red 2", "B1": "Blue 1", "B2": "Blue 2"})
        self.assertEqual(robots.found_text(result), "2 red robots, 2 blue robots")
        self.assertTrue(robots.is_full_match(result))
        info = {"R2": {"team": "27305"}}
        self.assertEqual(robots.labels(result, info)["R2"], "Red 2 · 27305")
        self.assertEqual(robots.labels(result, info, with_team=False)["R2"], "Red 2")

    def test_one_robot_and_three_robots(self):
        from control_vision.app import robots
        one = result_with({"B1": "blue"})
        self.assertEqual(robots.labels(one), {"B1": "Robot 1"})   # one colour only: a practice video, no error
        self.assertEqual(robots.found_text(one), "1 blue robot")
        self.assertFalse(robots.is_full_match(one))
        practice = result_with({"R1": "red", "R2": "red"})
        self.assertEqual(robots.labels(practice), {"R1": "Robot 1", "R2": "Robot 2"})
        three = result_with({"R1": "red", "R2": "red", "B1": "blue"})
        self.assertEqual(robots.labels(three), {"R1": "Red 1", "R2": "Red 2", "B1": "Blue 1"})
        self.assertEqual(robots.found_text(three), "2 red robots, 1 blue robot")
        self.assertFalse(robots.is_full_match(three))
        self.assertEqual(robots.found_text(result_with({})), "No robots seen")

    def test_the_alliance_toggle_recomputes_totals(self):
        from control_vision.analytics.run import summary
        from control_vision.app import robots
        # A mis-coloured track: three "red" robots, one of them really blue.
        result = result_with({"R1": "red", "R2": "red", "B1": "blue", "B2": "red"},
                             shots=[("R1", "made"), ("B2", "made"), ("B2", "missed"), ("B1", "made")])
        self.assertEqual(result["score"], {"red": 4, "blue": 2})
        self.assertEqual(robots.found_text(result), "3 red robots, 1 blue robot")
        shown = robots.apply_robot_info(result, {"B2": {"alliance": "blue"}})
        self.assertEqual(shown["score"], {"red": 2, "blue": 4})
        self.assertEqual(summary(shown)["blue"]["shots"], 3)
        self.assertEqual(shown["robot_labels"], {"R1": "Red 1", "R2": "Red 2", "B1": "Blue 1", "B2": "Blue 2"})
        self.assertEqual(result["score"], {"red": 4, "blue": 2})   # the saved result is not changed
        # A score read from the overlay stays as read; the shots still follow their robot.
        read = dict(result_with({"R1": "red", "B1": "red"}, shots=[("B1", "made")], source="overlay"),
                    score={"red": 30, "blue": 12})
        shown = robots.apply_robot_info(read, {"B1": {"alliance": "blue"}})
        self.assertEqual(shown["score"], {"red": 30, "blue": 12})
        self.assertEqual(shown["shots"][0]["alliance"], "blue")

    def test_info_is_saved_beside_the_result_and_cleaned(self):
        from control_vision.app import robots
        with tempfile.TemporaryDirectory() as folder:
            result_file = Path(folder) / "analysis" / "video-7.json"
            self.assertEqual(robots.load_info(result_file), {})
            robots.save_info(result_file, {"R1": {"team": "27305", "alliance": "blue"}, "B1": {"alliance": "pink"}})
            self.assertEqual(robots.info_path(result_file).name, "video-7-robots.json")
            self.assertEqual(robots.load_info(result_file), {"R1": {"team": "27305", "alliance": "blue"}})
        self.assertEqual(robots.clean_team(" #27 305 "), "27305")


class SnapshotTests(unittest.TestCase):
    def test_the_largest_sharpest_moments_are_kept_apart(self):
        import numpy as np
        from control_vision.analytics.snapshots import RobotSnapshots

        class Slot:
            def __init__(self, name, box, t):
                self.name, self.box, self.last_t = name, np.array(box, float), t

        rng = np.random.default_rng(1)
        snaps = RobotSnapshots(keep=3)
        for k in range(40):
            t = k * 0.5
            frame = rng.integers(0, 255, (180, 320, 3), dtype=np.uint8)
            size = 20 + k   # the robot comes closer
            snaps.offer(t, frame, [Slot("R1", [10, 10, 10 + size, 10 + size], t)])
        out = snaps.export()["R1"]
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["t"], 19.5)                      # the largest
        times = sorted(item["t"] for item in out)
        self.assertTrue(all(b - a >= 1.5 for a, b in zip(times, times[1:])))
        self.assertTrue(out[0]["jpg"])


class RobotCardWindowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.video = write_video(self.folder / "practice.mp4")
        for name, value in (("CONTROL_VISION_CONFIG_DIR", self.folder / "config"),
                            ("CONTROL_VISION_SETTINGS", self.folder / "settings.ini"),
                            ("CONTROL_VISION_MODELS_DIR", self.folder / "models")):
            old = os.environ.get(name)
            os.environ[name] = str(value)
            self.addCleanup(lambda name=name, old=old: os.environ.pop(name) if old is None
                            else os.environ.__setitem__(name, old))
        self.app = qt_app()
        from control_vision.app import main_window as mw
        from control_vision.storage.database import ProjectDatabase
        self.mw = mw
        db = ProjectDatabase(self.folder / "project.sqlite")
        db.add_project("Practice")
        db.close()
        self.window = mw.MainWindow()
        self.addCleanup(self.close)
        self.assertTrue(self.window._open_project_file(self.folder / "project.sqlite"))

    def close(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        if self.window.db:
            self.window.db.close()
            self.window.db = None
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def analyse(self):
        from PySide6.QtTest import QTest
        window = self.window
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells(hit=False)})  # R1 shoots, misses
        end = time.monotonic() + 30
        while window._analysis_active and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertFalse(window._analysis_active)
        QTest.qWait(50)

    def test_a_team_number_is_saved_reloaded_and_shown_everywhere(self):
        window = self.window
        video_id = window.add_analysis_video(self.video)
        self.analyse()
        view = window.results_page.analysis
        cards = view.robot_cards
        self.assertEqual(list(cards.cards), ["R1"])
        card = cards.cards["R1"]
        self.assertEqual(card.title.text(), "Robot 1")             # one red robot only: no error, no warning
        self.assertEqual(cards.found.text(), "1 red robot")
        self.assertTrue(card.red_btn.isChecked())
        self.assertFalse(card.photo.pixmap().isNull())             # a snapshot of the robot
        self.assertEqual(view.shots_table.item(0, 1).text(), "Robot 1")
        # Type a team number: saved with the video, shown in both tables, Field map and the export.
        card.team.setText("27305")
        card.team.editingFinished.emit()
        saved = self.folder / "analysis" / f"video-{video_id}-robots.json"
        self.assertTrue(saved.is_file())
        self.assertEqual(view.shots_table.item(0, 1).text(), "Robot 1 · 27305")
        self.assertEqual(view.robots_table.item(0, 0).text(), "Robot 1 · 27305")
        window._go_to_tab(self.mw.FIELD_MAP_TAB)
        self.assertIn("Robot 1 · 27305", window.field_map_page.robots_line.text())
        shots_csv, robots_csv = window.export_analysis_csv(self.folder / "exports")
        with open(shots_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual((rows[0]["robot"], rows[0]["team"]), ("Robot 1", "27305"))
        with open(robots_csv, encoding="utf-8") as f:
            self.assertEqual(list(csv.DictReader(f))[0]["team"], "27305")
        # Reloaded later, and kept when the same video is analysed again.
        window.reset_video_state()
        self.assertEqual(window.robot_info, {})
        window.load_saved_video_id(video_id)
        self.assertEqual(window.robot_info, {"R1": {"alliance": "red", "team": "27305"}})
        self.analyse()
        self.assertEqual(window.results_page.analysis.shots_table.item(0, 1).text(), "Robot 1 · 27305")

    def test_the_alliance_toggle_on_a_card_moves_the_shots(self):
        window = self.window
        window.add_analysis_video(self.video)
        self.analyse()
        view = window.results_page.analysis
        red_before = view.red.score.text() if hasattr(view.red, "score") else None
        card = view.robot_cards.cards["R1"]
        card.blue_btn.click()
        self.assertEqual(window.robot_info["R1"]["alliance"], "blue")
        shown = window.shown_analysis()
        self.assertTrue(all(shot["alliance"] == "blue" for shot in shown["shots"] if shot["robot"] == "R1"))
        self.assertEqual(view.robot_cards.found.text(), "1 blue robot")
        self.assertEqual(view.shots_table.item(0, 2).text().lower(), "blue")
        del red_before


if __name__ == "__main__":
    unittest.main()
