"""The live tracking picture on Analyse video: drawn from the analysis as it runs, throttled, shown on the page.

Stub models and a tiny synthetic clip (tests/analysis_fixtures.py): no weights, GPU or network."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubDetector, write_video  # noqa: E402


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def detections(t=1.0):
    from control_vision.analytics.detect import POLLEN, ROBOT, FrameDetections
    return FrameDetections(index=30, t=t, boxes=np.array([[100, 100, 300, 260], [500, 400, 520, 420]], np.float32),
                           scores=np.array([0.9, 0.8], np.float32), classes=np.array([ROBOT, POLLEN], np.int16))


class DrawingTests(unittest.TestCase):
    def test_robot_labels_name_the_alliance(self):
        from control_vision.analytics.live_view import BLUE, GREY, RED, robot_label
        self.assertEqual(robot_label("R1"), ("Red 1", RED))
        self.assertEqual(robot_label("B2"), ("Blue 2", BLUE))
        self.assertEqual(robot_label(None), ("Robot", GREY))

    def test_picture_is_shrunk_drawn_on_and_leaves_the_frame_alone(self):
        from control_vision.analytics.engine import BallTrack
        from control_vision.analytics.live_view import RED, draw_live
        frame = np.zeros((1080, 1920, 3), np.uint8)
        ball = BallTrack(0, pts=[(0.8, 400, 500, 20, 0.8, 1), (1.0, 510, 410, 20, 0.8, 1)], cls_votes={1: 2})
        img = draw_live(frame, detections(), {0: "R1"}, [ball], shots=2, width=960)
        self.assertEqual(img.shape, (540, 960, 3))
        self.assertFalse(frame.any(), "the analysed frame must not be drawn on")
        corner = img[48:53, 55].astype(int)   # the bracket on the robot box's top-left corner (50, 50 at half size)
        self.assertLess(np.abs(corner - np.array(RED)).sum(axis=1).min(), 30)
        self.assertFalse(img[75, 100].any(), "no full box: the middle of the top edge stays clear")
        self.assertTrue(img[200:215, 250:258].any(), "the ball's trail is drawn")

    def test_a_recent_shot_is_drawn_as_an_arc_from_its_release_point(self):
        from control_vision.analytics.annotate import MADE
        from control_vision.analytics.live_view import draw_live
        flight = {"t": 0.2, "t_end": 0.9, "alliance": "blue", "outcome": "made", "launch": [200, 800],
                  "end": [1200, 300], "path": [[0.2, 200, 800], [0.5, 700, 200], [0.9, 1200, 300]]}
        img = draw_live(np.zeros((1080, 1920, 3), np.uint8), detections(), {}, flights=[flight], width=960)
        arc = img[95:115, 340:360].reshape(-1, 3).astype(int)   # along the line from (350, 100) at half size
        self.assertLess(np.abs(arc - np.array(MADE)).sum(axis=1).min(), 60, "made arcs are green")
        self.assertTrue(img[398:402, 98:102].any(), "the release point is marked")

    def test_small_frames_are_not_enlarged(self):
        from control_vision.analytics.live_view import draw_live
        img = draw_live(np.zeros((360, 640, 3), np.uint8), detections(), {}, width=960)
        self.assertEqual(img.shape, (360, 640, 3))


class ThrottleTests(unittest.TestCase):
    def test_draws_at_most_the_set_rate(self):
        from control_vision.analytics.live_view import LivePreview
        now = [0.0]
        got = []
        live = LivePreview(got.append, fps=10, clock=lambda: now[0])
        frame = np.zeros((360, 640, 3), np.uint8)
        for _ in range(30):   # 30 frames in 0.3 s
            live(frame, detections(), {}, None)
            now[0] += 0.01
        self.assertEqual(len(got), 3)


class PipelineTests(unittest.TestCase):
    def test_analysis_hands_each_analysed_frame_to_the_preview(self):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with tempfile.TemporaryDirectory() as folder:
            video = write_video(Path(folder) / "practice.mp4")
            seen = []
            result = analyze_video(video, AnalysisOptions(), detector=StubDetector(),
                                   preview=lambda frame, d, taken, an: seen.append((frame.shape, d.t, an)))
        self.assertEqual(len(seen), result["frames_analysed"])
        self.assertTrue(all(an is not None for *_, an in seen))
        self.assertEqual([t for _, t, _ in seen], sorted(t for _, t, _ in seen))


class PageTests(unittest.TestCase):
    def test_live_card_shows_with_the_first_picture_and_clears_on_the_next_run(self):
        qt_app()
        from PySide6.QtGui import QImage
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        image = QImage(64, 36, QImage.Format.Format_RGB888)
        page.set_live_frame(image)
        self.assertTrue(page.live_card.isHidden(), "no picture outside a run")
        page.set_running(True)
        self.assertTrue(page.live_card.isHidden(), "hidden until the first picture")
        page.set_live_frame(image)
        self.assertFalse(page.live_card.isHidden())
        self.assertIs(page.live_view.image, image)
        page.finish()
        self.assertFalse(page.live_card.isHidden(), "the last picture stays after the run")
        page.set_running(True)
        self.assertTrue(page.live_card.isHidden())
        self.assertIsNone(page.live_view.image)

    def test_live_card_comes_before_the_ways_in(self):
        qt_app()
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        layout = page.inputs.parentWidget().layout()
        self.assertLess(layout.indexOf(page.live_card), layout.indexOf(page.inputs))
        self.assertLess(layout.indexOf(page.progress_card), layout.indexOf(page.inputs))

    def test_worker_sends_pictures(self):
        qt_app()
        from control_vision.analytics.run import AnalysisOptions
        from control_vision.app.analysis import AnalysisWorker
        with tempfile.TemporaryDirectory() as folder:
            video = write_video(Path(folder) / "practice.mp4")
            worker = AnalysisWorker(video, AnalysisOptions(), {"detector": StubDetector()})
            pictures, done = [], []
            worker.frame.connect(pictures.append)
            worker.done.connect(done.append)
            worker.run()
        self.assertTrue(done)
        self.assertTrue(pictures)
        self.assertFalse(pictures[0].isNull())


if __name__ == "__main__":
    unittest.main()


class RobotStatsTests(unittest.TestCase):
    def shots(self):
        def shot(t, robot, outcome, alliance="red"):
            return {"t": t, "t_end": t + 0.8, "robot": robot, "alliance": alliance, "outcome": outcome}
        # R1: a volley of 3 at 10 s (2 made, 1 missed), a volley of 2 at 17 s (made, unknown), 1 made at 25 s
        return [shot(10.0, "R1", "made"), shot(10.3, "R1", "made"), shot(10.6, "R1", "missed"),
                shot(17.0, "R1", "made"), shot(17.4, "R1", "unknown"), shot(25.0, "R1", "made"),
                shot(12.0, None, "missed", "blue"), shot(13.0, None, "made", None)]

    def test_per_robot_accuracy_and_cycle_time(self):
        from control_vision.analytics.annotate import robot_stats
        st = robot_stats(self.shots())
        r1 = st["R1"]
        self.assertEqual((r1["shots"], r1["made"], r1["missed"], r1["unknown"]), (6, 4, 1, 1))
        self.assertEqual(r1["accuracy"], 0.8)          # made / (made + missed), unknown left out
        self.assertEqual(r1["volleys"], 3)
        self.assertEqual(r1["cycle_s"], 7.5)           # volley starts 10, 17, 25: gaps 7 and 8
        self.assertEqual(st["blue ?"]["missed"], 1)    # no robot: kept under its alliance
        self.assertEqual(st["?"]["made"], 1)           # no robot and no alliance
        so_far = robot_stats(self.shots(), t=15.0)["R1"]
        self.assertEqual((so_far["shots"], so_far["cycle_s"]), (3, None))

    def test_card_text(self):
        from control_vision.analytics.annotate import robot_stats
        from control_vision.app.pages.robot_cards import stats_text
        self.assertEqual(stats_text(robot_stats(self.shots())["R1"]),
                         "6 shots: 4 made, 1 missed, 1 unknown · 80% accuracy · cycle 7.5 s")
        self.assertEqual(stats_text(None), "No shots")
