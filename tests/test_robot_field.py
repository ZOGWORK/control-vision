"""Robots off the field are not the match's robots; a robot seen for a moment is not a robot either."""
import unittest

import numpy as np

from control_vision.analytics.detect import FrameDetections
from control_vision.analytics.engine import FIELD_MARGIN_FT, RobotTracker
from control_vision.pipeline.homography import matrix_from_corners

# A 1280 x 720 broadcast view: the field's far edge high and narrow, its near edge low and wide (perspective).
CORNERS = [[440.0, 200.0], [840.0, 200.0], [1180.0, 660.0], [100.0, 660.0]]   # far left, far right, near right, near left


def robots(t, *boxes, colour=1):
    """One frame of red (colour 1) robot boxes, xyxy pixels."""
    b = np.array(boxes, dtype=np.float32)
    n = len(b)
    return FrameDetections(int(t * 30), t, b, np.full(n, 0.9, np.float32), np.zeros(n, np.int16),
                           np.full(n, colour, np.int8))


class FieldGateTests(unittest.TestCase):
    def setUp(self):
        self.tracker = RobotTracker(field=matrix_from_corners(CORNERS))

    def test_a_robot_standing_on_the_field_counts(self):
        self.assertTrue(self.tracker.on_field([600, 380, 680, 440]))     # middle of the field
        self.assertTrue(self.tracker.on_field([120, 600, 200, 655]))     # by the near-left corner

    def test_a_robot_off_the_field_does_not(self):
        self.assertFalse(self.tracker.on_field([10, 420, 70, 480]))      # far left of the field, queueing
        self.assertFalse(self.tracker.on_field([600, 40, 660, 90]))      # in the stands, above the far wall

    def test_the_margin_keeps_a_robot_against_the_wall(self):
        h = matrix_from_corners(CORNERS)
        inv = np.linalg.inv(h)
        # a ground point half the margin outside the near edge, in the middle: still on
        p = inv @ np.array([6.0, 12.0 + FIELD_MARGIN_FT / 2, 1.0])
        x, y = p[0] / p[2], p[1] / p[2]
        self.assertTrue(self.tracker.on_field([x - 30, y - 40, x + 30, y]))
        p = inv @ np.array([6.0, 12.0 + 2 * FIELD_MARGIN_FT, 1.0])
        x, y = p[0] / p[2], p[1] / p[2]
        self.assertFalse(self.tracker.on_field([x - 30, y - 40, x + 30, y]))

    def test_off_field_robots_never_take_a_slot(self):
        for k in range(30):
            taken = self.tracker.update(robots(k / 30, [600, 380, 680, 440], [10, 420, 70, 480]), None)
            self.assertEqual(list(taken), [0])           # only the robot on the field is tracked
        self.assertEqual(self.tracker.off_field, 30)
        filled = [s.name for s in self.tracker.slots.values() if s.path]
        self.assertEqual(filled, ["R1"])
        self.assertFalse(any(row[1] == 1 for row in self.tracker.log))   # nor reach the identity repair

    def test_without_a_field_every_box_counts_as_before(self):
        tracker = RobotTracker()
        taken = tracker.update(robots(0.0, [600, 380, 680, 440], [10, 420, 70, 480]), None)
        self.assertEqual(sorted(taken), [0, 1])
        self.assertTrue(tracker.on_field([10, 420, 70, 480]))


class PresenceTests(unittest.TestCase):
    def test_a_slot_seen_for_a_moment_is_not_a_robot(self):
        from control_vision.app.robots import MIN_ROBOT_SEEN_S, seen_robots
        result = {"robots": {"R1": {"alliance": "red", "seen_s": 110.0, "shots": 9},
                             "R2": {"alliance": "red", "seen_s": MIN_ROBOT_SEEN_S - 0.5, "shots": 1},
                             "B1": {"alliance": "blue", "seen_s": 0.0, "shots": 0},
                             "B2": {"alliance": "blue", "seen_s": 0.4, "shots": 0}},
                  "shots": [{"robot": "R2"}], "robot_snapshots": {"B2": {}}}
        self.assertEqual(seen_robots(result), ["R1"])    # a solo run: one robot, not four

    def test_seen_time_counts_every_frame_at_a_stride(self):
        from control_vision.analytics.engine import MatchAnalyzer
        from control_vision.analytics.report import build_report
        an = MatchAnalyzer(60.0)
        an.stride = 2                                      # a 60 fps video analysed at every 2nd frame
        for k in range(120):                               # 4 s of video
            an.step(robots(k * 2 / 60, [600, 380, 680, 440]), None)
        rep = build_report(an, 1280)
        self.assertAlmostEqual(rep["robots"]["R1"]["seen_s"], 4.0, places=1)


if __name__ == "__main__":
    unittest.main()


class StubField:
    """A field model stand-in: `estimate_video` returns the field at `corners` with `confidence`."""

    def __init__(self, corners, confidence=0.9):
        self.corners, self.confidence = corners, confidence

    def estimate_video(self, video):
        from control_vision.analytics.field_model import FieldEstimate
        return FieldEstimate(self.corners, [self.confidence] * 4, self.confidence, matrix_from_corners(self.corners))


class AnalysisFieldTests(unittest.TestCase):
    """analyze_video with a field: the stub video's one robot stands at x 40-80, y 120-160 of a 320 x 180 picture."""

    def setUp(self):
        import tempfile
        from pathlib import Path
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from analysis_fixtures import write_video
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = write_video(Path(folder.name) / "clip.mp4")

    def analyse(self, field):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from analysis_fixtures import StubDetector
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        return analyze_video(self.video, AnalysisOptions(read_overlay=False), detector=StubDetector(),
                             field_model=field)

    def test_a_robot_off_the_found_field_is_not_tracked(self):
        result = self.analyse(StubField([[170, 20], [310, 20], [310, 170], [170, 170]]))   # the right half only
        self.assertTrue(result["field"]["used"])
        self.assertGreater(result["field"]["robot_boxes_off_field"], 0)
        self.assertEqual({n: r["seen_s"] for n, r in result["robots"].items() if r["seen_s"]}, {})

    def test_a_robot_on_the_found_field_is(self):
        result = self.analyse(StubField([[10, 10], [310, 10], [310, 175], [10, 175]]))     # the whole picture
        self.assertTrue(result["field"]["used"])
        self.assertEqual(result["field"]["robot_boxes_off_field"], 0)
        self.assertGreater(result["robots"]["R1"]["seen_s"], 1.5)

    def test_an_unsure_field_is_not_used(self):
        result = self.analyse(StubField([[170, 20], [310, 20], [310, 170], [170, 170]], confidence=0.2))
        self.assertFalse(result["field"]["used"])
        self.assertGreater(result["robots"]["R1"]["seen_s"], 1.5)   # every box counts, as without a field

    def test_no_field_model_means_no_field(self):
        self.assertIsNone(self.analyse(None)["field"])


class StillAndSplitTests(unittest.TestCase):
    def test_something_that_never_moves_is_not_a_robot(self):
        from control_vision.analytics.report import moved_sizes
        from control_vision.app.robots import seen_robots
        poster = [(t / 30, 1792.0 + (t % 3), 160.0, 150.0, 100.0) for t in range(3000)]    # jitters a pixel or two
        robot = [(t / 30, 400.0 + t, 700.0 - t / 10, 200.0, 150.0) for t in range(1000)]   # drives
        self.assertLess(moved_sizes(poster), 0.1)
        self.assertGreater(moved_sizes(robot), 2.0)
        self.assertIsNone(moved_sizes([]))
        result = {"robots": {"R1": {"seen_s": 100.0, "moved": moved_sizes(poster)},
                             "B1": {"seen_s": 33.0, "moved": moved_sizes(robot)},
                             "B2": {"seen_s": 50.0}}}                                       # older results: no "moved"
        self.assertEqual(seen_robots(result), ["B1", "B2"])
        result["robots"]["R1"]["seen_s"] = 10.0                                           # a short clip: may hold still
        self.assertEqual(seen_robots(result), ["R1", "B1", "B2"])

    def test_a_short_clip_still_lists_its_robot(self):
        from control_vision.app.robots import seen_robots
        result = {"window": [0, 2.0], "robots": {"R1": {"seen_s": 1.9, "moved": 0.0}, "B1": {"seen_s": 0.0}}}
        self.assertEqual(seen_robots(result), ["R1"])

    def test_one_robot_seen_in_pieces_keeps_one_name(self):
        """A solo robot, lost now and then and looking a little different each time it comes back, is one robot."""
        from control_vision.analytics.identity import appearance, repair
        log, feats = [], {}
        rng = np.random.default_rng(3)
        crop = np.zeros((64, 64, 3), np.uint8)
        crop[:32] = (60, 60, 60)
        crop[32:] = (200, 40, 120)                              # a purple-bumpered robot
        for k in range(900):                                    # 30 s at 30 fps, hidden for 1 s in every 5 s
            t = k / 30
            if int(t) % 5 == 4:
                continue
            x = 300 + 20 * t
            slot = ("R1", "B1", "R2", "B2")[int(t) // 5 % 4]   # the online tracker gave each piece another slot
            log.append((k, 0, t, slot, np.array([x, 300, x + 100, 400], np.float64), 0, "u"))
            if k % 3 == 0:   # each time it comes back it is seen from another side, in other light
                light = (0.8, 1.0, 0.9, 1.1, 0.85, 1.05)[int(t) // 5]
                noisy = np.clip(crop * light + rng.integers(-25, 26, crop.shape), 0, 255).astype(np.uint8)
                feats[(k, 0)] = appearance(noisy)
        names = {p.identity for p in repair(log, feats).pieces if p.identity}
        self.assertEqual(len(names), 1)
