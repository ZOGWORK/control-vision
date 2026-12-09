"""What is not one of the match's robots: a robot box off the field, a box that came and went, something that never
moves outside where the robots drive, and one robot split over several names (docs/ROBOT_TRACKING.md)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_vision.analytics.detect import FrameDetections  # noqa: E402
from control_vision.analytics.engine import FIELD_MARGIN_FT, MatchAnalyzer, RobotTracker, Shot  # noqa: E402
from control_vision.pipeline.homography import matrix_from_corners  # noqa: E402

# A 1280 x 720 broadcast view: the field's far edge high and narrow, its near edge low and wide (perspective).
CORNERS = [[440.0, 200.0], [840.0, 200.0], [1180.0, 660.0], [100.0, 660.0]]   # far left, far right, near right, near left
FPS = 30.0


def robots(t, *boxes, colour=1):
    """One frame of robot boxes (red: colour 1), xyxy pixels."""
    b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    n = len(b)
    return FrameDetections(int(round(t * FPS)), t, b, np.full(n, 0.9, np.float32), np.zeros(n, np.int16),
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
        self.assertFalse(self.tracker.on_field([600, -2100, 680, -2000]))  # above the horizon: maps mirrored

    def test_the_margin_keeps_a_robot_against_the_wall(self):
        inv = np.linalg.inv(matrix_from_corners(CORNERS))
        for out_ft, expected in ((FIELD_MARGIN_FT / 2, True), (2 * FIELD_MARGIN_FT, False)):
            p = inv @ np.array([6.0, 12.0 + out_ft, 1.0])
            x, y = p[0] / p[2], p[1] / p[2]
            self.assertEqual(self.tracker.on_field([x - 30, y - 40, x + 30, y]), expected, out_ft)

    def test_off_field_robots_never_take_a_slot(self):
        for k in range(30):
            taken = self.tracker.update(robots(k / FPS, [600, 380, 680, 440], [10, 420, 70, 480]), None)
            self.assertEqual(list(taken), [0])           # only the robot on the field is tracked
        self.assertEqual(self.tracker.off_field, 30)
        self.assertEqual([s.name for s in self.tracker.slots.values() if s.path], ["R1"])
        self.assertFalse(any(row[1] == 1 for row in self.tracker.log))   # nor reach the identity repair

    def test_off_field_boxes_are_dropped_from_the_frame_for_everything(self):
        d = robots(0.0, [600, 380, 680, 440], [10, 420, 70, 480])
        kept = self.tracker.without_off_field(d)
        self.assertEqual(len(kept.boxes), 1)
        np.testing.assert_array_equal(kept.boxes[0], d.boxes[0])
        self.assertEqual(self.tracker.off_field, 1)
        self.assertIs(RobotTracker().without_off_field(d), d)   # no field: the frame as it was

    def test_without_a_field_every_box_counts_as_before(self):
        tracker = RobotTracker()
        self.assertEqual(sorted(tracker.update(robots(0.0, [600, 380, 680, 440], [10, 420, 70, 480]), None)), [0, 1])
        self.assertTrue(tracker.on_field([10, 420, 70, 480]))

    def test_a_degenerate_field_is_no_field(self):
        flat = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 0.0]])   # not invertible
        self.assertIsNone(RobotTracker(field=flat).field)


class NotRobotTests(unittest.TestCase):
    """identity.not_robots on whole-video paths: rows (t, centre x, bottom, width, height), one per analysed frame."""

    STEP = 1 / FPS

    @staticmethod
    def driving(n=3000, x0=400.0):
        return [(k / FPS, x0 + 0.3 * k, 700.0 - 0.05 * k, 200.0, 150.0) for k in range(n)]   # drives across

    @staticmethod
    def still(x, bottom, n=3000):
        return [(k / FPS, x + (k % 3), bottom, 150.0, 100.0) for k in range(n)]                # jitters a pixel

    def test_something_still_outside_where_robots_drive_is_not_a_robot(self):
        from control_vision.analytics.identity import not_robots
        paths = {"B1": self.driving(), "B2": self.driving(x0=500.0), "R1": self.still(1792.0, 160.0)}
        self.assertEqual(not_robots(paths, self.STEP), {"R1"})          # a poster on the wall

    def test_a_robot_that_stops_on_the_field_is_still_a_robot(self):
        from control_vision.analytics.identity import not_robots
        paths = {"B1": self.driving(), "R1": self.still(700.0, 650.0)}   # dead, where the others drive
        self.assertEqual(not_robots(paths, self.STEP), set())

    def test_a_solo_robot_that_only_turns_and_shoots_is_a_robot(self):
        from control_vision.analytics.identity import not_robots
        self.assertEqual(not_robots({"R1": self.still(900.0, 600.0)}, self.STEP), set())   # nothing to compare with

    def test_a_still_box_seen_only_a_short_while_is_judged_by_time_only(self):
        from control_vision.analytics.identity import not_robots
        paths = {"B1": self.driving(), "R1": self.still(1792.0, 160.0, n=300)}   # 10 s: may be a robot holding still
        self.assertEqual(not_robots(paths, self.STEP), set())

    def test_a_box_that_came_and_went_is_not_a_robot(self):
        from control_vision.analytics.identity import not_robots
        paths = {"B1": self.driving(), "R2": self.driving(n=45)}          # 1.5 s
        self.assertEqual(not_robots(paths, self.STEP), {"R2"})
        short = {"B1": self.driving(n=60)}                                 # a 2 s clip: its robot stays
        self.assertEqual(not_robots(short, self.STEP), set())

    def test_moved_sizes(self):
        from control_vision.analytics.identity import moved_sizes
        self.assertLess(moved_sizes(self.still(1792.0, 160.0)), 0.1)
        self.assertGreater(moved_sizes(self.driving()), 2.0)
        self.assertIsNone(moved_sizes([]))


class AnalyzerTests(unittest.TestCase):
    def test_a_poster_loses_its_name_and_its_shot_goes_to_the_robot(self):
        an = MatchAnalyzer(FPS)
        for k in range(1500):                                   # 50 s: a robot drives, a poster hangs on the wall
            t = k / FPS
            x = 300 + 0.5 * k
            an.step(robots(t, [x, 500, x + 120, 600], [1700, 60, 1850, 160]), None)
        poster = next(r[3] for r in an.robots.log if r[1] == 1)
        t = 30.0                                                # a shot the online tracker gave the poster's slot
        x = 300 + 0.5 * t * FPS + 60
        an.shots.append(Shot(poster, "red", t, t + 0.5, "pollen", (x, 500), (x, 300), 10.0, 60.0, (x, 300),
                             [(t, x, 500), (t + 0.5, x, 300)]))
        an.finish()
        self.assertEqual(len(an.not_robots), 1)
        dropped = an.not_robots[0]
        self.assertEqual(an.robots.slots[dropped].path, [])
        self.assertIsNone(an.robot_name(None, 0.0, (int(10 * FPS), 1)))   # the poster's boxes: no robot
        robot = an.robot_name(None, 0.0, (int(10 * FPS), 0))
        self.assertEqual(an.shots[0].robot, robot)                       # the shot went to the robot by it

    def test_one_robot_seen_in_pieces_keeps_one_name(self):
        """A solo robot, lost now and then and looking a little different each time it comes back, is one robot
        (fails with NEW_IDENTITY_COST 0: every piece took a free name)."""
        from control_vision.analytics.identity import appearance, repair
        log, feats = [], {}
        rng = np.random.default_rng(3)
        crop = np.zeros((64, 64, 3), np.uint8)
        crop[:32] = (60, 60, 60)
        crop[32:] = (200, 40, 120)                              # a purple-bumpered robot
        for k in range(900):                                    # 30 s at 30 fps, hidden for 1 s in every 5 s
            t = k / FPS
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

    def test_seen_time_counts_every_frame_at_a_stride(self):
        from control_vision.analytics.report import build_report
        an = MatchAnalyzer(60.0)
        an.stride = 2                                      # a 60 fps video analysed at every 2nd frame
        for k in range(120):                               # 4 s of video
            an.step(robots(k * 2 / 60, [600, 380, 680, 440]), None)
        self.assertAlmostEqual(build_report(an, 1280)["robots"]["R1"]["seen_s"], 4.0, places=1)


class StubField:
    """A field model stand-in: `estimate_video` returns the field at `corners` with `confidence`."""

    name = "stub-field.pt"

    def __init__(self, corners, confidence=0.9):
        self.corners, self.confidence, self.calls = corners, confidence, []

    def estimate_video(self, video, count=5, start_s=0.0, end_s=None):
        from control_vision.analytics.field_model import FieldEstimate
        self.calls.append((start_s, end_s))
        return FieldEstimate(self.corners, [self.confidence] * 4, self.confidence, matrix_from_corners(self.corners))


RIGHT_HALF = [[170, 20], [310, 20], [310, 170], [170, 170]]
WHOLE = [[10, 10], [310, 10], [310, 175], [10, 175]]


class AnalysisFieldTests(unittest.TestCase):
    """analyze_video with a field: the stub video's one robot stands at x 40-80, y 120-160 of a 320 x 180 picture."""

    def setUp(self):
        from analysis_fixtures import write_video
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = write_video(Path(folder.name) / "clip.mp4")

    def analyse(self, field=None, **options):
        from analysis_fixtures import StubDetector
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        return analyze_video(self.video, AnalysisOptions(read_overlay=False, **options), detector=StubDetector(),
                             field_model=field)

    def test_a_robot_off_the_found_field_is_not_tracked(self):
        result = self.analyse(StubField(RIGHT_HALF))
        self.assertTrue(result["field"]["used"])
        self.assertEqual(result["field"]["model"], "stub-field.pt")
        self.assertGreater(result["field"]["robot_boxes_off_field"], 0)
        self.assertEqual({n: r["seen_s"] for n, r in result["robots"].items() if r["seen_s"]}, {})

    def test_a_robot_on_the_found_field_is(self):
        result = self.analyse(StubField(WHOLE))
        self.assertTrue(result["field"]["used"])
        self.assertEqual(result["field"]["robot_boxes_off_field"], 0)
        self.assertGreater(result["robots"]["R1"]["seen_s"], 1.5)

    def test_an_unsure_field_is_not_used(self):
        result = self.analyse(StubField(RIGHT_HALF, confidence=0.2))
        self.assertFalse(result["field"]["used"])
        self.assertGreater(result["robots"]["R1"]["seen_s"], 1.5)   # every box counts, as without a field

    def test_no_field_model_means_no_field(self):
        self.assertIsNone(self.analyse()["field"])

    def test_the_field_is_found_in_the_analysed_part(self):
        field = StubField(WHOLE)
        self.analyse(field, start_s=0.5, end_s=1.5)
        self.assertEqual(field.calls, [(0.5, 1.5)])

    def test_saved_corners_win_over_the_model(self):
        field = StubField(WHOLE)
        result = self.analyse(field, field_corners=RIGHT_HALF)
        self.assertEqual(field.calls, [])                              # the model was not asked
        self.assertEqual(result["field"]["source"], "saved")
        self.assertTrue(result["field"]["used"])
        self.assertGreater(result["field"]["robot_boxes_off_field"], 0)


class SampleFramesTests(unittest.TestCase):
    def test_frames_come_from_the_analysed_part(self):
        import cv2
        from control_vision.analytics.field_model import sample_frames
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "ramp.mp4")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
            for i in range(90):                                        # 3 s; brightness = 2 x frame number
                writer.write(np.full((48, 64, 3), 2 * i, np.uint8))
            writer.release()
            frames = sample_frames(path, 3, start_s=1.0, end_s=2.0)    # frames 30-59
            self.assertEqual(len(frames), 3)
            for f in frames:
                self.assertTrue(55 <= f.mean() <= 125, f.mean())


class OptionsTests(unittest.TestCase):
    def test_options_by_position_keep_their_meaning(self):
        from control_vision.analytics.run import AnalysisOptions
        o = AnalysisOptions("det.pt", "cells.pt", 1280)                # as scripts and the command line pass them
        self.assertEqual((o.detector, o.cell_model, o.imgsz, o.field_model, o.field_corners),
                         ("det.pt", "cells.pt", 1280, None, None))

    def test_the_app_passes_the_saved_field_else_the_field_model(self):
        from control_vision.app.analysis import AnalysisSettings
        from control_vision.app.model_finder import FIELD_MODEL_ENV
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "control-vision-field-v1.pt"
            weights.write_bytes(b"x")
            with mock.patch.dict(os.environ, {FIELD_MODEL_ENV: str(weights)}):
                o = AnalysisSettings(detector="det.pt").options(0.0, None)
                self.assertEqual((Path(o.field_model), o.field_corners), (weights, None))
                o = AnalysisSettings(detector="det.pt").options(0.0, None, field_corners=WHOLE)
                self.assertEqual((o.field_model, o.field_corners), (None, WHOLE))


if __name__ == "__main__":
    unittest.main()
