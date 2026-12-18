"""Each robot's LEAVE and AUTO PARK as the scorekeeper marked them on the FTC Live overlay (analytics/overlay.py)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_vision.analytics import overlay as O  # noqa: E402

TOP = 75   # band top, 1920 x 1080


def tick(img, cx, cy, h=13):
    pts = np.int32([[cx - h, cy], [cx - h // 3, cy + h], [cx + h, cy - h]])
    cv2.polylines(img, [pts], False, (20, 20, 20), 5)


def cross(img, cx, cy, h=12):
    cv2.line(img, (cx - h, cy - h), (cx + h, cy + h), (20, 20, 20), 5)
    cv2.line(img, (cx - h, cy + h), (cx + h, cy - h), (20, 20, 20), 5)


def overlay_frame(left="red", marks=None):
    """A 1920 x 1080 frame with a CANOPY-like band at the top: red on the left, blue on the right, the white timer
    box, and the mark boxes with `marks` {'red' | 'blue': {'leave': [bool, bool], 'park': [...]}}."""
    f = np.full((1080, 1920, 3), 90, np.uint8)
    right = "blue" if left == "red" else "red"
    col = {"red": (30, 30, 200), "blue": (200, 90, 20)}
    f[TOP:TOP + 185, :960] = col[left]
    f[TOP:TOP + 185, 960:] = col[right]
    f[TOP + 15:TOP + 165, 880:1040] = 255
    for side, colour in (("L", left), ("R", right)):
        m = (marks or {}).get(colour)
        if m is None:
            continue
        x0, y0, x1, y1 = O.MARK_BOX[side]
        f[TOP + y0:TOP + y1, x0:x1] = 255
        for row, ry in O.MARK_ROWS.items():
            for cx, v in zip(O.MARK_COLS[side], m[row]):
                (tick if v else cross)(f, cx, TOP + ry)
    return f


MARKS = {"red": {"leave": [True, False], "park": [False, True]}, "blue": {"leave": [True, True], "park": [False, False]}}


class RobotMarksTests(unittest.TestCase):
    def test_the_overlay_is_found(self):
        self.assertEqual(O.locate_overlay(overlay_frame()), (TOP, "red"))

    def test_ticks_and_crosses(self):
        self.assertEqual(O.robot_marks(overlay_frame(marks=MARKS), TOP, "red"), MARKS)

    def test_blue_on_the_left(self):
        f = overlay_frame("blue", MARKS)
        self.assertEqual(O.locate_overlay(f), (TOP, "blue"))
        self.assertEqual(O.robot_marks(f, TOP, "blue"), MARKS)

    def test_no_box_before_auto_is_entered(self):
        self.assertEqual(O.robot_marks(overlay_frame(), TOP, "red"), {"red": None, "blue": None})

    def test_an_empty_cell_is_unknown(self):
        f = overlay_frame(marks=MARKS)
        x0, y0, x1, y1 = O.MARK_BOX["L"]
        f[TOP + y0:TOP + y1, x0:x1] = 255     # the red box with nothing in it
        self.assertEqual(O.robot_marks(f, TOP, "red")["red"], {"leave": [None, None], "park": [None, None]})

    def test_a_smaller_frame(self):
        small = cv2.resize(overlay_frame(marks=MARKS), (1280, 720), interpolation=cv2.INTER_AREA)
        loc = O.locate_overlay(small)
        self.assertIsNotNone(loc)
        self.assertEqual(O.robot_marks(small, *loc), MARKS)


class SummaryTests(unittest.TestCase):
    def test_majority_over_the_last_30_s(self):
        other = {"red": {"leave": [False, False], "park": [True, True]}, "blue": None}
        reads = [(t, MARKS, None) for t in (150.0, 155.0)] + [(160.0, other, None)]
        reads += [(60.0, other, None)] * 5       # early in TELEOP: not used
        res = O.summarize_marks(reads, auto_end=40.0, end=168.0)
        self.assertEqual(res["frames"], 3)
        self.assertEqual(res["red"]["leave"], [True, False])
        self.assertEqual(res["red"]["park"], [False, True])
        self.assertEqual((res["red"]["leave_count"], res["red"]["park_count"]), (1, 1))
        self.assertEqual(res["blue"]["park_count"], 0)

    def test_a_tie_is_unknown(self):
        other = {"red": {"leave": [False, False], "park": [True, False]}, "blue": None}
        res = O.summarize_marks([(150.0, MARKS, None), (151.0, other, None)], 40.0, 168.0)
        self.assertEqual(res["red"]["leave"], [None, False])

    def test_team_numbers_by_majority(self):
        reads = [(150.0, MARKS, {"red": [24378, 27305], "blue": [30403, None]}),
                 (151.0, MARKS, {"red": [24378, 27303], "blue": [30403, 35722]}),
                 (152.0, MARKS, {"red": [24378, 27305], "blue": [30403, 35722]})]
        res = O.summarize_marks(reads, 40.0, 168.0)
        self.assertEqual(res["red"]["teams"], [24378, 27305])
        self.assertEqual(res["blue"]["teams"], [30403, 35722])

    def test_team_numbers_read_early_count(self):
        # the analysis reads them on the first readings that show marks, just after AUTO
        reads = [(60.0, MARKS, {"red": [11, 12], "blue": [21, 22]}), (150.0, MARKS, None)]
        res = O.summarize_marks(reads, 40.0, 168.0)
        self.assertEqual(res["frames"], 1)
        self.assertEqual(res["red"]["teams"], [11, 12])

    def test_tied_team_numbers_are_unknown(self):
        reads = [(150.0, MARKS, {"red": [24378, 27305], "blue": [30403, 35722]}),
                 (151.0, MARKS, {"red": [2437, 27305], "blue": [30403, 35722]})]
        res = O.summarize_marks(reads, 40.0, 168.0)
        self.assertEqual(res["red"]["teams"], [None, 27305])

    def test_nothing_shown(self):
        self.assertIsNone(O.summarize_marks([(150.0, {"red": None, "blue": None}, None)], 40.0, 168.0))
        self.assertIsNone(O.summarize_marks([], 40.0, 168.0))

    def test_team_numbers_are_read_from_their_boxes(self):
        class Reader:
            def __init__(self):
                self.keys = []

            def _read(self, frame, key, top, roi=None, digits_only=True):
                self.keys.append((key, roi[key]))
                return {"L_team1": "24378", "L_team2": "27305", "R_team1": "30403", "R_team2": "x"}[key]
        r = Reader()
        self.assertEqual(O.team_numbers(r, overlay_frame(), TOP, "blue"),
                         {"blue": [24378, 27305], "red": [30403, None]})
        self.assertEqual(dict(r.keys)["L_team1"], O.TEAM_ROI["L_team1"])


class ReadVideoTests(unittest.TestCase):
    def test_read_from_a_video(self):
        with tempfile.TemporaryDirectory() as folder:
            video = str(Path(folder) / "m.mp4")
            w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (1920, 1080))
            frame = overlay_frame(marks=MARKS)
            for _ in range(2 * 40):
                w.write(frame)
            w.release()
            res = O.read_auto_marks(video, auto_end=5.0, end=38.0, count=3)
        self.assertEqual(res["red"]["leave"], [True, False])
        self.assertEqual(res["blue"]["leave_count"], 2)
        self.assertEqual(res["red"]["teams"], [None, None])

    def test_team_numbers_are_read_once_the_marks_show(self):
        class Reader:
            def _read(self, frame, key, top, roi=None, digits_only=True):
                return {"L_team1": "11", "L_team2": "12", "R_team1": "21", "R_team2": "22"}[key]
        with tempfile.TemporaryDirectory() as folder:
            video = str(Path(folder) / "m.mp4")
            w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (1920, 1080))
            for i in range(2 * 40):   # no marks until 30 s, after the first three sampled frames
                w.write(overlay_frame(marks=MARKS if i >= 60 else None))
            w.release()
            res = O.read_auto_marks(video, auto_end=5.0, end=38.0, reader=Reader(), count=7)
        self.assertEqual(res["red"]["teams"], [11, 12])


class AnalysisTests(unittest.TestCase):
    def test_the_analysis_reads_the_marks_on_its_overlay_samples(self):
        from analysis_fixtures import StubDetector, write_video
        from control_vision.analytics.count import MatchClock
        from control_vision.analytics.overlay import OverlaySample
        from control_vision.analytics.run import AnalysisOptions, analyze_video

        class Reader:
            def sample(self, frame, t, top, left):
                return OverlaySample(t, 0, 0, 10, 20, "1:00")

            def _read(self, frame, key, top, roi=None, digits_only=True):
                return {"L_team1": "11", "L_team2": "12", "R_team1": "21", "R_team2": "22"}[key]
        with tempfile.TemporaryDirectory() as folder:
            video = write_video(Path(folder) / "o.mp4", frames=8 * 10, fps=10)
            with mock.patch("control_vision.analytics.overlay.locate_overlay", return_value=(75, "red")), \
                    mock.patch("control_vision.analytics.overlay.robot_marks", return_value=MARKS), \
                    mock.patch("control_vision.analytics.count.MatchClock.from_overlay",
                               return_value=MatchClock(-140.0, 18.0)):   # readings 0-7 s: team numbers early
                result = analyze_video(video, AnalysisOptions(), detector=StubDetector(), ocr=Reader())
        marks = result["auto_marks"]
        self.assertEqual(marks["source"], "overlay")
        self.assertEqual(marks["red"]["park"], [False, True])
        self.assertEqual(marks["red"]["teams"], [11, 12])
        self.assertEqual(marks["blue"]["teams"], [21, 22])

    def test_no_clock_no_marks(self):
        from analysis_fixtures import StubDetector, write_video
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with tempfile.TemporaryDirectory() as folder:
            video = write_video(Path(folder) / "o.mp4")
            result = analyze_video(video, AnalysisOptions(read_overlay=False), detector=StubDetector())
        self.assertIsNone(result["auto_marks"])


if __name__ == "__main__":
    unittest.main()
