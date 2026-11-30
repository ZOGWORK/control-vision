import unittest

import numpy as np

from control_vision.analytics.engine import MatchAnalyzer, Shot, _nearest_robot_at
from control_vision.analytics.frames import trail_image
from control_vision.analytics.hive import cells_near, fill_fraction
from control_vision.analytics.report import attribute_tips, classify_by_cells


def shot(t_end, robot="R1", outcome="hive", alliance="red"):
    return Shot(robot=robot, alliance=alliance, t_start=t_end - 0.5, t_end=t_end, ball="pollen", launch=(0, 0),
                end=(0, 0), speed_fps=5.0, angle_deg=45.0, apex=(0, 0), path=[], outcome=outcome)


class AttributeTipsTest(unittest.TestCase):
    def test_two_levels_at_one_time_share_the_shots(self):
        shots = [shot(10.0), shot(11.0), shot(12.0, robot="R2")]
        tips = attribute_tips(shots, {"red": [(13.0, 1), (13.0, 1)]})
        self.assertEqual(len(tips), 2)
        for tip in tips:
            self.assertEqual(tip["robot"], "R1")
            self.assertEqual(tip["hive_shots_since_prev_tip"], 3)

    def test_misses_alone_credit_no_robot(self):
        shots = [shot(10.0, outcome="miss"), shot(11.0, outcome="miss")]
        tips = attribute_tips(shots, {"red": [(13.0, 1)]})
        self.assertIsNone(tips[0]["robot"])
        self.assertEqual(tips[0]["shots_since_prev_tip"], 2)


class FillFractionTest(unittest.TestCase):
    def test_off_colour_nectar_counts_in_the_cell(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[60:100, :] = (255, 0, 0)  # BGR blue: blue NECTAR filling the red CELL's ball row
        box = (0, 0, 100, 100)
        self.assertGreater(fill_fraction(frame, box, "red"), 0.9)
        self.assertLess(fill_fraction(frame, box, "blue"), 0.1)  # own colour: indistinguishable from the frame
        self.assertLess(fill_fraction(frame, box), 0.1)  # colour unknown: POLLEN only


RED = ("red", (100.0, 100.0, 200.0, 200.0), 0.9)
BLUE = ("blue", (300.0, 100.0, 400.0, 200.0), 0.9)


class CellTrackTest(unittest.TestCase):
    def test_cell_missed_once_is_taken_from_the_next_second(self):
        track = [(9.0, [RED, BLUE]), (10.0, [RED]), (11.0, [RED, BLUE])]
        self.assertEqual({c[0] for c in cells_near(track, 10.0)}, {"red", "blue"})

    def test_cell_seen_only_far_away_is_not_borrowed(self):
        track = [(8.0, [RED, BLUE]), (10.0, [RED]), (12.0, [RED])]
        self.assertEqual({c[0] for c in cells_near(track, 10.0)}, {"red"})

    def test_missing_target_cell_keeps_alliance(self):
        an = MatchAnalyzer(30.0)
        s = shot(10.0, alliance="blue", outcome="miss")
        s.path = [(9.5, 350.0, 400.0), (10.0, 350.0, 150.0)]  # ends where the blue CELL normally is
        an.shots = [s]
        classify_by_cells(an, [(10.0, [RED])])  # blue CELL not detected in any nearby second
        self.assertEqual(s.alliance, "blue")


class NearestRobotTest(unittest.TestCase):
    def test_finds_robot_early_in_a_long_path(self):
        an = MatchAnalyzer(30.0)
        r = an.robots.slots["R1"]
        r.path = [(i / 30.0, 500.0, 600.0) for i in range(30 * 240)]
        r.box = np.array([450.0, 500.0, 550.0, 600.0])
        self.assertEqual(_nearest_robot_at(an.robots, 60.0, 500.0, 560.0, 10.0, alliance="red", loose=True), "R1")


class TrailImageTest(unittest.TestCase):
    def test_empty_window(self):
        self.assertEqual(trail_image([]).ndim, 3)


if __name__ == "__main__":
    unittest.main()
