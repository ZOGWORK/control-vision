import unittest

import numpy as np

from control_vision.analytics.engine import Shot
from control_vision.analytics.frames import trail_image
from control_vision.analytics.hive import fill_fraction
from control_vision.analytics.report import attribute_tips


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


class TrailImageTest(unittest.TestCase):
    def test_empty_window(self):
        self.assertEqual(trail_image([]).ndim, 3)


if __name__ == "__main__":
    unittest.main()
