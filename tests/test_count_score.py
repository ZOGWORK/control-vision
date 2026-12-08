import unittest

import numpy as np

from control_vision.analytics.count import (CellSeries, MatchClock, balls_to_tip, cell_reading, count_match,
                                            detect_tips, end_count, leave_counts, upward_cells)
from control_vision.analytics.detect import FrameDetections
from control_vision.analytics.overlay import OverlaySample, OverlayTimeline
from control_vision.analytics.score import compare, official_parts, official_score, points, running_score

# USMIMIQ1 Q1 red alliance, the official FTCScout breakdown (fetched 2026-12-05): used to check the point table
MIMI_Q1_RED = {"autoLeave1": 3, "autoLeave2": 3, "autoLeavePoints": 6, "autoParkPoints1": 0, "autoParkPoints2": 0,
               "autoHiveTips": 2, "autoHivePoints": 40, "dcHiveTips": 2, "dcHivePollenNectar": 8, "dcHivePoints": 56,
               "dcFlowerPoints": 0, "dcGardenPollenNectar": 0, "dcParkPoints1": 5, "dcParkPoints2": 0,
               "penaltyPointsByOpp": 20, "totalPointsNp": 107, "totalPoints": 127}


def series(colour, pts):
    s = CellSeries()
    for t, b in pts:
        s.add(colour, t, b)
    return s


class ClockTest(unittest.TestCase):
    def test_periods(self):
        c = MatchClock(10.0, 168.0)
        self.assertEqual(c.period(5.0), "pre")
        self.assertEqual(c.period(25.0), "auto")
        self.assertEqual(c.period(45.0), "transition")
        self.assertEqual(c.period(100.0), "teleop")
        self.assertEqual(c.period(175.0), "post")

    def test_from_overlay_uses_the_timer(self):
        tm = ["2:30", "2:30", "2:29", "2:28"] + ["1:00"] * 5 + ["0:00", "0:00"]
        ov = OverlayTimeline(True, [OverlaySample(float(i * 20), 0, 0, 0, 0, x) for i, x in enumerate(tm)])
        c = MatchClock.from_overlay(ov)
        self.assertAlmostEqual(c.start, 40.0)
        self.assertAlmostEqual(c.end, 180.0)

    def test_from_overlay_without_a_start_uses_the_match_length(self):
        tm = ["1:00"] * 3 + ["0:00", "0:00"]
        ov = OverlayTimeline(True, [OverlaySample(100.0 + i, 0, 0, 0, 0, x) for i, x in enumerate(tm)])
        c = MatchClock.from_overlay(ov)
        self.assertAlmostEqual(c.end, 103.0)
        self.assertAlmostEqual(c.start, 0.0)   # clamped at the clip start

    def test_no_overlay(self):
        self.assertIsNone(MatchClock.from_overlay(None))


class CellTest(unittest.TestCase):
    def test_upward_cell_is_the_higher_box_of_each_colour(self):
        row = [("red", (0, 300, 100, 400), 0.9), ("red", (0, 100, 100, 200), 0.8), ("blue", (200, 50, 300, 150), 0.9)]
        up = upward_cells(row)
        self.assertEqual(up["red"], (0.0, 100.0, 100.0, 200.0))
        self.assertEqual(up["blue"], (200.0, 50.0, 300.0, 150.0))

    def test_reading_grows_with_balls_and_ignores_own_colour_nectar(self):
        import cv2
        img = np.full((200, 200, 3), 128, np.uint8)
        box = (0, 0, 200, 200)
        empty = cell_reading(img, box, "red")
        cv2.circle(img, (40, 180), 12, (0, 220, 240), -1)       # a yellow POLLEN in the ball band
        one = cell_reading(img, box, "red")
        cv2.circle(img, (100, 180), 12, (0, 220, 240), -1)
        two = cell_reading(img, box, "red")
        cv2.circle(img, (160, 180), 12, (0, 0, 230), -1)         # red NECTAR in the red CELL: not seen
        same = cell_reading(img, box, "red")
        self.assertEqual(empty, 0.0)
        self.assertGreater(one, 0.0)
        self.assertAlmostEqual(two, 2 * one, delta=0.1 * one)
        self.assertAlmostEqual(same, two)
        self.assertGreater(cell_reading(img, box, "blue"), two)  # in the blue CELL the red NECTAR counts

    def test_reading_on_a_crop_uses_its_origin(self):
        import cv2
        frame = np.full((400, 400, 3), 128, np.uint8)
        cv2.circle(frame, (250, 380), 12, (0, 220, 240), -1)
        box = (200, 200, 400, 400)
        crop = frame[150:400, 150:400]
        self.assertAlmostEqual(cell_reading(crop, box, "red", origin=(150, 150)), cell_reading(frame, box, "red"))

    def test_band_outside_the_image_is_none(self):
        self.assertIsNone(cell_reading(np.zeros((100, 100, 3), np.uint8), (0, 50, 100, 150), "red"))


class TipTest(unittest.TestCase):
    def test_a_cell_that_fills_and_empties_is_one_tip(self):
        pts = [(t, min(6, t // 5)) for t in range(0, 40)] + [(t, 0) for t in range(40, 60)]
        tips = detect_tips(series("red", pts), "red", MatchClock(0.0, 158.0))
        self.assertEqual(len(tips), 1)
        self.assertEqual(tips[0]["t"], 40.0)
        self.assertEqual(tips[0]["period"], "teleop")
        self.assertGreaterEqual(tips[0]["level"], 5)

    def test_one_dark_sample_is_not_a_tip(self):
        pts = [(t, 5) for t in range(0, 30)]
        pts[15] = (15, 0)
        self.assertEqual(detect_tips(series("red", pts), "red"), [])

    def test_tips_after_the_match_are_dropped(self):
        pts = [(t, 5) for t in range(150, 170)] + [(t, 0) for t in range(170, 180)]
        self.assertEqual(detect_tips(series("red", pts), "red", MatchClock(0.0, 158.0)), [])

    def test_auto_tip(self):
        pts = [(t, 4) for t in range(0, 20)] + [(t, 0) for t in range(20, 30)]
        tips = detect_tips(series("blue", pts), "blue", MatchClock(0.0, 158.0))
        self.assertEqual([x["period"] for x in tips], ["auto"])

    def test_balls_to_tip(self):
        self.assertEqual(balls_to_tip([6, 6, 7], 2), {"tip_level": 6.0, "measured": True, "to_tip": 4})
        self.assertEqual(balls_to_tip([], None)["measured"], False)


class EndCountTest(unittest.TestCase):
    def test_median_around_the_end(self):
        s = series("red", [(150, 2), (157, 6), (158, 6), (159, 7), (160, 6), (170, 0)])
        self.assertEqual(end_count(s, "red", MatchClock(0.0, 158.0)), 6)

    def test_no_samples(self):
        self.assertIsNone(end_count(CellSeries(), "blue", MatchClock(0.0, 158.0)))


def dets_at(t, boxes, colours):
    n = len(boxes)
    return FrameDetections(0, t, np.array(boxes, np.float32), np.full(n, 0.9, np.float32),
                           np.zeros(n, np.int16), np.array(colours, np.int8))


class LeaveTest(unittest.TestCase):
    def test_a_robot_that_moves_leaves(self):
        start = [(0, 0, 50, 50), (500, 0, 550, 50)]
        end_ = [(0, 0, 50, 50), (500, 300, 550, 350)]     # the blue robot moved 300 px (6 robot lengths)
        dets = [dets_at(0.5, start, [1, 2])] + [dets_at(t, end_, [1, 2]) for t in (28.5, 29.5)]
        lv = leave_counts(dets, MatchClock(0.0, 158.0))
        self.assertEqual(lv["blue"], 1)
        self.assertEqual(lv["red"], 0)
        self.assertEqual(lv["robots_at_start"], 2)


class ScoreTest(unittest.TestCase):
    def test_official_breakdown_matches_the_point_table(self):
        p = official_parts(MIMI_Q1_RED)
        self.assertEqual((p["leave"], p["auto_tips"], p["teleop_tips"], p["cell_balls"], p["park"]), (2, 2, 2, 8, 1))
        s = official_score(MIMI_Q1_RED)
        self.assertEqual(s["auto_tips"] + s["teleop_tips"] + s["cell_balls"], 40 + 56)   # autoHive + dcHive points
        self.assertEqual(s["leave"], MIMI_Q1_RED["autoLeavePoints"])
        nonpen = s["leave"] + s["auto_tips"] + s["teleop_tips"] + s["cell_balls"] + s["park"] + s["flower"] + s["garden"]
        self.assertEqual(nonpen, MIMI_Q1_RED["totalPointsNp"])
        self.assertEqual(nonpen + s["fouls"], MIMI_Q1_RED["totalPoints"])

    def test_points_keeps_not_counted_parts_none(self):
        p = points({"leave": 2, "auto_tips": 1, "teleop_tips": 0, "cell_balls": 3})
        self.assertEqual(p["seen_total"], 6 + 20 + 0 + 6)
        self.assertIsNone(p["park"])

    def test_compare_and_running_score(self):
        cells = series("red", [(t, 3) for t in range(0, 60)] + [(t, 0) for t in range(60, 170)])
        for t in range(0, 170):
            cells.add("blue", t, 2)
        counts = count_match(cells, MatchClock(10.0, 168.0))
        counts["alliances"]["red"]["leave"] = 2
        counts["alliances"]["blue"]["leave"] = 1
        official = {"red": dict(MIMI_Q1_RED), "blue": dict(MIMI_Q1_RED, dcHivePollenNectar=2, autoHiveTips=0,
                                                                  dcHiveTips=0, totalPoints=30)}
        cmp = compare(counts, official, {"red": 90, "blue": 20})
        self.assertEqual(cmp["red"]["counts"]["teleop_tips"], {"vision": 1, "official": 2})
        self.assertEqual(cmp["red"]["vision_seen"], 6 + 20)
        self.assertEqual(cmp["blue"]["counts"]["cell_balls"], {"vision": 2, "official": 2})
        self.assertEqual(cmp["red"]["overlay_final"], 90)
        self.assertEqual(cmp["winner"]["official"], "red")
        run = running_score(counts, "red")
        self.assertEqual(run[0][1], 6)                       # 3 balls before the tip
        self.assertEqual(run[-1][1], 20 + 6)                 # tip + LEAVE after AUTO, empty CELL



def track_with_states(states, other=None):
    """A CELL track at 1 sample/s: `states` is a list of (seconds, red layout), a layout being 'two' (two stacked red
    CELLs) or 'one' (one merged red box). The blue CELL stays still unless `other` gives its layout the same way."""
    two = [("red", (850, 365, 985, 485), 0.9), ("red", (865, 498, 1013, 630), 0.9)]
    one = [("red", (855, 392, 1011, 552), 0.9)]
    blue_a = [("blue", (1000, 360, 1133, 476), 0.9)]
    blue_b = [("blue", (1000, 300, 1133, 416), 0.9)]
    track, t = [], 0.0
    other = other or [(sum(s for s, _ in states), "a")]
    blue_at = []
    for secs, lay in other:
        blue_at += [lay] * secs
    for secs, lay in states:
        for _ in range(secs):
            b = blue_a if blue_at[int(t)] == "a" else blue_b
            track.append((t, (two if lay == "two" else one) + b))
            t += 1.0
    return track


class PoseTipTest(unittest.TestCase):
    def test_each_flip_between_two_poses_is_a_tip(self):
        from control_vision.analytics.count import detect_tips_stable
        track = track_with_states([(40, "two"), (30, "one"), (40, "two"), (60, "one")])
        tips = detect_tips_stable(track, "red", MatchClock(0.0, 158.0))
        self.assertEqual([round(x["t"]) for x in tips], [40, 70, 110])
        self.assertEqual(tips[0]["period"], "teleop")

    def test_a_robot_passing_for_a_second_is_not_a_tip(self):
        from control_vision.analytics.count import detect_tips_stable
        track = track_with_states([(40, "two"), (1, "one"), (60, "two")])
        self.assertEqual(detect_tips_stable(track, "red", MatchClock(0.0, 158.0)), [])

    def test_both_hives_moving_together_is_the_camera(self):
        from control_vision.analytics.count import detect_tips_stable
        track = track_with_states([(50, "two"), (50, "one")], other=[(50, "a"), (50, "b")])
        self.assertEqual(detect_tips_stable(track, "red", MatchClock(0.0, 158.0)), [])

    def test_count_match_uses_the_cell_track_for_tips(self):
        track = track_with_states([(40, "two"), (30, "one"), (90, "two")])
        counts = count_match(CellSeries(), MatchClock(0.0, 158.0), cell_track=track)
        self.assertEqual(counts["tip_source"], "hive pose")
        self.assertEqual(counts["alliances"]["red"]["teleop_tips"], 2)
        self.assertEqual(counts["alliances"]["blue"]["teleop_tips"], 0)


if __name__ == "__main__":
    unittest.main()


class ShotCountTest(unittest.TestCase):
    def test_per_alliance_and_period(self):
        from control_vision.analytics.count import shot_counts
        clock = MatchClock(0.0, 158.0)
        shots = [{"t": 5.0, "alliance": "red", "robot": "R1", "outcome": "made", "launch": [100, 400],
                  "speed_fps": 10.0, "angle_deg": 60.0},
                 {"t": 80.0, "alliance": "red", "robot": None, "outcome": "missed", "launch": [120, 410],
                  "speed_fps": 12.0, "angle_deg": 50.0},
                 {"t": 90.0, "alliance": "blue", "robot": "B1", "outcome": "unknown", "launch": [700, 400],
                  "speed_fps": 8.0, "angle_deg": 70.0}]
        c = shot_counts(shots, clock)
        self.assertEqual((c["red"]["shots"], c["red"]["made"], c["red"]["missed"], c["red"]["with_robot"]), (2, 1, 1, 1))
        self.assertEqual(c["red"]["by_period"]["auto"], {"shots": 1, "made": 1, "missed": 0})
        self.assertEqual(c["red"]["by_period"]["teleop"], {"shots": 1, "made": 0, "missed": 1})
        self.assertEqual(c["red"]["median_speed_fps"], 11.0)
        self.assertEqual(c["blue"]["made"], 0)
        self.assertEqual(c["blue"]["release_points"], [[700, 400]])
