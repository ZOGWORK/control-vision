"""PARK from where each robot stands after AUTO and at the buzzer, against loading zones found on their own tape
(control_vision/analytics/park.py)."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from control_vision.analytics import park as P  # noqa: E402
from control_vision.analytics.count import MatchClock  # noqa: E402
from control_vision.pipeline.homography import matrix_from_corners  # noqa: E402

# A 1280 x 720 view from the audience: far edge high and narrow, near edge low and wide.
CORNERS = [[440.0, 200.0], [840.0, 200.0], [1180.0, 660.0], [100.0, 660.0]]
M = matrix_from_corners(CORNERS)
CLOCK = MatchClock(10.0, 168.0)     # AUTO ends at 40, the buzzer at 168
RED_ZONE = (0.5, 3.5)               # a robot's near edge just inside the red zone (x 0-0.92, y 2-4)
BLUE_ZONE = (11.5, 9.5)


def box_at(x, y, side=1.5, matrix=M):
    """(cx, bottom, w, h) in pixels of a robot whose near edge is centred on field point (x, y) feet, seen from the
    audience (near = larger y)."""
    inv = np.linalg.inv(matrix)
    left, right, top = cv2.perspectiveTransform(
        np.array([[[x - side / 2, y], [x + side / 2, y], [x, y - side]]], dtype=np.float64), inv)[0]
    w = float(right[0] - left[0])
    return float((left[0] + right[0]) / 2), float((left[1] + right[1]) / 2), w, max(w, 2.0 * (left[1] - top[1]))


def path(*stays, matrix=M):
    """A path from (t0, t1, x, y) stays: one sample every 0.25 s."""
    out = []
    for t0, t1, x, y in stays:
        for t in np.arange(t0, t1 + 1e-9, 0.25):
            out.append((float(t), *box_at(x, y, matrix=matrix)))
    return out


def textured(seed=1, size=(720, 1280)):
    """A grey floor with texture (so pictures of it can be matched to each other)."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(60, 140, size=(size[0] // 8, size[1] // 8), dtype=np.uint8)
    grey = cv2.resize(noise, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def with_tape(frame, matrix=M, turn=0, shift=(0.0, 0.0), alliances=("red", "blue")):
    """The zones' tape drawn where the field `matrix` puts them, turned and moved (feet)."""
    inv = np.linalg.inv(matrix)
    colour = {"red": (40, 30, 220), "blue": (230, 140, 20)}
    for a in alliances:
        for edge in P._turn(P._tape_edges(a, per_edge=2), -turn % 4):
            u = cv2.perspectiveTransform((edge + np.array(shift)).reshape(1, -1, 2), inv)[0]
            cv2.line(frame, tuple(np.int32(u[0])), tuple(np.int32(u[-1])), colour[a], 4)
    return frame


class FootprintTests(unittest.TestCase):
    def test_footprint_lands_where_the_robot_stands(self):
        fp = P.footprint(M, *box_at(6.0, 8.0))
        near = (fp[0] + fp[1]) / 2
        self.assertAlmostEqual(near[0], 6.0, places=1)
        self.assertAlmostEqual(near[1], 8.0, places=1)
        self.assertLess(fp[2:].mean(axis=0)[1], 8.0)        # it reaches away from the camera (to the far wall)

    def test_a_box_with_no_size_has_no_footprint(self):
        self.assertIsNone(P.footprint(M, 600, 500, 0, 40))

    def test_a_half_turn_puts_red_where_blue_is(self):
        np.testing.assert_allclose(P.zone_rect("red", 2), P.ZONES["blue"])


class ParkedTests(unittest.TestCase):
    V = P.view(M)

    def test_in_its_own_zone_is_parked(self):
        self.assertTrue(P.parked(self.V, path((39, 45, *RED_ZONE)), "red", 40.0, P.AUTO_WINDOW))
        self.assertTrue(P.parked(self.V, path((39, 45, *BLUE_ZONE)), "blue", 40.0, P.AUTO_WINDOW))

    def test_in_the_middle_is_not(self):
        self.assertFalse(P.parked(self.V, path((39, 45, 6.0, 6.0)), "red", 40.0, P.AUTO_WINDOW))

    def test_in_the_other_alliances_zone_is_not(self):
        self.assertFalse(P.parked(self.V, path((39, 45, *BLUE_ZONE)), "red", 40.0, P.AUTO_WINDOW))

    def test_partly_inside_counts(self):
        # the near edge 0.6 ft beyond the zone's audience-side tape: the robot still reaches into the zone
        self.assertTrue(P.parked(self.V, path((39, 45, 0.8, 4.6)), "red", 40.0, P.AUTO_WINDOW))

    def test_well_outside_does_not(self):
        self.assertFalse(P.parked(self.V, path((39, 45, 3.5, 3.5)), "red", 40.0, P.AUTO_WINDOW))

    def test_not_seen_then_is_unknown(self):
        self.assertIsNone(P.parked(self.V, path((0, 20, *RED_ZONE)), "red", 40.0, P.AUTO_WINDOW))

    def test_the_majority_of_the_window_decides(self):
        p = path((39, 40.5, *RED_ZONE), (40.75, 45, 6.0, 6.0))
        self.assertFalse(P.parked(self.V, p, "red", 40.0, P.AUTO_WINDOW))

    def test_a_moved_zone_is_judged_where_it_was_found(self):
        moved = P.view(M, 0, {"red": (1.5, 0.0)})       # the tape is 1.5 ft further in than the fit says
        self.assertTrue(P.parked(moved, path((39, 45, 2.6, 3.5)), "red", 40.0, P.AUTO_WINDOW, margin=0.0))
        self.assertFalse(P.parked(P.view(M), path((39, 45, 2.6, 3.5)), "red", 40.0, P.AUTO_WINDOW, margin=0.0))


class LocateTests(unittest.TestCase):
    def test_tape_where_the_fit_says(self):
        loc = P.locate_zones([with_tape(textured())], M)
        self.assertEqual(loc["turn"], 0)
        for a in ("red", "blue"):
            self.assertTrue(loc[a]["found"])
            self.assertLessEqual(max(abs(x) for x in loc[a]["shift"]), 0.25)

    def test_tape_away_from_the_fit_is_found(self):
        loc = P.locate_zones([with_tape(textured(), shift=(0.75, -1.0))], M)
        self.assertTrue(loc["red"]["found"])
        self.assertAlmostEqual(loc["red"]["shift"][0], 0.75, delta=0.25)
        self.assertAlmostEqual(loc["red"]["shift"][1], -1.0, delta=0.25)

    def test_a_camera_behind_the_field_is_half_a_turn(self):
        loc = P.locate_zones([with_tape(textured(), turn=2)], M)
        self.assertEqual(loc["turn"], 2)
        self.assertTrue(loc["red"]["found"] and loc["blue"]["found"])

    def test_no_tape_is_not_found(self):
        loc = P.locate_zones([textured()], M)
        self.assertFalse(loc["red"]["found"] or loc["blue"]["found"])

    def test_a_block_of_colour_is_not_tape(self):
        frame = textured()
        inv = np.linalg.inv(M)
        x0, y0, x1, y1 = P.ZONES["red"]
        quad = cv2.perspectiveTransform(np.array([[[x0 - 0.5, y0 - 0.5], [x1 + 0.5, y0 - 0.5], [x1 + 0.5, y1 + 0.5],
                                                   [x0 - 0.5, y1 + 0.5]]]), inv)[0]
        cv2.fillPoly(frame, [np.int32(quad)], (40, 30, 220))          # a red banner or bumper over the zone
        self.assertFalse(P.locate_zones([frame], M)["red"]["found"])

    def test_without_frames_or_field(self):
        self.assertIsNone(P.locate_zones([], M))
        self.assertIsNone(P.locate_zones([textured()], None))


class RegisterTests(unittest.TestCase):
    def test_the_same_view_moved_is_matched(self):
        a = textured(3)
        shift = np.float32([[1, 0, 25], [0, 1, -15]])
        b = cv2.warpAffine(a, shift, (a.shape[1], a.shape[0]))
        H = P.register(a, b)
        self.assertIsNotNone(H)
        moved = cv2.perspectiveTransform(np.array([[[640.0, 360.0]]]), H)[0, 0]
        np.testing.assert_allclose(moved, [665, 345], atol=2)

    def test_another_camera_is_not(self):
        self.assertIsNone(P.register(textured(3), textured(4)))


class FindViewsTests(unittest.TestCase):
    def test_zones_found_before_the_match_hold_in_the_same_view(self):
        pre = with_tape(textured(5), shift=(0.5, 0.0))
        later = textured(5)                       # robots now cover the tape: the same picture otherwise
        views = P.find_views({"start": [pre], "auto": [later], "teleop": [later]},
                             {"start": M, "auto": None, "teleop": None})
        self.assertEqual(views["start"]["zones_found"], ["blue", "red"])
        self.assertEqual(views["auto"]["source"], "tape, same view")
        self.assertAlmostEqual(views["auto"]["zones"]["red"][0], 0.5, delta=0.25)

    def test_a_cut_to_another_camera_without_its_tape_is_not_judged(self):
        views = P.find_views({"start": [with_tape(textured(5))], "auto": [textured(6)], "teleop": [textured(6)]},
                             {"start": M, "auto": M, "teleop": None})
        self.assertIsNone(views["auto"])
        self.assertIsNone(views["teleop"])

    def test_a_cut_to_a_camera_whose_tape_shows_is(self):
        other = matrix_from_corners([[300.0, 150.0], [980.0, 150.0], [1250.0, 700.0], [30.0, 700.0]])
        views = P.find_views({"start": [with_tape(textured(5))], "auto": [with_tape(textured(6), other)],
                              "teleop": [textured(6)]}, {"start": M, "auto": other, "teleop": None})
        self.assertEqual(views["auto"]["source"], "tape, new view")

    def test_without_the_start_field_nothing_is_carried_over(self):
        views = P.find_views({"start": [with_tape(textured(5))], "auto": [textured(5)]}, {"start": None})
        self.assertIsNone(views["auto"])


class ParkCountsTests(unittest.TestCase):
    def paths(self):
        return {
            "R1": path((39, 45, *RED_ZONE), (167, 171, *RED_ZONE)),     # parks both times
            "R2": path((39, 45, 4.0, 6.0), (167, 171, *RED_ZONE)),      # parks at the end only
            "B1": path((39, 45, *BLUE_ZONE)),                            # gone by the buzzer
            "B2": path((39, 45, 8.0, 6.0), (167, 171, 8.0, 6.0)),
        }

    def test_counts_per_alliance_and_robot(self):
        v = P.view(M)
        res = P.park_counts({"auto": v, "teleop": v}, self.paths(), CLOCK)
        self.assertEqual(res["red"], {"auto": 1, "teleop": 2, "not_seen": 0})
        self.assertEqual(res["blue"], {"auto": 1, "teleop": 0, "not_seen": 1})
        self.assertEqual(res["robots"]["B1"], {"auto": True, "teleop": None})
        self.assertEqual(res["robots"]["R2"], {"auto": False, "teleop": True})

    def test_an_alliance_whose_zone_was_not_found_is_not_judged(self):
        v = P.view(M, 0, {"red": (0.0, 0.0)})
        res = P.park_counts({"auto": v, "teleop": None}, self.paths(), CLOCK)
        self.assertEqual(res["red"], {"auto": 1, "teleop": None, "not_seen": 0})
        self.assertEqual(res["blue"], {"auto": None, "teleop": None, "not_seen": 0})
        self.assertIsNone(res["robots"]["B1"]["auto"])
        self.assertEqual(res["views"]["auto"]["source"], "fit")

    def test_needs_a_view_and_a_clock(self):
        v = P.view(M)
        self.assertIsNone(P.park_counts({"auto": None, "teleop": None}, self.paths(), CLOCK))
        self.assertIsNone(P.park_counts({"auto": v, "teleop": v}, self.paths(), None))

    def test_unnamed_and_empty_paths_are_skipped(self):
        v = P.view(M)
        res = P.park_counts({"auto": v, "teleop": v}, {"-": path((39, 45, *RED_ZONE)), "R1": []}, CLOCK)
        self.assertEqual(res["robots"], {})

    def test_official_park(self):
        self.assertEqual(P.official_park({"autoParkPoints1": 0, "autoParkPoints2": 5, "dcParkPoints1": 5,
                                          "dcParkPoints2": 5}), {"auto": 1, "teleop": 2})


class FromVideoTests(unittest.TestCase):
    def test_saved_corners_and_tape_in_a_video(self):
        frame = with_tape(textured(7))
        with tempfile.TemporaryDirectory() as folder:
            video = str(Path(folder) / "match.mp4")
            writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (1280, 720))
            for _ in range(5 * 175):
                writer.write(frame)
            writer.release()
            res = P.park_from_video(video, CLOCK, {"R1": path((39, 45, *RED_ZONE), (167, 171, *RED_ZONE))},
                                    matrix=M)
        self.assertEqual(res["red"]["auto"], 1)
        self.assertEqual(res["red"]["teleop"], 1)
        self.assertEqual(res["views"]["auto"]["source"], "tape, same view")

    def test_nothing_without_a_clock_or_a_field(self):
        self.assertIsNone(P.park_from_video("x.mp4", None, {}, matrix=M))
        self.assertIsNone(P.park_from_video("x.mp4", CLOCK, {}))


class AnalysisParkTests(unittest.TestCase):
    def test_no_match_clock_means_no_park(self):
        from analysis_fixtures import StubDetector, write_video
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with tempfile.TemporaryDirectory() as folder:
            video = write_video(Path(folder) / "clip.mp4")
            result = analyze_video(video, AnalysisOptions(read_overlay=False, field_corners=[[0, 0], [320, 0],
                                                                                            [320, 180], [0, 180]]),
                                   detector=StubDetector())
        self.assertIsNone(result["park"])
        self.assertTrue(all(r["park"] is None for r in result["robots"].values()))
        self.assertIsNone((result["vision_score"] or {}).get("red", {}).get("park"))   # never in the score


if __name__ == "__main__":
    unittest.main()
