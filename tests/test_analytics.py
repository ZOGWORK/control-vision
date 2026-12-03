import unittest
from pathlib import Path

import numpy as np

from control_vision.analytics.engine import Intake, MatchAnalyzer, Shot, _nearest_robot_at
from control_vision.analytics.overlay import OverlaySample, OverlayTimeline
from control_vision.analytics.frames import trail_image
from control_vision.analytics.hive import cells_near, fill_fraction
from control_vision.analytics.io import (cache_tagged, extract_tar_swap, load_or, load_overlay, load_track_cache,
                                        restore_stranded, single_instance, swap_dir, tag_cache, write_atomic)
from control_vision.analytics.report import attribute_tips, build_report, classify_by_cells, learn_target_zones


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

    def test_merged_tips_count_their_shots_once_per_tip(self):
        an = MatchAnalyzer(30.0)
        for t in (10.0, 11.0, 12.0):
            s = shot(t)
            s.path = [(t - 0.5, 150.0, 400.0), (t, 150.0, 150.0)]  # ends in the red CELL
            an.shots.append(s)
        # red counter 0 -> 2 in one sample at t=13: two tips from one window of 3 shots
        ov = OverlayTimeline(True, [OverlaySample(float(t), 0 if t < 13 else 2, 0, None, None, None) for t in range(25)])
        rep = build_report(an, 1920, ov, cell_track=[(float(t), [RED, BLUE]) for t in range(25)])
        self.assertEqual(rep["robots"]["R1"]["tips"], 2)
        self.assertEqual(rep["robots"]["R1"]["shots_per_tip"], 1.5)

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


class SaveDetectionsTest(unittest.TestCase):
    def test_uncomputed_colour_survives_a_round_trip(self):
        import tempfile
        from control_vision.analytics.detect import FrameDetections, load_detections, save_detections
        d = FrameDetections(0, 0.0, np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([0.9]), np.array([0], np.int16), None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.npz"
            save_detections([d], path, 30.0, (1920, 1080))
            self.assertIsNone(load_detections(path)[0][0].colour)


class MixedColourTest(unittest.TestCase):
    def test_mixed_list_loads_as_not_computed(self):
        import tempfile
        from control_vision.analytics.detect import FrameDetections, load_detections, save_detections
        box, sc, cl = np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([0.9]), np.array([0], np.int16)
        dets = [FrameDetections(0, 0.0, box, sc, cl, None), FrameDetections(1, 0.1, box, sc, cl, np.array([1], np.int8))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.npz"
            save_detections(dets, path, 30.0, (1920, 1080))
            self.assertTrue(all(d.colour is None for d in load_detections(path)[0]))


class BuzzerTipTest(unittest.TestCase):
    def test_tip_read_in_the_last_two_samples_counts(self):
        tips = [0, 1, 1, 1, 1, 1, 1, 1, 2, 2]
        tl = OverlayTimeline(True, [OverlaySample(float(i), v, None, None, None, None) for i, v in enumerate(tips)])
        self.assertEqual(tl.final("red_tips"), 2)
        st = tl.steps("red_tips")
        self.assertEqual(len(st), 2)  # the buzzer tip has its own step, at the end
        self.assertGreaterEqual(st[-1][0], 8.0)

    def test_zero_area_cell_box_dropped(self):
        from control_vision.analytics.hive import parse_cell_track
        tr = parse_cell_track([[1.0, [["red", [100, 100, 100, 100], 0.9], ["blue", [0, 0, 10, 10], 0.8]]]])
        self.assertEqual([c[0] for c in tr[0][1]], ["blue"])


class MatchEndTest(unittest.TestCase):
    def test_single_zero_misread_mid_match_is_ignored(self):
        timers = ["2:00", "0:00", "1:58", "1:57", "0:00", "0:00"]
        tl = OverlayTimeline(True, [OverlaySample(float(i), None, None, None, None, x) for i, x in enumerate(timers)])
        self.assertEqual(tl.match_end(), 4.0)

    def test_misread_first_reading_is_not_the_baseline(self):
        timers = ["2:29", "2:30", "2:30", "2:30", "2:29", "2:28"]
        tl = OverlayTimeline(True, [OverlaySample(float(i), None, None, None, None, x) for i, x in enumerate(timers)])
        self.assertEqual(tl.match_start(), 4.0)

    def test_malformed_colon_forms_are_unreadable(self):
        from control_vision.analytics.overlay import canon_timer
        self.assertEqual([canon_timer(x) for x in ("2:300", "10:5", "12:30")], [None, None, "12:30"])

    def test_single_misread_before_the_start_is_ignored(self):
        timers = ["2:30", "2:29", "2:30", "2:30", "2:29", "2:28"]
        tl = OverlayTimeline(True, [OverlaySample(float(i), None, None, None, None, x) for i, x in enumerate(timers)])
        self.assertEqual(tl.match_start(), 4.0)

    def test_timer_reads_without_colon_or_with_leading_zero_are_one_form(self):
        from control_vision.analytics.overlay import canon_timer
        self.assertEqual([canon_timer(x) for x in ("230", "02:30", "2:30", "000", "0:00", "2:3", "7:75", "")],
                         ["2:30", "2:30", "2:30", "0:00", "0:00", None, None, None])
        timers = ["2:30", "02:30", "229", "1:00", "000", "0:00"]
        tl = OverlayTimeline(True, [OverlaySample(float(i), None, None, None, None, x) for i, x in enumerate(timers)])
        self.assertEqual((tl.match_start(), tl.match_end()), (2.0, 4.0))


class EmptyDetectionsTest(unittest.TestCase):
    def test_empty_detections_round_trip(self):
        import tempfile
        from control_vision.analytics.detect import load_detections, save_detections
        with tempfile.TemporaryDirectory() as d:
            save_detections([], Path(d) / "e.npz", 30.0, (1920, 1080))
            dets, fps, size = load_detections(Path(d) / "e.npz")
            self.assertEqual((dets, fps, tuple(size)), ([], 30.0, (1920, 1080)))


class SplitFlightTest(unittest.TestCase):
    def test_flight_lost_behind_the_hive_counts_once(self):
        from control_vision.analytics.engine import merge_split_flights
        a = shot(10.0)
        a.track_id, a.path, a.end = 1, [(9.9, 100.0, 300.0), (10.0, 110.0, 280.0)], (110.0, 280.0)
        b = shot(10.8)
        b.track_id, b.t_start, b.launch = 2, 10.2, (130.0, 240.0)  # where 0.2 s more of a's flight puts the ball (tol 40 px)
        b.path, b.end = [(10.2, 130.0, 240.0), (10.8, 190.0, 260.0)], (190.0, 260.0)
        far = shot(11.5)
        far.track_id, far.t_start, far.launch = 3, 10.3, (900.0, 600.0)
        far.path = [(10.3, 900.0, 600.0)]
        out = merge_split_flights([a, b, far])
        self.assertEqual(len(out), 2)
        self.assertEqual((out[0].t_end, out[0].end), (10.8, (190.0, 260.0)))


    def test_continuation_found_past_a_volley(self):
        from control_vision.analytics.engine import merge_split_flights
        a = shot(10.0)
        a.track_id, a.path, a.end = 1, [(9.9, 100.0, 300.0), (10.0, 110.0, 280.0)], (110.0, 280.0)
        others = []
        for k in range(10):  # ten other robots' shots start between a's end and its continuation
            o = shot(11.0)
            o.track_id, o.t_start, o.launch, o.robot = 10 + k, 10.05 + k * 0.01, (900.0 + 50 * k, 600.0), None
            o.path = [(o.t_start, 900.0 + 50 * k, 600.0)]
            others.append(o)
        b = shot(10.8)
        b.track_id, b.t_start, b.launch = 2, 10.2, (130.0, 240.0)
        b.path, b.end = [(10.2, 130.0, 240.0), (10.8, 190.0, 260.0)], (190.0, 260.0)
        out = merge_split_flights([a, b] + others)
        self.assertEqual(len(out), 11)
        self.assertEqual(out[0].end, (190.0, 260.0))

class LiveAtEndIntakeTest(unittest.TestCase):
    def test_ball_still_visible_at_clip_end_is_not_an_intake(self):
        from control_vision.analytics.engine import BallTrack, track_to_intake
        an = MatchAnalyzer(30.0)
        pts = [(i / 30.0, 100.0, 100.0, 10.0, 0.9, 1) for i in range(8)]  # class 1 = POLLEN
        tr = BallTrack(1, pts, near_robot=[None] * 5 + ["R1"] * 3, cls_votes={1: 1.0})
        self.assertIsNotNone(track_to_intake(tr, an.robots))
        tr.ended_live = True
        self.assertIsNone(track_to_intake(tr, an.robots))


class CellTrackParseTest(unittest.TestCase):
    def test_wrong_shape_raises(self):
        from control_vision.analytics.hive import parse_cell_track
        self.assertEqual(parse_cell_track([[1, [["red", [0, 0, 1, 1], 0.5]]]]), [(1.0, [("red", (0.0, 0.0, 1.0, 1.0), 0.5)])])
        for bad in ([1, 2], [[1, [["red", [0, 0], 0.5]]]], {}):
            with self.assertRaises((TypeError, ValueError)):
                parse_cell_track(bad)


class PathlessShotTest(unittest.TestCase):
    def test_shot_without_path_uses_its_end_point(self):
        an = MatchAnalyzer(30.0)
        s = shot(10.0, outcome="miss")
        s.end = (150.0, 150.0)  # inside the red CELL, no path recorded
        an.shots = [s]
        classify_by_cells(an, [(10.0, [RED, BLUE])])
        self.assertEqual(s.outcome, "hive")


class HeldTest(unittest.TestCase):
    def test_intake_and_shot_in_one_frame_need_no_preload(self):
        from control_vision.analytics.engine import Intake
        from control_vision.analytics.report import held_timeline
        an = MatchAnalyzer(30.0)
        s = shot(10.5)
        s.t_start = 10.0
        an.shots, an.intakes = [s], [Intake("R1", "red", 10.0, "pollen", (0.0, 0.0))]
        self.assertEqual(held_timeline(an)["R1"]["preload_inferred"], 0)


class RobotSeedTest(unittest.TestCase):
    def test_robot_at_the_right_edge_seeds_a_slot(self):
        from control_vision.analytics.detect import FrameDetections
        an = MatchAnalyzer(30.0)
        d = FrameDetections(0, 0.0, np.array([[1800.0, 500.0, 1900.0, 600.0]]), np.array([0.9]),
                            np.array([0], np.int16), np.array([2], np.int8))  # blue robot at x = 1850 px
        self.assertEqual(an.robots.update(d, None), {0: "B1"})


class NearestRobotTest(unittest.TestCase):
    def test_finds_robot_early_in_a_long_path(self):
        an = MatchAnalyzer(30.0)
        r = an.robots.slots["R1"]
        r.path = [(i / 30.0, 500.0, 600.0) for i in range(30 * 240)]
        r.box = np.array([450.0, 500.0, 550.0, 600.0])
        self.assertEqual(_nearest_robot_at(an.robots, 60.0, 500.0, 560.0, 10.0, alliance="red", loose=True), "R1")

    def test_uses_robot_size_at_that_time(self):
        an = MatchAnalyzer(30.0)
        r = an.robots.slots["R1"]
        # 100 px wide at t=10, the camera later zooms out to a 20 px box
        r.path = [(10.0, 500.0, 600.0, 100.0, 100.0)]
        r.box = np.array([490.0, 580.0, 510.0, 600.0])
        # 80 px from the centre then: inside 1.2 x 100, outside 1.2 x 20 and 6 x s
        self.assertEqual(_nearest_robot_at(an.robots, 10.0, 580.0, 550.0, 5.0), "R1")


class EmptyArchiveTest(unittest.TestCase):
    def test_empty_tar_keeps_previous_copy(self):
        import io as _io, tarfile, tempfile
        from control_vision.analytics.io import extract_tar_swap
        buf = _io.BytesIO()
        tarfile.open(fileobj=buf, mode="w").close()  # valid, padded, no entries
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "amelia"
            (dst / "reports").mkdir(parents=True)
            (dst / "reports" / "x.json").write_text("{}")
            with self.assertRaises(OSError):
                extract_tar_swap(buf.getvalue(), dst)
            self.assertTrue((dst / "reports" / "x.json").exists())
            buf = _io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as t:  # only empty folders, as a mini with no results yet sends
                ti = tarfile.TarInfo("reports"); ti.type = tarfile.DIRTYPE; t.addfile(ti)
            with self.assertRaises(OSError):
                extract_tar_swap(buf.getvalue(), dst)
            self.assertTrue((dst / "reports" / "x.json").exists())


class SwapLockReaderTest(unittest.TestCase):
    def test_same_directory_twice_is_locked_once(self):
        import tempfile
        from control_vision.analytics.io import hold_swap_locks
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "final"
            held = hold_swap_locks([a, Path(d) / "." / "final"], wait_s=1.0)
            self.assertEqual(len(held), 1)
            for h in held:
                h.close()


class SingleInstanceTest(unittest.TestCase):
    def test_second_holder_refused_until_release(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "w.lock"
            a = single_instance(lock)
            self.assertIsNotNone(a)
            self.assertIsNone(single_instance(lock))
            a.close()
            b = single_instance(lock)
            self.assertIsNotNone(b)
            b.close()


class ZoneAllianceTest(unittest.TestCase):
    def test_uncoloured_nearest_zone_keeps_alliance(self):
        from control_vision.analytics.report import assign_alliance_by_zone
        an = MatchAnalyzer(30.0)
        s = shot(10.0, alliance="blue")
        s.path = [(10.0, 300.0, 100.0)]  # ends in the uncoloured zone; the red one is 1 radius further
        an.shots = [s]
        self.assertEqual(assign_alliance_by_zone(an, [(100.0, 100.0, 100.0), (300.0, 100.0, 100.0)], ["red", None]), 0)
        self.assertEqual(s.alliance, "blue")


class FileDigestTest(unittest.TestCase):
    def test_same_name_other_bytes_differ(self):
        import tempfile
        from control_vision.analytics.io import file_digest
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "best.pt"
            w.write_bytes(b"a")
            a = file_digest(w)
            w.write_bytes(b"b")
            self.assertNotEqual(a, file_digest(w))


class BoundaryHitTest(unittest.TestCase):
    def test_tail_in_both_padded_boxes_counts_for_the_nearer_cell(self):
        an = MatchAnalyzer(30.0)
        s = shot(10.0, alliance="red", outcome="miss")
        s.path = [(9.5, 210.0, 400.0), (10.0, 207.0, 150.0)]  # inside both padded boxes, nearer the right one
        an.shots = [s]
        red, blue = ("red", (100.0, 100.0, 200.0, 200.0), 0.9), ("blue", (205.0, 100.0, 305.0, 200.0), 0.9)
        classify_by_cells(an, [(10.0, [red, blue])])
        self.assertEqual((s.outcome, s.alliance), ("hive", "blue"))


class IntakeDedupTest(unittest.TestCase):
    def test_regrab_with_another_robot_in_between(self):
        an = MatchAnalyzer(30.0)
        an.intakes = [Intake("R1", "red", 10.0, "pollen", (100.0, 100.0)),
                      Intake("B1", "blue", 10.1, "pollen", (600.0, 100.0)),
                      Intake("R1", "red", 10.2, "pollen", (105.0, 100.0))]
        an._post()
        self.assertEqual([i.robot for i in an.intakes], ["R1", "B1"])


class OverlayFinalTest(unittest.TestCase):
    def test_tip_in_the_last_seconds_counts(self):
        tl = OverlayTimeline(True, [OverlaySample(float(i), v, None, None, None, None)
                                    for i, v in enumerate([2, 2, 2, 2, 2, 3, 3, 3])])
        self.assertEqual(tl.final("red_tips"), 3)

    def test_final_score_follows_late_scoring(self):
        tl = OverlayTimeline(True, [OverlaySample(float(i), None, None, v, None, None)
                                    for i, v in enumerate([100, 100, 100, 100, 102, 104, 106])])
        self.assertEqual(tl.final("red_score"), 104)


class ZonesTest(unittest.TestCase):
    def test_side_by_side_cells_get_two_zones(self):
        ends = [(890.0 + dx, 197.0) for dx in (-5, 0, 5, 3)] + [(1082.0 + dx, 185.0) for dx in (-5, 0, 5, 3)]
        shots = []
        for x, y in ends:
            s = shot(10.0)
            s.end = (x, y)
            shots.append(s)
        self.assertEqual(len(learn_target_zones(shots, 1920)), 2)

    def test_minority_cell_keeps_its_zone(self):
        ends = [(890.0 + (i % 7) - 3, 197.0) for i in range(36)] + [(1082.0 + dx, 185.0) for dx in (-5, 0, 5, 3)]
        shots = []
        for x, y in ends:
            s = shot(10.0)
            s.end = (x, y)
            shots.append(s)
        self.assertEqual(len(learn_target_zones(shots, 1920)), 2)  # 4 of 40 is under 12%, but all 4 that are left

    def test_cell_gap_keeps_zone_outcome(self):
        an = MatchAnalyzer(30.0)
        s = shot(100.0, outcome="hive")
        s.path = [(99.5, 150.0, 400.0), (100.0, 150.0, 150.0)]
        an.shots = [s]
        classify_by_cells(an, [(10.0, [RED, BLUE])])  # no CELL sample near t=100
        self.assertEqual(s.outcome, "hive")


class WriteAtomicTest(unittest.TestCase):
    def test_failed_write_leaves_no_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.json"

            def boom(f):
                f.write("{")
                raise OSError("disk full")
            with self.assertRaises(OSError):
                write_atomic(path, boom)
            self.assertEqual(list(Path(d).iterdir()), [])


class UnreadableVideoTest(unittest.TestCase):
    def test_missing_file_raises(self):
        from control_vision.analytics.detect import iter_frames
        with self.assertRaises(OSError):
            list(iter_frames("no-such-clip.mp4"))


class TarSwapTest(unittest.TestCase):
    def test_bad_stream_keeps_previous_copy(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "amelia"
            dst.mkdir()
            (dst / "keep.txt").write_text("good")
            with self.assertRaises(OSError):
                extract_tar_swap(b"not a tar stream", dst)
            self.assertEqual((dst / "keep.txt").read_text(), "good")
            self.assertEqual(sorted(p.name for p in Path(d).iterdir() if not p.name.endswith(".swap.lock")), ["amelia"])

    def test_remove_swapped_clears_copy_and_stranded(self):
        import tempfile
        from control_vision.analytics.io import remove_swapped
        with tempfile.TemporaryDirectory() as d:
            for n in ("amelia", "amelia.old"):
                (Path(d) / n).mkdir()
                (Path(d) / n / "x.json").write_text("{}")
            remove_swapped(Path(d) / "amelia")
            self.assertEqual([p.name for p in Path(d).iterdir() if not p.name.endswith(".swap.lock")], [])

    def test_interrupted_swap_is_restored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "final.old"
            old.mkdir()
            (old / "r.json").write_text("{}")
            restore_stranded(Path(d) / "final")  # killed after final -> final.old, before final.new -> final
            self.assertTrue((Path(d) / "final" / "r.json").exists())
            new = Path(d) / "final.new"
            new.mkdir()
            (new / "s.json").write_text("{}")
            swap_dir(new, Path(d) / "final")
            self.assertEqual(sorted(p.name for p in Path(d).iterdir() if not p.name.endswith(".swap.lock")), ["final"])
            self.assertTrue((Path(d) / "final" / "s.json").exists())

    def test_wrong_typed_caches_give_none(self):
        import pickle
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pkl"
            p.write_bytes(pickle.dumps({"not": "an overlay"}))
            self.assertIsNone(load_overlay(p))
            self.assertIsNone(load_track_cache(p))
            p.write_bytes(pickle.dumps(OverlayTimeline(True, [])))
            self.assertIsInstance(load_overlay(p), OverlayTimeline)
            p.write_bytes(pickle.dumps((MatchAnalyzer(30.0), (1920, 1080))))
            self.assertIsNotNone(load_track_cache(p))

    def test_cache_tags(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "det.npz"
            self.assertTrue(cache_tagged(p, "v050.pt 960"))  # nothing cached yet
            p.write_bytes(b"x")
            self.assertFalse(cache_tagged(p, "v050.pt 960"))  # untagged, no legacy: unknown
            # untagged with a legacy tag: stamped as the legacy model, so a different current model rejects it
            self.assertFalse(cache_tagged(p, "v060.pt 960", legacy="v050.pt 960"))
            self.assertEqual(Path(str(p) + ".tag").read_text().splitlines()[0], "v050.pt 960")
            self.assertTrue(cache_tagged(p, "v050.pt 960", legacy="v060.pt 960"))  # tagged now: legacy ignored
            self.assertFalse(cache_tagged(p, "v060.pt 960"))  # other weights
            tag_cache(p, "v060.pt 960")
            self.assertTrue(cache_tagged(p, "v060.pt 960"))
            import os
            st = p.stat()
            p.write_bytes(bytes([p.read_bytes()[0] ^ 1]) + p.read_bytes()[1:])  # same size, other bytes
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))  # same second, 1 us later (NTFS: 100 ns units)
            self.assertFalse(cache_tagged(p, "v060.pt 960"))  # the tag no longer describes this file

    def test_unreadable_cache_gives_default(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cells.json"
            p.write_text("[[1.0, [")
            self.assertIsNone(load_or(p, json.load, mode="r"))


class TrailImageTest(unittest.TestCase):
    def test_empty_window(self):
        self.assertEqual(trail_image([]).ndim, 3)


class RunUnblockedTest(unittest.TestCase):
    """A bot check or rate limit pauses and retries; any other download failure raises at once."""

    def fake(self, results):
        calls = []
        def run(cmd, **kw):
            import subprocess
            calls.append(cmd)
            code, err = results[len(calls) - 1]
            return subprocess.CompletedProcess(cmd, code, "", err)
        return run, calls

    def test_block_then_success_waits_and_retries(self):
        from control_vision.analytics.io import run_unblocked
        run, calls = self.fake([(1, "ERROR: Sign in to confirm you're not a bot"), (1, "HTTP Error 429: Too Many Requests"),
                                (0, "")])
        slept = []
        run_unblocked(["yt"], run=run, sleep=slept.append, waits=(5, 7, 9), log=lambda *a, **k: None)
        self.assertEqual(len(calls), 3)
        self.assertEqual(slept, [5, 7])

    def test_other_failure_raises_without_waiting(self):
        import subprocess
        from control_vision.analytics.io import run_unblocked
        run, calls = self.fake([(1, "ERROR: ffmpeg exited with code 8")])
        slept = []
        with self.assertRaises(subprocess.CalledProcessError) as cm:
            run_unblocked(["yt"], run=run, sleep=slept.append, waits=(5,), log=lambda *a, **k: None)
        self.assertEqual((len(calls), slept), (1, []))
        self.assertIn("ffmpeg", cm.exception.stderr)

    def test_block_that_outlasts_every_wait_raises(self):
        import subprocess
        from control_vision.analytics.io import run_unblocked
        run, calls = self.fake([(1, "not a bot")] * 3)
        slept = []
        with self.assertRaises(subprocess.CalledProcessError):
            run_unblocked(["yt"], run=run, sleep=slept.append, waits=(1, 2), log=lambda *a, **k: None)
        self.assertEqual((len(calls), slept), (3, [1, 2]))


if __name__ == "__main__":
    unittest.main()
