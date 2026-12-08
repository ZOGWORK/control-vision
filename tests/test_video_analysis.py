"""A video goes in, the analysis comes out: the pipeline, its worker and the app's Analyse video / Record flow.

The video is a tiny synthetic clip and the models are stubs (tests/analysis_fixtures.py), so this runs without YOLO
weights or a GPU. The real models are exercised on a labelled match by hand (docs/DESIGN.md "Phase 4: as built")."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import FPS, FRAMES, StubCells, StubDetector, write_video  # noqa: E402


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class TempDir(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.video = write_video(self.folder / "practice.mp4")
        old = os.environ.get("CONTROL_VISION_CONFIG_DIR")
        os.environ["CONTROL_VISION_CONFIG_DIR"] = str(self.folder / "config")
        self.addCleanup(lambda: os.environ.pop("CONTROL_VISION_CONFIG_DIR") if old is None
                        else os.environ.__setitem__("CONTROL_VISION_CONFIG_DIR", old))


class PipelineTests(TempDir):
    def run_video(self, **kwargs):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        options = kwargs.pop("options", AnalysisOptions())
        return analyze_video(self.video, options, detector=kwargs.pop("detector", StubDetector()), **kwargs)

    def test_a_video_without_a_score_overlay_is_analysed_whole(self):
        result = self.run_video(cell_model=StubCells(hit=True))
        self.assertFalse(result["overlay_present"])
        self.assertEqual(result["score_source"], "estimate")
        self.assertEqual(result["frames_analysed"], FRAMES)
        self.assertEqual(result["window"], [0.0, round(FRAMES / FPS, 2)])
        self.assertEqual(len(result["shots"]), 1)
        shot = result["shots"][0]
        self.assertEqual((shot["alliance"], shot["outcome"]), ("blue", "made"))
        self.assertAlmostEqual(shot["t"], 10 / FPS, delta=0.1)
        self.assertGreater(len(shot["path"]), 10)
        self.assertEqual(result["score"], {"red": 0, "blue": 2})  # 2 points per made shot, no tips seen
        self.assertEqual(result["timeline"]["blue"], [(shot["t_end"], 2)])
        self.assertEqual(result["size"], [320, 180])

    def test_a_flight_that_misses_the_cells_is_a_miss_for_the_launching_robot(self):
        result = self.run_video(cell_model=StubCells(hit=False))
        shot = result["shots"][0]
        self.assertEqual((shot["robot"], shot["alliance"], shot["outcome"]), ("R1", "red", "missed"))
        self.assertEqual(result["robots"]["R1"]["missed"], 1)
        self.assertEqual(result["score"], {"red": 0, "blue": 0})

    def test_without_a_cell_model_the_shot_is_still_found(self):
        result = self.run_video()
        self.assertEqual(len(result["shots"]), 1)
        self.assertIsNone(result["models"]["cell_model"])
        self.assertIsNone(result["cells_sampled"])

    def test_a_chosen_start_and_end_limit_the_frames(self):
        from control_vision.analytics.run import AnalysisOptions
        detector = StubDetector()
        result = self.run_video(detector=detector, options=AnalysisOptions(start_s=1.0, end_s=1.5))
        self.assertEqual(result["window"], [1.0, 1.5])
        self.assertLessEqual(result["frames_analysed"], 17)
        self.assertGreaterEqual(result["frames_analysed"], 14)
        with self.assertRaises(ValueError):
            self.run_video(options=AnalysisOptions(start_s=1.5, end_s=1.0))

    def test_progress_is_reported_and_cancel_stops_the_run(self):
        from control_vision.analytics.run import STAGE_DETECT, STAGE_MODELS, STAGE_SCORE
        stages = []
        self.run_video(progress=lambda stage, frac, detail: stages.append(stage))
        self.assertEqual([s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s],
                         [STAGE_MODELS, STAGE_DETECT, STAGE_SCORE])
        with self.assertRaises(InterruptedError):
            self.run_video(cancelled=lambda: True)

    def test_target_fps_picks_the_frame_step(self):
        from control_vision.analytics.run import AnalysisOptions, frame_stride
        self.assertEqual(frame_stride(60.0, AnalysisOptions(target_fps=30)), 2)
        self.assertEqual(frame_stride(59.94, AnalysisOptions(target_fps=30)), 2)
        self.assertEqual(frame_stride(50.0, AnalysisOptions(target_fps=30)), 2)
        self.assertEqual(frame_stride(30.0, AnalysisOptions(target_fps=30)), 1)
        self.assertEqual(frame_stride(24.0, AnalysisOptions(target_fps=30)), 1)
        self.assertEqual(frame_stride(60.0, AnalysisOptions(target_fps=15)), 4)
        self.assertEqual(frame_stride(60.0, AnalysisOptions(stride=3)), 3)   # no target: the stride as given
        self.assertEqual(frame_stride(60.0, AnalysisOptions()), 1)

    def test_a_60fps_video_at_30_frames_a_second_finds_the_same_shot(self):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        video = write_video(self.folder / "sixty.mp4", frames=2 * FRAMES, fps=2 * FPS)

        det = StubDetector()   # counts frames it is given: analysed frame k at 60 fps is t = k / 30, as at 30 fps
        result = analyze_video(video, AnalysisOptions(target_fps=30), detector=det)
        self.assertEqual(result["stride"], 2)
        self.assertEqual(result["frames_analysed"], FRAMES)
        self.assertEqual(len(result["shots"]), 1)

    def test_a_flight_end_covers_the_same_time_at_any_stride(self):
        from control_vision.analytics.report import TAIL_POINTS, tail_points
        self.assertEqual(tail_points(1), TAIL_POINTS)   # every frame: as before
        self.assertEqual(tail_points(2), 2)             # 60 fps at 30 a second: the last 2 points span ~the same time
        self.assertEqual(tail_points(4), 2)             # never fewer than 2

    def test_frames_shrunk_ahead_give_boxes_in_full_frame_pixels(self):
        import numpy as np
        from control_vision.analytics.detect import detect_batch, model_input_size, shrink_for_model
        self.assertEqual(model_input_size(1920, 1080, 960), (960, 540))
        self.assertEqual(model_input_size(1280, 720, 960), (960, 540))
        self.assertEqual(model_input_size(3840, 2160, 960), (960, 540))
        self.assertEqual(model_input_size(1080, 1920, 960), (540, 960))   # portrait
        self.assertIsNone(model_input_size(320, 180, 960))                # small enough: as it is
        frame = np.zeros((1080, 1920, 3), np.uint8)
        small = shrink_for_model(frame, 960)
        self.assertEqual(small.shape, (540, 960, 3))
        seen = []

        class Boxes(StubDetector):   # one box at a fixed place in whatever picture it is given
            def predict(self, frames, **kwargs):
                seen.extend(f.shape for f in frames)
                from analysis_fixtures import _Boxes, _Result
                return [_Result(_Boxes([[96, 54, 192, 108]], [1], [0.9])) for _ in frames]
        [d] = detect_batch(Boxes(), [(0, 0.0, frame)], small=[small])
        self.assertEqual(seen, [(540, 960, 3)])
        self.assertEqual(d.boxes.tolist(), [[192.0, 108.0, 384.0, 216.0]])
        [d] = detect_batch(Boxes(), [(0, 0.0, frame)])   # not shrunk: the model's boxes as they are
        self.assertEqual(d.boxes.tolist(), [[96.0, 54.0, 192.0, 108.0]])

    def test_time_left_reads_plainly(self):
        from control_vision.analytics.run import time_left_text
        self.assertEqual(time_left_text(3), "about 5 s left")
        self.assertEqual(time_left_text(42), "about 40 s left")
        self.assertEqual(time_left_text(170), "about 3 min left")

    def test_decoding_ahead_passes_frames_and_errors_in_order(self):
        from control_vision.analytics.run import Prefetch

        def source():
            yield from range(50)
            raise OSError("decoding stopped at frame 50 of 100")
        got = []
        p = Prefetch(source(), 4)
        with self.assertRaisesRegex(OSError, "decoding stopped"):
            for item in p:
                got.append(item)
        p.close()
        self.assertEqual(got, list(range(50)))
        stopped = Prefetch(iter(range(10 ** 9)), 2)   # closed early (cancel): the thread ends
        next(iter(stopped))
        stopped.close()
        self.assertFalse(stopped._thread.is_alive())

    def test_the_score_overlay_is_read_once_a_second_in_order(self):
        from unittest import mock
        from control_vision.analytics.overlay import OverlaySample
        video = write_video(self.folder / "overlay.mp4", frames=8 * 10, fps=10)

        class Reader:
            def __init__(self):
                self.times = []

            def sample(self, frame, t, top, left):
                time.sleep(0.02)   # OCR takes a while: readings finish after later frames are decoded
                self.times.append(t)
                return OverlaySample(t, 0, 0, int(round(t)), 1, "2:00")
        reader = Reader()
        with mock.patch("control_vision.analytics.overlay.locate_overlay", return_value=(75, "red")):
            from control_vision.analytics.run import AnalysisOptions, analyze_video
            result = analyze_video(video, AnalysisOptions(), detector=StubDetector(), ocr=reader)
        self.assertEqual(result["frames_analysed"], 80)
        self.assertEqual(reader.times, [float(k) for k in range(8)])
        self.assertTrue(result["overlay_present"])
        self.assertEqual(result["score_source"], "overlay")
        self.assertEqual(result["score"]["blue"], 1)

    def test_a_video_without_an_overlay_stops_looking_for_it(self):
        from unittest import mock
        video = write_video(self.folder / "long.mp4", frames=40 * 5, fps=5)
        with mock.patch("control_vision.analytics.overlay.locate_overlay", return_value=None) as locate:
            from control_vision.analytics.run import OVERLAY_GIVE_UP_SAMPLES, AnalysisOptions, analyze_video
            result = analyze_video(video, AnalysisOptions(), detector=StubDetector())
        self.assertFalse(result["overlay_present"])
        # the same give-up as reading one by one; a few readings already queued may still be looked at
        self.assertGreaterEqual(locate.call_count, OVERLAY_GIVE_UP_SAMPLES)
        self.assertLessEqual(locate.call_count, OVERLAY_GIVE_UP_SAMPLES + 4)

    def test_no_detector_is_a_clear_error(self):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with self.assertRaisesRegex(ValueError, "no detector model"):
            analyze_video(self.video, AnalysisOptions())
        with self.assertRaises(OSError):
            analyze_video(self.folder / "missing.mp4", AnalysisOptions(), detector=StubDetector())

    def test_results_are_saved_and_read_back(self):
        from control_vision.analytics.run import load_result, result_path, save_result
        result = self.run_video(cell_model=StubCells())
        path = save_result(result, result_path(self.folder, 7))
        self.assertEqual(path, self.folder / "analysis" / "video-7.json")
        back = load_result(path)
        self.assertEqual(back["score"], result["score"])
        self.assertEqual(len(back["shots"]), 1)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["version"] = 99
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(load_result(path))
        self.assertIsNone(load_result(self.folder / "nothing.json"))

    def test_estimated_points_count_made_shots_and_tips(self):
        from control_vision.analytics.run import estimate_points, summary
        shots = [{"t_end": 5.0, "alliance": "red", "outcome": "made"},
                 {"t_end": 6.0, "alliance": "red", "outcome": "missed"},
                 {"t_end": 9.0, "alliance": "red", "outcome": "made"}]
        tips = [{"t": 7.0, "alliance": "red"}]
        self.assertEqual(estimate_points(shots, tips, "red"), [(5.0, 2), (7.0, 22), (9.0, 24)])
        self.assertEqual(estimate_points(shots, tips, "blue"), [])
        totals = summary({"shots": [dict(s, alliance=s["alliance"]) for s in shots], "tips": tips})
        self.assertEqual(totals["red"], {"shots": 3, "made": 2, "missed": 1, "tips": 1})


    def test_video_points_without_an_overlay_reset_the_cell_at_each_tip(self):
        from control_vision.analytics.run import video_points
        shots = [{"t_end": 2.0, "alliance": "red", "outcome": "made"},
                 {"t_end": 3.0, "alliance": "red", "outcome": "made"},
                 {"t_end": 4.0, "alliance": "red", "outcome": "missed"},
                 {"t_end": 6.0, "alliance": "red", "outcome": "made"},
                 {"t_end": 6.5, "alliance": "blue", "outcome": "made"}]
        tips = [{"t": 5.0, "alliance": "red"}]
        # 2 balls in, a TIP empties the CELL (20), then 1 ball in: 20 + 2, not 20 + 3 x 2
        self.assertEqual(video_points(shots, tips, "red"), [(2.0, 2), (3.0, 4), (5.0, 20), (6.0, 22)])
        self.assertEqual(video_points(shots, tips, "blue"), [(6.5, 2)])
        self.assertEqual(video_points([], [], "red"), [])

    def test_balls_left_in_the_cell_at_the_end_are_made_shots_since_the_last_tip_capped_at_a_full_cell(self):
        from control_vision.analytics.run import CELL_FULL, cell_balls_at_end
        made = lambda t, a="red": {"t_end": t, "alliance": a, "outcome": "made"}
        shots = [made(1.0), made(2.0), made(6.0), made(7.0), made(150.0), made(8.0, "blue")]
        tips = [{"t": 5.0, "alliance": "red"}]
        self.assertEqual(cell_balls_at_end(shots, tips, "red"), 3)            # 6, 7 and 150 s
        self.assertEqual(cell_balls_at_end(shots, tips, "red", end=100.0), 2)  # 150 s is after the match
        self.assertEqual(cell_balls_at_end(shots, tips, "blue"), 1)          # no blue tip: all its made shots
        self.assertEqual(cell_balls_at_end([made(float(t)) for t in range(10, 30)], tips, "red"), CELL_FULL)

    def test_end_cell_balls_go_on_the_last_live_reading_and_follow_shot_fixes(self):
        from control_vision.analytics.run import add_end_cell
        from control_vision.app.shot_fixes import apply_shot_fixes
        made = lambda t, a="red": {"t": t - 1.0, "t_end": t, "alliance": a, "outcome": "made", "robot": None}
        shots = [made(150.0), made(155.0)]
        tips = [{"t": 140.0, "alliance": "red"}]
        # a referee-entry rise after the buzzer (160 s) is not the base, and the timeline stays in time order
        ov = [(100.0, 156), (140.0, 176), (170.0, 180)]
        score, timeline, balls = add_end_cell(ov, 180, shots, tips, "red", 160.0)
        self.assertEqual((score, balls), (180, 2))
        self.assertEqual(timeline, [(100.0, 156), (140.0, 176), (160.0, 180)])
        self.assertEqual(add_end_cell(ov, 180, [], tips, "red", 160.0), (180, ov, 0))   # no balls: as read
        self.assertEqual(add_end_cell(ov, 180, shots, tips, "red", None), (180, ov, 0))  # no buzzer seen: as read
        self.assertEqual(add_end_cell([(170.0, 180)], 180, shots, tips, "red", 160.0)[2], 0)   # only post-match readings
        result = {"score_source": "overlay", "score": {"red": score, "blue": 0}, "timeline": {"red": timeline},
                  "shots": shots, "tips": tips, "robots": {},
                  "cell_end": {"red": {"base": 180, "end": 160.0, "timeline": ov, "balls": balls}}}
        shown = apply_shot_fixes(result, {"154.00": {"outcome": "missed"}})
        self.assertEqual(shown["score"]["red"], 178)
        self.assertEqual(result["score"]["red"], 180)   # the saved result is not changed

    def test_a_shot_fix_keeps_the_hive_pose_score_capped(self):
        from control_vision.analytics.run import CELL_FULL, MADE_POINTS
        from control_vision.app.shot_fixes import apply_shot_fixes
        shots = [{"t": float(k), "t_end": k + 0.5, "alliance": "red", "outcome": "made", "robot": None}
                 for k in range(10)] + [{"t": 20.0, "t_end": 20.5, "alliance": "red", "outcome": "missed", "robot": None}]
        result = {"score_source": "estimate", "counts": {"alliances": {}}, "shots": shots, "tips": [], "robots": {},
                  "score": {"red": 0, "blue": 0}, "timeline": {}}
        shown = apply_shot_fixes(result, {"20.00": {"outcome": "made"}})
        self.assertEqual(shown["score"]["red"], MADE_POINTS * CELL_FULL)

    def test_video_tips_come_from_the_hive_pose_counts_and_go_to_the_shooting_robot(self):
        from control_vision.analytics.engine import Shot
        from control_vision.analytics.run import video_tips
        shot = Shot.__new__(Shot)
        shot.__dict__.update(alliance="blue", t_end=9.0, outcome="hive", robot="B1")
        counts = {"alliances": {"red": {"tips": []}, "blue": {"tips": [{"t": 10.0, "period": "teleop"}]}}}
        tips = video_tips([shot], counts)
        self.assertEqual([(x["t"], x["alliance"], x["robot"]) for x in tips], [(10.0, "blue", "B1")])


class DeviceTests(unittest.TestCase):
    """The GPU is used when torch can see one; otherwise the CPU (torch.cuda mocked: CI has no GPU)."""

    def patched(self, cuda: bool, mps: bool = False, name="NVIDIA GeForce RTX 4050 Laptop GPU"):
        from unittest.mock import patch
        import torch
        stack = [patch.object(torch.cuda, "is_available", return_value=cuda),
                 patch.object(torch.cuda, "get_device_name", return_value=name),
                 patch.object(torch.backends.mps, "is_available", return_value=mps)]
        for p in stack:
            p.start()
            self.addCleanup(p.stop)

    def test_cuda_is_gpu_zero_in_half_precision(self):
        from control_vision.analytics.run import describe_device, pick_device
        self.patched(cuda=True)
        self.assertEqual(pick_device(), (0, True))
        self.assertEqual(describe_device(), "Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU")

    def test_no_gpu_is_the_cpu_in_full_precision(self):
        from control_vision.analytics.run import describe_device, pick_device
        self.patched(cuda=False)
        self.assertEqual(pick_device(), ("cpu", False))
        self.assertEqual(describe_device(), "Using CPU (slower)")

    def test_apple_gpu_and_explicit_devices(self):
        from control_vision.analytics.run import pick_device
        self.patched(cuda=False, mps=True)
        self.assertEqual(pick_device(), ("mps", False))
        self.assertEqual(pick_device("cpu"), ("cpu", False))
        self.assertEqual(pick_device(1), (1, True))
        self.assertEqual(pick_device("cuda:1"), ("cuda:1", True))

    def test_the_page_says_which_device(self):
        qt_app()
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        self.patched(cuda=False)
        self.assertEqual(page.show_device(), "Using CPU (slower)")
        self.assertEqual(page.device_label.text(), "Using CPU (slower)")
        self.assertIn("USER_GUIDE", page.device_label.toolTip())
        self.patched(cuda=True)
        self.assertEqual(page.show_device(), "Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU")

    def test_the_run_uses_the_chosen_device(self):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        from analysis_fixtures import write_video as make
        import tempfile as tf
        self.patched(cuda=True)
        seen = []

        class Recording(StubDetector):
            def predict(self, frames, **kwargs):
                seen.append((kwargs.get("device"), kwargs.get("half") or kwargs.get("quantize") == 16))
                return super().predict(frames, **kwargs)

        with tf.TemporaryDirectory() as folder:
            result = analyze_video(make(Path(folder) / "v.mp4"), AnalysisOptions(), detector=Recording())
        self.assertEqual(set(seen), {(0, True)})
        self.assertEqual(result["models"]["device_label"], "Using GPU: NVIDIA GeForce RTX 4050 Laptop GPU")


class SettingsAndWorkerTests(TempDir):
    def test_model_settings_are_saved_for_the_app(self):
        from control_vision.app.analysis import AnalysisSettings
        settings = AnalysisSettings.load()
        self.assertEqual(settings.detector, "")
        self.assertIn("Choose the ball and robot model", settings.problem())
        weights = self.folder / "best.pt"
        weights.write_bytes(b"x")
        self.assertEqual(settings.speed, "balanced")   # 30 frames a second unless the person chooses otherwise
        settings.detector, settings.speed = str(weights), "fastest"
        settings.save()
        again = AnalysisSettings.load()
        self.assertEqual((again.detector, again.speed), (str(weights), "fastest"))
        self.assertIsNone(again.problem())
        again.cell_model = str(self.folder / "missing.pt")
        self.assertIn("CELL model is missing", again.problem())
        options = again.options(3.0, 9.0)
        self.assertEqual((options.start_s, options.end_s, options.target_fps, options.cell_model),
                         (3.0, 9.0, 15.0, str(self.folder / "missing.pt")))
        again.speed = "accurate"
        self.assertIsNone(again.options().target_fps)   # every frame
        self.assertEqual(again.options().stride, 1)

    def test_settings_saved_before_speeds_had_names_load(self):
        from control_vision.app.analysis import AnalysisSettings
        AnalysisSettings.path().parent.mkdir(parents=True, exist_ok=True)
        for stride, speed in ((1, "balanced"), (2, "fastest"), (3, "fastest")):
            AnalysisSettings.path().write_text(json.dumps({"detector": "d.pt", "stride": stride}), encoding="utf-8")
            self.assertEqual(AnalysisSettings.load().speed, speed)
        AnalysisSettings.path().write_text(json.dumps({"speed": "warp"}), encoding="utf-8")
        self.assertEqual(AnalysisSettings.load().speed, "balanced")

    def test_worker_emits_the_result_or_the_reason_it_stopped(self):
        qt_app()
        from control_vision.analytics.run import AnalysisOptions
        from control_vision.app.analysis import AnalysisWorker
        worker = AnalysisWorker(self.video, AnalysisOptions(), {"detector": StubDetector()})
        done, failed = [], []
        worker.done.connect(done.append)
        worker.failed.connect(failed.append)
        worker.run()
        self.assertEqual((len(done), failed), (1, []))
        worker = AnalysisWorker(self.video, AnalysisOptions(), {"detector": StubDetector()})
        worker.failed.connect(failed.append)
        worker.cancel()
        worker.run()
        self.assertEqual(failed, ["Analysis was cancelled."])


class PageTests(TempDir):
    def setUp(self):
        super().setUp()
        qt_app()

    def result(self):
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        return analyze_video(self.video, AnalysisOptions(), detector=StubDetector(), cell_model=StubCells())

    def test_clock_rounds_to_the_tenth(self):
        from control_vision.app.pages.analysis import clock
        self.assertEqual(clock(83.3), "1:23.3")
        self.assertEqual(clock(5.1), "0:05.1")
        self.assertEqual(clock(59.96), "1:00")
        self.assertEqual(clock(3725.0), "1:02:05")
        self.assertEqual(clock(None), "—")

    def test_canvas_marks_use_dark_colours_in_every_theme(self):
        # Robot numbers and labels on Robots sit on video and a dark disc: light text whatever the app theme.
        from control_vision.app.frameview import tokens as canvas_tokens
        from control_vision.ui import tokens
        self.assertIs(canvas_tokens(), tokens.DARK)
        self.assertNotEqual(canvas_tokens().text, tokens.LIGHT.text)

    def test_time_window_reads_minutes_and_seconds(self):
        from control_vision.app.pages.analysis import AnalyzeVideoPage, parse_time
        self.assertEqual(parse_time("1:05"), 65.0)
        self.assertEqual(parse_time("1:00:02"), 3602.0)
        self.assertEqual(parse_time("83.5"), 83.5)
        self.assertIsNone(parse_time(" "))
        for bad in ("1::2", "a", "1:2:3:4"):
            with self.assertRaises(ValueError):
                parse_time(bad)
        page = AnalyzeVideoPage()
        self.assertEqual(page.time_window(), (0.0, None))
        page.part.setChecked(True)
        page.set_video("practice.mp4", "", 120.0)
        page.start_edit.setText("0:30")
        page.end_edit.setText("1:10")
        self.assertEqual(page.time_window(), (30.0, 70.0))
        page.end_edit.setText("0:20")
        with self.assertRaisesRegex(ValueError, "after the start"):
            page.time_window()
        page.start_edit.setText("3:00")
        page.end_edit.setText("")
        with self.assertRaisesRegex(ValueError, "after the end of the video"):
            page.time_window()

    def test_page_states_and_progress(self):
        from control_vision.analytics.run import STAGE_DETECT
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        # Three ways in, no project needed; the confirm row appears once a video is chosen.
        self.assertFalse(page.inputs.isHidden())
        self.assertTrue(page.video_card.isHidden())
        self.assertFalse(page.analyze_btn.isEnabled())
        self.assertTrue(page.window_row.isHidden())  # the whole video unless "Only part of it"
        page.set_video("practice.mp4", "320×180", 2.0)
        self.assertFalse(page.video_card.isHidden())
        self.assertTrue(page.analyze_btn.isEnabled())
        page.set_running(True)
        self.assertFalse(page.analyze_btn.isEnabled())
        self.assertFalse(page.cancel_btn.isHidden())
        page.set_progress(STAGE_DETECT, 0.5, "0:01 of 0:02")
        states = [state for _, state, _ in page.stage_list.stages()]
        self.assertEqual(states, ["done", "current", "pending", "pending"])
        self.assertEqual(page.progress_bar.value(), round(100 * (0.02 + 0.93 * 0.5)))
        page.finish("The camera file is damaged.")
        self.assertIn("failed", [state for _, state, _ in page.stage_list.stages()])
        self.assertEqual(page.error.text(), "The camera file is damaged.")
        self.assertTrue(page.cancel_btn.isHidden())

    def test_choosing_models_saves_them(self):
        from control_vision.app.analysis import AnalysisSettings
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        self.assertEqual(page.detector_label.text(), "Not chosen")
        page.set_model("detector", str(self.folder / "biobuzz.pt"))
        page.speed.setCurrentIndex(1)
        self.assertEqual(page.detector_label.text(), "biobuzz.pt")
        saved = AnalysisSettings.load()
        self.assertEqual((saved.detector, saved.speed), (str(self.folder / "biobuzz.pt"), "accurate"))

    def test_results_view_lists_shots_robots_and_seeks_to_a_shot(self):
        from control_vision.app.pages.analysis import AnalysisResultsView
        result = self.result()
        view = AnalysisResultsView()
        asked = []
        view.frame_at = lambda t: (asked.append(t), None)[1]
        seeks = []
        view.seek.connect(seeks.append)
        view.show_result(result)
        self.assertEqual(view.blue.score.text(), "2")
        self.assertIn("estimate", view.blue.detail.text())
        self.assertIn("Estimated", view.source_note.text())
        self.assertEqual(view.shots_table.rowCount(), 1)
        self.assertEqual(view.shots_table.item(0, 4).text(), "Made")
        self.assertEqual(view.kpi_made.value.text(), "1")
        self.assertGreaterEqual(view.robots_table.rowCount(), 1)
        self.assertEqual(view.tips_table.rowCount(), 0)
        self.assertIn("no tips", view.tips_note.text())
        view.shots_table.selectRow(0)
        self.assertEqual(view.preview.selected, 0)
        self.assertEqual(asked, [result["shots"][0]["t_end"]])
        self.assertEqual(seeks, [result["shots"][0]["t"]])
        self.assertIn("Blue", view.preview_caption.text())

    def test_timeline_click_seeks(self):
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        from control_vision.app.pages.analysis import ScoreTimeline
        timeline = ScoreTimeline()
        timeline.resize(400, 180)
        timeline.set_result(self.result())
        seeks = []
        timeline.seek.connect(seeks.append)
        QTest.mouseClick(timeline, Qt.MouseButton.LeftButton, pos=QPoint(timeline.PAD_L, 50))
        self.assertEqual(seeks, [0.0])
        self.assertIn("blue at 2", timeline.accessibleName())
        timeline.grab()  # paints without error

    def test_shot_view_selects_the_shot_landing_under_the_click(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from control_vision.app.pages.analysis import ShotView
        result = self.result()
        view = ShotView()
        view.resize(640, 360)
        view.set_shots(result["shots"], result["size"])
        clicked = []
        view.shot_clicked.connect(clicked.append)
        end = view.to_widget(*result["shots"][0]["end"]).toPoint()
        QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=end)
        self.assertEqual(clicked, [0])
        view.grab()


class RecordPageTests(TempDir):
    def setUp(self):
        super().setUp()
        qt_app()

    def test_no_camera_shows_an_empty_state(self):
        from control_vision.app.pages.record import RecordPage
        page = RecordPage(lambda: self.folder, list_cameras=lambda: [])
        self.assertFalse(page.no_project.isHidden())
        page.set_project(True)
        self.assertTrue(page.no_project.isHidden())
        self.assertFalse(page.no_camera.isHidden())
        self.assertTrue(page.camera_card.isHidden())
        self.assertFalse(page.record_btn.isEnabled())

    def test_a_camera_shows_the_camera_card(self):
        from control_vision.app.pages.record import RecordPage

        class Device:
            def description(self):
                return "Field camera"

        page = RecordPage(lambda: self.folder, list_cameras=lambda: [Device()])
        page.set_project(True)
        self.assertTrue(page.no_camera.isHidden())
        self.assertFalse(page.camera_card.isHidden())
        self.assertEqual(page.device_combo.itemText(0), "Field camera")
        self.assertTrue(page.record_btn.isEnabled())
        self.assertTrue(page.analyse_after.isChecked())

    def test_recordings_are_named_by_time(self):
        from datetime import datetime
        from control_vision.app.pages.record import recording_path
        self.assertEqual(recording_path(self.folder, datetime(2026, 12, 2, 9, 5, 7)).name,
                         "recording-20261202-090507.mp4")


class WindowFlowTests(TempDir):
    """The whole flow in the window: choose a video, analyse it, see the results, find them again."""

    def setUp(self):
        super().setUp()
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

    def wait_for_analysis(self, timeout=30.0):
        from PySide6.QtTest import QTest
        end = time.monotonic() + timeout
        while self.window._analysis_active and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)  # releases the GIL so the worker thread runs (QTest.qWait holds it)
        self.assertFalse(self.window._analysis_active, "analysis did not finish")
        QTest.qWait(50)

    def test_sidebar_has_analyse_video_and_record(self):
        mw = self.mw
        keys = [key for key, _, _ in mw.NAV_ENTRIES]
        self.assertLess(keys.index(mw.ANALYZE_TAB), keys.index(mw.IMPORT_TAB))
        self.assertEqual(self.window._nav_labels[mw.ANALYZE_TAB], "Analyse video")
        self.assertEqual(self.window._nav_labels[mw.RECORD_TAB], "Record")

    def test_video_in_analysis_out(self):
        mw, window = self.mw, self.window
        window._go_to_tab(mw.ANALYZE_TAB)
        self.assertFalse(window.analyze_page.inputs.isHidden())
        video_id = window.add_analysis_video(self.video)
        self.assertIsNotNone(video_id)
        self.assertEqual(window.analyze_page.video_name.text(), "practice.mp4")
        self.assertEqual(window.add_analysis_video(self.video), video_id)  # the same file is not added twice
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.assertTrue(window._analysis_active)
        self.wait_for_analysis()
        self.assertEqual(window.tabs.currentIndex(), mw.RESULTS_TAB)
        page = window.results_page
        self.assertTrue(page.showing_analysis())
        self.assertTrue(page.empty.isHidden())
        self.assertEqual(page.analysis.shots_table.rowCount(), 1)
        saved = self.folder / "analysis" / f"video-{video_id}.json"
        self.assertTrue(saved.is_file())
        # Field map opens for an analysed video and draws its shots.
        self.assertTrue(window.tabs.isTabEnabled(mw.FIELD_MAP_TAB))
        window._go_to_tab(mw.FIELD_MAP_TAB)
        self.assertFalse(window.field_map_page.shots_card.isHidden())
        self.assertEqual(len(window.field_map_page.shot_view.shots), 1)
        self.assertTrue(window.field_map_page.empty.isHidden())
        # Opening the video again later finds the saved analysis.
        window.reset_video_state()
        self.assertIsNone(window.analysis_result)
        window.load_saved_video_id(video_id)
        self.assertEqual(window.analysis_result["score"], {"red": 0, "blue": 2})
        self.assertIn("Red 0 · Blue 2", window.analyze_page.last.text())

    def test_missing_models_and_bad_times_are_explained(self):
        window = self.window
        window.add_analysis_video(self.video)
        window.start_analysis()
        self.assertFalse(window._analysis_active)
        self.assertFalse(window.analyze_page.need_model.isHidden())  # no model: the one row asks for it
        window.analyze_page.part.setChecked(True)
        window.analyze_page.start_edit.setText("x")
        window.start_analysis({"detector": StubDetector()})
        self.assertFalse(window._analysis_active)
        self.assertIn("minutes:seconds", window.analyze_page.error.text())

    def test_cancel_stops_the_analysis(self):
        window = self.window
        window.add_analysis_video(self.video)

        class Slow(StubDetector):
            def predict(self, frames, **kwargs):
                time.sleep(0.2)
                return super().predict(frames, **kwargs)

        window.start_analysis({"detector": Slow()})
        window.cancel_analysis()
        self.wait_for_analysis()
        self.assertEqual(window.analyze_page.error.text(), "Analysis was cancelled.")
        self.assertIsNone(window.analysis_result)

    def test_a_recording_is_added_and_analysed(self):
        mw, window = self.mw, self.window
        window.record_page.analyse_after.setChecked(False)
        window._recorded(self.video)
        self.assertEqual(window.tabs.currentIndex(), mw.ANALYZE_TAB)
        self.assertEqual(window.video_path, self.video)
        self.assertFalse(window._analysis_active)
        window.record_page.analyse_after.setChecked(True)
        window._recorded(self.video)  # no detector chosen: says so instead of running
        self.assertFalse(window.analyze_page.need_model.isHidden())  # no model: the one row asks for it


def _ffmpeg():
    from control_vision.analytics.decode import find_ffmpeg
    return find_ffmpeg()


@unittest.skipUnless(_ffmpeg(), "needs FFmpeg (imageio-ffmpeg)")
class FFmpegDecodeTests(TempDir):
    """AV1 is decoded through FFmpeg (analytics/decode.py): the same frames, times and pixels as OpenCV's."""

    def frames_both(self, video, stride=1, start=0.0, end=None):
        from control_vision.analytics.decode import iter_frames_ffmpeg
        from control_vision.analytics.detect import iter_frames
        from control_vision.analytics.run import probe
        info = probe(video)
        piped = list(iter_frames_ffmpeg(video, _ffmpeg(), info["fps"], (info["width"], info["height"]),
                                        info["frames"], stride, start, end))
        return piped, list(iter_frames(video, stride, start, end))

    def test_same_frames_as_opencv(self):
        import numpy as np
        for stride, start, end in ((1, 0.0, None), (2, 0.0, None), (2, 0.5, 1.5), (3, 0.4, None)):
            piped, cv = self.frames_both(self.video, stride, start, end)
            self.assertEqual([(i, round(t, 4)) for i, t, _ in piped], [(i, round(t, 4)) for i, t, _ in cv],
                             (stride, start, end))
            for k, (_, _, a) in enumerate(piped):
                # the same picture (the frame number drawn in it): nearest to OpenCV's frame k, and close in colour
                # (this MPEG-4 test clip converts a level or two apart; AV1 match streams match exactly)
                d = [float(np.abs(a.astype(int) - b.astype(int)).mean()) for _, _, b in cv]
                self.assertEqual(int(np.argmin(d)), k)
                self.assertLess(d[k], 3.0)
                self.assertTrue(a.flags.writeable)

    def test_a_file_cut_short_says_where_decoding_stopped(self):
        from control_vision.analytics.decode import iter_frames_ffmpeg
        from control_vision.analytics.run import probe
        info = probe(self.video)
        with self.assertRaisesRegex(OSError, "decoding stopped at frame"):   # told the file is 3x as long
            list(iter_frames_ffmpeg(self.video, _ffmpeg(), info["fps"], (info["width"], info["height"]),
                                    3 * info["frames"]))

    def test_the_analysis_falls_back_to_opencv_without_a_working_ffmpeg(self):
        from unittest import mock
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with mock.patch("control_vision.analytics.decode.pipe_decoder", return_value=str(self.folder / "nope.exe")):
            result = analyze_video(self.video, AnalysisOptions(), detector=StubDetector())
        self.assertEqual(result["frames_analysed"], FRAMES)
        self.assertEqual(len(result["shots"]), 1)

    def test_the_analysis_through_ffmpeg_finds_the_same_shot(self):
        from unittest import mock
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with mock.patch("control_vision.analytics.decode.pipe_decoder", return_value=_ffmpeg()):
            piped = analyze_video(self.video, AnalysisOptions(), detector=StubDetector())
        plain = analyze_video(self.video, AnalysisOptions(), detector=StubDetector())
        self.assertEqual(piped["frames_analysed"], plain["frames_analysed"])
        self.assertEqual([s["path"] for s in piped["shots"]], [s["path"] for s in plain["shots"]])

    def test_only_av1_goes_through_ffmpeg(self):
        from unittest import mock
        from control_vision.analytics.decode import DECODER_ENV, pipe_decoder
        self.assertIsNone(pipe_decoder(self.video))   # the test clip is MPEG-4: OpenCV
        self.assertIsNone(pipe_decoder("0"))          # a camera
        with mock.patch.dict(os.environ, {DECODER_ENV: "opencv"}):
            self.assertIsNone(pipe_decoder(self.video))


if __name__ == "__main__":
    unittest.main()
