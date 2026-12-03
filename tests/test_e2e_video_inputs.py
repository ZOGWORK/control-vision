"""Regression tests from the end-to-end video pass (docs/E2E_VIDEO_PASS.md): odd inputs on the simple flow.

Every input either reaches the results or says in plain words why it cannot; a file that is not a video never leaves
an empty project behind. Videos are tiny and synthesized; the models are stubs (tests/analysis_fixtures.py)."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubCells, StubDetector, write_video  # noqa: E402
from test_simple_flow import WindowTest  # noqa: E402

PLAIN_FORBIDDEN = ("Traceback", "ffprobe", "Errno", "Error:", "Exception", "cv2.", "moov")


def ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class UnreadableFiles(WindowTest):
    def choose(self, window, path):
        with mock.patch.object(self.mw.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            window.analyze_page.choose_btn.click()

    def assert_plain(self, text: str):
        self.assertTrue(text)
        for word in PLAIN_FORBIDDEN:
            self.assertNotIn(word, text)

    def test_a_file_that_is_not_a_video_says_so_and_makes_no_project(self):
        bad = self.folder / "notes.mp4"
        bad.write_text("not a video, just notes from the match\n", encoding="utf-8")
        window = self.make_window()
        self.choose(window, bad)
        page = window.analyze_page
        self.assertIsNone(window.project_id)
        self.assertFalse((self.folder / "Documents" / "Control Vision" / "notes").exists())
        self.assertFalse(page.error.isHidden())
        self.assertIn("notes.mp4 can't be opened as a video", page.error.text())
        self.assert_plain(page.error.text())
        self.assertTrue(page.video_card.isHidden())

    def test_an_empty_file_says_it_is_empty(self):
        empty = self.folder / "phone copy.mov"
        empty.write_bytes(b"")
        window = self.make_window()
        self.choose(window, empty)
        self.assertIsNone(window.project_id)
        self.assertIn("is empty (0 bytes)", window.analyze_page.error.text())
        self.assert_plain(window.analyze_page.error.text())

    def test_a_cut_off_download_says_so(self):
        good = write_video(self.folder / "whole.mp4")
        half = self.folder / "half.mp4"
        data = good.read_bytes()
        half.write_bytes(data[: len(data) // 3])
        window = self.make_window()
        self.choose(window, half)
        self.assertIsNone(window.project_id)
        self.assert_plain(window.analyze_page.error.text())

    def test_a_bad_file_then_a_good_one_goes_through(self):
        bad = self.folder / "bad.mp4"
        bad.write_bytes(b"\x00" * 4096)
        good = write_video(self.folder / "Q3 practice.mp4")
        window = self.make_window()
        self.choose(window, bad)
        self.assertIsNone(window.project_id)
        self.choose(window, good)
        self.assertIsNotNone(window.project_id)
        self.assertTrue(window.analyze_page.error.isHidden())
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.wait_for_analysis(window)
        self.assertIsNotNone(window.analysis_result)

    def test_a_path_with_spaces_and_unicode_is_analysed_and_reopened(self):
        folder = self.folder / "Matches ünïcode 試合"
        folder.mkdir()
        video = write_video(folder / "Q12 finals — Red é.MP4")
        window = self.make_window()
        self.choose(window, video)
        self.assertIsNotNone(window.video_id)
        self.assertNotIn("Set up the field", window.progress_label.text())   # no calibration gate
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.wait_for_analysis(window)
        self.assertIsNotNone(window.analysis_result)
        project = Path(window.db.path)
        video_id = window.video_id
        window.db.close()
        window.db = None
        again = self.make_window()
        self.assertTrue(again.open_project_path(project))
        again.load_saved_video_id(video_id)
        self.assertIsNotNone(again.analysis_result)
        self.assertEqual(again.video_path, video)
        # The reopened video says its analysis is saved, not that it still needs one.
        self.assertIn("saved analysis is in Results", again.progress_label.text())


class AnalysisErrors(unittest.TestCase):
    def test_a_file_damaged_part_way_says_where_and_what_to_do(self):
        from control_vision.app.analysis import analysis_error_text
        exc = OSError(r"decoding stopped at frame 554 of 1800 in C:\Users\x\match.mp4")
        text = analysis_error_text(exc, Path("C:/Users/x/match.mp4"), fps=60.0)
        self.assertEqual(text, "match.mp4 is damaged after 0:09 (of 0:30): the pictures stop decoding there. "
                               "Tick \"Only part of it\" and end at 0:08, or export the video again.")

    def test_other_failures_are_plain_too(self):
        from control_vision.app.analysis import analysis_error_text
        video = Path("C:/clips/Q1.mp4")
        for exc in (OSError(r"no frames decoded from C:\clips\Q1.mp4"), OSError(r"cannot open video C:\clips\Q1.mp4"),
                    RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
                    OSError(r"decoding stopped at frame 5 of 9 in C:\clips\Q1.mp4")):
            text = analysis_error_text(exc, video, fps=30.0)
            for word in PLAIN_FORBIDDEN + ("C:\\", "CUDA"):
                self.assertNotIn(word, text)
        self.assertEqual(analysis_error_text(ValueError("the end (3.0s) must be after the start (9.0s)"), video),
                         "The end (3.0s) must be after the start (9.0s)")

    def test_the_worker_reports_a_damaged_file_in_plain_words(self):
        import tempfile
        from test_simple_flow import qt_app
        qt_app()
        from control_vision.analytics.run import AnalysisOptions
        from control_vision.app import analysis
        with tempfile.TemporaryDirectory() as tmp:
            video = write_video(Path(tmp) / "Q4.mp4")
            worker = analysis.AnalysisWorker(video, AnalysisOptions(), {"detector": StubDetector()})
            failed = []
            worker.failed.connect(failed.append)
            with mock.patch.object(analysis, "analyze_video",
                                   side_effect=OSError(f"decoding stopped at frame 10 of 30 in {video}")):
                worker.run()
        self.assertEqual(len(failed), 1)
        self.assertTrue(failed[0].startswith("Q4.mp4 is damaged after 0:"), failed[0])
        self.assertNotIn(tmp, failed[0])


@unittest.skipUnless(ffmpeg(), "needs FFmpeg (imageio-ffmpeg)")
class CutOffVideos(unittest.TestCase):
    """A recording or download cut off part-way: the part that decodes is analysed, and the result says where the
    pictures stop (it used to fail at the end and lose the whole run)."""

    def test_a_cut_off_file_keeps_the_analysis_of_what_decodes(self):
        import tempfile
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with tempfile.TemporaryDirectory() as tmp:
            whole = write_video(Path(tmp) / "whole.mp4", frames=150)
            fast = Path(tmp) / "fast.mp4"
            subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(whole), "-c", "copy",
                            "-movflags", "+faststart", str(fast)], check=True, timeout=60)
            data = fast.read_bytes()
            cut = Path(tmp) / "cut.mp4"
            cut.write_bytes(data[: int(len(data) * 0.6)])
            result = analyze_video(cut, AnalysisOptions(), detector=StubDetector(), cell_model=StubCells())
        self.assertIsNotNone(result["damaged_after_s"])
        self.assertLess(result["damaged_after_s"], 5.0)
        self.assertGreater(result["frames_analysed"], 30)
        self.assertEqual(result["window"][1], result["damaged_after_s"])
        from test_simple_flow import qt_app
        qt_app()
        from control_vision.app.pages.analysis import AnalysisResultsView
        view = AnalysisResultsView()
        view.show_result(result)
        self.assertIn("damaged after that point", view.source_note.text())

    def test_a_whole_file_is_not_called_damaged(self):
        import tempfile
        from control_vision.analytics.run import AnalysisOptions, analyze_video
        with tempfile.TemporaryDirectory() as tmp:
            result = analyze_video(write_video(Path(tmp) / "ok.mp4"), AnalysisOptions(), detector=StubDetector())
        self.assertIsNone(result["damaged_after_s"])


def stream_frame(width: int = 1920, height: int = 1080):
    """A busy picture with an FTC Live style score band at the bottom: red at the far left, blue at the far right,
    the white timer box in the middle (what overlay.locate_overlay looks for)."""
    import numpy as np
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    s = width / 1920
    top = int(900 * s)
    frame[top:, : width // 2] = (30, 30, 200)
    frame[top:, width // 2:] = (200, 60, 20)
    frame[int(top + 15 * s):int(top + 165 * s), int(880 * s):int(1040 * s)] = 255
    return frame


class ScreenRecordings(unittest.TestCase):
    """A livestream recorded in a window (title bar, side panel, letterbox): the score overlay is found in the
    picture inside, so the score is read instead of estimated."""

    def window_around(self, picture):
        import numpy as np
        canvas = np.full((1080, 1920, 3), 43, np.uint8)
        canvas[:60] = 60                       # title bar
        canvas[240:880, 40:280] = 68           # a side panel
        canvas[200:200 + picture.shape[0], 320:320 + picture.shape[1]] = picture
        return canvas

    def test_the_overlay_is_found_inside_a_window(self):
        from control_vision.analytics.overlay import content_view, locate_overlay
        picture = stream_frame(1280, 720)
        recording = self.window_around(picture)
        self.assertIsNone(locate_overlay(recording))
        inside = content_view(recording)
        self.assertEqual(inside.shape, picture.shape)
        self.assertEqual(locate_overlay(inside), (900, "red"))

    def test_the_results_screen_is_not_the_live_overlay(self):
        """After the match the stream shows the results screen: red and blue edge to edge for ~650 px. Its HIVE row
        was read as the final score (30-20 instead of the live 36-28 on the 4:08 Q12 clip)."""
        from control_vision.analytics.overlay import locate_overlay
        results = stream_frame()
        results[315:965, :960] = (30, 30, 200)
        results[315:965, 960:] = (200, 60, 20)
        results[330:480, 880:1040] = 255
        self.assertIsNone(locate_overlay(results))
        self.assertEqual(locate_overlay(stream_frame()), (900, "red"))

    def test_a_full_frame_or_a_flat_frame_is_left_alone(self):
        import numpy as np
        from control_vision.analytics.overlay import content_view
        full = stream_frame()
        self.assertIs(content_view(full), full)
        flat = np.full((720, 1280, 3), 90, np.uint8)
        self.assertIs(content_view(flat), flat)
        tiny = flat.copy()
        tiny[300:340, 600:700] = stream_frame(100, 40)   # a thumbnail is not the video
        self.assertIs(content_view(tiny), tiny)


class FrameCountEstimates(unittest.TestCase):
    """Without ffprobe the frame count is OpenCV's estimate. A whole 4:08 livestream clip "reported" 4:12 and was
    called truncated on every load; a few seconds short of the estimate is a complete video."""

    def probe(self, decodes: int, count: int = 300 * 60):
        import cv2

        class Capture:
            position = 0

            def isOpened(self): return True

            def get(self, prop):
                return {cv2.CAP_PROP_FPS: 60, cv2.CAP_PROP_FRAME_COUNT: count, cv2.CAP_PROP_POS_FRAMES: self.position,
                        cv2.CAP_PROP_FRAME_WIDTH: 1920, cv2.CAP_PROP_FRAME_HEIGHT: 1080}[prop]

            def set(self, _prop, value): self.position = int(value)

            def read(self):
                ok = self.position < decodes
                self.position = min(self.position + 1, decodes) if ok else decodes
                return ok, None

            def release(self): pass

        from control_vision.pipeline.ingest import probe_video
        with mock.patch("control_vision.pipeline.ingest.shutil.which", return_value=None), \
                mock.patch("control_vision.pipeline.ingest.cv2.VideoCapture", return_value=Capture()), \
                mock.patch("control_vision.pipeline.ingest.Path.stat", return_value=mock.Mock(st_size=1000)):
            return probe_video(Path("Q12.mp4"))

    def test_a_few_seconds_short_of_the_estimate_is_complete(self):
        meta = self.probe(decodes=296 * 60)   # 4 s short of 300 s
        self.assertEqual(meta["warnings"], [])
        self.assertNotIn("truncated", meta)
        self.assertAlmostEqual(meta["duration_s"], 296.0)

    def test_a_video_that_stops_well_short_is_still_called_truncated(self):
        meta = self.probe(decodes=200 * 60)
        self.assertTrue(meta["truncated"])
        self.assertIn("may be truncated", meta["warnings"][0])


class VerticalVideos(unittest.TestCase):
    def test_a_phone_held_upright_is_not_called_low_resolution(self):
        from control_vision.pipeline.ingest import quality_warnings
        self.assertEqual(quality_warnings({"width": 1080, "height": 1920, "fps": 30.0}), [])
        self.assertEqual(quality_warnings({"width": 720, "height": 1280, "fps": 30.0}), [])
        self.assertEqual(len(quality_warnings({"width": 480, "height": 854, "fps": 30.0})), 1)
        self.assertEqual(len(quality_warnings({"width": 854, "height": 480, "fps": 30.0})), 1)

    @unittest.skipUnless(ffmpeg(), "needs FFmpeg (imageio-ffmpeg)")
    def test_rotation_metadata_gives_upright_frames(self):
        import tempfile
        from control_vision.analytics.run import probe
        from control_vision.pipeline.ingest import probe_video
        with tempfile.TemporaryDirectory() as tmp:
            stored = write_video(Path(tmp) / "stored.mp4")   # 320 x 180 pixels
            rotated = Path(tmp) / "phone.mp4"
            subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-display_rotation", "90", "-i",
                            str(stored), "-c", "copy", str(rotated)], check=True, timeout=60)
            meta = probe_video(rotated)
            self.assertEqual((meta["width"], meta["height"]), (180, 320))
            self.assertEqual(probe(rotated)["width"], 180)
            from control_vision.analytics.detect import iter_frames
            _, _, frame = next(iter(iter_frames(rotated)))
            self.assertEqual(frame.shape[:2], (320, 180))


if __name__ == "__main__":
    unittest.main()
