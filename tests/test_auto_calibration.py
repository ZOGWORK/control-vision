"""The field found automatically (docs/FIELD_CALIBRATION.md): the field model runs with no clicks when a video is
added and after an analysis, its corners are saved with the video, Adjust opens them in place to nudge, and an unsure
model falls back to four clicks and says so. The model is a stub (no weights, no GPU, no network)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubCells, StubDetector, write_video  # noqa: E402
from test_simple_flow import CORNERS, Isolated, WindowTest  # noqa: E402

from control_vision.analytics.field_model import GRID_FT, FieldModel, Keypoints  # noqa: E402


def stub_keypoints(frame, corners=CORNERS, conf=0.95):
    h, w = frame.shape[:2]
    to_image = cv2.getPerspectiveTransform(GRID_FT[:4].astype(np.float32), np.float32(corners)).astype(np.float64)
    xy = cv2.perspectiveTransform(GRID_FT.reshape(-1, 1, 2), to_image).reshape(-1, 2)
    return Keypoints(xy, np.full(9, conf), conf, (w, h))


class StubFieldModel(FieldModel):
    def __init__(self, conf=0.95):
        self.calls = 0

        def predict(frame):
            self.calls += 1
            return stub_keypoints(frame, conf=conf)
        super().__init__(predict=predict)


class AutoCalibrationWindowTests(WindowTest):
    def window_with_model(self, conf=0.95):
        window = self.make_window()
        window._field_model = StubFieldModel(conf)
        window._auto_calibration_inline = True
        return window

    def test_adding_a_video_finds_the_field_with_no_clicks(self):
        video = write_video(self.folder / "match.mp4")
        window = self.window_with_model()
        window.analyse_file(video)
        self.assertGreaterEqual(window._field_model.calls, 1)
        self.assertEqual(window._auto_states[window.video_id], "found")
        np.testing.assert_allclose(window.corners, CORNERS, atol=0.5)
        corners, _ = window.db.calibration_for(window.video_id)
        np.testing.assert_allclose(corners, CORNERS, atol=0.5)
        source = window.db.calibration_source(window.video_id)
        self.assertEqual(source["source"], "model")
        self.assertGreaterEqual(source["confidence"], 0.6)
        # Not run again for a video that has corners.
        calls = window._field_model.calls
        self.assertFalse(window.auto_calibrate())
        self.assertEqual(window._field_model.calls, calls)

    def test_analysis_finds_the_field_and_field_map_shows_it_with_adjust(self):
        video = write_video(self.folder / "match.mp4")
        window = self.make_window()
        window._auto_calibration_inline = True
        window.analyse_file(video)            # no field model yet: nothing found, nothing asked
        self.assertIsNone(window.db.calibration_for(window.video_id))
        window._field_model = StubFieldModel()
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.wait_for_analysis(window)
        self.assertEqual(window._auto_states[window.video_id], "found")
        self.assertIsNotNone(window.db.calibration_for(window.video_id))
        window._go_to_tab(self.mw.FIELD_MAP_TAB)
        window._refresh_field_map_page()
        page = window.field_map_page
        self.assertTrue(page.calibrate_prompt.isHidden())      # no prompt: it just works
        self.assertFalse(page.top_card.isHidden())             # the top-down view is there
        self.assertEqual(page.shots_auto_note.text(), "Field found automatically")
        self.assertFalse(page.adjust_btn.isHidden())
        self.assertEqual(page.redo_btn.text(), "Adjust")
        np.testing.assert_allclose(page.shot_view.field_outline, CORNERS, atol=0.5)
        # Adjust: the panel opens with the model's corners in place, to nudge one.
        page.adjust_btn.click()
        panel = page.calibration
        self.assertFalse(panel.isHidden())
        self.assertEqual(panel.mode, "adjust")
        np.testing.assert_allclose(panel.corners(), CORNERS, atol=0.5)
        self.assertTrue(panel.save_btn.isEnabled())
        panel.canvas._press(*panel.corners()[0])
        panel.canvas._move(62.0, 44.0)
        panel.save_btn.click()
        self.assertEqual(window.db.calibration_source(window.video_id), {"source": "adjusted"})
        self.assertEqual(window.corners[0], [62.0, 44.0])
        self.assertEqual(page.shots_auto_note.text(), "Field found automatically, adjusted by you")

    def test_an_unsure_model_falls_back_to_four_clicks_and_says_so(self):
        video = write_video(self.folder / "match.mp4")
        window = self.window_with_model(conf=0.3)
        window.analyse_file(video)
        self.assertEqual(window._auto_states[window.video_id], "unsure")
        self.assertIsNone(window.db.calibration_for(window.video_id))   # an unsure guess is never saved
        self.assertEqual(window.corners, [])
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.wait_for_analysis(window)
        window._refresh_field_map_page()
        page = window.field_map_page
        self.assertFalse(page.calibrate_prompt.isHidden())
        self.assertIn("wasn't sure", page.calibrate_prompt.text())
        self.assertFalse(page.start_calibration())
        panel = page.calibration
        self.assertEqual((panel.mode, panel.corners()), ("manual", []))
        self.assertIn("corner 1 of 4", panel.step.text())
        self.assertIn("wasn't sure", panel.hint.text())
        for x, y in CORNERS:
            panel.canvas._press(x, y)
        panel.save_btn.click()
        self.assertIsNone(window.db.calibration_source(window.video_id))   # clicked by hand
        self.assertEqual(window.db.calibration_for(window.video_id)[0], CORNERS)

    def test_corners_saved_by_hand_are_never_replaced(self):
        video = write_video(self.folder / "match.mp4")
        window = self.make_window()
        window._auto_calibration_inline = True
        window.analyse_file(video)
        window.db.save_calibration(window.video_id, [[1, 1], [300, 1], [300, 170], [1, 170]], {})
        window._field_model = StubFieldModel()
        self.assertFalse(window.auto_calibrate())
        self.assertEqual(window._field_model.calls, 0)

    def test_the_analysis_uses_the_saved_field_to_drop_robots_off_it(self):
        video = write_video(self.folder / "match.mp4")
        window = self.make_window()
        window._auto_calibration_inline = True
        window.analyse_file(video)
        # the field, marked by hand, is the right half of the picture: the stub robot (x 40-80) stands off it
        window.db.save_calibration(window.video_id, [[170, 20], [310, 20], [310, 170], [170, 170]], {})
        with mock.patch("control_vision.analytics.field_model.FieldModel.estimate_video") as model:
            window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
            self.wait_for_analysis(window)
        model.assert_not_called()
        result = window.analysis_result
        self.assertEqual(result["field"]["source"], "saved")
        self.assertTrue(result["field"]["used"])
        self.assertGreater(result["field"]["robot_boxes_off_field"], 0)
        self.assertFalse(any(r["seen_s"] for r in result["robots"].values()))

    def test_a_failing_model_is_no_field_not_a_crash(self):
        video = write_video(self.folder / "match.mp4")
        window = self.make_window()
        window._auto_calibration_inline = True
        window._field_model = FieldModel(predict=lambda frame: 1 / 0)
        window.analyse_file(video)
        self.assertEqual(window._auto_states[window.video_id], "unsure")
        self.assertIsNone(window.db.calibration_for(window.video_id))


class FieldModelFinderTests(Isolated):
    def test_the_field_model_is_found_and_never_taken_for_the_detector(self):
        from control_vision.app import model_finder
        folder = Path(os.environ["CONTROL_VISION_MODELS_DIR"])
        folder.mkdir(parents=True, exist_ok=True)
        self.assertEqual(model_finder.find_field_model(), "")
        (folder / "control-vision-field-v1.pt").write_bytes(b"x")
        self.assertTrue(model_finder.find_field_model().endswith("control-vision-field-v1.pt"))
        found = model_finder.find_models()
        self.assertEqual(found.detector, "")
        with mock.patch.dict(os.environ, {"CONTROL_VISION_FIELD_MODEL": str(folder / "control-vision-field-v1.pt")}):
            self.assertTrue(model_finder.find_field_model().endswith("control-vision-field-v1.pt"))

    def test_a_checkout_release_folder_is_searched(self):
        from control_vision.app import model_finder
        release = self.folder / "repo" / "detector-v4" / "field" / "release"
        release.mkdir(parents=True)
        (release / "control-vision-field-v1.pt").write_bytes(b"x")
        start = self.folder / "repo" / "control-vision" / "control_vision"
        start.mkdir(parents=True)
        self.assertTrue(model_finder.find_field_model(start=start).endswith("control-vision-field-v1.pt"))

    def test_the_download_entry_is_offered_only_when_published(self):
        from control_vision.app import model_finder
        entry = {"file": "f.pt", "url": "https://example.invalid/f.pt", "sha256": "ab", "size": 10}
        self.assertIsNone(model_finder.field_model_download({"enabled": True, "field_model": dict(entry, url="")}))
        self.assertEqual(model_finder.field_model_download({"enabled": True, "field_model": entry}), entry)
        manifest = model_finder.download_manifest()
        self.assertIn("field_model", manifest)
        self.assertTrue(manifest["field_model"].get("sha256"))


if __name__ == "__main__":
    unittest.main()
