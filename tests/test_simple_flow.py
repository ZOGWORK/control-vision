"""The simple flow (docs/DESIGN.md "Simple flow"): Home -> Analyse a video -> a file -> the results, with no project
set up first; the expert pages folded under "Advanced"; the field corners optional, found by themselves when they can
be and four clicks when they cannot.

The video is a tiny synthetic clip and the models are stubs (tests/analysis_fixtures.py)."""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubCells, StubDetector, write_video  # noqa: E402

# The video is 320 x 180; these outline a field seen from the stands (far side narrower).
CORNERS = [[60.0, 40.0], [260.0, 40.0], [300.0, 160.0], [20.0, 160.0]]


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class Isolated(unittest.TestCase):
    """A temporary folder for the video, the projects, the app's config and its settings."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, value in (("CONTROL_VISION_CONFIG_DIR", self.folder / "config"),
                            ("CONTROL_VISION_SETTINGS", self.folder / "settings.ini"),
                            ("CONTROL_VISION_MODELS_DIR", self.folder / "models"),
                            ("CONTROL_VISION_MODEL", ""), ("CONTROL_VISION_CELL_MODEL", "")):
            old = os.environ.get(name)
            os.environ[name] = str(value)
            self.addCleanup(lambda name=name, old=old: os.environ.pop(name) if old is None
                            else os.environ.__setitem__(name, old))
        self.app = qt_app()


class WindowTest(Isolated):
    def make_window(self):
        from control_vision.app import main_window as mw
        self.mw = mw
        projects = self.folder / "Documents" / "Control Vision"
        patcher = mock.patch.object(mw.MainWindow, "_default_project_folder",
                                    staticmethod(lambda name: projects / name))
        patcher.start()
        self.addCleanup(patcher.stop)
        window = mw.MainWindow()
        self.addCleanup(self.close, window)
        return window

    @staticmethod
    def close(window):
        from PySide6.QtCore import QCoreApplication, QEvent
        if window.db:
            window.db.close()
            window.db = None
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def wait_for_analysis(self, window, timeout=30.0):
        from PySide6.QtTest import QTest
        end = time.monotonic() + timeout
        while window._analysis_active and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)  # releases the GIL so the worker thread runs
        self.assertFalse(window._analysis_active, "analysis did not finish")
        QTest.qWait(50)


class SimpleFlowTests(WindowTest):
    def test_home_to_results_with_no_project_open(self):
        video = write_video(self.folder / "Q12 practice.mp4")
        window = self.make_window()
        mw = self.mw
        self.assertIsNone(window.project_id)
        # 1. Home's primary: Analyse a video.
        window._go_to_tab(mw.HOME_TAB)
        window.home_page.analyse_btn.click()
        self.assertEqual(window.tabs.currentIndex(), mw.ANALYZE_TAB)
        page = window.analyze_page
        self.assertFalse(page.inputs.isHidden())
        self.assertTrue(page.video_card.isHidden())
        # 2. Choose a file: a project is made for it, named after the video, and the confirm row shows it.
        with mock.patch.object(mw.QFileDialog, "getOpenFileName", return_value=(str(video), "")):
            page.choose_btn.click()
        self.assertIsNotNone(window.project_id)
        folder = self.folder / "Documents" / "Control Vision" / "Q12 practice"
        self.assertTrue((folder / "control_vision.sqlite").is_file())
        self.assertIn("Made a project for this video: Q12 practice", window.last_message)
        self.assertFalse(page.video_card.isHidden())
        self.assertEqual(page.video_name.text(), "Q12 practice.mp4")
        self.assertTrue(page.analyze_btn.isEnabled())
        # 3. Analyse: progress, then the results open.
        window.start_analysis({"detector": StubDetector(), "cell_model": StubCells()})
        self.assertTrue(window._analysis_active)
        self.wait_for_analysis(window)
        self.assertEqual(window.tabs.currentIndex(), mw.RESULTS_TAB)
        self.assertTrue(window.results_page.showing_analysis())
        self.assertEqual(window.results_page.analysis.shots_table.rowCount(), 1)
        # A second video goes into the same project: no new project each time.
        project = window.project_id
        other = write_video(self.folder / "second.mp4")
        window.analyse_file(other)
        self.assertEqual(window.project_id, project)

    def test_a_dropped_file_and_a_second_project_with_the_same_name(self):
        video = write_video(self.folder / "match.mp4")
        window = self.make_window()
        window.analyze_page.file_dropped.emit(video)
        self.assertEqual(window.analyze_page.video_name.text(), "match.mp4")
        first = window.project_dir()
        window.db.close()
        window.db, window.project_id = None, None
        self.assertTrue(window.ensure_project("match"))
        self.assertNotEqual(window.project_dir(), first)  # never reuses another project's folder

    def test_project_names_from_titles(self):
        name = self.make_window()._project_name_for
        self.assertEqual(name("Q12_practice"), "Q12 practice")
        self.assertEqual(name('Finals: "Match 3" / day 2?'), "Finals Match 3 day 2")
        self.assertEqual(name("   "), "My videos")
        self.assertLessEqual(len(name("x" * 200)), 60)


class AdvancedGroupTests(WindowTest):
    def test_advanced_is_closed_by_default_remembered_and_still_navigates(self):
        window = self.make_window()
        mw = self.mw
        main = [text for key, text, _ in mw.NAV_ENTRIES[:mw.NAV_ENTRIES.index(("advanced", "Advanced", None))]]
        self.assertEqual(main, ["Home", "Analyse video", "Match results", "Field map", "Record", "Projects",
                                "BIOBUZZ rules"])
        self.assertFalse(window.advanced_toggle.is_open())
        for key in mw.ADVANCED_TABS:
            self.assertTrue(window.nav_items[key].isHidden(), key)
        for key in (mw.HOME_TAB, mw.ANALYZE_TAB, mw.RESULTS_TAB, mw.RECORD_TAB, mw.PROJECTS_TAB):
            self.assertFalse(window.nav_items[key].isHidden(), key)
        # Opening it shows every expert page, and the choice is remembered for the next window.
        window.advanced_toggle.click()
        self.assertTrue(window.advanced_toggle.is_open())
        for key in mw.ADVANCED_TABS:
            self.assertFalse(window.nav_items[key].isHidden(), key)
        window._nav_clicked(mw.MODELS_TAB)
        self.assertEqual(window.tabs.currentIndex(), mw.MODELS_TAB)
        self.assertTrue(self.make_window().advanced_toggle.is_open())
        window.advanced_toggle.click()
        self.assertTrue(self.make_window().advanced_toggle.is_open() is False)
        # A link or shortcut to an expert page opens the group so its row shows.
        window._go_to_tab(mw.IMPORT_TAB)
        self.assertEqual(window.tabs.currentIndex(), mw.IMPORT_TAB)
        self.assertFalse(window.nav_items[mw.IMPORT_TAB].isHidden())

    def test_a_link_pasted_on_import_videos_is_downloaded_on_analyse_video(self):
        window = self.make_window()
        mw = self.mw
        calls = []
        with mock.patch.object(mw.MainWindow, "start_download", lambda self, text, ydl_class=None: calls.append(text)):
            window._go_to_tab(mw.IMPORT_TAB)
            window.import_page.youtube.setText("https://youtu.be/abcdefghijk")
            window.import_page.link_btn.click()
        self.assertEqual(calls, ["https://youtu.be/abcdefghijk"])
        self.assertEqual(window.tabs.currentIndex(), mw.ANALYZE_TAB)
        self.assertEqual(window.analyze_page.link_edit.text(), "https://youtu.be/abcdefghijk")


class CalibrationTests(Isolated):
    def frame(self):
        return np.zeros((180, 320, 3), dtype=np.uint8)

    def test_found_corners_are_offered_for_one_click(self):
        from control_vision.app.field_calibration import FieldCalibration
        panel = FieldCalibration(detector=lambda frame: CORNERS)
        saved = []
        panel.saved.connect(saved.append)
        self.assertTrue(panel.start(self.frame()))
        self.assertEqual(panel.mode, "auto")
        self.assertEqual(panel.save_btn.text(), "Looks right")
        self.assertTrue(panel.save_btn.isEnabled())
        self.assertFalse(panel.manual_btn.isHidden())
        panel.save_btn.click()
        self.assertEqual(saved, [CORNERS])

    def test_nothing_found_or_a_bad_quad_falls_back_to_four_clicks(self):
        from control_vision.app.field_calibration import FieldCalibration
        for detector in (lambda frame: None, lambda frame: [[0, 0], [1, 0], [2, 0], [3, 0]],
                         lambda frame: 1 / 0):
            panel = FieldCalibration(detector=detector)
            self.assertFalse(panel.start(self.frame()))
            self.assertEqual(panel.mode, "manual")
            self.assertEqual(panel.corners(), [])
            self.assertIn("corner 1 of 4", panel.step.text())
            self.assertFalse(panel.save_btn.isEnabled())
        # "Mark them myself" also clears found corners.
        panel = FieldCalibration(detector=lambda frame: CORNERS)
        panel.start(self.frame())
        panel.manual_btn.click()
        self.assertEqual((panel.mode, panel.corners()), ("manual", []))

    def test_four_clicks_make_the_homography_with_undo_and_reset(self):
        import cv2
        from control_vision.app.field_calibration import FieldCalibration
        from control_vision.pipeline.homography import matrix_from_corners
        panel = FieldCalibration(detector=None)
        panel.start(self.frame())
        for x, y in CORNERS[:3]:
            panel.canvas._press(x, y)
        panel.canvas._press(5.0, 5.0)        # a wrong fourth click...
        panel.undo_btn.click()               # ...undone
        self.assertEqual(len(panel.corners()), 3)
        self.assertIn("corner 4 of 4", panel.step.text())
        panel.canvas._press(*CORNERS[3])
        self.assertEqual(panel.corners(), CORNERS)
        self.assertTrue(panel.save_btn.isEnabled())
        matrix = panel.homography()
        np.testing.assert_allclose(matrix, matrix_from_corners(CORNERS))
        field = cv2.perspectiveTransform(np.asarray([CORNERS], dtype=np.float32), matrix)[0]
        np.testing.assert_allclose(field, [[0, 0], [12, 0], [12, 12], [0, 12]], atol=1e-3)
        panel.reset_btn.click()
        self.assertEqual(panel.corners(), [])

    def test_field_map_offers_the_corners_and_saves_them(self):
        from control_vision.app.fieldmap import FieldMapPage
        page = FieldMapPage()
        page.calibration.detector = lambda frame: CORNERS
        page.frame_for_calibration = self.frame
        result = {"shots": [{"alliance": "blue", "outcome": "made", "path": [[150, 60], [160, 50], [165, 100]],
                             "t": 1.0, "t_end": 1.5, "robot": "B1"}], "size": [320, 180], "window": [0, 2]}
        page.set_shots(result, self.frame())
        self.assertFalse(page.calibrate_prompt.isHidden())   # optional, never a blocker
        self.assertFalse(page.shots_card.isHidden())
        saved = []
        page.corners_saved.connect(saved.append)
        self.assertTrue(page.start_calibration())
        self.assertFalse(page.calibration.isHidden())
        page.calibration.save_btn.click()
        self.assertEqual(saved, [CORNERS])
        self.assertTrue(page.calibration.isHidden())
        self.assertTrue(page.calibrate_prompt.isHidden())
        self.assertFalse(page.top_card.isHidden())


class ModelFinderTests(Isolated):
    """The first-run model step: found on this computer when it can be, one row asking for the file when not."""

    def weights(self, path, data=b"weights"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_the_env_var_wins(self):
        from control_vision.app import model_finder
        mine = self.weights(self.folder / "env" / "mine.pt")
        cells = self.weights(self.folder / "env" / "my-cells.pt")
        self.weights(self.folder / "models" / "folder.pt")
        chosen = self.weights(self.folder / "chosen.pt")
        with mock.patch.dict(os.environ, {"CONTROL_VISION_MODEL": str(mine), "CONTROL_VISION_CELL_MODEL": str(cells)}):
            found = model_finder.find_models(str(chosen))
        self.assertEqual((found.detector, found.detector_source), (str(mine), model_finder.ENV))
        self.assertEqual((found.cell_model, found.cell_source), (str(cells), model_finder.ENV))
        # Without it, the user's own choice comes before the folder.
        found = model_finder.find_models(str(chosen))
        self.assertEqual((found.detector, found.detector_source), (str(chosen), model_finder.CHOSEN))

    def test_the_models_folder_is_found(self):
        from control_vision.app import model_finder
        local = self.folder / "LocalAppData"
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(local), "CONTROL_VISION_MODELS_DIR": ""}), \
                mock.patch.object(model_finder, "_under_tests", return_value=False), \
                mock.patch.object(model_finder, "checkout_detector", return_value=""), \
                mock.patch.object(model_finder, "checkout_cell_model", return_value=""):
            folder = local / "Control Vision" / "models"
            self.assertEqual(model_finder.models_dir(), folder)
            self.assertEqual(model_finder.find_models().detector, "")
            detector = self.weights(folder / "biobuzz-0.6.0.pt")
            cells = self.weights(folder / "cells-v1.pt")
            found = model_finder.find_models()
        self.assertEqual((found.detector, found.detector_source), (str(detector), model_finder.MODELS_FOLDER))
        self.assertEqual((found.cell_model, found.cell_source), (str(cells), model_finder.MODELS_FOLDER))

    def test_a_developer_checkout_gives_the_highest_version(self):
        from control_vision.app import model_finder
        root = self.folder / "work"
        code = root / "control-vision" / "control_vision" / "app"
        code.mkdir(parents=True)
        for version in ("0.4.0", "0.6.0", "0.10.0", "0.9.2"):
            self.weights(root / "detector-v4" / f"runs-v{version}" / f"biobuzz-{version}" / "weights" / "best.pt")
        self.weights(root / "detector-v4" / "work" / "speedtest" / "weights" / "best.pt")   # not a runs-v* folder
        cells = self.weights(root / "analytics-v1" / "cell_runs" / "cells-v1" / "weights" / "best.pt")
        found = model_finder.find_models(start=code)
        self.assertEqual(Path(found.detector).parent.parent.name, "biobuzz-0.10.0")  # 0.10 > 0.9: by number
        self.assertEqual(found.detector_source, model_finder.CHECKOUT)
        self.assertEqual(found.cell_model, str(cells))
        self.assertEqual(model_finder.display_name(found.detector), "biobuzz-0.10.0")
        # Tests never search a real checkout on their own.
        self.assertEqual(model_finder.find_models().detector, "")

    def test_found_models_say_so_and_nothing_found_shows_the_one_row(self):
        from control_vision.app import model_finder
        from control_vision.app.pages.analysis import AnalyzeVideoPage
        page = AnalyzeVideoPage()
        self.assertFalse(page.need_model.isHidden())
        # The published models: 19.2 + 5.5 MB, offered as one download; nothing is fetched until Download.
        self.assertEqual(page.need_model.text(),
                         "Control Vision needs its detection models (25 MB, one-time download).")
        self.assertFalse(page.download_model_btn.isHidden())
        self.assertEqual(page.download_model_btn.text(), "Download")
        self.assertEqual(page.choose_own_btn.text(), "Choose my own…")
        self.assertTrue(page.model_progress.isHidden())
        self.assertTrue(page.models_card.isHidden())         # no settings card in the way
        self.assertTrue(page.model_status.isHidden())
        manifest = model_finder.download_manifest()
        self.assertTrue(model_finder.download_available())
        self.assertEqual(manifest["detector"]["size"], 19191066)
        self.assertEqual(manifest["cell_model"]["sha256"],
                         "467be375cedef9a014e9509a1dfb7bf72a79f7e21608298be5cc77f6eb0a07b5")
        self.assertTrue(manifest["detector"]["url"].startswith(
            "https://github.com/ZOGWORK/control-vision/releases/download/detector-v0.9.0/"))
        # Without a published file, only "Choose my own…".
        with mock.patch.object(model_finder, "download_manifest", return_value={"enabled": False}):
            page.show_settings()
        self.assertTrue(page.download_model_btn.isHidden())
        self.assertIn("Choose the model file", page.need_model.text())
        # A model found locally: no prompt at all.
        self.weights(self.folder / "models" / "biobuzz.pt")
        page.show_settings()
        self.assertTrue(page.need_model.isHidden())
        self.assertEqual(page.model_status.text(), "Using model: biobuzz.pt (found automatically)")
        self.assertFalse(page.change_model_btn.isHidden())


class ChooseModelFlowTests(WindowTest):
    def test_choosing_the_model_copies_it_and_the_analysis_carries_on(self):
        from control_vision.app import model_finder
        from control_vision.app.pages import analysis as page_module
        video = write_video(self.folder / "practice.mp4")
        chosen = self.folder / "Downloads" / "biobuzz-0.6.0-s960" / "weights" / "best.pt"
        chosen.parent.mkdir(parents=True)
        chosen.write_bytes(b"weights")
        window = self.make_window()
        window.analyse_file(video)
        page = window.analyze_page
        window.start_analysis()                        # no model on this computer yet
        self.assertFalse(window._analysis_active)
        self.assertFalse(page.need_model.isHidden())
        window._analysis_models = {"detector": StubDetector(), "cell_model": StubCells()}  # stand-ins for the weights
        with mock.patch.object(page_module.QFileDialog, "getOpenFileName", return_value=(str(chosen), "")):
            page.choose_own_btn.click()
        copy = self.folder / "models" / "biobuzz-0.6.0-s960.pt"
        self.assertTrue(copy.is_file())                # found next time
        self.assertEqual(model_finder.find_models().detector, str(copy))
        self.assertTrue(page.need_model.isHidden())
        self.assertTrue(window._analysis_active)       # the analysis the user started carries on
        self.wait_for_analysis(window)
        self.assertEqual(window.tabs.currentIndex(), self.mw.RESULTS_TAB)
        # The same file chosen again is not copied twice.
        self.assertEqual(model_finder.install_model(chosen), copy)
        self.assertEqual(len(list((self.folder / "models").glob("*.pt"))), 1)



def fake_release(files: dict):
    """A manifest for ``files`` ({key: bytes}) and an opener that serves them from memory: no network."""
    import hashlib
    import io
    manifest = {"enabled": True}
    served = {}
    for key, data in files.items():
        url = f"https://example.invalid/{key}.pt"
        manifest[key] = {"file": f"control-vision-{key}.pt", "url": url, "size": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()}
        served[url] = data
    return manifest, (lambda url: io.BytesIO(served[url]))


class ModelDownloadTests(Isolated):
    DETECTOR, CELLS = b"d" * 300_000, b"c" * 70_000

    def test_a_download_reports_progress_and_lands_in_the_models_folder(self):
        from control_vision.app import model_finder
        manifest, opener = fake_release({"detector": self.DETECTOR})
        seen = []
        path = model_finder.download_file(manifest["detector"], opener=opener, chunk=65536,
                                          progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(path, self.folder / "models" / "control-vision-detector.pt")
        self.assertEqual(path.read_bytes(), self.DETECTOR)
        self.assertEqual(seen[-1], (300_000, 300_000))
        self.assertGreater(len(seen), 3)
        self.assertEqual(list((self.folder / "models").glob("*.part")), [])

    def test_a_bad_checksum_deletes_the_file(self):
        from control_vision.app import model_finder
        manifest, opener = fake_release({"detector": self.DETECTOR})
        manifest["detector"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "did not match its checksum"):
            model_finder.download_file(manifest["detector"], opener=opener)
        self.assertEqual(list((self.folder / "models").iterdir()), [])
        self.assertEqual(model_finder.find_models().detector, "")

    def test_cancel_stops_and_deletes_the_partial_file(self):
        from control_vision.app import model_finder
        manifest, opener = fake_release({"detector": self.DETECTOR, "cell_model": self.CELLS})
        worker = model_finder.ModelDownloadWorker(model_finder.download_plan(model_finder.FoundModels(), manifest),
                                                  opener=opener)
        failed, progress = [], []
        worker.failed.connect(failed.append)
        worker.progress.connect(lambda done, total: (progress.append(done), done > 100_000 and worker.cancel()))
        worker.run()
        self.assertEqual(failed, ["The download was cancelled."])
        self.assertEqual(list((self.folder / "models").iterdir()), [])
        self.assertLess(progress[-1], 300_000)


class ModelDownloadWindowTests(WindowTest):
    def test_download_then_the_analysis_carries_on(self):
        from control_vision.app import model_finder
        manifest, opener = fake_release({"detector": ModelDownloadTests.DETECTOR,
                                         "cell_model": ModelDownloadTests.CELLS})
        patcher = mock.patch.object(model_finder, "download_manifest", return_value=manifest)
        patcher.start()
        self.addCleanup(patcher.stop)
        video = write_video(self.folder / "practice.mp4")
        window = self.make_window()
        window.analyse_file(video)
        page = window.analyze_page
        window.start_analysis()                      # nothing on this computer: the one row, nothing downloaded yet
        self.assertFalse(window._analysis_active)
        self.assertFalse(page.need_model.isHidden())
        self.assertEqual(list((self.folder / "models").glob("*.pt")), [])
        states = []
        original = page.set_model_download
        off_ui = []  # updates made from the download thread (they crashed the app in Qt6Gui.dll)
        page.set_model_download = lambda *a, **k: (states.append(a), off_ui.append(a) if threading.current_thread()
                                                   is not threading.main_thread() else None, original(*a, **k))
        window._model_opener = opener
        window._analysis_models = {"detector": StubDetector(), "cell_model": StubCells()}  # stand-ins for the weights
        page.download_model_btn.click()
        self.assertFalse(page.cancel_download_btn.isHidden())
        end = time.monotonic() + 20
        while getattr(window, "_model_worker", None) is not None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertIsNone(window._model_worker)
        self.assertTrue(any(state[0] == "running" and state[1] > 0 for state in states))  # progress was shown
        self.assertEqual(off_ui, [])  # every update reached the page on the UI thread
        self.assertTrue((self.folder / "models" / "control-vision-detector.pt").is_file())
        self.assertTrue((self.folder / "models" / "control-vision-cell_model.pt").is_file())
        found = model_finder.find_models()
        self.assertEqual(Path(found.detector).name, "control-vision-detector.pt")
        self.assertEqual(Path(found.cell_model).name, "control-vision-cell_model.pt")
        self.assertTrue(page.need_model.isHidden())
        self.assertTrue(window._analysis_active)     # the analysis the user started carries on
        self.wait_for_analysis(window)
        self.assertEqual(window.tabs.currentIndex(), self.mw.RESULTS_TAB)

    def test_a_failed_download_says_why_and_offers_again(self):
        from control_vision.app import model_finder
        manifest, opener = fake_release({"detector": ModelDownloadTests.DETECTOR})
        manifest["detector"]["sha256"] = "f" * 64
        patcher = mock.patch.object(model_finder, "download_manifest", return_value=manifest)
        patcher.start()
        self.addCleanup(patcher.stop)
        window = self.make_window()
        window._model_opener = opener
        page = window.analyze_page
        page.download_model_btn.click()
        end = time.monotonic() + 20
        while getattr(window, "_model_worker", None) is not None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)
        self.assertIn("did not match its checksum", page.need_model.text())
        self.assertEqual(page.need_model.property("tone"), "danger")
        self.assertEqual(page.download_model_btn.text(), "Try again")
        self.assertFalse(page.choose_own_btn.isHidden())
        self.assertEqual(list((self.folder / "models").iterdir()), [])

    def test_a_local_model_means_no_prompt(self):
        (self.folder / "models").mkdir()
        (self.folder / "models" / "biobuzz.pt").write_bytes(b"weights")
        window = self.make_window()
        page = window.analyze_page
        self.assertTrue(page.need_model.isHidden())
        self.assertTrue(page.download_model_btn.isHidden() or page.need_model.isHidden())
        self.assertIn("found automatically", page.model_status.text())


if __name__ == "__main__":
    unittest.main()
