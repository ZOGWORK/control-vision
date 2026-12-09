"""Paste a video link, download it, analyse it. yt-dlp is replaced by a fake (no network in tests)."""
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_fixtures import StubCells, StubDetector, write_video  # noqa: E402


def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def fake_ydl(source: Path, *, info=None, extract_error=None, download_error=None, steps=3):
    """A yt_dlp.YoutubeDL stand-in: reads `info`, reports `steps` progress updates and copies `source` into the
    output folder; or raises the given errors."""

    class FakeYDL:
        calls = []

        def __init__(self, opts):
            self.opts = opts
            FakeYDL.calls.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download=False):
            if extract_error:
                raise extract_error
            base = {"id": "abc123", "title": "Team 27305 practice", "uploader": "Hive Robotics",
                    "webpage_url": url, "duration": 2.0, "ext": "mp4", "live_status": "not_live"}
            return dict(base, **(info or {}))

        def prepare_filename(self, info):
            return str(Path(self.opts["outtmpl"].replace("%(title).80B", info["title"])
                            .replace("%(id)s", info["id"]).replace("%(ext)s", "mp4")))

        def process_ie_result(self, info, download=True):
            total = 1000
            for k in range(1, steps + 1):
                for hook in self.opts["progress_hooks"]:
                    hook({"status": "downloading", "downloaded_bytes": total * k // steps, "total_bytes": total,
                          "speed": 2.5 * 1024 * 1024, "eta": steps - k})
            if download_error:
                raise download_error
            path = Path(self.prepare_filename(info))
            shutil.copy(source, path)
            for hook in self.opts["progress_hooks"]:
                hook({"status": "finished", "filename": str(path)})
            return dict(info, requested_downloads=[{"filepath": str(path)}])

    return FakeYDL


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.video = write_video(self.folder / "source.mp4")
        old = os.environ.get("CONTROL_VISION_CONFIG_DIR")
        os.environ["CONTROL_VISION_CONFIG_DIR"] = str(self.folder / "config")
        self.addCleanup(lambda: os.environ.pop("CONTROL_VISION_CONFIG_DIR") if old is None
                        else os.environ.__setitem__("CONTROL_VISION_CONFIG_DIR", old))


class DownloadTests(Base):
    def download(self, ydl, **kwargs):
        from control_vision.app.download import download_video
        return download_video("https://www.youtube.com/watch?v=abc123", self.folder / "videos", ydl_class=ydl,
                              **kwargs)

    def test_links_are_checked_first(self):
        from control_vision.app.download import validate_url
        self.assertEqual(validate_url("  https://youtu.be/abc123 "), "https://youtu.be/abc123")
        self.assertEqual(validate_url("youtube.com/watch?v=abc"), "https://youtube.com/watch?v=abc")
        for bad in ("", "hello", "ftp://example.com/a.mp4", "https://"):
            with self.assertRaises(ValueError):
                validate_url(bad)

    def test_a_video_downloads_with_progress_and_its_source(self):
        updates = []
        ydl = fake_ydl(self.video)
        info = self.download(ydl, progress=lambda frac, text: updates.append((frac, text)))
        self.assertTrue(info["path"].is_file())
        self.assertEqual(info["path"].parent, self.folder / "videos")
        self.assertEqual((info["title"], info["uploader"]), ("Team 27305 practice", "Hive Robotics"))
        self.assertAlmostEqual(updates[0][0], 333 / 1000)
        self.assertEqual(updates[0][1], "33% · 2.5 MB/s · about 2 s left")
        self.assertEqual(updates[-1], (1.0, "Finishing"))
        opts = ydl.calls[0]
        self.assertTrue(opts["noplaylist"])
        self.assertEqual(opts["merge_output_format"], "mp4")
        self.assertIn("height<=1080", opts["format"])

    def test_the_app_ffmpeg_is_passed_on(self):
        ydl = fake_ydl(self.video)
        self.download(ydl, ffmpeg="C:/tools/ffmpeg.exe")
        self.assertEqual(ydl.calls[0]["ffmpeg_location"], "C:/tools/ffmpeg.exe")

    def test_cancel_stops_the_download(self):
        seen = []
        with self.assertRaises(InterruptedError):
            self.download(fake_ydl(self.video, steps=5), progress=lambda f, t: seen.append(f),
                          cancelled=lambda: len(seen) >= 2)
        self.assertEqual(len(seen), 2)
        self.assertFalse(list((self.folder / "videos").glob("*.mp4")))

    def test_livestreams_are_refused(self):
        from control_vision.app.download import MSG_LIVE, DownloadError
        for info in ({"is_live": True}, {"live_status": "is_upcoming"}, {"live_status": "post_live"}):
            ydl = fake_ydl(self.video, info=info)
            with self.assertRaises(DownloadError) as caught:
                self.download(ydl)
            self.assertEqual(str(caught.exception), MSG_LIVE)
        self.assertFalse(list((self.folder / "videos").glob("*.mp4")))

    def test_playlists_are_refused(self):
        from control_vision.app.download import MSG_PLAYLIST, DownloadError
        with self.assertRaises(DownloadError) as caught:
            self.download(fake_ydl(self.video, info={"_type": "playlist", "entries": []}))
        self.assertEqual(str(caught.exception), MSG_PLAYLIST)

    def test_the_bot_check_is_explained(self):
        from control_vision.app.download import MSG_BOT, DownloadError
        error = Exception("ERROR: [youtube] abc123: Sign in to confirm you’re not a bot. Use --cookies-from-browser")
        with self.assertRaises(DownloadError) as caught:
            self.download(fake_ydl(self.video, extract_error=error))
        self.assertEqual(str(caught.exception), MSG_BOT)
        self.assertIn("Choose video", MSG_BOT)

    def test_other_failures_are_plain_words(self):
        from control_vision.app.download import (MSG_DISK, MSG_NETWORK, MSG_PRIVATE, DownloadError,
                                                 friendly_error)
        cases = [(Exception("ERROR: [youtube] abc: Private video. Sign in if you've been granted access"), MSG_PRIVATE),
                 (Exception("ERROR: [youtube] abc: Video unavailable. This video has been removed by the uploader"),
                  MSG_PRIVATE),
                 (Exception("ERROR: Unable to download webpage: <urlopen error [Errno 11001] getaddrinfo failed>"),
                  MSG_NETWORK),
                 (OSError(28, "No space left on device"), MSG_DISK)]
        for exc, message in cases:
            self.assertEqual(friendly_error(exc), message, exc)
        with self.assertRaises(DownloadError) as caught:
            self.download(fake_ydl(self.video, download_error=OSError(28, "No space left on device")))
        self.assertEqual(str(caught.exception), MSG_DISK)
        self.assertTrue(friendly_error(Exception("ERROR: something new")).startswith("The download failed: "))

    def test_worker_reports_cancel_and_failure(self):
        qt_app()
        from control_vision.app.download import DownloadWorker
        failed, done = [], []
        worker = DownloadWorker("https://youtu.be/abc123", self.folder / "videos", None, fake_ydl(self.video))
        worker.failed.connect(failed.append)
        worker.done.connect(done.append)
        worker.cancel()
        worker.run()
        self.assertEqual((failed, done), (["Download cancelled."], []))
        worker = DownloadWorker("https://youtu.be/abc123", self.folder / "videos", None, fake_ydl(self.video))
        worker.done.connect(done.append)
        worker.run()
        self.assertEqual(len(done), 1)


class WindowDownloadTests(Base):
    def setUp(self):
        super().setUp()
        self.app = qt_app()
        from control_vision.app import main_window as mw
        from control_vision.storage.database import ProjectDatabase
        self.mw = mw
        db = ProjectDatabase(self.folder / "project.sqlite")
        db.add_project("Scrimmage")
        db.close()
        self.window = mw.MainWindow()
        self.addCleanup(self.close)
        self.assertTrue(self.window._open_project_file(self.folder / "project.sqlite"))
        self.window._go_to_tab(mw.ANALYZE_TAB)

    def close(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        if self.window.db:
            self.window.db.close()
            self.window.db = None
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def wait(self, timeout=30.0):
        end = time.monotonic() + timeout
        while (self.window._download_active or self.window._analysis_active) and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.02)  # releases the GIL so the worker threads run
        self.app.processEvents()

    def test_a_finished_download_is_added_and_analysed(self):
        mw, window = self.mw, self.window
        window._analysis_models = {"detector": StubDetector(), "cell_model": StubCells()}
        page = window.analyze_page
        page.link_edit.setText("https://www.youtube.com/watch?v=abc123")
        self.assertTrue(page.download_btn.isEnabled())
        window.start_download(page.link_edit.text(), fake_ydl(self.video))
        self.assertTrue(window._download_active)
        self.assertEqual(page.stage_list.stages()[0][0], "Downloading video")
        self.wait()
        self.assertEqual(window.analyze_page.error.text(), "")
        self.assertEqual(window.tabs.currentIndex(), mw.RESULTS_TAB)
        self.assertEqual(window.video_path.parent, self.folder / "videos")
        self.assertEqual(window.db.video_source(window.video_id),
                         {"url": "https://www.youtube.com/watch?v=abc123", "title": "Team 27305 practice",
                          "uploader": "Hive Robotics"})
        self.assertTrue(window.results_page.showing_analysis())
        self.assertIn("Team 27305 practice", window.results_page.analysis.source_note.text())
        self.assertIn("Hive Robotics", window.results_page.analysis.source_note.text())
        self.assertEqual(window.results_page.analysis.shots_table.rowCount(), 1)

    def test_download_progress_reaches_the_page_on_the_ui_thread(self):
        # The download runs on a worker thread; its progress must be handed to the UI thread. Updating widgets from
        # the worker thread crashed the app in Qt6Gui.dll (access violation) while a pasted link downloaded.
        import threading
        window = self.window
        window._analysis_models = {"detector": StubDetector(), "cell_model": StubCells()}
        page = window.analyze_page
        on_ui = []
        real = page.set_progress
        page.set_progress = lambda *a: (on_ui.append(threading.current_thread() is threading.main_thread()), real(*a))
        window.start_download("https://www.youtube.com/watch?v=abc123", fake_ydl(self.video, steps=5))
        self.wait()
        self.assertGreaterEqual(len(on_ui), 5)
        self.assertTrue(all(on_ui), "the page was updated from the download thread")

    def test_a_live_link_is_refused_in_plain_words(self):
        from control_vision.app.download import MSG_LIVE
        window = self.window
        window._analysis_models = {"detector": StubDetector()}
        window.start_download("https://www.youtube.com/watch?v=live1", fake_ydl(self.video, info={"is_live": True}))
        self.wait()
        self.assertEqual(window.analyze_page.error.text(), MSG_LIVE)
        self.assertIsNone(window.video_id)
        self.assertIn("failed", [state for _, state, _ in window.analyze_page.stage_list.stages()])

    def test_a_bad_link_or_missing_model_is_explained_before_downloading(self):
        window = self.window
        window.start_download("not a link")
        self.assertFalse(window._download_active)
        self.assertIn("doesn't look like a video link", window.analyze_page.error.text())
        window.start_download("https://youtu.be/abc123", fake_ydl(self.video))
        self.assertFalse(window._download_active)
        self.assertFalse(window.analyze_page.need_model.isHidden())  # no model: the one row asks for it


if __name__ == "__main__":
    unittest.main()
