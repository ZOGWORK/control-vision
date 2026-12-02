"""The window fits its smallest size (docs/DESIGN.md "Responsive"): at the 800 x 600 minimum and at 1440 x 900 no
button's text is cut short, nothing on a page reaches past the page's width (no sideways scroll), the title bar's
parts never overlap, KPI tiles reflow 4 -> 2 -> 1 and project cards reflow by width."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

META = {"duration_s": 158.0, "fps": 30.0, "width": 1280, "height": 720}


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def settle(ms=120):
    import time
    from PySide6.QtCore import QCoreApplication
    end = time.time() + ms / 1000
    while time.time() < end:
        QCoreApplication.processEvents()
        time.sleep(0.005)


def close_window(window):
    from PySide6.QtCore import QCoreApplication, QEvent
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class LayoutTests(unittest.TestCase):
    """The three layouts on their own, without the window."""

    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_flow_wraps_buttons_at_their_full_width(self):
        from PySide6.QtWidgets import QPushButton, QWidget
        from control_vision.ui.responsive import FlowLayout
        host = QWidget()
        flow = FlowLayout(host, spacing=8)
        buttons = [QPushButton(text) for text in ("Import video", "New project", "Resume last project")]
        for button in buttons:
            flow.addWidget(button)
        widest = max(b.sizeHint().width() for b in buttons)
        self.assertEqual(flow.minimumSize().width(), widest)
        one_line = flow.heightForWidth(2000)
        stacked = flow.heightForWidth(widest)
        self.assertGreater(stacked, one_line * 2)
        host.resize(widest, stacked)
        flow.setGeometry(host.rect())
        for button in buttons:
            self.assertGreaterEqual(button.width(), button.sizeHint().width())

    def test_reflow_stacks_when_the_row_does_not_fit(self):
        from PySide6.QtWidgets import QLabel, QPushButton, QWidget
        from control_vision.ui.responsive import ReflowLayout
        host = QWidget()
        reflow = ReflowLayout(host, spacing=12)
        title = QLabel("Recent projects")
        button = QPushButton("Resume last project")
        reflow.add(title, 1)
        reflow.add(button, whole=True)
        need = reflow.row_width()
        self.assertTrue(reflow.is_row(need))
        self.assertFalse(reflow.is_row(need - 1))
        self.assertGreater(reflow.heightForWidth(need - 1), reflow.heightForWidth(need))

    def test_grid_goes_four_two_one(self):
        from PySide6.QtWidgets import QWidget
        from control_vision.ui.responsive import GridFlowLayout
        host = QWidget()
        grid = GridFlowLayout(host, spacing=16, min_tile=200, columns=(4, 2, 1))
        for _ in range(4):
            grid.addWidget(QWidget())
        self.assertEqual(grid.columns_for(4 * 200 + 3 * 16), 4)
        self.assertEqual(grid.columns_for(4 * 200 + 3 * 16 - 1), 2)
        self.assertEqual(grid.columns_for(2 * 200 + 16 - 1), 1)

    def test_elided_label_keeps_the_full_text_in_its_tooltip(self):
        from control_vision.ui.responsive import ElidedLabel
        label = ElidedLabel("A project name much longer than the card it sits in")
        label.resize(80, label.sizeHint().height())
        label.show()
        settle(20)
        self.assertTrue(label.is_elided())
        self.assertEqual(label.text(), "A project name much longer than the card it sits in")
        self.assertEqual(label.toolTip(), label.text())
        label.resize(label.sizeHint().width() + 4, label.height())
        settle(20)
        self.assertFalse(label.is_elided())
        self.assertEqual(label.toolTip(), "")
        label.close()


class WindowSizeTests(unittest.TestCase):
    """The built window with a project open, at the minimum and at 1440 x 900."""

    PAGES = ("HOME_TAB", "PROJECTS_TAB", "WIZARD_TAB", "ANALYZE_TAB", "RESULTS_TAB", "FIELD_MAP_TAB", "RECORD_TAB",
             "QUEUE_TAB", "IMPORT_TAB", "SPLITTER_TAB", "CALIBRATE_TAB", "IDENTITY_TAB", "SETTINGS_TAB")

    @classmethod
    def setUpClass(cls):
        cls.app = _app()
        cls._home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._settings = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls._previous = {key: os.environ.get(key) for key in ("CONTROL_VISION_HOME", "CONTROL_VISION_SETTINGS")}
        os.environ["CONTROL_VISION_HOME"] = cls._home.name
        os.environ["CONTROL_VISION_SETTINGS"] = str(Path(cls._settings.name) / "settings.ini")
        from control_vision.app import main_window as mw
        from control_vision.storage.database import ProjectDatabase
        cls.mw = mw
        folder = Path(cls._home.name) / "Worlds practice with a long event name"
        folder.mkdir()
        db_path = folder / "control_vision.sqlite"
        db = ProjectDatabase(db_path)
        project = db.add_project("Worlds practice with a long event name")
        db.set_project_details(project, event_name="Sample event", event_code="SAMPLE", model_name="cells-v6")
        for code in ("Q-11", "Q-12"):
            path = folder / f"{code}.mp4"
            path.write_bytes(b"")
            db.add_video(project, path, META, "SAMPLE", code)
        db.close()
        cls.window = mw.MainWindow()
        cls.window.library.register(db_path)
        cls.window.open_project_path(db_path)
        cls.window.show()
        settle()

    @classmethod
    def tearDownClass(cls):
        cls.window._processing_active = False
        if cls.window.db is not None:
            cls.window.db.close()
            cls.window.db = None
        close_window(cls.window)
        for key, value in cls._previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls._home.cleanup()
        cls._settings.cleanup()

    def size_to(self, width, height):
        self.window.resize(width, height)
        settle()
        self.assertEqual((self.window.width(), self.window.height()), (width, height))

    def show_page(self, name):
        index = getattr(self.mw, name)
        if index == self.mw.WIZARD_TAB:
            self.window.show_new_project_wizard()
        else:
            self.window.tabs.setTabEnabled(index, True)
            self.window.tabs.setCurrentIndex(index)
        settle(80)
        return self.window.tabs.widget(index)

    def check_page_fits(self, name):
        """Every visible button shows its whole text, and nothing on the page reaches past the page's right edge."""
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QAbstractButton, QScrollArea
        from control_vision.ui.responsive import text_is_elided
        window = self.window
        page = self.show_page(name)
        viewport = window.page_scroll.viewport()
        right = viewport.mapTo(window, QPoint(viewport.width(), 0)).x()
        self.assertLessEqual(page.width(), viewport.width(), f"{name} is wider than the page area")
        scrolls = ([page] if isinstance(page, QScrollArea) else []) + page.findChildren(QScrollArea)
        for scroll in scrolls:
            inner = scroll.widget()
            if inner is not None and scroll.isVisible():
                self.assertLessEqual(inner.minimumSizeHint().width(), scroll.viewport().width() + 1,
                                     f"{name}: {type(inner).__name__} needs a sideways scroll")
        for button in page.findChildren(QAbstractButton):
            if not button.isVisible() or not button.text():
                continue
            label = f"{name}: button {button.text()!r}"
            self.assertFalse(text_is_elided(button), f"{label} is cut short ({button.width()} < "
                                                     f"{button.sizeHint().width()})")
            edge = button.mapTo(window, QPoint(button.width(), 0)).x()
            self.assertLessEqual(edge, right + 1, f"{label} reaches past the page's edge")

    def check_title_bar(self):
        bar = self.window.titleBar
        parts = []
        for i in range(bar.hBoxLayout.count()):
            widget = bar.hBoxLayout.itemAt(i).widget()
            if widget is not None and widget.isVisible():
                parts.append(widget)
        self.assertIn(bar.brand, parts)
        for part in parts:
            self.assertTrue(bar.rect().contains(part.geometry()), f"{type(part).__name__} sticks out of the bar")
        for n, first in enumerate(parts):
            for second in parts[n + 1:]:
                self.assertFalse(first.geometry().intersects(second.geometry()),
                                 f"{type(first).__name__} overlaps {type(second).__name__}")
        for child in (bar.mark, bar.wordmark):
            if child.isVisible():
                self.assertTrue(bar.brand.rect().contains(child.geometry()))
        self.assertLessEqual(bar.needed_width(), bar.width())

    def test_minimum_window_is_800_by_600_and_every_page_fits(self):
        mw = self.mw
        self.assertEqual((self.window.minimumWidth(), self.window.minimumHeight()), mw.MINIMUM_WINDOW)
        self.assertEqual(mw.MINIMUM_WINDOW, (800, 600))
        self.size_to(*mw.MINIMUM_WINDOW)
        for name in self.PAGES:
            with self.subTest(page=name):
                self.check_page_fits(name)
        self.check_title_bar()

    def test_every_page_fits_at_1440_by_900(self):
        self.size_to(1440, 900)
        for name in self.PAGES:
            with self.subTest(page=name):
                self.check_page_fits(name)
        self.check_title_bar()
        self.assertEqual(self.window.titleBar.stage(), "full")
        self.assertTrue(self.window.titleBar.wordmark.isVisible())

    def test_title_bar_gives_way_in_order(self):
        bar = self.window.titleBar
        self.size_to(1440, 900)
        self.assertTrue(self.window.top_search.isVisible())
        self.assertFalse(self.window.search_btn.isVisible())
        self.size_to(800, 600)
        # The wordmark goes first, then the search field becomes a button; the mark always stays.
        self.assertFalse(bar.wordmark.isVisible())
        self.assertTrue(bar.mark.isVisible())
        self.check_title_bar()
        # Narrower than the window can go (a long breadcrumb or a big text size): the pills become dots.
        bar.resize(560, bar.height())
        settle(40)
        self.assertEqual(bar.stage(), "dots")
        self.assertTrue(self.window.search_btn.isVisible())
        self.assertFalse(self.window.top_search.isVisible())
        for pill in (self.window.top_model, self.window.top_scout):
            self.assertTrue(pill.is_compact())
            self.assertEqual(pill.width(), pill.HEIGHT)
            self.assertIn(pill.text(), pill.toolTip())
        self.check_title_bar()
        self.size_to(1440, 900)
        self.assertFalse(self.window.top_model.is_compact())

    def test_search_button_opens_the_projects_search(self):
        self.size_to(800, 600)
        if self.window.top_search.isVisible():
            self.skipTest("the search field fits at this font size")
        self.window.search_btn.click()
        settle(40)
        self.assertEqual(self.window.tabs.currentIndex(), self.mw.PROJECTS_TAB)

    def test_kpi_tiles_reflow_four_two_one(self):
        home = self.window.home_page
        grid = home.stats_row.layout()
        self.assertEqual(grid.columns_for(4 * 200 + 3 * 16), 4)
        self.assertEqual(grid.columns_for(700), 2)
        self.assertEqual(grid.columns_for(380), 1)
        results = self.window.results_page
        self.assertEqual(results.kpis.layout().columns_for(4 * 180 + 3 * 12), 4)
        self.assertEqual(results.kpis.layout().columns_for(500), 2)

    def test_project_cards_reflow_and_keep_16_by_9(self):
        self.size_to(800, 600)
        self.show_page("HOME_TAB")
        grid = self.window.home_page.grid
        self.assertGreaterEqual(grid.column_count(), 1)
        cards = [grid.grid.itemAt(i).widget() for i in range(grid.grid.count())]
        self.assertTrue(cards)
        thumb = cards[0].thumbnail
        self.assertLessEqual(cards[0].width(), grid.width())
        self.assertAlmostEqual(thumb.height(), round(thumb.width() * 9 / 16), delta=2)
        wide = grid.grid.columns_for(1160)
        self.assertGreater(wide, grid.grid.columns_for(700))


if __name__ == "__main__":
    unittest.main()
