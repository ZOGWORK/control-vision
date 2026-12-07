"""Match results' tables at any window size (docs/DESIGN.md "Responsive"): every header and cell shown whole, the
cards stacking on a narrow window instead of squeezing columns down to "…"."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_robots import qt_app, result_with  # noqa: E402


class TableWidthTests(unittest.TestCase):
    def setUp(self):
        app = qt_app()
        from control_vision.app import theme
        theme.apply_theme(app, "dark")   # the app's padding and fonts: column widths depend on them
        from control_vision.app.pages.analysis import AnalysisResultsView
        from PySide6.QtWidgets import QScrollArea
        self.view = AnalysisResultsView()
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setWidget(self.view)
        result = result_with({"R1": "red", "R2": "red", "B1": "blue", "B2": "blue"},
                             [("R1", "made"), ("B1", "missed"), ("R2", "unknown")])
        self.view.show_result(dict(result, robot_labels={"R1": "Red 1 · 27305", "R2": "Red 2", "B1": "Blue 1",
                                                         "B2": "Blue 2"}))

    def show_at(self, width: int):
        from PySide6.QtTest import QTest
        self.area.resize(width, 900)
        self.area.show()
        QTest.qWait(50)

    def assert_whole(self, table):
        metrics = table.horizontalHeader().fontMetrics()
        for c in range(table.columnCount()):
            label = table.horizontalHeaderItem(c).text()
            self.assertGreaterEqual(table.columnWidth(c), metrics.horizontalAdvance(label) + 24, label)
            self.assertGreaterEqual(table.columnWidth(c), table.sizeHintForColumn(c), label)
        self.assertLessEqual(sum(table.columnWidth(c) for c in range(table.columnCount())),
                             table.viewport().width() + 1)

    def test_narrow_window_stacks_the_cards_and_keeps_columns_whole(self):
        view = self.view
        self.show_at(700)   # the page column of an 800 x 600 window with the compact sidebar
        self.assertLessEqual(view.width(), 700)                         # nothing pushes the page sideways
        self.assertGreater(view.tips_card.y(), view.robots_card.y())    # stacked, not side by side
        for table in (view.shots_table, view.robots_table, view.tips_table):
            self.assert_whole(table)

    def test_wide_window_keeps_cards_side_by_side_and_shares_the_spare_width(self):
        view = self.view
        self.show_at(1200)
        self.assertEqual(view.tips_card.y(), view.robots_card.y())
        table = view.robots_table
        self.assert_whole(table)
        total = sum(table.columnWidth(c) for c in range(table.columnCount()))
        self.assertGreaterEqual(total, table.viewport().width() - 1)    # the columns fill the table

    def test_the_largest_text_never_pushes_the_page_sideways(self):
        from control_vision.app import theme
        from control_vision.app.pages.analysis import MAX_CARD_MIN
        from PySide6.QtWidgets import QApplication
        theme.apply_theme(QApplication.instance(), "dark", 18)
        self.addCleanup(lambda: theme.apply_theme(QApplication.instance(), "dark"))
        self.view.show_result(self.view.result)
        self.show_at(700)
        self.assertLessEqual(self.view.robots_card.minimumWidth(), MAX_CARD_MIN)
        self.assertLessEqual(self.view.width(), 700)


if __name__ == "__main__":
    unittest.main()
