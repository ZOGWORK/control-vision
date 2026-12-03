"""Phase 3 of docs/DESIGN.md: the components (buttons, chips, status pills, cards, KPI tiles, callouts, the table
delegate, empty / loading / error states, inputs, toasts, the breadcrumb) and the gallery that shows them all."""
import os
import re
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]


def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def flush():
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()


class ButtonTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()
        from control_vision.ui import theme, tokens
        theme.apply(tokens.DARK)

    def test_variants_are_library_buttons_with_token_style_sheets(self):
        from qfluentwidgets import PrimaryPushButton, PushButton, TransparentPushButton
        from control_vision.ui import components as c, tokens
        expected = {"primary": PrimaryPushButton, "outline": PushButton, "plain": TransparentPushButton,
                    "danger": TransparentPushButton, "link": TransparentPushButton}
        for variant, base in expected.items():
            button = c.make_button("Go", variant)
            self.assertIsInstance(button, base, variant)
            self.assertEqual(button.property("variant"), variant)
            dark = button.styleSheet()
            light = c.button_qss(button.SELECTOR, button.VARIANT, tokens.LIGHT, 14)
            self.assertIn(f'[focusVisible="true"] {{ border: 2px solid {tokens.rgba(tokens.DARK.accent, 0.6)}', dark)
            for sheet, palette in ((dark, tokens.DARK), (light, tokens.LIGHT)):
                # The accent is never a button fill: it only appears in the focus ring (and as a link's text).
                self.assertNotIn(f"background: {palette.accent}", sheet, variant)
                self.assertNotRegex(sheet, r"background: rgba\(%d, %d, %d" % tokens.hex_to_rgb(palette.accent))
        with self.assertRaises(ValueError):
            c.make_button("Go", "loud")

    def test_variant_colours_follow_the_spec(self):
        from control_vision.ui import components as c, tokens
        p = tokens.DARK
        primary = c.make_button("Process 3 queued", "primary").styleSheet()
        self.assertIn(f"background: {tokens.rgba(p.ink, 0.10)}", primary)
        self.assertIn(f"border: 1px solid {tokens.rgba(p.ink, 0.12)}", primary)
        self.assertIn(f"background: {tokens.rgba(p.ink, 0.14)}", primary)   # hover
        self.assertIn(f"background: {tokens.rgba(p.ink, 0.18)}", primary)   # pressed
        self.assertIn("font-weight: 600", primary)
        outline = c.make_button("Add videos", "outline").styleSheet()
        self.assertIn(f"border: 1px solid {p.line_strong}", outline)
        self.assertIn("font-weight: 500", outline)
        danger = c.make_button("Delete 3 clips", "danger").styleSheet()
        self.assertIn(f"color: {p.danger_text}", danger)
        self.assertIn(f"background: {tokens.rgba(p.danger, 0.1)}", danger)
        filled = c.VisionDestructiveButton("Delete 3 clips", filled=True)
        self.assertTrue(filled.is_filled())
        self.assertIn(f"background: {tokens.rgba(p.danger, 0.14)}", filled.styleSheet())
        plain = c.make_button("Shortcuts", "plain").styleSheet()
        self.assertIn(f"color: {p.text_muted}", plain)

    def test_sizes_and_icon_buttons_are_the_spec_heights(self):
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from control_vision.ui import components as c
        from control_vision.ui.icons import VisionIcon
        holder = QWidget()
        layout = QVBoxLayout(holder)
        buttons = {"sm": c.make_button("Small", "outline", size="sm"), "md": c.make_button("Default", "primary"),
                   "lg": c.make_button("Large", "primary", size="lg"),
                   "icon": c.make_button("Add videos", "outline", icon=VisionIcon.PLUS)}
        icon = c.VisionIconButton(VisionIcon.SETTINGS, "Settings")
        small_icon = c.VisionIconButton(VisionIcon.PAUSE, "Pause", size="sm")
        for widget in (*buttons.values(), icon, small_icon):
            layout.addWidget(widget)
        holder.show()
        flush()
        self.assertEqual(buttons["sm"].height(), 28)
        self.assertEqual(buttons["md"].height(), 32)
        self.assertEqual(buttons["lg"].height(), 36)
        self.assertEqual(buttons["icon"].height(), 32)
        self.assertEqual((icon.width(), icon.height()), (32, 32))
        self.assertEqual((small_icon.width(), small_icon.height()), (28, 28))
        self.assertEqual(icon.accessibleName(), "Settings")
        with self.assertRaises(ValueError):
            c.make_button("Huge", "outline", size="xl")
        holder.close()

    def test_keyboard_focus_ring_keeps_the_button_size(self):
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from control_vision.ui import components as c
        holder = QWidget()
        layout = QVBoxLayout(holder)
        button = c.make_button("Add videos", "outline")
        layout.addWidget(button)
        holder.show()
        flush()
        before = button.height()
        button.setProperty("focusVisible", True)
        button.style().unpolish(button)
        button.style().polish(button)
        flush()
        self.assertEqual(button.height(), before)
        self.assertIn("border: 2px solid", button.styleSheet())
        holder.close()

    def test_page_helper_maps_old_variants_onto_the_components(self):
        from control_vision.app import widgets
        from control_vision.ui import components as c
        self.assertIsInstance(widgets.button("Open"), c.VisionSecondaryButton)
        self.assertIsInstance(widgets.button("Open", "primary"), c.VisionPrimaryButton)
        self.assertIsInstance(widgets.button("Delete zone", "danger-outline"), c.VisionDestructiveButton)
        self.assertIsInstance(widgets.button("Delete", "danger"), c.VisionDestructiveButton)
        # Status colour never fills a control: the old green button is an outline.
        self.assertIsInstance(widgets.button("Confirm split", "success"), c.VisionSecondaryButton)
        self.assertIsInstance(widgets.button("Use it", "link"), c.VisionLinkButton)
        clicked = []
        button = widgets.button("Go", on_click=lambda: clicked.append(1), tooltip="Starts it")
        button.click()
        self.assertEqual((clicked, button.toolTip()), ([1], "Starts it"))
        with self.assertRaises(ValueError):
            widgets.button("Go", "loud")

    def test_checkable_alliance_buttons_keep_their_checked_tint(self):
        from control_vision.app import widgets
        from control_vision.ui import tokens
        red = widgets.button("Red")
        red.setCheckable(True)
        red.setProperty("alliance", "red")
        self.assertIn('[alliance="red"]:checked', red.styleSheet())
        self.assertIn(f"color: {tokens.DARK.red_text}", red.styleSheet())


class RestyleTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def tearDown(self):
        from control_vision.ui import theme, tokens
        theme.apply(tokens.DARK)

    def test_style_sheets_rebuild_only_when_the_palette_or_text_size_changes(self):
        from qfluentwidgets.common.style_sheet import styleSheetManager
        from control_vision.ui import components as c, theme, tokens
        theme.apply(tokens.DARK)
        button = c.make_button("Add videos", "outline")
        # A Vision button keeps only its own short sheet, out of Fluent's manager (see components._set_own_qss).
        self.assertNotIn(button, styleSheetManager.widgets)
        self.assertIn(tokens.DARK.text, button.styleSheet())
        self.assertLess(button.styleSheet().count("{"), 20)
        calls = []
        counter = lambda: calls.append(1)  # noqa: E731 (called alongside the components' own refresh)
        theme.on_restyle(counter)
        try:
            theme.apply(tokens.DARK)          # same theme again: nothing
            self.assertEqual(len(calls), 0)
            theme.apply(tokens.DIM)
            self.assertEqual(len(calls), 1)
            self.assertIn(tokens.DIM.text, button.styleSheet())
            theme.apply(tokens.DIM)           # again: nothing
            self.assertEqual(len(calls), 1)
            theme.apply(tokens.LIGHT)
            self.assertEqual(len(calls), 2)
            self.assertIn(tokens.LIGHT.text, button.styleSheet())
        finally:
            theme._restyle_listeners.remove(counter)
        # The Fluent-managed inputs keep a light and a dark half; the dark half is the last dark palette used.
        self.assertIs(theme.dark_palette(), tokens.DIM)

    def test_text_size_rebuilds_fonts(self):
        from control_vision.ui import components as c, theme, tokens
        theme.apply(tokens.DARK)
        button = c.make_button("Add videos", "outline")
        self.assertEqual(button.font().pixelSize(), 13)
        theme.set_text_scale(1.2)
        try:
            theme.apply(tokens.DARK)
            self.assertEqual(button.font().pixelSize(), round(13 * 1.2))
        finally:
            theme.set_text_scale(1.0)
            theme.apply(tokens.DARK)
        self.assertEqual(button.font().pixelSize(), 13)

    def test_unchanged_sheets_are_not_set_again(self):
        from control_vision.ui import components as c
        button = c.make_button("Add videos", "outline")
        sheet = button.styleSheet()
        with mock.patch.object(button, "setStyleSheet") as set_sheet:
            button.restyle()
        set_sheet.assert_not_called()
        self.assertEqual(button.styleSheet(), sheet)


class PillChipAndKbdTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_status_pills_cover_the_status_table_with_words(self):
        from control_vision.ui import components as c, tokens
        from control_vision.ui.icons import ICON_DIR, status_icon
        for key, status in tokens.STATUS.items():
            for bare in (False, True):
                pill = c.StatusPill(key, bare=bare)
                self.assertEqual(pill.text(), status.label)
                self.assertEqual(pill.accessibleName(), status.label)
                self.assertEqual(pill.height(), 20)
                self.assertFalse(pill.grab().isNull())
            self.assertTrue((ICON_DIR / f"{status_icon(status.icon).value}.svg").is_file(), key)
        custom = c.StatusPill("needs_review", "Needs review · 11")
        self.assertEqual((custom.text(), custom.tone()), ("Needs review · 11", "review"))
        with self.assertRaises(ValueError):
            c.StatusPill("exploded")

    def test_project_status_badges_are_pills_without_glyphs(self):
        from control_vision.app import widgets
        for status in ("Not processed", "Processing", "Ready to review", "Reviewed", "Exported", "Something else"):
            pill = widgets.status_badge(status)
            self.assertEqual(pill.text(), status)
            self.assertNotRegex(pill.text(), "[○◐⚑✓✕]")
        self.assertEqual(widgets.status_badge("Ready to review").tone(), "review")
        self.assertEqual(widgets.badge("failed", "Missing file").tone(), "danger")

    def test_filter_chips_count_and_toggle(self):
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from control_vision.ui import components as c
        holder = QWidget()
        chip = c.FilterChip("Needs review", 11, "needs_review")
        QVBoxLayout(holder).addWidget(chip)
        holder.show()
        flush()
        self.assertEqual(chip.height(), 28)
        self.assertEqual(chip.accessibleName(), "Needs review, 11")
        self.assertFalse(chip.isChecked())
        chip.click()
        self.assertTrue(chip.isChecked())
        wide = chip.sizeHint().width()
        chip.set_count(1234)
        self.assertGreater(chip.sizeHint().width(), wide)
        self.assertEqual(chip.accessibleName(), "Needs review, 1234")
        self.assertFalse(chip.grab().isNull())
        holder.close()

    def test_kbd_hint(self):
        from control_vision.ui import components as c
        hint = c.Kbd("Ctrl K")
        self.assertEqual((hint.text(), hint.height()), ("Ctrl K", 18))
        self.assertGreater(hint.width(), 20)


class CardTileAndCalloutTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_card_header_count_and_actions(self):
        from control_vision.ui import components as c
        card = c.VisionCard(title="Review queue", count=1234)
        self.assertEqual(card.title(), "Review queue")
        self.assertEqual(card.count_label.text(), "1,234")
        self.assertEqual(card.header.height(), 44)
        self.assertEqual(card.body.contentsMargins().left(), 16)
        action = card.add_action(c.VisionPlainButton("Show all", size="sm"))
        self.assertIs(action.parent(), card.header)
        plain = c.VisionCard()
        with self.assertRaises(ValueError):
            plain.add_action(c.VisionPlainButton("Show all"))
        self.assertFalse(card.grab().isNull())

    def test_interactive_card_is_one_hit_area_with_keyboard(self):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from control_vision.ui import components as c
        card = c.VisionCard(interactive=True)
        clicked = []
        card.clicked.connect(lambda: clicked.append(1))
        card.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertEqual(clicked, [1])
        self.assertTrue(card.is_interactive())
        still = c.VisionCard()
        still.clicked.connect(lambda: clicked.append(2))
        still.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
        self.assertEqual(clicked, [1])

    def test_kpi_tile_value_and_phase_colour(self):
        from control_vision.ui import components as c, theme, tokens
        tile = c.KpiTile("Auto", "38", "average points", phase="auto")
        self.assertEqual(tile.value.font().families()[0], "Space Grotesk")
        self.assertEqual(tile.value.colour(), tokens.PHASE_TEXT[theme.TOKENS.name]["auto"])
        tile.set("41", "after review")
        self.assertEqual((tile.value.text(), tile.note.text()), ("41", "after review"))
        accent = c.KpiTile("Score", "142", accent=True)
        self.assertEqual(accent.value.colour(), theme.TOKENS.accent)
        from control_vision.app import widgets
        stat = widgets.StatCard("Matches analysed", "0", "Processed match videos")
        stat.set("3", "1 needs review")
        self.assertEqual((stat.value.text(), stat.note.text()), ("3", "1 needs review"))

    def test_callout_tones_icons_and_action(self):
        from control_vision.ui import components as c
        from control_vision.ui.icons import VisionIcon
        callout = c.Callout("Score and export opens when the queue is empty.", "pending", icon=VisionIcon.LOCK)
        self.assertEqual(callout.tone(), "pending")
        self.assertEqual(callout.glyph.icon(), VisionIcon.LOCK)
        self.assertFalse(callout.glyph.isHidden())
        clicked = []
        callout.set_action("Next event 3", lambda: clicked.append(1))
        callout.action.click()
        self.assertEqual(clicked, [1])
        callout.set_action("Next event 4", lambda: clicked.append(2))
        callout.action.click()
        self.assertEqual(clicked, [1, 2])
        plain = c.Callout("Saved")
        self.assertIsNone(plain.tone())
        self.assertTrue(plain.glyph.isHidden())
        plain.set_tone("danger")
        self.assertEqual(plain.glyph.icon(), VisionIcon.CIRCLE_ALERT)
        self.assertEqual(plain.label.colour(), c.theme.TOKENS.danger_text)
        plain.setText("Could not save.")
        self.assertEqual(plain.text(), "Could not save.")

    def test_pages_have_no_set_tone_or_set_badge_left(self):
        for path in (ROOT / "control_vision").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("theme.set_tone(", text, path)
            self.assertNotIn("set_badge(", text, path)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_empty_state_card_sits_at_the_top_with_one_action(self):
        from PySide6.QtWidgets import QPushButton
        from control_vision.app import widgets
        from control_vision.ui.states import EmptyStateCard
        clicked = []
        empty = widgets.EmptyState("No projects yet", "Create a project to see it here.", "New project",
                                   lambda: clicked.append(1))
        empty.resize(800, 600)
        empty.show()
        flush()
        self.assertIsInstance(empty.card, EmptyStateCard)
        self.assertEqual(empty.card.y(), 0)
        self.assertLess(empty.card.height(), 200, "a small card, not a full-page box")
        self.assertEqual(len(empty.card.findChildren(QPushButton)), 1)
        empty.action.click()
        self.assertEqual(clicked, [1])
        self.assertEqual((empty.title.text(), empty.text.text()), ("No projects yet", "Create a project to see it here."))
        empty.close()

    def test_planned_page_says_why_in_a_pending_callout(self):
        from control_vision.app import widgets
        page = widgets.PlannedPage("Models", "Compare model versions.", "Not available in this build yet.")
        self.assertEqual(page.status.tone(), "pending")
        self.assertIsNone(page.empty.action)

    def test_loading_waits_150_ms_and_reduced_motion_stops_the_shimmer(self):
        from PySide6.QtCore import QEventLoop, QTimer
        from control_vision.ui import states
        # apply_theme sets this from the system setting; a CI runner may reduce motion.
        previous = self.app.property("control_vision_reduce_motion")
        self.addCleanup(self.app.setProperty, "control_vision_reduce_motion", previous)
        self.app.setProperty("control_vision_reduce_motion", False)
        loading = states.LoadingState(3)
        loading.show()
        loading.start()
        flush()
        self.assertFalse(loading.showing())
        loop = QEventLoop()
        QTimer.singleShot(states.LOADING_DELAY_MS + 60, loop.quit)
        loop.exec()
        self.assertTrue(loading.showing())
        self.assertTrue(loading.blocks[0].shimmering())
        loading.stop()
        self.assertFalse(loading.showing())
        self.app.setProperty("control_vision_reduce_motion", True)
        block = states.SkeletonBlock()
        block.show()
        flush()
        self.assertFalse(block.shimmering())
        self.assertFalse(block.grab().isNull())
        loading.close()

    def test_error_callout_offers_the_recovery(self):
        from control_vision.ui import states
        retried = []
        error = states.error_callout("Frames stop at 0:05. The file may be cut short.", "Retry", lambda: retried.append(1))
        self.assertEqual(error.tone(), "danger")
        error.action.click()
        self.assertEqual(retried, [1])


class TableTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def _view(self):
        from PySide6.QtGui import QStandardItem, QStandardItemModel
        from qfluentwidgets import TableView
        from control_vision.ui import table
        view = TableView()
        model = QStandardItemModel(0, 5, view)
        model.setHorizontalHeaderLabels(["Match", "Status", "Progress", "Frames", "Note"])
        first = QStandardItem("qual-12.mp4")
        first.setData("Q-12", table.CODE_ROLE)
        status = QStandardItem("Needs review · 11")
        status.setData("needs_review", table.STATUS_ROLE)
        progress = QStandardItem()
        progress.setData({"value": 42, "state": "running", "eta": "about 2 min left"}, table.PROGRESS_ROLE)
        frames = QStandardItem("6,065")
        frames.setData(9480, table.DENOMINATOR_ROLE)
        note = QStandardItem("medium confidence")
        model.appendRow([first, status, progress, frames, note])
        view.setModel(model)
        return view, model

    def test_delegate_reads_the_cell_kinds(self):
        from control_vision.ui import table
        view, model = self._view()
        delegate = table.style_table(view)
        kinds = [delegate.kind(model.index(0, column)) for column in range(5)]
        self.assertEqual(kinds, ["name", "status", "progress", "number", "text"])
        self.assertTrue(table.is_number("1,706"))
        self.assertTrue(table.is_number("42%"))
        self.assertFalse(table.is_number("Q-12"))
        self.assertEqual(table.progress_text(None), "—")
        self.assertEqual(table.progress_text({"value": None}), "—")
        self.assertEqual(table.progress_text({"value": 41.6}), "42%")
        self.assertEqual(table.progress_text({"value": 63, "state": "paused"}), "Paused")

    def test_style_table_sets_the_spec_and_keeps_header_settings(self):
        from PySide6.QtWidgets import QHeaderView, QTableWidget, QTableWidgetItem
        from control_vision.ui import table
        widget = QTableWidget(2, 3)
        widget.setHorizontalHeaderLabels(["Time", "Team", "Points"])
        widget.setAlternatingRowColors(True)
        widget.setShowGrid(True)
        widget.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        widget.horizontalHeader().setStretchLastSection(True)
        widget.setSortingEnabled(True)
        widget.setItem(0, 0, QTableWidgetItem("0:12"))
        delegate = table.style_table(widget, numeric_columns=(2,))
        header = widget.horizontalHeader()
        self.assertIsInstance(header, table.VisionHeaderView)
        self.assertIs(widget.itemDelegate(), delegate)
        self.assertEqual(header.height(), 30)
        self.assertEqual(header.sectionResizeMode(0), QHeaderView.ResizeMode.ResizeToContents)
        self.assertTrue(header.stretchLastSection())
        self.assertTrue(header.isSortIndicatorShown())
        self.assertFalse(widget.alternatingRowColors())
        self.assertFalse(widget.showGrid())
        self.assertEqual(widget.verticalHeader().defaultSectionSize(), 32)
        self.assertFalse(widget.verticalHeader().isVisible())
        self.assertEqual(header.numeric_columns, {2})
        compact = QTableWidget(1, 1)
        table.style_table(compact, compact=True)
        self.assertEqual(compact.verticalHeader().defaultSectionSize(), 28)

    def test_every_theme_paints_the_table(self):
        from control_vision.ui import table, theme, tokens
        view, model = self._view()
        delegate = table.style_table(view, numeric_columns=(3,))
        view.resize(900, 200)
        view.show()
        view.selectRow(0)
        delegate.setHoverRow(0)
        view.horizontalHeader().setSortIndicatorShown(True)
        view.horizontalHeader().setSortIndicator(3, view.horizontalHeader().sortIndicatorOrder())
        try:
            for palette in (tokens.DARK, tokens.DIM, tokens.LIGHT):
                theme.apply(palette)
                flush()
                self.assertFalse(view.grab().isNull())
        finally:
            theme.apply(tokens.DARK)
        two_line = model.index(0, 0)
        model.setData(two_line, "Frames stop at 0:05.", table.SECONDARY_ROLE)
        from PySide6.QtWidgets import QStyleOptionViewItem
        self.assertEqual(delegate.sizeHint(QStyleOptionViewItem(), two_line).height(), table.ROW_TWO_LINES)
        self.assertEqual(delegate.sizeHint(QStyleOptionViewItem(), model.index(0, 4)).height(), table.ROW)
        view.close()

    def test_app_tables_use_the_delegate(self):
        from control_vision.app.pages.projects import ProjectsPage
        from control_vision.ui import table
        page = ProjectsPage()
        self.assertIsInstance(page.table.itemDelegate(), table.VisionTableDelegate)
        self.assertIsInstance(page.table.horizontalHeader(), table.VisionHeaderView)


class InputToastAndBreadcrumbTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_inputs_get_the_token_style_and_the_focus_ring(self):
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from qfluentwidgets import ComboBox, LineEdit, SearchLineEdit, SpinBox
        from control_vision.ui import components as c, tokens
        holder = QWidget()
        layout = QVBoxLayout(holder)
        fields = [c.style_input(LineEdit()), c.style_input(SearchLineEdit()), c.style_input(ComboBox()),
                  c.style_input(SpinBox())]
        for field in fields:
            layout.addWidget(field)
        holder.show()
        flush()
        for field, selector in zip(fields, ("LineEdit", "SearchLineEdit", "ComboBox", "SpinBox")):
            sheet = field.property("darkCustomQss")
            self.assertIn(f"{selector}[focusVisible=\"true\"]", sheet)
            self.assertIn(f"background-color: {tokens.DARK.surface_3}", sheet)
            self.assertIn(f"border: 1px solid {tokens.DARK.accent}", sheet)
            self.assertEqual(field.height(), 32, selector)
        holder.close()

    def test_toasts_are_surface_2_with_a_status_icon(self):
        from PySide6.QtWidgets import QWidget
        from control_vision.ui import components as c, tokens
        parent = QWidget()
        parent.resize(800, 600)
        parent.show()
        flush()
        done = c.toast(parent, "Exported Q-13 for Scout.", "success")
        error = c.toast(parent, "Could not open qual-15.mp4.", "danger")
        self.assertIsInstance(done, c.VisionToast)
        self.assertEqual((done.tone(), done.duration), ("success", 4000))
        self.assertEqual((error.tone(), error.duration), ("danger", -1))
        self.assertEqual(error.contentLabel.text(), "Could not open qual-15.mp4.")
        self.assertEqual(done.iconWidget.icon.colour, tokens.DARK.success)
        self.assertIn(f"color: {tokens.DARK.text}", done.property("darkCustomQss"))
        self.assertFalse(error.grab().isNull())
        error.close()
        done.close()
        parent.close()

    def test_breadcrumb_parts_paint_in_token_colours(self):
        from control_vision.ui.shell import BreadcrumbPart, VisionBreadcrumbBar
        bar = VisionBreadcrumbBar()
        bar.addItem("project", "Worlds practice")
        bar.addItem("match", "Q-13")
        bar.addItem("page", "Review queue")
        self.assertTrue(all(isinstance(item, BreadcrumbPart) for item in bar.items))
        self.assertEqual([item.text for item in bar.items], ["Worlds practice", "Q-13", "Review queue"])
        self.assertTrue(bar.items[-1].isSelected)
        bar.resize(600, 30)
        bar.show()
        flush()
        self.assertFalse(bar.grab().isNull())
        bar.close()


class IconAndGalleryTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_new_icons_are_bundled_lucide_files(self):
        from control_vision.ui.icons import ICON_DIR, VisionIcon
        for icon in (VisionIcon.X, VisionIcon.BAN, VisionIcon.INFO, VisionIcon.INBOX, VisionIcon.PLUS,
                     VisionIcon.CHEVRON_DOWN, VisionIcon.CHEVRON_UP, VisionIcon.CHEVRON_RIGHT):
            text = (ICON_DIR / f"{icon.value}.svg").read_text(encoding="utf-8")
            self.assertIn("@license lucide-static v0.460.0 - ISC", text)
            self.assertIn('stroke="currentColor"', text)

    def test_gallery_shows_every_component_in_every_theme(self):
        from control_vision.ui import components as c, gallery, tokens
        window = gallery.GalleryWindow(self.app, "dark")
        try:
            window.resize(1440, 900)
            window.show()
            flush()
            buttons = window.findChildren(c._VisionButtonMixin)
            variants = {button.variant() for button in buttons}
            self.assertTrue({"primary", "outline", "plain", "danger", "danger_filled", "link"} <= variants)
            self.assertTrue({"hover", "pressed"} <= {button.property("demo") for button in buttons})
            self.assertTrue(any(button.property("focusVisible") for button in buttons))
            self.assertTrue(any(not button.isEnabled() for button in buttons))
            self.assertTrue(set(tokens.STATUS) - {"confirmed", "flagged"}
                            <= {pill.status() for pill in window.findChildren(c.StatusPill)})
            for cls in (c.FilterChip, c.Kbd, c.VisionCard, c.KpiTile, c.Callout, c.VisionIconButton):
                self.assertTrue(window.findChildren(cls), cls.__name__)
            for mode in ("dim", "light", "dark"):
                window.gallery.set_mode(mode)
                flush()
                self.assertEqual(self.app.property("control_vision_theme"), mode)
                self.assertFalse(window.grab().isNull())
        finally:
            window.close()

    def test_gallery_flag_opens_the_gallery(self):
        import control_vision.__main__ as entry
        with mock.patch("control_vision.ui.gallery.run", return_value=0) as run:
            self.assertEqual(entry.main(["--gallery"]), 0)
        run.assert_called_once_with(["--gallery"])
        self.assertTrue(re.search(r"--gallery", (ROOT / "docs" / "DESIGN.md").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
