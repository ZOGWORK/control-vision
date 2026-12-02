import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]


def qt_app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class FluentFoundationTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()
        from control_vision.ui import theme
        theme.apply()

    def test_theme_is_dark_with_the_slate_accent_not_fluent_blue(self):
        from PySide6.QtGui import QColor
        from qfluentwidgets import isDarkTheme, qconfig, themeColor
        from control_vision.ui import theme, tokens
        self.assertTrue(isDarkTheme())
        self.assertEqual(theme.ACCENT, tokens.DARK.accent)
        self.assertEqual(qconfig.get(qconfig.themeColor).name().upper(), "#A3B6E0")
        # On dark, Fluent draws a shade of the accent; it must still be the slate, not Fluent's blue #0078D4.
        self.assertLess(abs(themeColor().hslHue() - QColor(theme.ACCENT).hslHue()), 6)
        self.assertGreater(abs(themeColor().hslHue() - QColor("#0078D4").hslHue()), 6)

    def test_light_and_dim_follow_the_palette(self):
        from qfluentwidgets import isDarkTheme, qconfig
        from control_vision.ui import theme, tokens
        try:
            theme.apply(tokens.LIGHT)
            self.assertFalse(isDarkTheme())
            self.assertEqual(qconfig.get(qconfig.themeColor).name().lower(), tokens.LIGHT.accent)
            self.assertEqual(theme.WINDOW, tokens.LIGHT.bg)
            theme.apply(tokens.DIM)
            self.assertTrue(isDarkTheme())
            self.assertEqual(theme.TEXT, tokens.DIM.text)
        finally:
            theme.apply()

    def test_applying_the_theme_writes_no_config_file(self):
        import tempfile
        from unittest import mock
        from PySide6.QtGui import QColor
        from qfluentwidgets import Theme, qconfig
        from control_vision.ui import theme
        # Start from other values: qfluentwidgets skips saving when a value does not change.
        qconfig.set(qconfig.themeMode, Theme.LIGHT, save=False)
        qconfig.set(qconfig.themeColor, QColor("#0078D4"), save=False)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(qconfig, "save") as save:
            before = Path.cwd()
            os.chdir(folder)
            try:
                theme.apply()
            finally:
                os.chdir(before)
            self.assertEqual(list(Path(folder).rglob("*")), [])
        save.assert_not_called()

    def test_buttons_are_the_library_widgets(self):
        from qfluentwidgets import PrimaryPushButton, PushButton, TransparentPushButton
        from control_vision.ui import components, tokens
        self.assertIsInstance(components.VisionPrimaryButton("Process"), PrimaryPushButton)
        self.assertIsInstance(components.VisionSecondaryButton("Cancel"), PushButton)
        delete = components.VisionDestructiveButton("Delete correction")
        # Destructive is transparent with danger text now, not a red fill with white text.
        self.assertIsInstance(delete, TransparentPushButton)
        self.assertIn(f"color: {tokens.DARK.danger_text}", delete.styleSheet())
        self.assertNotIn("#FFFFFF", delete.styleSheet().upper())

    def test_missing_scores_and_teams_show_a_dash_never_a_number(self):
        from control_vision.ui import components
        strip = components.VisionScoreStrip(ours=(120, None), official=(None, 95))
        texts = [label.text() for label in strip.findChildren(components.TokenLabel)]
        self.assertEqual(texts, ["Red  120  ·  official —", "Blue  —  ·  official 95"])
        card = components.VisionRobotCard(None, None)
        self.assertEqual([label.text() for label in card.findChildren(components.TokenLabel)][0], "Team —")

    def test_cards_use_the_library_card_with_16px_padding(self):
        from qfluentwidgets import CardWidget
        from control_vision.ui import components
        clicked = []
        card = components.empty_state_card("No results yet for Q3", "Set up and process", lambda: clicked.append(1))
        self.assertIsInstance(card, CardWidget)
        self.assertEqual(card.body.contentsMargins().left(), 16)
        button = card.findChild(components.VisionPrimaryButton)
        button.click()
        self.assertEqual(clicked, [1])


class TypeAndFocusTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_bundled_fonts_register_with_their_licences(self):
        from control_vision.ui import theme
        families = theme.register_fonts()
        for family in ("Inter", "Space Grotesk", "JetBrains Mono"):
            self.assertIn(family, families)
        for name in theme.FONT_FILES:
            self.assertTrue((theme.FONT_DIR / name).is_file(), name)
        for licence in ("OFL-1.1-Inter.txt", "OFL-1.1-SpaceGrotesk.txt", "OFL-1.1-JetBrainsMono.txt"):
            text = (ROOT / "licenses" / licence).read_text(encoding="utf-8")
            self.assertIn("SIL Open Font License", text)
        notices = (ROOT / "docs" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        for family in ("Inter", "Space Grotesk", "JetBrains Mono"):
            self.assertIn(family, notices)
        self.assertIn("assets/fonts", (ROOT / "control_vision.spec").read_text(encoding="utf-8"))

    def test_type_roles_are_fonts_with_tabular_figures_on_numbers(self):
        from PySide6.QtGui import QFont, QFontMetrics
        from control_vision.ui import theme, tokens
        theme.register_fonts()
        body = theme.body(1.0)
        self.assertEqual(body.families()[0], "Inter")
        self.assertEqual(body.pixelSize(), 13)
        self.assertEqual(body.weight(), QFont.Weight(400))
        self.assertAlmostEqual(theme.page_title(1.0).letterSpacing(), -0.2, delta=0.02)  # Qt stores 1/64 px
        self.assertEqual(theme.kpi(1.0).families()[0], "Space Grotesk")
        self.assertEqual(theme.code(1.0).families()[0], "JetBrains Mono")
        self.assertEqual(theme.wordmark(1.0).weight(), QFont.Weight(700))
        self.assertEqual(theme.font("body", tokens.TEXT_SIZES["xl"]).pixelSize(), 16)
        for role, spec in tokens.TYPE.items():
            font = theme.font(role, 1.0)
            self.assertEqual(font.featureValue(QFont.Tag("tnum")) == 1, spec.tabular, role)
        widths = {QFontMetrics(theme.number(1.0)).horizontalAdvance(digit) for digit in "0123456789"}
        self.assertEqual(len(widths), 1, "tabular figures: every digit is the same width")

    def test_focus_ring_flag_is_set_by_the_keyboard_only(self):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QFocusEvent, QMouseEvent
        from PySide6.QtWidgets import QPushButton
        from control_vision.ui import theme
        focus = theme.install_focus_filter(self.app)
        self.assertIs(theme.install_focus_filter(self.app), focus)
        button = QPushButton("Process")
        focus.eventFilter(button, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
        self.assertTrue(button.property("focusVisible"))
        focus.eventFilter(button, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
        self.app.processEvents()  # cleared on the next turn of the loop, so a dying widget is never repolished
        self.assertFalse(button.property("focusVisible"))
        doomed = QPushButton("Delete")
        focus.eventFilter(doomed, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason))
        focus.eventFilter(doomed, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.OtherFocusReason))
        doomed.deleteLater()
        self.app.processEvents()
        focus.eventFilter(button, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.MouseFocusReason))
        self.assertFalse(button.property("focusVisible"))
        focus.eventFilter(button, QFocusEvent(QEvent.Type.FocusIn, Qt.FocusReason.ShortcutFocusReason))
        self.assertTrue(button.property("focusVisible"))
        button.show()
        button.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(2, 2), QPointF(2, 2), Qt.MouseButton.LeftButton,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        focus.eventFilter(button, press)
        self.assertFalse(button.property("focusVisible"))
        button.close()

    def test_the_stylesheet_draws_the_ring_only_for_keyboard_focus(self):
        from control_vision.app import theme
        sheet = theme.build_stylesheet(theme.DARK)
        self.assertIn('QPushButton[focusVisible="true"]', sheet)
        self.assertNotIn("QPushButton:focus", sheet)


class LucideIconTests(unittest.TestCase):
    def setUp(self):
        self.app = qt_app()

    def test_every_icon_is_bundled_with_its_licence(self):
        from control_vision.ui.icons import ICON_DIR, VisionIcon
        for icon in VisionIcon:
            self.assertTrue((ICON_DIR / f"{icon.value}.svg").is_file(), icon)
        licence = (ROOT / "licenses" / "ISC-Lucide.txt").read_text(encoding="utf-8")
        self.assertIn("ISC License", licence)
        self.assertIn("Lucide Contributors", licence)
        self.assertIn("Lucide", (ROOT / "docs" / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8"))
        self.assertIn("assets/icons/lucide/*.svg", (ROOT / "control_vision.spec").read_text(encoding="utf-8"))

    def test_icons_draw_in_the_colour_asked_for_at_a_1_75_stroke(self):
        from PySide6.QtGui import QColor
        from qfluentwidgets import FluentIconBase
        from control_vision.ui import theme, tokens
        from control_vision.ui.icons import VisionIcon, pixmap
        self.assertIsInstance(VisionIcon.HOUSE, FluentIconBase)  # Fluent buttons and the sidebar accept it
        svg = VisionIcon.FLAG.svg(tokens.DARK.review)
        self.assertNotIn("currentColor", svg)
        self.assertIn(f'stroke="{tokens.DARK.review}"', svg)
        self.assertIn('stroke-width="1.75"', svg)
        theme.apply(tokens.DARK)
        self.assertIn(f'stroke="{tokens.DARK.text}"', VisionIcon.FLAG.svg())  # default: the palette's text
        image = pixmap(VisionIcon.HOUSE, 32, tokens.DARK.review).toImage()
        from collections import Counter
        drawn = Counter(image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())
                        if image.pixelColor(x, y).alpha() == 255)
        self.assertTrue(drawn)
        self.assertEqual(drawn.most_common(1)[0][0], QColor(tokens.DARK.review).name())


class UiSkillTests(unittest.TestCase):
    def test_skill_is_in_the_repo_and_in_docs_with_the_same_text(self):
        skill = (ROOT / ".claude" / "skills" / "control-vision-ui" / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(skill.startswith("---\nname: control-vision-ui\n"))
        self.assertEqual(skill, (ROOT / "docs" / "CONTROL_VISION_UI_SKILL.md").read_text(encoding="utf-8"))

    def test_library_version_is_pinned(self):
        for name in ("requirements.in", "requirements.txt"):
            text = (ROOT / name).read_text(encoding="utf-8").lower()
            self.assertIn("pyside6-fluent-widgets==1.11.3", text, name)


if __name__ == "__main__":
    unittest.main()
