"""docs/DESIGN.md's tokens (control_vision/ui/tokens.py): contrast, shape and parity with Control Scout v8."""
import re
import unittest

from control_vision.ui import tokens as t

HEX = re.compile(r"^#[0-9a-f]{6}$")
RGBA = re.compile(r"^rgba\(\d{1,3}, \d{1,3}, \d{1,3}, (0|1|0?\.\d+)\)$")
RGBA_FIELDS = {"line", "line_strong", "accent_soft"}


class TokenShapeTests(unittest.TestCase):
    def test_every_palette_value_is_lower_case_hex_or_rgba(self):
        for p in t.PALETTES.values():
            for name, value in vars(p).items():
                if name == "name":
                    continue
                pattern = RGBA if name in RGBA_FIELDS else HEX
                self.assertRegex(value, pattern, f"{p.name}.{name}")

    def test_three_themes_and_dark_is_the_default(self):
        self.assertEqual(tuple(t.PALETTES), t.THEMES)
        self.assertEqual(t.DEFAULT_THEME, "dark")
        self.assertIs(t.palette("nonsense"), t.DARK)

    def test_video_canvas_is_black_in_every_theme(self):
        for p in t.PALETTES.values():
            self.assertEqual(p.canvas, "#000000")

    def test_three_radii_and_three_weights(self):
        self.assertEqual(set(t.RADIUS), {"control", "card", "pill"})
        weights = {role.weight for name, role in t.TYPE.items() if name != "wordmark"}
        self.assertLessEqual(weights, {400, 500, 600})

    def test_numbers_and_display_roles_use_tabular_figures(self):
        for name in ("number", "kpi", "score"):
            self.assertTrue(t.TYPE[name].tabular, name)
        self.assertEqual(t.TYPE["kpi"].family, t.FONT_DISPLAY)

    def test_no_ease_in_curve(self):
        for name, (x1, y1, x2, y2) in t.EASE.items():
            # An ease-in starts slow: its first control point sits on or under the diagonal with a flat start.
            self.assertGreater(y1 if y1 else x2, 0, name)
            self.assertNotEqual((x1, y1), (0.42, 0.0), name)

    def test_nothing_but_sheets_and_the_wash_runs_over_300ms(self):
        long = {k for k, v in t.DURATION_MS.items() if v > 300}
        self.assertEqual(long, {"sheet", "wash_rise", "spinner_turn"})

    def test_wash_falloff_is_smooth_from_full_to_nothing(self):
        stops = t.wash_falloff()
        self.assertEqual(stops[0], (0.0, 1.0))
        self.assertEqual(stops[-1], (1.0, 0.0))
        alphas = [a for _, a in stops]
        self.assertEqual(alphas, sorted(alphas, reverse=True))

    def test_every_status_has_a_word_and_an_icon(self):
        tones = {"neutral", "accent", "success", "review", "danger", "live", "faint"}
        for key, status in t.STATUS.items():
            self.assertTrue(status.label and status.icon, key)
            self.assertIn(status.tone, tones, key)


class ContrastTests(unittest.TestCase):
    """WCAG 2: 4.5:1 for text, 3:1 for faint captions at 11-12px weight 500 and for graphics."""

    def surfaces(self, p):
        return {"bg": p.bg, "surface_1": p.surface_1, "surface_2": p.surface_2}

    def test_text_and_muted_text_read_on_every_surface(self):
        for p in t.PALETTES.values():
            for where, surface in {**self.surfaces(p), "surface_3": p.surface_3}.items():
                for role in ("text", "text_muted"):
                    ratio = t.contrast(getattr(p, role), surface)
                    self.assertGreaterEqual(ratio, 4.5, f"{p.name} {role} on {where}: {ratio:.2f}")

    def test_faint_text_reads_on_cards(self):
        for p in t.PALETTES.values():
            for where, surface in self.surfaces(p).items():
                ratio = t.contrast(p.text_faint, surface)
                self.assertGreaterEqual(ratio, 3.0, f"{p.name} faint on {where}: {ratio:.2f}")
        # Dim's lifted faint (#8b8b94) reaches full text contrast on its cards.
        self.assertGreaterEqual(t.contrast(t.DIM.text_faint, t.DIM.surface_1), 4.5)

    def test_meaning_colours_read_as_small_text(self):
        roles = ("accent", "live", "red_text", "blue_text", "success_text", "review_text", "danger_text")
        for p in t.PALETTES.values():
            for where, surface in self.surfaces(p).items():
                for role in roles:
                    ratio = t.contrast(getattr(p, role), surface)
                    self.assertGreaterEqual(ratio, 4.5, f"{p.name} {role} on {where}: {ratio:.2f}")

    def test_text_on_the_accent_fill(self):
        for p in t.PALETTES.values():
            self.assertGreaterEqual(t.contrast(p.accent_ink, p.accent), 4.5, p.name)

    def test_phase_colours(self):
        for theme in t.THEMES:
            p = t.palette(theme)
            for phase, colour in t.PHASE_TEXT[theme].items():
                self.assertGreaterEqual(t.contrast(colour, p.surface_1), 4.5, f"{theme} {phase} text")
            for phase, colour in t.PHASE_FILL[theme].items():
                self.assertGreaterEqual(t.contrast(colour, p.surface_1), 3.0, f"{theme} {phase} fill")


class MockupTests(unittest.TestCase):
    """The HTML mockups in docs/design/mockups show the spec, so they follow its desktop rules."""

    def test_buttons_press_with_a_colour_step_not_a_scale(self):
        from pathlib import Path
        css = (Path(__file__).resolve().parents[1] / "docs/design/mockups/vision.css").read_text(encoding="utf-8")
        self.assertNotIn("scale(0.97)", css)
        for rule in re.findall(r"([^{}]*:active[^{]*)\{([^}]*)\}", css):
            self.assertNotIn("transform", rule[1], rule[0].strip())
        self.assertIn(".btn.primary:active { background: rgb(var(--ink) / 0.18); }", css)


class ScoutParityTests(unittest.TestCase):
    """Values that must match Control Scout's v8 (src/index.css on its main branch) exactly. A change here is a
    family decision: change both apps, not one."""

    def test_dark(self):
        d = t.DARK
        self.assertEqual((d.bg, d.surface_1, d.surface_2, d.surface_3), ("#0a0a0b", "#0e0e10", "#141416", "#1b1b1e"))
        self.assertEqual((d.text, d.text_muted, d.text_faint), ("#f4f4f5", "#a1a1aa", "#71717a"))
        self.assertEqual((d.accent, d.accent_hover, d.accent_ink), ("#a3b6e0", "#b8c8ea", "#141a2b"))
        self.assertEqual((d.red, d.blue, d.success, d.live), ("#f43f5e", "#38bdf8", "#34d399", "#f2555a"))

    def test_dim_and_light(self):
        self.assertEqual((t.DIM.bg, t.DIM.surface_1, t.DIM.text, t.DIM.text_muted),
                         ("#1e1f23", "#232428", "#e4e4e7", "#b4b4bd"))
        self.assertEqual((t.LIGHT.bg, t.LIGHT.surface_1, t.LIGHT.text, t.LIGHT.accent),
                         ("#fafafa", "#ffffff", "#18181b", "#3f5a96"))
        self.assertEqual((t.LIGHT.red_text, t.LIGHT.blue_text, t.LIGHT.success_text),
                         ("#be123c", "#0369a1", "#047857"))

    def test_wash(self):
        self.assertEqual((t.WASH.a, t.WASH.b, t.WASH.c), ("#5a76ad", "#5f5785", "#91689c"))
        self.assertEqual(t.WASH_MIX["dim"], 0.82)
        self.assertEqual(t.DURATION_MS["wash_rise"], 1400)
        self.assertEqual([d["seconds"] for d in t.WASH_DRIFT], [13, 16, 19])


if __name__ == "__main__":
    unittest.main()
