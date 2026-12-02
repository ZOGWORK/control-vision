"""No hex colour outside control_vision/ui/tokens.py (docs/DESIGN.md, "The stray-hex test").

Every ``.py`` under control_vision/app and control_vision/ui except ui/tokens.py is scanned for ``#rrggbb``. Files
that later phases of the design plan still own are listed in HEX_PENDING with their exact count: the test fails
when a file outside the table has a hex, when a listed file has more than its count, and when it has fewer, so
the PR that removes a colour lowers or deletes its entry and the table only shrinks. When the table is empty the
rule is simply "no hex outside tokens.py".
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = (ROOT / "control_vision" / "app", ROOT / "control_vision" / "ui")
EXEMPT = {"control_vision/ui/tokens.py"}
HEX = re.compile(r"#[0-9a-fA-F]{6}\b")

# path: count, and the phase of docs/DESIGN.md that clears it.
HEX_PENDING = {
    "control_vision/app/main_window.py": 20,      # FrameCanvas (phase 4 item 2) and FieldMap (phase 4 item 6)
    "control_vision/app/frameview.py": 1,         # placeholder text on the canvas (phase 4 item 5)
    "control_vision/app/pages/identity.py": 1,    # robot number on the canvas (phase 4 item 5)
    "control_vision/ui/components.py": 1,         # VisionDestructiveButton's red fill (phase 3)
}


def hex_counts() -> dict[str, int]:
    counts = {}
    for folder in SCANNED:
        for path in sorted(folder.rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            if name in EXEMPT:
                continue
            found = len(HEX.findall(path.read_text(encoding="utf-8")))
            if found:
                counts[name] = found
    return counts


class StrayHexTests(unittest.TestCase):
    def test_no_hex_outside_the_tokens_and_the_pending_table(self):
        counts = hex_counts()
        stray = {name: count for name, count in counts.items() if name not in HEX_PENDING}
        self.assertEqual(stray, {}, "Use control_vision.ui.tokens (via the theme) instead of a hex colour")

    def test_pending_files_never_gain_a_hex(self):
        counts = hex_counts()
        for name, allowed in HEX_PENDING.items():
            self.assertLessEqual(counts.get(name, 0), allowed, f"{name} gained a hex colour")

    def test_pending_table_shrinks_when_a_colour_is_removed(self):
        counts = hex_counts()
        for name, allowed in HEX_PENDING.items():
            self.assertEqual(counts.get(name, 0), allowed,
                             f"{name} now has {counts.get(name, 0)} hex colours: lower (or delete) its HEX_PENDING entry")

    def test_the_theme_modules_hold_no_hex(self):
        counts = hex_counts()
        self.assertNotIn("control_vision/app/theme.py", counts)
        self.assertNotIn("control_vision/ui/theme.py", counts)


if __name__ == "__main__":
    unittest.main()
