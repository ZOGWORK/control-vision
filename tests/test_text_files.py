r"""Tracked text files hold no stray control characters.

A Windows path written through a Python string ("scripts\build_windows.ps1") once turned "\b" into a backspace,
so the user guide told people to run a command that does not exist. Tab, line feed and carriage return are the only
control characters a text file here may contain.
"""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ("*.md", "*.txt", "*.ps1", "*.iss", "*.py", "*.yml", "*.yaml", "*.json", "*.spec", "*.cfg", "*.toml")
ALLOWED = {9, 10, 13}


def tracked_text_files() -> list[Path]:
    listed = subprocess.run(["git", "ls-files", "-z", "--", *PATTERNS], cwd=ROOT, capture_output=True, check=True)
    return [ROOT / name for name in listed.stdout.decode("utf-8").split("\0") if name]


class TextFileTests(unittest.TestCase):
    def test_no_control_characters_in_tracked_text_files(self):
        files = tracked_text_files()
        self.assertTrue(files)
        bad = []
        for path in files:
            data = path.read_bytes()
            for line_number, line in enumerate(data.split(b"\n"), start=1):
                found = sorted({byte for byte in line if byte < 32 and byte not in ALLOWED})
                if found:
                    bad.append(f"{path.relative_to(ROOT)}:{line_number}: {', '.join(hex(b) for b in found)}")
        self.assertEqual(bad, [], "control characters in text files:\n" + "\n".join(bad))

    def test_the_gpu_build_command_is_spelled_out(self):
        guide = (ROOT / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("`scripts\\build_windows.ps1 -Gpu`", guide)
        requirements = (ROOT / "requirements-gpu.txt").read_text(encoding="utf-8")
        self.assertIn("scripts\\build_windows.ps1 -Gpu", requirements)


if __name__ == "__main__":
    unittest.main()
