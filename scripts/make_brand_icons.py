"""Write the Control Vision app icon files from the vector mark (control_vision/ui/brand.py).

    python scripts/make_brand_icons.py

Writes control_vision/assets/brand/control-vision.ico (16, 24, 32, 48, 64, 128 and 256 px, for the packaged .exe
and the window) and mark.png (the white mark alone, 256 px). Run it again after changing the mark.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QBuffer, QIODevice  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

from control_vision.ui import brand  # noqa: E402

OUT = ROOT / "control_vision" / "assets" / "brand"
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def _pil(image) -> Image.Image:
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGBA")


def main() -> None:
    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841 (Qt painting needs an application)
    OUT.mkdir(parents=True, exist_ok=True)
    images = [_pil(brand.icon_image(size)) for size in ICO_SIZES]
    # Pillow writes one ICO entry per size from the largest image unless each size is given as its own frame.
    images[-1].save(OUT / "control-vision.ico", format="ICO", sizes=[(s, s) for s in ICO_SIZES],
                    append_images=images[:-1])
    _pil(brand.mark_pixmap(256).toImage()).save(OUT / "mark.png")
    print(f"Wrote {OUT / 'control-vision.ico'} and {OUT / 'mark.png'}")


if __name__ == "__main__":
    main()
