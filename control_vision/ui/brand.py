"""The Control Vision mark: Control Scout's heavy "C" ring with a lens in it instead of Scout's pointer.

Scout's mark is a bold white C whose opening, upper right, holds a triangular pointer. Vision's sibling keeps the
same ring and the same opening, and puts a solid lens (a pupil) inside the ring, looking out through the opening:
an eye, or a camera, in the Control family. It is one solid colour with no tile: white on Dark and Dim, Light's
near-black text on Light (``tokens.MARK_INK``). The app and window icon is the white mark on Dark's page colour,
as Scout's favicon is.

Everything is a vector ``QPainterPath`` drawn on a 1 x 1 box, so it is crisp at 16 px and at 256 px.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPixmap

from control_vision.ui import tokens

# Geometry on a 1 x 1 box (the mark fills it edge to edge; a tile adds its own padding).
OUTER = 0.48          # the ring's outer radius
INNER = 0.25          # its inner radius: the ring is about half the radius thick, as Scout's is
GAP_AT = 12.0         # the opening's centre, degrees anticlockwise from 3 o'clock (right, tipped up, as Scout's)
GAP_HALF = 34.0       # half the opening's angle
PUPIL = 0.16          # the lens
PUPIL_SHIFT = 0.035   # how far the lens leans toward the opening, so the eye looks out of it
GLINT = 0.045         # the highlight cut from the lens, upper left (drawn from 32 px up; it is a speck below that)
GLINT_MIN_PX = 32
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
TILE_PAD = 0.16       # the app icon's tile: the mark inset by this much of the tile on each side
TILE_RADIUS = 0.22


def _ring(size: float) -> QPainterPath:
    centre = QPointF(size / 2, size / 2)
    outer, inner = OUTER * size, INNER * size
    start = GAP_AT + GAP_HALF          # the ring runs anticlockwise from the opening's upper edge round to its lower
    sweep = 360.0 - 2 * GAP_HALF
    path = QPainterPath()
    path.arcMoveTo(QRectF(centre.x() - outer, centre.y() - outer, 2 * outer, 2 * outer), start)
    path.arcTo(QRectF(centre.x() - outer, centre.y() - outer, 2 * outer, 2 * outer), start, sweep)
    path.arcTo(QRectF(centre.x() - inner, centre.y() - inner, 2 * inner, 2 * inner), start + sweep, -sweep)
    path.closeSubpath()
    return path


def mark_path(size: float = 1.0, glint: bool = True) -> QPainterPath:
    """The mark as one path on a ``size`` x ``size`` box (odd-even filled, so the glint is a hole in the lens)."""
    path = _ring(size)
    angle = math.radians(GAP_AT)
    cx = size / 2 + PUPIL_SHIFT * size * math.cos(angle)
    cy = size / 2 - PUPIL_SHIFT * size * math.sin(angle)
    pupil = PUPIL * size
    path.addEllipse(QPointF(cx, cy), pupil, pupil)
    if glint:
        offset = pupil * 0.42
        path.addEllipse(QPointF(cx - offset, cy - offset), GLINT * size, GLINT * size)
    path.setFillRule(Qt.FillRule.OddEvenFill)
    return path


def mark_colour(theme_name: str) -> str:
    """White on Dark and Dim, near-black on Light."""
    return tokens.MARK_INK.get(theme_name, tokens.MARK_INK["dark"])


def paint_mark(painter: QPainter, rect: QRectF, colour: str | QColor) -> None:
    """Draw the mark filling ``rect`` (square) in one solid colour."""
    side = min(rect.width(), rect.height())
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.x() + (rect.width() - side) / 2, rect.y() + (rect.height() - side) / 2)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(colour))
    painter.drawPath(mark_path(side, glint=side >= GLINT_MIN_PX))
    painter.restore()


def mark_pixmap(size: int, ratio: float = 1.0, colour: str | QColor | None = None) -> QPixmap:
    """The mark on a transparent ``size`` px pixmap at device pixel ratio ``ratio`` (default: white)."""
    pixels = max(1, round(size * ratio))
    pixmap = QPixmap(QSize(pixels, pixels))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    paint_mark(painter, QRectF(0, 0, size, size), colour or tokens.MARK_INK["dark"])
    painter.end()
    return pixmap


def icon_image(size: int) -> QImage:
    """The app icon at ``size`` px: the white mark on a rounded tile in Dark's page colour."""
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    tile = QPainterPath()
    radius = TILE_RADIUS * size
    tile.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    painter.fillPath(tile, QColor(tokens.APP_ICON_TILE))
    # Small icons get less padding, so the ring keeps a readable thickness at 16 px.
    pad = TILE_PAD * size if size >= 32 else max(1.0, 0.08 * size)
    paint_mark(painter, QRectF(pad, pad, size - 2 * pad, size - 2 * pad), tokens.APP_ICON_MARK)
    painter.end()
    return image


def app_icon() -> QIcon:
    """The window and taskbar icon, drawn at every common size so Windows never scales a bitmap."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(QPixmap.fromImage(icon_image(size)))
    return icon
