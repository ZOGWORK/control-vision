"""Lucide icons (ISC, licenses/ISC-Lucide.txt) as a ``FluentIconBase`` enum, per docs/DESIGN.md "Icons".

The SVGs in ``control_vision/assets/icons/lucide`` are the published files, unmodified. They stroke in
``currentColor``, which Qt's SVG renderer reads as black, so every draw recolours the stroke: by default to the
active palette's ``text`` (icons inherit text colour and are never a decorative colour), or to the colour a caller
passes. The stroke is drawn at 1.75 instead of Lucide's 2, as the spec says. ``NavigationInterface`` and every
Fluent button accept a ``VisionIcon`` wherever they accept a ``FluentIcon``.
"""
from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QIcon, QPainter
from qfluentwidgets import FluentIconBase, Theme
from qfluentwidgets.common.icon import SvgIconEngine, drawSvgIcon

from control_vision.ui import theme

ICON_DIR = Path(__file__).resolve().parents[1] / "assets" / "icons" / "lucide"
STROKE = "1.75"


class VisionIcon(FluentIconBase, Enum):
    # Sidebar: one per page (DESIGN.md "Icons" table).
    HOUSE = "house"
    FOLDER_OPEN = "folder-open"
    FILE_VIDEO = "file-video"
    SCISSORS = "scissors"
    SCAN = "scan"
    BOT = "bot"
    LIST_VIDEO = "list-video"
    FLAG = "flag"
    TROPHY = "trophy"
    CHART_GANTT = "chart-gantt"
    MAP = "map"
    REPEAT = "repeat"
    CLAPPERBOARD = "clapperboard"
    FILE_OUTPUT = "file-output"
    DATABASE = "database"
    BOX = "box"
    BOOK_OPEN = "book-open"
    # Status
    CLOCK = "clock"
    LOADER_CIRCLE = "loader-circle"
    PAUSE = "pause"
    CHECK = "check"
    CIRCLE_ALERT = "circle-alert"
    RADIO = "radio"
    # Title bar
    APERTURE = "aperture"
    LOCK = "lock"
    SEARCH = "search"
    SETTINGS = "settings"

    def path(self, theme_=Theme.AUTO) -> str:
        return str(ICON_DIR / f"{self.value}.svg")

    def svg(self, colour: str | QColor | None = None) -> str:
        """The SVG source stroked in ``colour`` (default: the active palette's text)."""
        name = QColor(colour).name() if colour is not None else theme.TOKENS.text
        return _recoloured(self.value, name)

    def icon(self, theme_=Theme.AUTO, color: QColor | str | None = None) -> QIcon:
        return QIcon(SvgIconEngine(self.svg(color)))

    def render(self, painter: QPainter, rect, theme_=Theme.AUTO, indexes=None, **attributes):
        # Fluent passes ``fill`` when it wants a colour (e.g. a selected item); Lucide icons are strokes.
        colour = attributes.get("stroke") or attributes.get("fill")
        drawSvgIcon(self.svg(colour).encode(), painter, QRectF(rect))


@lru_cache(maxsize=256)
def _recoloured(name: str, colour: str) -> str:
    source = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    return source.replace("currentColor", colour).replace('stroke-width="2"', f'stroke-width="{STROKE}"')


def pixmap(icon: VisionIcon, size: int, colour: str | QColor | None = None):
    """A ``size`` px pixmap of ``icon`` in ``colour``: for labels and the smoke test."""
    return icon.icon(color=colour).pixmap(size, size)
