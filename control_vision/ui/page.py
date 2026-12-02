"""What a page asks of the window around it: the wash, and a readable width (docs/DESIGN.md "Brand pass: as built").

A page opts in once, when it is built, and the window reads the flags each time the page is shown:

    from control_vision.ui import page
    page.overview(self)    # an overview page: the wash behind its header, and the readable width
    page.readable(self)    # only the readable width (a form, a text page)

Pages whose top is a video, a canvas or a wide table opt in to neither: they keep the full width, and nothing tints
the video. The flags are Qt dynamic properties, so a page needs no base class.
"""
from __future__ import annotations

from PySide6.QtWidgets import QWidget

from control_vision.ui import tokens

WASH = "cvWash"
READABLE = "cvReadable"
READABLE_WIDTH = tokens.SIZE["readable"]


def overview(widget: QWidget) -> QWidget:
    """Mark ``widget`` as an overview page: the wash shows behind its header and its content keeps to the readable
    width."""
    widget.setProperty(WASH, True)
    widget.setProperty(READABLE, True)
    return widget


def readable(widget: QWidget) -> QWidget:
    """Keep ``widget``'s content to the readable width on wide windows, without the wash."""
    widget.setProperty(READABLE, True)
    return widget


def has_wash(widget: QWidget | None) -> bool:
    return bool(widget is not None and widget.property(WASH))


def is_readable(widget: QWidget | None) -> bool:
    return bool(widget is not None and widget.property(READABLE))
