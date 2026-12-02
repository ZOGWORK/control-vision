"""Control Vision components (docs/DESIGN.md "Components"), built on qfluentwidgets.

Library first: every button is the library's button class, carrying a short token style sheet of its own for the
active palette (``_set_own_qss``; see DESIGN.md "Phase 3: as built" for why not Fluent's whole sheet). Inputs and
toasts take ``setCustomStyleSheet`` halves (``tokens.LIGHT`` and the active dark palette). Small status pieces that
are only a shape and a word (status pills, chips, kbd hints, callout fills, card surfaces) paint from
``theme.TOKENS`` when they draw, so a theme change needs only the repaint Qt does anyway.

Style sheets and fonts are rebuilt only when ``theme.on_restyle`` says so (the palette or the text size changed),
and then only for the widgets in this module, never for every Fluent widget alive.

- Buttons: ``VisionPrimaryButton``, ``VisionSecondaryButton`` (outline), ``VisionPlainButton``,
  ``VisionDestructiveButton``, ``VisionLinkButton``, ``VisionIconButton``; sizes ``"sm"`` 28, ``"md"`` 32, ``"lg"`` 36.
- ``FilterChip``, ``StatusPill``, ``Kbd``.
- ``VisionCard`` (optional 44px header with a title, a count and actions), ``KpiTile``, ``Callout``.
- ``TokenLabel``, ``Glyph`` and ``Dot``: text, an icon and a dot in a token colour.
- ``style_input`` (Fluent inputs per "Inputs", with the keyboard focus ring) and ``toast`` (``InfoBar``s per
  "Menus, dialogs, tooltips, toasts").
"""
from __future__ import annotations

import weakref
from collections.abc import Callable

import shiboken6
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (CardWidget, InfoBar, InfoBarPosition, PillPushButton, PrimaryPushButton, PushButton,
                            TransparentPushButton, TransparentToolButton, isDarkTheme, setCustomStyleSheet)
from qfluentwidgets.common.style_sheet import CustomStyleSheet, styleSheetManager

from control_vision.ui import theme, tokens
from control_vision.ui.icons import TintedIcon, VisionIcon, status_icon

MISSING = "—"
PADDING = tokens.SIZE["card_pad"]
CARD_HEADER = 44
RADIUS = tokens.RADIUS["control"]
CARD_RADIUS = tokens.RADIUS["card"]
# size: (height, side padding, type role)
BUTTON_SIZES = {"sm": (tokens.SIZE["control_sm"], 10, "small"), "md": (tokens.SIZE["control"], 14, "body"),
                "lg": (tokens.SIZE["control_lg"], 14, "body")}


# ---- Colour helpers ----------------------------------------------------------------------------------------------
def qcolor(colour: str, alpha: float | None = None) -> QColor:
    """A ``QColor`` for a token: ``rgba()`` strings keep their alpha (``QColor`` cannot parse them itself)."""
    if colour.startswith("rgba("):
        r, g, b, a = (part.strip() for part in colour[5:-1].split(","))
        result = QColor(int(r), int(g), int(b))
        result.setAlphaF(float(a) if alpha is None else alpha)
        return result
    result = QColor(colour)
    if alpha is not None:
        result.setAlphaF(alpha)
    return result


def resolve(colour, palette: tokens.Palette | None = None) -> str:
    """A colour given as a palette field name (``"text_faint"``), a callable of the palette, or a literal token."""
    palette = palette or theme.TOKENS
    if callable(colour):
        return colour(palette)
    return getattr(palette, colour, colour)


# Status tones (tokens.STATUS) as (text colour, dot / icon colour) field names.
TONE_TEXT = {"neutral": "text_muted", "faint": "text_faint", "accent": "accent", "success": "success_text",
             "review": "review_text", "danger": "danger_text", "live": "live"}
TONE_MARK = {"neutral": "text_muted", "faint": "text_faint", "accent": "accent", "success": "success",
             "review": "review", "danger": "danger", "live": "live"}


# ---- Restyling -----------------------------------------------------------------------------------------------------
_styled: "weakref.WeakSet[QWidget]" = weakref.WeakSet()


def _track(widget: QWidget) -> None:
    _styled.add(widget)
    widget.restyle()


def refresh_styles() -> int:
    """Rebuild the style sheets and fonts of this module's live widgets; returns how many were restyled."""
    count = 0
    for widget in list(_styled):
        if shiboken6.isValid(widget):
            widget.restyle()
            count += 1
    return count


theme.on_restyle(refresh_styles)


def _set_qss(widget: QWidget, build: Callable[[tokens.Palette], str]) -> None:
    """Set a component's light and dark custom style sheets, re-polishing it at most once.

    Each half is a dynamic property that Fluent watches; the half not on screen is set first, so only the visible
    one restyles the widget, and nothing happens when both are unchanged."""
    light, dark = build(tokens.LIGHT), build(theme.dark_palette())
    if (widget.property(CustomStyleSheet.LIGHT_QSS_KEY) == light
            and widget.property(CustomStyleSheet.DARK_QSS_KEY) == dark):
        return
    sheet = CustomStyleSheet(widget)
    if isDarkTheme():
        sheet.setLightStyleSheet(light)
        sheet.setDarkStyleSheet(dark)
    else:
        sheet.setDarkStyleSheet(dark)
        sheet.setLightStyleSheet(light)


def _set_own_qss(widget: QWidget, build: Callable[[tokens.Palette], str]) -> None:
    """Give a library button only its own token style sheet, for the active palette.

    A Fluent button carries Fluent's whole button.qss (about 300 rules), and Qt parses a widget's sheet again every
    time the widget or one of its ancestors is re-parented, which made a window with ~80 buttons take twice as long
    to build. So a Vision button leaves Fluent's style-sheet manager and keeps a ~15-rule sheet of its own, rebuilt
    by ``refresh_styles`` when the palette or the text size changes."""
    styleSheetManager.deregister(widget)
    qss = build(theme.TOKENS)
    if widget.styleSheet() != qss:
        widget.setStyleSheet(qss)


def _font(role: str, weight: int | None = None) -> QFont:
    font = theme.font(role)
    if weight is not None:
        font.setWeight(QFont.Weight(weight))
    return font


# ---- Buttons ---------------------------------------------------------------------------------------------------------
def _variant_colours(variant: str, p: tokens.Palette) -> dict[str, str]:
    """Rest / hover / pressed fills, edge and text for a button variant (DESIGN.md "Buttons")."""
    ink = lambda a: tokens.rgba(p.ink, a)  # noqa: E731
    clear = "transparent"
    if variant == "primary":
        return dict(bg=ink(0.10), hover=ink(0.14), pressed=ink(0.18), edge=ink(0.12), fg=p.text, hover_fg=p.text,
                    disabled_bg=ink(0.05), disabled_edge=ink(0.06))
    if variant == "plain":
        return dict(bg=clear, hover=ink(0.06), pressed=ink(0.10), edge=clear, fg=p.text_muted, hover_fg=p.text,
                    disabled_bg=clear, disabled_edge=clear)
    if variant == "danger":
        danger = lambda a: tokens.rgba(p.danger, a)  # noqa: E731
        return dict(bg=clear, hover=danger(0.10), pressed=danger(0.14), edge=clear, fg=p.danger_text,
                    hover_fg=p.danger_text, disabled_bg=clear, disabled_edge=clear)
    if variant == "danger_filled":
        danger = lambda a: tokens.rgba(p.danger, a)  # noqa: E731
        return dict(bg=danger(0.14), hover=danger(0.18), pressed=danger(0.22), edge=clear, fg=p.danger_text,
                    hover_fg=p.danger_text, disabled_bg=danger(0.07), disabled_edge=clear)
    if variant == "link":
        return dict(bg=clear, hover=clear, pressed=clear, edge=clear, fg=p.accent, hover_fg=p.accent_hover,
                    disabled_bg=clear, disabled_edge=clear)
    # outline
    return dict(bg=clear, hover=ink(0.06), pressed=ink(0.10), edge=p.line_strong, fg=p.text, hover_fg=p.text,
                disabled_bg=clear, disabled_edge=p.line)


def button_qss(selector: str, variant: str, p: tokens.Palette, pad: int, height: int = tokens.SIZE["control"],
               icon_pad: int = 24) -> str:
    """The style sheet for one button class. Hover and press are a colour step, never a scale. Fluent's own rules
    for the class are type selectors with ``[hasIcon]``, so the padding rules carry the same attribute to win.

    ``[demo="hover"]`` and ``[demo="pressed"]`` repeat the hover and pressed rules so the gallery can show them."""
    c = _variant_colours(variant, p)
    focus = tokens.rgba(p.accent, 0.6)
    weight = 600 if variant == "primary" else 500
    disabled_fg = tokens.rgba(c["fg"], 0.5) if c["fg"].startswith("#") else c["fg"]
    s = selector
    return f"""
{s}, {s}:focus {{ background: {c['bg']}; color: {c['fg']}; border: 1px solid {c['edge']}; border-radius: {RADIUS}px;
    font-weight: {weight}; outline: none; min-height: {height - 2}px; max-height: {height - 2}px; }}
{s}[hasIcon=false] {{ padding: 0px {pad}px; }}
{s}[hasIcon=true] {{ padding: 0px {pad}px 0px {pad + icon_pad}px; }}
{s}:hover, {s}[demo="hover"] {{ background: {c['hover']}; color: {c['hover_fg']}; border: 1px solid {c['edge']}; }}
{s}:pressed, {s}[demo="pressed"] {{ background: {c['pressed']}; color: {c['hover_fg']}; border: 1px solid {c['edge']}; }}
{s}:checked {{ background: {tokens.rgba(p.ink, 0.10)}; color: {p.text}; border: 1px solid {tokens.rgba(p.ink, 0.12)}; }}
{s}[alliance="red"]:checked {{ background: {tokens.rgba(p.red, 0.14)}; color: {p.red_text}; border: 1px solid {p.red}; font-weight: 600; }}
{s}[alliance="blue"]:checked {{ background: {tokens.rgba(p.blue, 0.14)}; color: {p.blue_text}; border: 1px solid {p.blue}; font-weight: 600; }}
{s}:disabled {{ background: {c['disabled_bg']}; color: {disabled_fg}; border: 1px solid {c['disabled_edge']}; }}
{s}[focusVisible="true"] {{ border: 2px solid {focus}; min-height: {height - 4}px; max-height: {height - 4}px; }}
{s}[focusVisible="true"][hasIcon=false] {{ padding: 0px {pad - 1}px; }}
{s}[focusVisible="true"][hasIcon=true] {{ padding: 0px {pad - 1}px 0px {pad + icon_pad - 1}px; }}
"""


class _VisionButtonMixin:
    """Shared by the push buttons: a variant, a size, a token style sheet, icons drawn in the label's colour."""

    VARIANT = "outline"
    SELECTOR = "PushButton"

    def _setup(self, size: str = "md"):
        if size not in BUTTON_SIZES:
            raise ValueError(f"Unknown button size: {size}")
        self._size = size
        self.setProperty("variant", self.VARIANT)
        self.setProperty("size", size)
        self.setFixedHeight(BUTTON_SIZES[size][0])
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        _track(self)

    def variant(self) -> str:
        return self.VARIANT

    def restyle(self):
        height, pad, role = BUTTON_SIZES[self._size]
        weight = 600 if self.VARIANT == "primary" else 500
        self.setFont(_font(role, weight))
        _set_own_qss(self, lambda p: button_qss(self.SELECTOR, self.VARIANT, p, pad, height))

    def _icon_colour(self) -> str:
        c = _variant_colours(self.VARIANT, theme.TOKENS)
        return c["hover_fg"] if (self.isDown() or self.underMouse()) else c["fg"]

    def _drawIcon(self, icon, painter, rect, state=None):  # noqa: N802 (Fluent's name)
        if not self.isEnabled():
            painter.setOpacity(0.5)
        if isinstance(icon, VisionIcon):
            icon.render(painter, rect, stroke=self._icon_colour())
        else:
            PushButton._drawIcon(self, icon, painter, rect)


class VisionPrimaryButton(_VisionButtonMixin, PrimaryPushButton):
    """The one main action of a page: ink 10% fill, ink 12% edge, text 600. Never the accent."""

    VARIANT = "primary"
    SELECTOR = "PrimaryPushButton"

    def __init__(self, *args, size: str = "md", **kwargs):
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self._setup(size)


class VisionSecondaryButton(_VisionButtonMixin, PushButton):
    """Outline: transparent, 1px ``line_strong``, text 500. Every other action that is a button."""

    VARIANT = "outline"
    SELECTOR = "PushButton"

    def __init__(self, *args, size: str = "md", **kwargs):
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self._setup(size)


VisionOutlineButton = VisionSecondaryButton


class VisionPlainButton(_VisionButtonMixin, TransparentPushButton):
    """Plain: transparent, muted 500; hover ink 6% and text. Toolbars, row actions."""

    VARIANT = "plain"
    SELECTOR = "TransparentPushButton"

    def __init__(self, *args, size: str = "md", **kwargs):
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self._setup(size)


class VisionDestructiveButton(_VisionButtonMixin, TransparentPushButton):
    """Delete / discard, with words that say what is lost: transparent with ``danger_text``.

    ``filled=True`` is the confirm-dialog form: danger at 14% with ``danger_text``."""

    SELECTOR = "TransparentPushButton"

    def __init__(self, *args, size: str = "md", filled: bool = False, **kwargs):
        # Fluent's text constructor calls self.__init__(parent=...) again, so the variant is set after it returns.
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self.VARIANT = "danger_filled" if filled else "danger"
        self._setup(size)

    def is_filled(self) -> bool:
        return self.VARIANT == "danger_filled"


class VisionLinkButton(_VisionButtonMixin, TransparentPushButton):
    """A link in running text: the accent, ``accent_hover`` on hover, no fill."""

    VARIANT = "link"
    SELECTOR = "TransparentPushButton"

    def __init__(self, *args, size: str = "md", **kwargs):
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self._setup(size)


class VisionIconButton(TransparentToolButton):
    """An icon-only button: 32 x 32 (28 small), muted icon, ink 6% hover, ink 10% pressed. Give it a tooltip."""

    def __init__(self, icon: VisionIcon | None = None, tooltip: str = "", parent: QWidget | None = None,
                 size: str = "md"):
        if icon is None or isinstance(icon, QWidget):
            # Fluent's icon constructor calls self.__init__(parent) again; pass that straight through.
            super().__init__(icon)
            return
        theme.ensure_style()
        super().__init__(icon, parent)
        self._size = size
        side = tokens.SIZE["control_sm"] if size == "sm" else tokens.SIZE["icon_button"]
        self.setFixedSize(side, side)
        self.setIconSize(QSize(tokens.SIZE["icon"], tokens.SIZE["icon"]))
        self.setProperty("variant", "icon")
        if tooltip:
            self.setToolTip(tooltip)
            self.setAccessibleName(tooltip)
        _track(self)

    def restyle(self):
        side = self.width()

        def build(p: tokens.Palette) -> str:
            focus = tokens.rgba(p.accent, 0.6)
            s = "TransparentToolButton"
            return (f"{s}, {s}:focus {{ background: transparent; border: 1px solid transparent; border-radius: {RADIUS}px;"
                    f" padding: 0px; outline: none; min-width: {side - 2}px; max-width: {side - 2}px;"
                    f" min-height: {side - 2}px; max-height: {side - 2}px; }}\n"
                    f"{s}:hover, {s}[demo=\"hover\"] {{ background: {tokens.rgba(p.ink, 0.06)}; border: 1px solid transparent; }}\n"
                    f"{s}:pressed, {s}[demo=\"pressed\"], {s}:checked {{ background: {tokens.rgba(p.ink, 0.10)}; border: 1px solid transparent; }}\n"
                    f"{s}:disabled {{ background: transparent; }}\n"
                    f"{s}[focusVisible=\"true\"] {{ border: 2px solid {focus}; min-width: {side - 4}px;"
                    f" max-width: {side - 4}px; min-height: {side - 4}px; max-height: {side - 4}px; }}")
        _set_own_qss(self, build)

    def _drawIcon(self, icon, painter, rect, state=None):  # noqa: N802 (Fluent's name)
        t = theme.TOKENS
        if not self.isEnabled():
            painter.setOpacity(0.5)
        hot = self.isDown() or self.underMouse() or self.property("demo") in ("hover", "pressed")
        if isinstance(icon, VisionIcon):
            icon.render(painter, rect, stroke=t.text if hot else t.text_muted)
        else:
            TransparentToolButton._drawIcon(self, icon, painter, rect)


BUTTON_VARIANTS = {"primary": VisionPrimaryButton, "outline": VisionSecondaryButton, "plain": VisionPlainButton,
                   "danger": VisionDestructiveButton, "link": VisionLinkButton}


def make_button(text: str, variant: str = "outline", *, icon: VisionIcon | None = None, size: str = "md",
                parent: QWidget | None = None):
    """A button of ``variant`` (``primary``, ``outline``, ``plain``, ``danger``, ``link``)."""
    if variant not in BUTTON_VARIANTS:
        raise ValueError(f"Unknown button variant: {variant}")
    cls = BUTTON_VARIANTS[variant]
    return cls(text, parent, icon, size=size) if icon is not None else cls(text, parent, size=size)


# ---- Text, icons and dots in a token colour ----------------------------------------------------------------------------
class TokenLabel(QLabel):
    """A label in a type role and a token colour (a palette field name, or a callable of the palette).

    It paints its own text, so it follows a theme change without a style sheet, whatever the app style says.
    ``elide``: a one-line label that a narrow row may squeeze; it ends in "…" and shows the full text as a tooltip
    instead of clipping mid-word (docs/DESIGN.md "Responsive")."""

    def __init__(self, text: str = "", role: str = "body", colour="text", *, wrap: bool = False,
                 weight: int | None = None, elide: bool = False, parent: QWidget | None = None):
        super().__init__(text, parent)
        self._role, self._colour, self._weight = role, colour, weight
        self._elide = elide and not wrap
        self.setWordWrap(wrap)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        _track(self)

    def restyle(self):
        self.setFont(_font(self._role, self._weight))
        self.update()

    def colour(self) -> str:
        return resolve(self._colour)

    def set_colour(self, colour) -> None:
        self._colour = colour
        self.update()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt name)
        hint = super().minimumSizeHint()
        if self._elide:
            metrics = self.fontMetrics()
            hint.setWidth(min(hint.width(), metrics.horizontalAdvance("MMMM…") + 2))
        return hint

    def shown_text(self) -> str:
        """The text as painted: elided to the width when ``elide`` is on."""
        if not self._elide:
            return self.text()
        return self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.contentsRect().width())

    def resizeEvent(self, event):  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if self._elide:
            self.setToolTip(self.text() if self.shown_text() != self.text() else "")

    def paintEvent(self, event):
        if not self.text():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setFont(self.font())
        painter.setPen(qcolor(self.colour()))
        flags = int(self.alignment())
        if self.wordWrap():
            flags |= int(Qt.TextFlag.TextWordWrap)
        painter.drawText(self.contentsRect(), flags, self.shown_text())


class Glyph(QWidget):
    """A Lucide icon at ``size`` px in a token colour."""

    def __init__(self, icon: VisionIcon, size: int = tokens.SIZE["icon"], colour="text_faint",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._icon, self._colour = icon, colour
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def icon(self) -> VisionIcon:
        return self._icon

    def set_icon(self, icon: VisionIcon, colour=None) -> None:
        self._icon = icon
        if colour is not None:
            self._colour = colour
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._icon.render(painter, QRectF(self.rect()), stroke=resolve(self._colour))


class Dot(QWidget):
    """A round dot (6px by default) in a token colour: a status, a phase, an alliance."""

    def __init__(self, colour="text_faint", size: int = 6, parent: QWidget | None = None):
        super().__init__(parent)
        self._colour = colour
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(resolve(self._colour)))
        painter.drawEllipse(QRectF(self.rect()))


def _focus_pen(p: tokens.Palette) -> QPen:
    return QPen(qcolor(p.accent, 0.6), 2)


# ---- Chips, status pills, kbd --------------------------------------------------------------------------------------
class FilterChip(PillPushButton):
    """A filter chip (``PillPushButton``): 28px, full radius, 1px ``line_strong``, 12px side padding, muted 500
    label with the count in text 600 tabular. Checked: ink 10% fill and ink 12% edge, label in text. A status chip
    leads with its 6px dot (a ``tokens.STATUS`` key). Never an accent chip."""

    HEIGHT = tokens.SIZE["chip"]

    def __init__(self, text: str | None = None, count: int | None = None, status: str | None = None,
                 parent: QWidget | None = None):
        if text is None:
            # Fluent's text constructor calls self.__init__(parent=...) again; pass that straight through.
            super().__init__(parent=parent)
            return
        theme.ensure_style()
        super().__init__(text, parent)
        self._count, self._status = count, status
        self.setFixedHeight(self.HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._update_name()
        _track(self)

    def restyle(self):
        self.setFont(_font("label"))
        # The chip paints itself; the sheet only pins the box so the app's QPushButton padding can't grow it.
        qss = (f"PillPushButton, PillPushButton[hasIcon=false], PillPushButton[hasIcon=true] {{ padding: 0px;"
               f" border: none; background: transparent; min-height: {self.HEIGHT}px; max-height: {self.HEIGHT}px; }}")
        _set_own_qss(self, lambda p: qss)
        self.updateGeometry()
        self.update()

    def count(self) -> int | None:
        return self._count

    def set_count(self, count: int | None) -> None:
        self._count = count
        self._update_name()
        self.updateGeometry()
        self.update()

    def _update_name(self):
        self.setAccessibleName(self.text() if self._count is None else f"{self.text()}, {self._count}")

    def _count_text(self) -> str:
        return "" if self._count is None else f"{self._count:,}"

    def sizeHint(self):  # noqa: N802 (Qt name)
        label = QFontMetrics(_font("label")).horizontalAdvance(self.text())
        width = 12 + label + 12
        if self._status:
            width += 6 + 6
        if self._count is not None:
            width += 6 + QFontMetrics(_font("number", 600)).horizontalAdvance(self._count_text())
        return QSize(width, self.HEIGHT)

    def minimumSizeHint(self):  # noqa: N802 (Qt name)
        return self.sizeHint()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = rect.height() / 2
        checked = self.isChecked()
        hover = self.isEnabled() and (self.underMouse() or self.property("demo") == "hover")
        if checked:
            painter.setBrush(qcolor(t.ink, 0.10))
            pen = QPen(qcolor(t.ink, 0.12), 1)
        else:
            painter.setBrush(qcolor(t.ink, 0.06) if hover else Qt.BrushStyle.NoBrush)
            pen = QPen(qcolor(t.line_strong), 1)
        if self.property("focusVisible"):
            pen = _focus_pen(t)
            rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, radius, radius)
        if not self.isEnabled():
            painter.setOpacity(0.5)
        x = 12.0
        if self._status:
            tone = tokens.STATUS[self._status].tone
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(resolve(TONE_MARK[tone])))
            painter.drawEllipse(QRectF(x, (self.height() - 6) / 2, 6, 6))
            x += 12
        font = _font("label")
        painter.setFont(font)
        painter.setPen(qcolor(t.text if checked or hover else t.text_muted))
        width = QFontMetrics(font).horizontalAdvance(self.text())
        painter.drawText(QRectF(x, 0, width + 1, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
        if self._count is not None:
            x += width + 6
            painter.setFont(_font("number", 600))
            painter.setPen(qcolor(t.text))
            painter.drawText(QRectF(x, 0, self.width() - x, self.height()), Qt.AlignmentFlag.AlignVCenter,
                             self._count_text())


class StatusPill(QWidget):
    """A status from ``tokens.STATUS`` as a word with its colour, never colour alone.

    Outlined (default): 20px, 1px ``line_strong``, a 6px dot and the word, 12/500 in the status colour. ``bare``
    is the table form: the status icon and the word, no outline. ``text`` replaces the status's own word
    ("Needs review · 11", "Missing file")."""

    HEIGHT = tokens.SIZE["pill"]

    def __init__(self, status: str, text: str | None = None, *, bare: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self._bare = bare
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.set_status(status, text)
        _track(self)

    def restyle(self):
        self._resize()
        self.update()

    def status(self) -> str:
        return self._status

    def tone(self) -> str:
        return tokens.STATUS[self._status].tone

    def text(self) -> str:
        return self._text

    def is_bare(self) -> bool:
        return self._bare

    def set_status(self, status: str, text: str | None = None) -> None:
        if status not in tokens.STATUS:
            raise ValueError(f"Unknown status: {status}")
        self._status = status
        self._text = text if text is not None else tokens.STATUS[status].label
        self.setAccessibleName(self._text)
        self._resize()
        self.update()

    def _resize(self):
        word = QFontMetrics(_font("label")).horizontalAdvance(self._text)
        self.setFixedWidth(word + (14 + 6 if self._bare else 8 + 6 + 6 + 8) + 1)

    def paintEvent(self, event):
        t = theme.TOKENS
        tone = self.tone()
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        if self._bare:
            status_icon(tokens.STATUS[self._status].icon).render(
                painter, QRectF(0, (self.height() - 14) / 2, 14, 14), stroke=resolve(TONE_MARK[tone]))
            x = 14 + 6
        else:
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            painter.setPen(QPen(qcolor(t.line_strong), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(resolve(TONE_MARK[tone])))
            painter.drawEllipse(QRectF(8, (self.height() - 6) / 2, 6, 6))
            x = 8 + 6 + 6
        painter.setFont(_font("label"))
        painter.setPen(qcolor(resolve(TONE_TEXT[tone])))
        painter.drawText(QRectF(x, 0, self.width() - x, self.height()), Qt.AlignmentFlag.AlignVCenter, self._text)


class Kbd(QWidget):
    """A keyboard hint: 18px tall, 4px radius, 1px ``line_strong``, JetBrains Mono 11, muted."""

    HEIGHT = 18

    def __init__(self, keys: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._keys = keys
        self.setFixedHeight(self.HEIGHT)
        self.setAccessibleName(keys)
        _track(self)

    def text(self) -> str:
        return self._keys

    def _font(self) -> QFont:
        font = _font("code")
        font.setPixelSize(max(1, round(11 * theme.text_scale())))
        return font

    def restyle(self):
        self.setFixedWidth(QFontMetrics(self._font()).horizontalAdvance(self._keys) + 12)
        self.update()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        painter.setPen(QPen(qcolor(t.line_strong), 1))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)
        painter.setFont(self._font())
        painter.setPen(qcolor(t.text_muted))
        painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self._keys)


# ---- Cards, KPI tiles, callouts ----------------------------------------------------------------------------------------
class VisionCard(CardWidget):
    """A card: ``surface_1``, 1px ``line``, 12px radius, no shadow, no hover lift. Content goes in ``body``
    (16px padding). With a ``title`` it gets the 44px header row: title 13/600, an optional faint count, actions on
    the right (``add_action``), a hairline below. An ``interactive`` card takes ink 3% on hover and is one hit area.
    Cards never nest."""

    def __init__(self, parent: QWidget | None = None, *, title: str | None = None, count: int | str | None = None,
                 interactive: bool = False):
        super().__init__(parent)
        self._interactive = interactive
        self.setClickEnabled(interactive)
        if interactive:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.header: QWidget | None = None
        self.title_label: TokenLabel | None = None
        self.count_label: TokenLabel | None = None
        if title is None:
            self.body = QVBoxLayout(self)
        else:
            outer = QVBoxLayout(self)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.setSpacing(0)
            self.header = QWidget(self)
            self.header.setFixedHeight(CARD_HEADER)
            self.header.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            row = QHBoxLayout(self.header)
            row.setContentsMargins(PADDING, 0, 12, 0)
            row.setSpacing(8)
            self.title_label = TokenLabel(title, "body", "text", weight=600)
            self.count_label = TokenLabel("", "number", "text_faint", elide=True)
            row.addWidget(self.title_label)
            row.addWidget(self.count_label)
            row.addStretch(1)
            self.actions = row
            outer.addWidget(self.header)
            self.body = QVBoxLayout()
            outer.addLayout(self.body, 1)
            self.set_count(count)
        self.body.setContentsMargins(PADDING, PADDING, PADDING, PADDING)
        self.body.setSpacing(8)

    def is_interactive(self) -> bool:
        return self._interactive

    def title(self) -> str:
        return self.title_label.text() if self.title_label is not None else ""

    def set_count(self, count: int | str | None) -> None:
        if self.count_label is not None:
            self.count_label.setText("" if count is None else (f"{count:,}" if isinstance(count, int) else str(count)))

    def add_action(self, widget: QWidget) -> QWidget:
        if self.header is None:
            raise ValueError("Only a card with a title has a header row for actions")
        self.actions.addWidget(widget)
        return widget

    def mouseReleaseEvent(self, event):
        if self._interactive:
            super().mouseReleaseEvent(event)
        else:
            QFrame.mouseReleaseEvent(self, event)

    def keyPressEvent(self, event):
        if self._interactive and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        hover = self._interactive and (self.isHover or self.property("demo") == "hover")
        fill = theme.ink(t, 0.03) if hover else t.surface_1
        focus = bool(self.property("focusVisible"))
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1) if focus else QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, CARD_RADIUS, CARD_RADIUS)
        painter.fillPath(path, QColor(fill))
        painter.setPen(_focus_pen(t) if focus else QPen(qcolor(t.line_strong if hover else t.line), 1))
        painter.drawPath(path)
        if self.header is not None:
            painter.setPen(QPen(qcolor(t.line), 1))
            y = CARD_HEADER - 0.5
            painter.drawLine(QPointF(1, y), QPointF(self.width() - 1, y))


class KpiTile(VisionCard):
    """A KPI tile: label row (14px faint icon, or a 6px phase dot, + label 12/500 muted), the value in the kpi
    role (a phase tile's value in its phase text hue, ``accent=True`` for the one number a page is about), a faint
    caption hint. 12/16px padding. Pages show a row of these only once there is data (never all zeros)."""

    def __init__(self, label: str, value: str = MISSING, hint: str = "", *, icon: VisionIcon | None = None,
                 phase: str | None = None, accent: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.body.setContentsMargins(PADDING, 12, PADDING, 12)
        self.body.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(6)
        if phase is not None:
            self.mark: QWidget | None = Dot(lambda p: tokens.PHASE_TEXT[p.name][phase])
        elif icon is not None:
            self.mark = Glyph(icon, 14, "text_faint")
        else:
            self.mark = None
        if self.mark is not None:
            row.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignVCenter)
        self.label = TokenLabel(label, "label", "text_muted")
        row.addWidget(self.label, 1)
        self.body.addLayout(row)
        if phase is not None:
            colour = lambda p: tokens.PHASE_TEXT[p.name][phase]  # noqa: E731
        else:
            colour = "accent" if accent else "text"
        self.value = TokenLabel(value, "kpi", colour)
        self.value.setAccessibleName(label)
        self.note = TokenLabel(hint, "caption", "text_faint", wrap=True)
        self.body.addWidget(self.value)
        self.body.addWidget(self.note)
        self.body.addStretch(1)

    def set(self, value: str, hint: str | None = None) -> None:
        self.value.setText(value)
        if hint is not None:
            self.note.setText(hint)


CALLOUT_TONES = ("info", "pending", "success", "danger")
# tone: (fill, text colour, icon, icon colour). "info" is neutral: there is no info colour.
_CALLOUT = {
    None: (None, "text", None, "text_faint"),
    "info": ("surface_2", "text", VisionIcon.INFO, "text_faint"),
    "pending": (lambda p: tokens.rgba(p.review, 0.14), "review_text", VisionIcon.FLAG, "review"),
    "success": (lambda p: tokens.rgba(p.success, 0.14), "success_text", VisionIcon.CHECK, "success"),
    "danger": (lambda p: tokens.rgba(p.danger, 0.14), "danger_text", VisionIcon.CIRCLE_ALERT, "danger"),
}


class Callout(QFrame):
    """A one-line (or wrapped) message in a tone: an icon and the words on a tint, 6px radius, no coloured edge.

    Tones: ``"info"`` (neutral ``surface_2``), ``"pending"`` (needs review: ``review`` at 14%), ``"success"``,
    ``"danger"`` (an error: say what failed and how to fix it), or ``None`` (plain text, no fill, no icon). The
    tone is also the widget's ``tone`` property. ``icon`` overrides the tone's icon (the gate uses the lock);
    ``set_action`` adds one outline button on the right ("Retry", "Next event")."""

    def __init__(self, text: str = "", tone: str | None = None, *, wrap: bool = True, icon: VisionIcon | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._tone = "unset"
        self._icon_override = icon
        self._row = QHBoxLayout(self)
        self._row.setSpacing(8)
        self.glyph = Glyph(VisionIcon.INFO, tokens.SIZE["icon"])
        self.label = TokenLabel(text, "body", "text", wrap=wrap)
        self.label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._row.addWidget(self.glyph, 0, Qt.AlignmentFlag.AlignTop)
        self._row.addWidget(self.label, 1)
        self.action = None
        self.set_tone(tone)

    def add_widget(self, widget: QWidget) -> QWidget:
        """Another control on the row, after the text (and before an action set later)."""
        self._row.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)
        return widget

    # QLabel-like API, so pages can treat it as their status line.
    def text(self) -> str:
        return self.label.text()

    def setText(self, text: str) -> None:  # noqa: N802 (QLabel's name)
        self.label.setText(text)

    def setWordWrap(self, wrap: bool) -> None:  # noqa: N802 (QLabel's name)
        self.label.setWordWrap(wrap)

    def tone(self) -> str | None:
        return self._tone

    def set_tone(self, tone: str | None) -> None:
        if tone is not None and tone not in CALLOUT_TONES:
            raise ValueError(f"Unknown tone: {tone}")
        if tone == self._tone:
            return
        self._tone = tone
        self.setProperty("tone", tone)
        fill, text, icon, icon_colour = _CALLOUT[tone]
        icon = self._icon_override or icon
        self.label.set_colour(text)
        self.label.setFont(_font("body"))
        if icon is None:
            self.glyph.hide()
            self._row.setContentsMargins(0, 0, 0, 0)
        else:
            self.glyph.set_icon(icon, icon_colour)
            self.glyph.show()
            self._row.setContentsMargins(10, 8, 10, 8)
        self.update()

    def set_action(self, text: str, on_click: Callable[[], None]):
        """One outline button at the right: the action that fixes or continues ("Retry", "Next event 3")."""
        if self.action is None:
            self.action = VisionSecondaryButton(text, size="sm")
            self._row.addWidget(self.action, 0, Qt.AlignmentFlag.AlignVCenter)
        else:
            self.action.setText(text)
            self.action.clicked.disconnect()
        self.action.clicked.connect(lambda *_: on_click())
        return self.action

    def paintEvent(self, event):
        fill = _CALLOUT[self._tone][0]
        if fill is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(resolve(fill)))
        painter.drawRoundedRect(QRectF(self.rect()), RADIUS, RADIUS)


# ---- Inputs --------------------------------------------------------------------------------------------------------
_INPUT_SELECTORS = ("SearchLineEdit", "LineEdit", "ComboBox", "EditableComboBox", "DoubleSpinBox", "SpinBox")
INPUT_H = tokens.SIZE["control"]


def input_qss(selector: str, p: tokens.Palette) -> str:
    """DESIGN.md "Inputs": 32px, ``surface_3``, 1px ``line_strong``, 6px radius, 10px side padding; a 1px accent edge
    on focus, and the 2px keyboard focus ring (accent at 60%) when focus came from the keyboard."""
    s = selector
    focus = tokens.rgba(p.accent, 0.6)
    return (f"{s}, {s}:hover, {s}:disabled {{ background-color: {p.surface_3}; color: {p.text};"
            f" border: 1px solid {p.line_strong}; border-radius: {RADIUS}px; padding: 0px 4px 0px 10px;"
            f" min-height: {INPUT_H - 2}px; max-height: {INPUT_H - 2}px; }}\n"
            f"{s}:disabled {{ color: {p.text_faint}; }}\n"
            f"{s}:focus, {s}:focus:hover, {s}:focus[transparent=true], {s}[transparent=false]:focus {{"
            f" background-color: {p.surface_3}; border: 1px solid {p.accent}; }}\n"
            f"{s}[focusVisible=\"true\"], {s}[focusVisible=\"true\"]:focus {{ border: 2px solid {focus};"
            f" padding: 0px 3px 0px 9px; min-height: {INPUT_H - 4}px; max-height: {INPUT_H - 4}px; }}\n"
            f"QToolButton#lineEditButton {{ border: none; padding: 0px; min-height: 0px; }}\n"
            # A spin box's text sits in an inner QLineEdit, which the app's QLineEdit rule would box again.
            f"{s} QLineEdit {{ background: transparent; border: none; padding: 0px; min-height: 0px; }}")


def style_input(widget: QWidget) -> QWidget:
    """Give a Fluent input (``LineEdit``, ``SearchLineEdit``, ``ComboBox``, ``SpinBox``) the token style and the
    keyboard focus ring, and keep it in step with theme changes. Returns the widget."""
    selector = next((name for name in _INPUT_SELECTORS
                     if any(cls.__name__ == name for cls in type(widget).__mro__)), type(widget).__name__)

    def restyle():
        _set_qss(widget, lambda p: input_qss(selector, p))
        widget.setFont(_font("body"))

    widget.restyle = restyle  # type: ignore[attr-defined]
    widget.setFixedHeight(tokens.SIZE["control"])
    _track(widget)
    return widget


# ---- Toasts --------------------------------------------------------------------------------------------------------
TOAST_TONES = {"info": (VisionIcon.INFO, "text_muted"), "success": (VisionIcon.CHECK, "success"),
               "pending": (VisionIcon.FLAG, "review"), "danger": (VisionIcon.CIRCLE_ALERT, "danger")}


class VisionToast(InfoBar):
    """An ``InfoBar`` on ``surface_2`` with a 12px radius and a ``line_strong`` edge; its icon in the status colour,
    its text in ``text``."""

    def __init__(self, *args, tone: str = "info", **kwargs):
        self._tone = tone
        theme.ensure_style()
        super().__init__(*args, **kwargs)
        self.setProperty("tone", tone)
        _track(self)

    def tone(self) -> str:
        return self._tone

    def restyle(self):
        def build(p: tokens.Palette) -> str:
            return (f"InfoBar {{ background: transparent; border: none; }}\n"
                    f"#titleLabel, #contentLabel {{ color: {p.text}; background: transparent; }}")
        _set_qss(self, build)
        for label in (self.titleLabel, self.contentLabel):
            label.setFont(_font("body"))
        self.update()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(qcolor(t.line_strong), 1))
        painter.setBrush(QColor(t.surface_2))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), CARD_RADIUS, CARD_RADIUS)


def toast(parent: QWidget, text: str, tone: str = "info", *, title: str = "") -> VisionToast:
    """Show a toast at the bottom right of ``parent``. Info and success hide after 4 s; a pending note after 4 s;
    an error stays until it is dismissed."""
    icon, colour = TOAST_TONES.get(tone, TOAST_TONES["info"])
    bar = VisionToast(TintedIcon(icon, resolve(colour)), title, text, Qt.Orientation.Horizontal, True,
                      -1 if tone == "danger" else 4000, InfoBarPosition.BOTTOM_RIGHT, parent, tone=tone)
    bar.show()
    return bar


# ---- Progress stages -------------------------------------------------------------------------------------------------
# state: (icon, icon colour, name colour, name weight)
_STAGE_LOOK = {
    "done": (VisionIcon.CHECK, "success", "text", None),
    "current": (VisionIcon.LOADER_CIRCLE, "accent", "text", 500),
    "pending": (VisionIcon.CIRCLE, "text_faint", "text_muted", None),
    "failed": (VisionIcon.CIRCLE_ALERT, "danger", "danger_text", 500),
}
STAGE_STATES = tuple(_STAGE_LOOK)


class StageList(QWidget):
    """The stages of a run (docs/DESIGN.md "Progress", Stages): done (green check), current (accent spinner, text 500,
    its %), pending (faint circle), failed (danger). Each row has its duration or value right-aligned, tabular, faint.
    ``set_stages([(name, state, detail), ...])`` replaces the rows; a hairline separates them."""

    ROW = tokens.SIZE["row"]

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._rows: list[QWidget] = []
        self._stages: list[tuple[str, str, str]] = []
        self.setAccessibleName("Stages")

    def stages(self) -> list[tuple[str, str, str]]:
        return list(self._stages)

    def set_stages(self, stages) -> None:
        stages = [(str(name), state if state in _STAGE_LOOK else "pending", str(detail or MISSING))
                  for name, state, detail in stages]
        if stages == self._stages:
            return
        self._stages = stages
        while len(self._rows) < len(stages):
            row = QWidget(self)
            row.setFixedHeight(self.ROW)
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(10)
            row.glyph = Glyph(VisionIcon.CIRCLE, 14, "text_faint")
            row.name = TokenLabel("", "body", "text")
            row.detail = TokenLabel("", "number", "text_faint")
            row.detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            line.addWidget(row.glyph, 0, Qt.AlignmentFlag.AlignVCenter)
            line.addWidget(row.name, 1)
            line.addWidget(row.detail)
            self._layout.addWidget(row)
            self._rows.append(row)
        for row, (name, state, detail) in zip(self._rows, stages):
            icon, icon_colour, colour, weight = _STAGE_LOOK[state]
            row.glyph.set_icon(icon, icon_colour)
            row.name._weight = weight
            row.name.restyle()
            row.name.set_colour(colour)
            row.name.setText(name)
            row.detail.setText(detail)
            row.setAccessibleName(f"{name}: {state}, {detail}")
            row.show()
        for row in self._rows[len(stages):]:
            row.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(QPen(qcolor(theme.TOKENS.line), 1))
        visible = [row for row in self._rows if not row.isHidden()]
        for row in visible[:-1]:
            y = row.geometry().bottom() + 0.5
            painter.drawLine(QPointF(0, y), QPointF(self.width(), y))


# ---- Page pieces -----------------------------------------------------------------------------------------------------
def page_header(title: str, subtitle: str = "") -> QWidget:
    """Page title (page_title role) with one muted sentence of context."""
    header = QWidget()
    layout = QVBoxLayout(header)
    layout.setContentsMargins(0, 0, 0, 8)
    layout.setSpacing(4)
    layout.addWidget(TokenLabel(title, "page_title", "text"))
    if subtitle:
        layout.addWidget(TokenLabel(subtitle, "body", "text_muted", wrap=True))
    return header


def empty_state_card(message: str, action: str, on_click: Callable[[], None], detail: str = "") -> VisionCard:
    """A small card at the top of a real layout with one clear action (never a full-page empty box)."""
    from control_vision.ui.states import EmptyStateCard
    return EmptyStateCard(message, detail, action, on_click)


def _score(value: int | None) -> str:
    return MISSING if value is None else str(value)


class VisionScoreStrip(VisionCard):
    """Red and Blue: our score next to the official one, never merged. Missing values show as —."""

    def __init__(self, ours: tuple[int | None, int | None], official: tuple[int | None, int | None]):
        super().__init__()
        row = QHBoxLayout()
        for index, alliance in enumerate(("red", "blue")):
            label = TokenLabel(f"{alliance.title()}  {_score(ours[index])}  ·  official {_score(official[index])}",
                               "body_strong", f"{alliance}_text")
            label.setAccessibleName(f"{alliance} score {_score(ours[index])}, official {_score(official[index])}")
            row.addWidget(label, 1)
        self.body.addLayout(row)


class VisionRobotCard(VisionCard):
    """One robot: team number in its alliance colour, and a status line."""

    def __init__(self, team: int | None, alliance: str | None, status: str = ""):
        super().__init__()
        colour = f"{alliance}_text" if alliance in ("red", "blue") else "text"
        self.body.addWidget(TokenLabel(f"Team {team}" if team is not None else f"Team {MISSING}", "body_strong", colour))
        self.body.addWidget(TokenLabel(f"{alliance.title()} alliance" if alliance else f"Alliance {MISSING}", "body",
                                       "text_muted"))
        if status:
            self.body.addWidget(TokenLabel(status, "caption", "text_faint"))
