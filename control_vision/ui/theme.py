"""The one place UI colours, fonts and focus behaviour come from: the Control Scout v8 palette (docs/DESIGN.md).

Colours are views of ``control_vision.ui.tokens``; this module holds no hex of its own. ``apply()`` points
qfluentwidgets at the active palette (dark or light Fluent theme, slate accent instead of Fluent's blue);
``control_vision.app.theme.apply_theme`` calls it together with the generated Qt stylesheet, so the Fluent widgets
and the pages not yet moved onto them look the same.

The aliases below (``TOKENS``, ``ACCENT``...) follow the active palette: ``apply()`` updates them, so a widget built
after a theme change reads the new values. Red and blue are reserved for the alliances, green for confirmed, amber
for needs review; the slate accent is never a fill.
"""
from __future__ import annotations

from pathlib import Path

import shiboken6
from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import QApplication, QWidget
from qfluentwidgets import Theme, qconfig, setFontFamilies, setTheme, setThemeColor
from qfluentwidgets.common.style_sheet import updateStyleSheet

from control_vision.ui import tokens

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
FONT_FILES = ("Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf",
              "SpaceGrotesk-SemiBold.ttf", "SpaceGrotesk-Bold.ttf", "JetBrainsMono-Regular.ttf")


def _set_aliases(palette: tokens.Palette) -> None:
    global TOKENS, ACCENT, ON_ACCENT, SURFACE, WINDOW, BORDER, TEXT, TEXT_MUTED, RED, BLUE
    global CONFIRMED, NEEDS_REVIEW, DESTRUCTIVE, ALLIANCE
    TOKENS = palette
    ACCENT = palette.accent              # progress, the nav selection marker, focus; never a fill
    ON_ACCENT = palette.accent_ink       # text on an accent fill
    SURFACE = palette.surface_1          # cards
    WINDOW = palette.bg                  # page background
    BORDER = solid(palette, palette.line_strong)
    TEXT = palette.text
    TEXT_MUTED = palette.text_muted
    RED = palette.red                    # red alliance only
    BLUE = palette.blue                  # blue alliance only
    CONFIRMED = palette.success          # green
    NEEDS_REVIEW = palette.review        # amber
    DESTRUCTIVE = palette.danger
    ALLIANCE = {"red": RED, "blue": BLUE}


# ---- Colour helpers --------------------------------------------------------------------------------------------
def alpha_of(colour: str) -> float:
    """The alpha of a ``rgba(r, g, b, a)`` token (1.0 for a plain hex)."""
    if colour.startswith("rgba("):
        return float(colour[5:-1].split(",")[3])
    return 1.0


def solid(palette: tokens.Palette, rgba_token: str) -> str:
    """A ``line``/``line_strong`` style rgba token as a solid ``#rrggbb``: ink at that alpha over ``bg``.

    ``QColor`` does not parse the ``rgba()`` strings, so ``QPalette`` roles and ``QPainter`` pens use this."""
    return tokens.mix(palette.ink, palette.bg, alpha_of(rgba_token))


def ink(palette: tokens.Palette, alpha: float, over: str | None = None) -> str:
    """The theme's ink at ``alpha`` over ``over`` (default ``surface_1``), solid: hover and selected fills."""
    return tokens.mix(palette.ink, over or palette.surface_1, alpha)


def tint(palette: tokens.Palette, colour: str, alpha: float = 0.14) -> str:
    """A solid status or alliance tint: ``colour`` at ``alpha`` over ``surface_1``."""
    return tokens.mix(colour, palette.surface_1, alpha)


def selection(palette: tokens.Palette) -> str:
    """The selected-row fill: ``accent_soft`` as a solid colour over ``surface_1``."""
    return tokens.mix(palette.accent, palette.surface_1, alpha_of(palette.accent_soft))


_set_aliases(tokens.DARK)


# ---- Fonts and type roles ----------------------------------------------------------------------------------------
_registered: list[str] | None = None
_text_scale = 1.0
_ui_family = tokens.FONT_UI


def register_fonts() -> list[str]:
    """Register the bundled Inter, Space Grotesk and JetBrains Mono once; returns the families Qt now knows.

    Call after the QApplication exists and before the first window. A missing file is skipped (the fallback
    families take over), so a broken bundle degrades to Segoe UI instead of failing to start."""
    global _registered
    if _registered is not None:
        return _registered
    families: list[str] = []
    for name in FONT_FILES:
        # In the frozen build this module sits under _MEIPASS/control_vision/ui, and the spec bundles the fonts
        # next to it, so FONT_DIR resolves the same way from source and from the bundle.
        font_id = QFontDatabase.addApplicationFont(str(FONT_DIR / name))
        if font_id >= 0:
            families += [f for f in QFontDatabase.applicationFontFamilies(font_id) if f not in families]
    _registered = families
    return families


def set_text_scale(scale: float) -> None:
    global _text_scale
    _text_scale = float(scale)


def text_scale() -> float:
    return _text_scale


def set_body_px(px: int) -> None:
    """The body size the user picked (Settings > Appearance > Text size); every role scales from it."""
    set_text_scale(int(px) / tokens.BODY_PX)


def body_px() -> int:
    return round(tokens.BODY_PX * _text_scale)


def set_ui_family(family: str | None) -> None:
    """The family for every Inter role (body, labels, titles). Space Grotesk and JetBrains Mono roles keep theirs."""
    global _ui_family
    _ui_family = family or tokens.FONT_UI


def ui_family() -> str:
    return _ui_family


def ui_families() -> list[str]:
    """The UI family with its fallbacks: what Qt and qfluentwidgets are told to use for body text."""
    return [_ui_family, *(f for f in (tokens.FONT_UI, *tokens.FONT_FALLBACK) if f != _ui_family)]


def apply_font_families() -> bool:
    """Point qfluentwidgets at the UI family (it defaults to Segoe UI), without saving its config file.

    Every Fluent widget takes its family from ``qconfig.fontFamilies`` through its style sheet, so this must run
    before the first Fluent widget is built. Changing it later restyles only the Fluent widgets on screen; the rest
    are marked and restyled when they are next shown (``updateStyleSheet(lazy=True)``). Returns whether it changed."""
    families = ui_families()
    if qconfig.get(qconfig.fontFamilies) == families:
        return False
    setFontFamilies(families, save=False)
    updateStyleSheet(lazy=True)
    return True


def font(role: str, scale: float | None = None) -> QFont:
    """A ``QFont`` for a type role in ``tokens.TYPE`` (``body``, ``label``, ``kpi``...), at the user's text size.

    Inter roles use the user's UI family (Inter by default). Families fall back to Segoe UI / SF Pro when the
    bundled ones are missing. Numeric roles turn on tabular
    figures, so a value that updates never makes its column jitter."""
    spec = tokens.TYPE[role]
    scale = _text_scale if scale is None else scale
    result = QFont()
    result.setFamilies(ui_families() if spec.family == tokens.FONT_UI else [spec.family, *tokens.FONT_FALLBACK])
    result.setPixelSize(max(1, round(spec.size * scale)))
    result.setWeight(QFont.Weight(spec.weight))
    if spec.tracking:
        result.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spec.tracking)
    if spec.tabular:
        result.setFeature(QFont.Tag("tnum"), 1)
    return result


def caption(scale: float | None = None) -> QFont: return font("caption", scale)
def small(scale: float | None = None) -> QFont: return font("small", scale)
def label(scale: float | None = None) -> QFont: return font("label", scale)
def body(scale: float | None = None) -> QFont: return font("body", scale)
def body_strong(scale: float | None = None) -> QFont: return font("body_strong", scale)
def title(scale: float | None = None) -> QFont: return font("title", scale)
def page_title(scale: float | None = None) -> QFont: return font("page_title", scale)
def number(scale: float | None = None) -> QFont: return font("number", scale)
def kpi(scale: float | None = None) -> QFont: return font("kpi", scale)
def score(scale: float | None = None) -> QFont: return font("score", scale)
def wordmark(scale: float | None = None) -> QFont: return font("wordmark", scale)
def code(scale: float | None = None) -> QFont: return font("code", scale)


# ---- Keyboard-only focus -----------------------------------------------------------------------------------------
KEYBOARD_REASONS = (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                    Qt.FocusReason.ShortcutFocusReason)


def _set_focus_visible(widget: QWidget, visible: bool) -> None:
    if bool(widget.property("focusVisible")) == visible:
        return
    widget.setProperty("focusVisible", visible)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def _clear_if_alive(widget: QWidget) -> None:
    if shiboken6.isValid(widget) and not widget.hasFocus():
        _set_focus_visible(widget, False)


class FocusVisibleFilter(QObject):
    """Sets ``focusVisible`` on a widget that got focus from the keyboard, so QSS draws the ring only then.

    QSS's ``:focus`` cannot tell a Tab from a click. Focus from Tab, Backtab or a shortcut sets the property; a
    mouse press, or focus from anywhere else, clears it; losing focus clears it."""

    def eventFilter(self, watched, event):  # noqa: N802 (Qt name)
        kind = event.type()
        if kind == QEvent.Type.FocusIn and isinstance(watched, QWidget):
            _set_focus_visible(watched, event.reason() in KEYBOARD_REASONS)
        elif kind == QEvent.Type.FocusOut and isinstance(watched, QWidget) and watched.property("focusVisible"):
            # A widget being destroyed gets FocusOut from its destructor; repolishing it there is unsafe, so the
            # ring is cleared on the next turn of the event loop, and only if the widget still exists.
            QTimer.singleShot(0, lambda widget=watched: _clear_if_alive(widget))
        elif kind == QEvent.Type.MouseButtonPress and isinstance(watched, QWidget):
            focused = QApplication.focusWidget()
            if focused is not None:
                _set_focus_visible(focused, False)
        return False


_focus_filter: FocusVisibleFilter | None = None


def install_focus_filter(app: QApplication) -> FocusVisibleFilter:
    """Install the keyboard-only focus filter on ``app`` once."""
    global _focus_filter
    if _focus_filter is None:
        _focus_filter = FocusVisibleFilter(app)
        app.installEventFilter(_focus_filter)
    return _focus_filter


# ---- Fluent ------------------------------------------------------------------------------------------------------
def ensure_style(app: QApplication | None = None) -> None:
    """Make Fusion the application style once, before the first Fluent button exists.

    A Fluent button calls ``setStyle(QApplication.style())`` when it is built, and Qt's style-sheet style keeps a
    plain pointer to that style; replacing the application style afterwards would leave every such button
    pointing at a deleted style. So the style is set once, by whichever comes first: ``apply_theme`` or the first
    component, and never replaced."""
    app = app or QApplication.instance()
    if app is not None and app.property("control_vision_style") != "Fusion":
        app.setStyle("Fusion")
        app.setProperty("control_vision_style", "Fusion")


_dark = tokens.DARK
_restyle_listeners: list = []
_restyle_key: tuple | None = None


def dark_palette() -> tokens.Palette:
    """The dark palette Fluent's dark theme stands for: the active one on Dark or Dim, the last one used on Light.

    A component's custom style sheet has a light and a dark half (``setCustomStyleSheet``); the light half is built
    from ``tokens.LIGHT`` and the dark half from this palette, so switching Light and Dark is Fluent's own swap."""
    return _dark


def on_restyle(callback) -> None:
    """Call ``callback()`` when component style sheets must be rebuilt: the palette, the text size or the UI family
    changed.

    Applying the same theme at the same size again calls nothing, so a theme apply never re-polishes widgets for
    no change; and the callback restyles only the Vision components (``components.refresh_styles``), not every
    Fluent widget alive."""
    if callback not in _restyle_listeners:
        _restyle_listeners.append(callback)


def apply(palette: tokens.Palette | None = None) -> None:
    """Fluent theme and accent for ``palette`` (default Dark). Call after QApplication exists.

    Dark and Dim use Fluent's dark theme, Light its light theme; the accent is the palette's slate. Nothing is
    written to disk: qfluentwidgets would otherwise save config/config.json in the working directory."""
    global _dark, _restyle_key
    palette = palette or tokens.DARK
    _set_aliases(palette)
    if palette.name != "light":
        _dark = palette
    apply_font_families()
    key = (palette.name, _dark.name, _text_scale, _ui_family)
    if key != _restyle_key:
        _restyle_key = key
        for callback in list(_restyle_listeners):
            callback()
    # Both setters restyle every Fluent widget alive, so only call them when the value changes.
    fluent_theme = Theme.LIGHT if palette.name == "light" else Theme.DARK
    if qconfig.get(qconfig.themeMode) != fluent_theme:
        setTheme(fluent_theme, save=False)
    if qconfig.get(qconfig.themeColor).name().lower() != QColor(palette.accent).name().lower():
        setThemeColor(QColor(palette.accent), save=False)
