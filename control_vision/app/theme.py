"""The desktop app's theme: the Control Scout v8 palette from ``control_vision.ui.tokens`` (docs/DESIGN.md).

Near-black graphite in four surface steps, three text steps, one slate-blue accent that marks progress, the
current page and keyboard focus and is never a fill. Amber marks anything that needs review, green is confirmed
or done, red and blue are the alliances and nothing else. Colour is never the only signal, so status helpers also
return text.

``DARK``, ``DIM`` and ``LIGHT`` are the token palettes themselves; this module holds no colour of its own. One
palette drives both the Qt palette (so native controls such as check boxes follow the theme) and a generated
stylesheet, and the same palette is handed to qfluentwidgets (``control_vision.ui.theme.apply``). The theme, the
text size and the motion preference are saved per computer. Nothing here touches analysis or scoring; it only
decides how things look.
"""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from control_vision.ui import theme as ui_theme
from control_vision.ui import tokens
from control_vision.ui.theme import ink, selection, solid, tint
from control_vision.ui.tokens import Palette as Tokens

THEME_MODES = ("system", "light", "dim", "dark")
DEFAULT_MODE = tokens.DEFAULT_THEME
TEXT_SIZES = tuple(tokens.TEXT_SIZES)            # "s", "m", "l", "xl"
DEFAULT_TEXT_SIZE = tokens.DEFAULT_TEXT_SIZE
MOTION_MODES = ("system", "reduce", "full")
DEFAULT_MOTION = "system"
SETTINGS_ORG = "ZOGWORK"
SETTINGS_APP = "Control Vision"
SETTINGS_KEY = "appearance/theme"
TEXT_SIZE_KEY = "appearance/text_size"        # the old S / M / L / XL preset, read once to seed BODY_PX_KEY
BODY_PX_KEY = "appearance/body_px"
FONT_FAMILY_KEY = "appearance/font_family"
MOTION_KEY = "appearance/motion"
DEFAULT_FONT_FAMILY = tokens.FONT_UI
DEFAULT_BODY_PX = tokens.BODY_PX
BODY_PX_RANGE = tokens.BODY_PX_RANGE

DARK = tokens.DARK
DIM = tokens.DIM
LIGHT = tokens.LIGHT


def system_prefers_dark(app: QApplication | None = None) -> bool:
    app = app or QApplication.instance()
    if app is None:
        return False
    try:
        return app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    except AttributeError:  # Qt older than 6.5 has no colour-scheme hint.
        return False


def resolve_tokens(mode: str, app: QApplication | None = None) -> Tokens:
    """The palette for "light", "dim", "dark" or "system" (unknown modes follow the system: Dark or Light)."""
    if mode in tokens.PALETTES:
        return tokens.PALETTES[mode]
    return DARK if system_prefers_dark(app) else LIGHT


SETTINGS_FILE_ENV = "CONTROL_VISION_SETTINGS"


def settings() -> QSettings:
    """This computer's app settings (the registry on Windows). ``CONTROL_VISION_SETTINGS`` points them at an INI
    file instead, so tests and screenshots never touch the real ones."""
    path = os.environ.get(SETTINGS_FILE_ENV)
    if path:
        return QSettings(path, QSettings.Format.IniFormat)
    return QSettings(SETTINGS_ORG, SETTINGS_APP)


def _saved(key: str, default: str, allowed: tuple[str, ...]) -> str:
    value = settings().value(key, default)
    return value if value in allowed else default


def _save(key: str, value: str, allowed: tuple[str, ...], what: str) -> None:
    if value not in allowed:
        raise ValueError(f"Unknown {what}: {value}")
    settings().setValue(key, value)


def saved_mode() -> str:
    return _saved(SETTINGS_KEY, DEFAULT_MODE, THEME_MODES)


def save_mode(mode: str) -> None:
    _save(SETTINGS_KEY, mode, THEME_MODES, "theme mode")


def saved_text_size() -> str:
    return _saved(TEXT_SIZE_KEY, DEFAULT_TEXT_SIZE, TEXT_SIZES)


def save_text_size(size: str) -> None:
    _save(TEXT_SIZE_KEY, size, TEXT_SIZES, "text size")


def saved_body_px() -> int:
    """The body size in px saved for this computer; before the picker existed, the old preset's size."""
    store = settings()
    value = store.value(BODY_PX_KEY, None)
    if value is None:
        return tokens.TEXT_SIZE_PX.get(store.value(TEXT_SIZE_KEY, DEFAULT_TEXT_SIZE), DEFAULT_BODY_PX)
    try:
        px = int(value)
    except (TypeError, ValueError):
        return DEFAULT_BODY_PX
    return px if BODY_PX_RANGE[0] <= px <= BODY_PX_RANGE[1] else DEFAULT_BODY_PX


def save_body_px(px: int) -> None:
    if not (isinstance(px, int) and BODY_PX_RANGE[0] <= px <= BODY_PX_RANGE[1]):
        raise ValueError(f"Unknown text size: {px}")
    settings().setValue(BODY_PX_KEY, px)


def saved_font_family() -> str:
    """The UI font saved for this computer (default Inter, Control Scout's). A family no longer installed falls back
    to Inter when it is applied (Qt substitutes, and the picker shows Inter)."""
    value = settings().value(FONT_FAMILY_KEY, DEFAULT_FONT_FAMILY)
    return value if isinstance(value, str) and value.strip() else DEFAULT_FONT_FAMILY


def save_font_family(family: str) -> None:
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"Unknown font: {family!r}")
    settings().setValue(FONT_FAMILY_KEY, family)


def saved_motion() -> str:
    return _saved(MOTION_KEY, DEFAULT_MOTION, MOTION_MODES)


def save_motion(mode: str) -> None:
    _save(MOTION_KEY, mode, MOTION_MODES, "motion setting")


def system_reduces_motion() -> bool:
    """True when the OS asks for less motion: Windows' "Show animations" off, or macOS "Reduce motion" on."""
    if sys.platform == "win32":
        try:
            import ctypes
            enabled = ctypes.c_int(1)
            spi_getclientareaanimation = 0x1042
            if ctypes.windll.user32.SystemParametersInfoW(spi_getclientareaanimation, 0, ctypes.byref(enabled), 0):
                return not enabled.value
        except (AttributeError, OSError):
            return False
        return False
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace  # pyobjc, optional
            return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
        except Exception:  # noqa: BLE001 - no pyobjc, or an old macOS: assume full motion
            return False
    return False


def reduces_motion(mode: str) -> bool:
    """Whether ambient and decorative motion is off for a motion setting ("system", "reduce", "full")."""
    if mode == "reduce":
        return True
    if mode == "full":
        return False
    return system_reduces_motion()


def build_palette(t: Tokens) -> QPalette:
    """The Qt palette for ``t``. rgba tokens become solid ink mixes, because QColor does not parse rgba()."""
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: t.bg, QPalette.ColorRole.WindowText: t.text,
        QPalette.ColorRole.Base: t.surface_3, QPalette.ColorRole.AlternateBase: t.surface_1,
        QPalette.ColorRole.Text: t.text, QPalette.ColorRole.Button: t.surface_3,
        QPalette.ColorRole.ButtonText: t.text, QPalette.ColorRole.Highlight: selection(t),
        QPalette.ColorRole.HighlightedText: t.text, QPalette.ColorRole.ToolTipBase: t.surface_2,
        QPalette.ColorRole.ToolTipText: t.text, QPalette.ColorRole.PlaceholderText: t.text_faint,
        QPalette.ColorRole.Link: t.accent, QPalette.ColorRole.LinkVisited: t.accent,
        QPalette.ColorRole.Mid: solid(t, t.line), QPalette.ColorRole.BrightText: t.text,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.text_faint))
    return palette


def build_stylesheet(t: Tokens, scale: float = 1.0) -> str:
    """The app stylesheet for palette ``t`` at text size ``scale``. Every colour is a token or a mix of one."""
    def px(size: float) -> str:
        return f"{max(1, round(size * scale))}px"

    T = tokens.TYPE
    ui, display, mono = tokens.FONT_UI, tokens.FONT_DISPLAY, tokens.FONT_MONO
    hover, press, selected = ink(t, 0.06), ink(t, 0.10), ink(t, 0.08)
    focus = tokens.rgba(t.accent, 0.6)
    line, line_strong = t.line, t.line_strong
    success_tint, danger_tint = tint(t, t.success), tint(t, t.danger)
    return f"""
QDialog {{ background: {t.bg}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {t.scrollbar}; border-radius: 4px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.scrollbar_hover}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QWidget {{ color: {t.text}; }}
QWidget#Page, QScrollArea#PageScroll, QScrollArea#PageScroll > QWidget > QWidget {{ background: {t.bg}; }}
/* A page showing the wash (ui/wash.py, ui/page.py) paints no background of its own over it. */
QWidget#Page[washed="true"] {{ background: transparent; }}
QToolTip {{ background: {t.surface_2}; color: {t.text}; border: 1px solid {line_strong}; border-radius: 6px;
    padding: 4px 8px; font-size: {px(T['small'].size)}; }}

/* Section tabs inside a page. The window shell (title bar, sidebar) is the FluentWindow's own, styled in
   control_vision/ui/shell.py and MainWindow._style_shell. */
QFrame#SubNav {{ background: transparent; border: none; border-bottom: 1px solid {line}; }}
QPushButton[subnav="true"] {{ background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0;
    padding: 8px 12px; color: {t.text_muted}; font-weight: 500; }}
QPushButton[subnav="true"]:hover {{ color: {t.text}; background: transparent; }}
QPushButton[subnav="true"]:checked {{ color: {t.text}; border-bottom: 2px solid {t.accent}; }}
QPushButton[subnav="true"][focusVisible="true"] {{ border: none; border-bottom: 2px solid {focus}; padding: 8px 12px; }}

/* Page header */
QLabel#PageTitle {{ font-size: {px(T['page_title'].size)}; font-weight: 600; letter-spacing: {T['page_title'].tracking}px; }}
QLabel#PageContext {{ color: {t.text_muted}; }}

/* Text roles. Sentence case, weights 400/500/600 only; numbers use Space Grotesk with tabular figures. */
QLabel[role="headline"] {{ font-size: {px(T['page_title'].size)}; font-weight: 600; letter-spacing: {T['page_title'].tracking}px; }}
QLabel[role="title"] {{ font-size: {px(T['title'].size)}; font-weight: 600; }}
QLabel[role="section"] {{ font-size: {px(T['body'].size)}; font-weight: 600; }}
QLabel[role="label"] {{ font-size: {px(T['label'].size)}; font-weight: 500; color: {t.text_faint}; }}
QLabel[role="muted"] {{ color: {t.text_muted}; }}
QLabel[role="stat"] {{ font-family: "{display}"; font-size: {px(T['kpi'].size)}; font-weight: 600; }}
QLabel[role="code"] {{ font-family: "{mono}"; font-size: {px(T['code'].size)}; }}
QLabel[role="step-number"] {{ background: {selected}; color: {t.text_muted}; border-radius: 11px;
    min-width: 22px; max-width: 22px; min-height: 22px; max-height: 22px; font-weight: 600; qproperty-alignment: AlignCenter; }}
QLabel[role="step-number"][state="done"] {{ background: {success_tint}; color: {t.success_text}; }}
QLabel[role="step-number"][state="current"] {{ background: {t.accent}; color: {t.accent_ink}; }}
QLabel[role="step-number"][state="running"] {{ background: {t.accent}; color: {t.accent_ink}; }}
QLabel[role="step-number"][state="failed"] {{ background: {danger_tint}; color: {t.danger_text}; }}
QLabel[role="step-state"] {{ color: {t.text_muted}; }}
QLabel[role="step-state"][state="done"] {{ color: {t.success_text}; }}
QLabel[role="step-state"][state="failed"] {{ color: {t.danger_text}; }}

/* Status callouts, status pills and badges are components (control_vision/ui/components.py: Callout,
   StatusPill), which paint from the palette themselves. */

/* Cards, panels and group boxes: surface_1, a hairline, 12px radius, no shadow, no lift. */
QFrame[card="true"] {{ background: {t.surface_1}; border: 1px solid {line}; border-radius: 12px; }}
QFrame[card="true"] QLabel {{ background: transparent; }}
QFrame[card="true"][interactive="true"]:hover {{ border: 1px solid {line_strong}; background: {ink(t, 0.03)}; }}
QFrame[card="true"][selected="true"] {{ border: 1px solid {t.accent}; }}
QFrame[card="true"][alliance="red"] {{ border: 2px solid {t.red}; }}
QFrame[card="true"][alliance="blue"] {{ border: 2px solid {t.blue}; }}
QFrame[card="true"][state="absent"] {{ border: 1px dashed {line_strong}; background: {t.bg}; }}
/* Repeated after the alliance borders so a selected card always shows the accent outline. */
QFrame[card="true"][selected="true"] {{ border: 1px solid {t.accent}; }}
QLabel#Thumbnail {{ background: {t.canvas}; color: {tokens.DARK.text}; border-radius: 6px; font-weight: 600; }}
QGroupBox {{ background: {t.surface_1}; border: 1px solid {line}; border-radius: 12px;
    margin-top: 22px; padding: 12px 12px 10px 12px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 2px; padding: 0 4px; }}
QGroupBox QLabel, QGroupBox QCheckBox {{ font-weight: normal; }}

/* Buttons. Outline by default; primary is an ink fill with an ink edge (never the accent); danger is
   transparent with danger text. Hover and press are a colour step only. The focus ring is keyboard-only. */
QPushButton, QToolButton {{ background: transparent; color: {t.text}; border: 1px solid {line_strong}; border-radius: 6px;
    padding: 6px 14px; min-height: 18px; font-weight: 500; }}
QPushButton:hover, QToolButton:hover {{ background: {hover}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {press}; }}
QPushButton[focusVisible="true"], QToolButton[focusVisible="true"] {{ border: 2px solid {focus}; padding: 5px 13px; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.text_faint}; background: transparent; border: 1px solid {line}; }}
QPushButton[variant="primary"] {{ background: {ink(t, 0.10)}; border: 1px solid {tokens.rgba(t.ink, 0.12)}; font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {ink(t, 0.14)}; }}
QPushButton[variant="primary"]:pressed {{ background: {ink(t, 0.18)}; }}
QPushButton[variant="primary"][focusVisible="true"] {{ border: 2px solid {focus}; padding: 5px 13px; }}
QPushButton[variant="primary"]:disabled {{ background: transparent; color: {t.text_faint}; border: 1px solid {line}; font-weight: 500; }}
QPushButton[variant="danger"] {{ background: transparent; color: {t.danger_text}; border: 1px solid transparent; }}
QPushButton[variant="danger"]:hover {{ background: {tint(t, t.danger, 0.10)}; }}
QPushButton[variant="danger"]:pressed {{ background: {danger_tint}; }}
QPushButton[variant="danger-outline"] {{ color: {t.danger_text}; border: 1px solid {line_strong}; background: transparent; }}
QPushButton[variant="danger-outline"]:hover {{ background: {tint(t, t.danger, 0.10)}; }}
QPushButton[variant="danger"][focusVisible="true"], QPushButton[variant="danger-outline"][focusVisible="true"] {{
    border: 2px solid {focus}; padding: 5px 13px; }}
QPushButton[variant="danger"]:disabled, QPushButton[variant="danger-outline"]:disabled {{ color: {t.text_faint}; background: transparent; }}
QPushButton[variant="success"] {{ background: {success_tint}; color: {t.success_text}; border: 1px solid {success_tint}; }}
QPushButton[variant="success"]:hover {{ background: {tint(t, t.success, 0.20)}; }}
QPushButton[variant="link"] {{ background: transparent; border: 1px solid transparent; color: {t.accent}; text-decoration: underline; padding: 2px 4px; }}
QPushButton[variant="link"]:hover {{ color: {t.accent_hover}; background: transparent; }}
QPushButton[alliance="red"]:checked {{ background: {tint(t, t.red)}; color: {t.red_text}; border-color: {t.red}; font-weight: 600; }}
QPushButton[alliance="blue"]:checked {{ background: {tint(t, t.blue)}; color: {t.blue_text}; border-color: {t.blue}; font-weight: 600; }}

/* Inputs: surface_3, a strong hairline, a 1px accent edge on focus. Combo and spin boxes keep the Fusion frame
   and arrows, drawn from the palette (Base and Button are surface_3). */
QLineEdit, QPlainTextEdit, QTextEdit, QDateEdit {{ background: {t.surface_3}; border: 1px solid {line_strong}; border-radius: 6px;
    padding: 5px 10px; min-height: 20px; selection-background-color: {t.accent}; selection-color: {t.accent_ink}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QDateEdit:focus {{ border: 1px solid {t.accent}; }}
QLineEdit[focusVisible="true"], QPlainTextEdit[focusVisible="true"], QTextEdit[focusVisible="true"],
QDateEdit[focusVisible="true"] {{ border: 2px solid {focus}; padding: 4px 9px; }}
QLineEdit:disabled, QPlainTextEdit:disabled {{ color: {t.text_faint}; background: {t.surface_1}; }}
QComboBox, QSpinBox, QDoubleSpinBox {{ min-height: 24px; }}
QDateEdit::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 22px; border: none;
    background: transparent; }}
QComboBox QAbstractItemView {{ background: {t.surface_2}; border: 1px solid {line_strong}; selection-background-color: {selected};
    selection-color: {t.text}; outline: none; }}

/* Tables and lists: surface_1, hairlines, no zebra stripes, the selected row in accent_soft. */
QTableWidget, QTableView, QListWidget, QTextBrowser {{ background: {t.surface_1}; alternate-background-color: {t.surface_1};
    border: 1px solid {line}; border-radius: 12px; gridline-color: {solid(t, line)};
    selection-background-color: {selection(t)}; selection-color: {t.text}; outline: none; }}
QTableWidget[focusVisible="true"], QTableView[focusVisible="true"], QListWidget[focusVisible="true"] {{ border: 1px solid {focus}; }}
QTableWidget::item, QTableView::item, QListWidget::item {{ padding: 4px 6px; }}
QListWidget::item:selected {{ background: {selection(t)}; color: {t.text}; }}
QHeaderView {{ background: transparent; }}
QHeaderView::section {{ background: {t.surface_1}; color: {t.text_faint}; border: none; border-bottom: 1px solid {line};
    padding: 7px 12px; font-size: {px(T['label'].size)}; font-weight: 500; }}
QTableCornerButton::section {{ background: {t.surface_1}; border: none; }}

/* Progress and seek bar: an ink track, the accent fill. The number is never drawn inside the bar. */
QProgressBar {{ background: {selected}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px;
    text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
QSlider::groove:horizontal {{ height: 4px; background: {selected}; border: none; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t.surface_1}; border: 2px solid {t.accent}; width: 12px; height: 12px; margin: -6px 0; border-radius: 8px; }}

QScrollArea {{ border: none; }}
QSplitter::handle {{ background: transparent; }}
"""


def body_px_for(text_size) -> int:
    """A body size in px for ``text_size``: a px value in range, an old preset key ("s"... "xl"), or the saved one."""
    if isinstance(text_size, int) and not isinstance(text_size, bool) and BODY_PX_RANGE[0] <= text_size <= BODY_PX_RANGE[1]:
        return text_size
    if text_size in TEXT_SIZES:
        return round(tokens.BODY_PX * tokens.TEXT_SIZES[text_size])
    return saved_body_px()


def apply_theme(app: QApplication, mode: str = "system", text_size: str | int | None = None,
                motion: str | None = None, font_family: str | None = None) -> Tokens:
    """Style the whole application for ``mode`` at ``text_size`` in ``font_family`` and return the palette used.

    Registers the bundled fonts, sets the body font, the Qt palette (``Window`` is ``bg``) and the generated
    stylesheet, points qfluentwidgets at the same palette and font family, and installs the keyboard-only focus
    filter. ``text_size`` is the body size in px (11-18) or an old preset key; it, ``motion`` and ``font_family``
    default to the saved settings."""
    palette = resolve_tokens(mode, app)
    px = body_px_for(text_size)
    text_size = text_size if text_size in TEXT_SIZES else px
    motion = motion if motion in MOTION_MODES else saved_motion()
    font_family = font_family or saved_font_family()
    # An old preset keeps its exact scale (XL is 1.2, not 16 / 13); a px size scales every role by px / 13.
    scale = tokens.TEXT_SIZES[text_size] if text_size in TEXT_SIZES else px / tokens.BODY_PX
    ui_theme.register_fonts()
    ui_theme.set_ui_family(font_family)
    ui_theme.set_text_scale(scale)
    # Each of these re-polishes every live widget, which is slow once a FluentWindow is open: skip the ones that
    # would change nothing (a second window, or a text-size change, keeps the style and often the sheet).
    ui_theme.ensure_style(app)
    app.setFont(ui_theme.body(scale))
    app.setPalette(build_palette(palette))
    sheet = build_stylesheet(palette, scale)
    if app.styleSheet() != sheet:
        app.setStyleSheet(sheet)
    ui_theme.apply(palette)
    ui_theme.install_focus_filter(app)
    app.setProperty("control_vision_theme", palette.name)
    app.setProperty("control_vision_text_size", text_size)
    app.setProperty("control_vision_body_px", px)
    app.setProperty("control_vision_font_family", font_family)
    app.setProperty("control_vision_motion", motion)
    app.setProperty("control_vision_reduce_motion", reduces_motion(motion))
    return palette


def set_flag(widget: QWidget, name: str, value: bool) -> None:
    """Set a boolean style property and re-polish only ``widget`` when it changes."""
    if bool(widget.property(name)) == bool(value):
        return
    widget.setProperty(name, bool(value))
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def set_state(widget: QWidget, state: str | None) -> None:
    if widget.property("state") == state:
        return
    widget.setProperty("state", state)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


# Words only: tables draw the status's Lucide icon beside them (ui.table STATUS_ROLE), never a unicode glyph.
STATUS_LABELS = {"flagged": "Needs review", "confirmed": "Confirmed", "rejected": "Rejected"}


def status_label(status: str) -> str:
    """Reviewer-facing text for an event status; unknown statuses are shown as stored."""
    return STATUS_LABELS.get(str(status), str(status))


def confidence_label(confidence: str) -> str:
    text = str(confidence)
    return "low, check it" if text == "low" else text


def review_tint(t: Tokens) -> str:
    """The needs-review row and callout background: ``review`` at 14% over ``surface_1``."""
    return tint(t, t.review)


def line_colour(t: Tokens, strong: bool = False) -> str:
    """``line`` (or ``line_strong``) as a solid colour, for QPainter pens."""
    return solid(t, t.line_strong if strong else t.line)


def row_colours(t: Tokens, status: str, confidence: str | None = None) -> tuple[str | None, str | None]:
    """(background, foreground) for a table row; (None, None) keeps the defaults.

    Flagged events and low-confidence rows use the review tone (an amber tint with amber text), which is
    distinct from the accent; rejected rows are muted.
    """
    if status == "rejected":
        return None, t.text_muted
    if status == "flagged" or confidence == "low":
        return review_tint(t), t.review_text
    return None, None


