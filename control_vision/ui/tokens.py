"""Control Vision design tokens: the Control Scout v8 family, sized for a dense desktop tool.

This module is the single source of truth described in docs/DESIGN.md. It is pure data (no Qt import), so it can
be read by the Qt theme, by QPainter-drawn widgets (video, field map, timeline), by tests and by tooling.

``control_vision.app.theme`` (the generated Qt palette and stylesheet) and ``control_vision.ui.theme`` (the Fluent
theme, the type-role fonts and the keyboard focus filter) read these values; neither holds a colour of its own.

Values come from Control Scout's ``html[data-v8]`` / ``.dim`` / ``.light`` blocks (src/index.css) with a few
deliberate changes for the desktop, each noted where it happens:

- hairlines are one step stronger (8% instead of 6% on Dark), because a desktop tool stacks panels on a flat page
  with no wash behind most of them;
- Dim's faint text is lifted to #8b8b94 and its live red to #f76369, so both still read on Dim's cards and menus;
- the type scale is in px at a 13px body, because Qt has no rem and the app is denser than a web page.
"""
from __future__ import annotations

from dataclasses import dataclass, field

THEMES = ("dark", "dim", "light")
DEFAULT_THEME = "dark"


@dataclass(frozen=True)
class Palette:
    name: str
    # Surfaces, darkest to lightest on the dark themes. Separation comes from these steps plus hairlines.
    bg: str              # window / page
    surface_1: str       # sidebar, cards, tables
    surface_2: str       # menus, popovers, dialogs, the table header, raised rows
    surface_3: str       # inputs, hover fill on solid surfaces
    canvas: str          # video and frame canvases: always pure black, never tinted, never under the wash
    line: str            # hairline between things (rgba for QSS)
    line_strong: str     # inputs, outlined buttons, focusable edges (rgba for QSS)
    ink: str             # the colour hover/selected fills are mixed from: white on dark, near-black on light
    # Text ladder: three steps, never more.
    text: str            # names, numbers, headings
    text_muted: str      # labels, secondary lines
    text_faint: str      # captions, units, table headers
    # The one accent (slate blue). Progress, the selected nav item's marker, focus, the one number you came for.
    # Never a button fill, never a chip fill, never a status.
    accent: str
    accent_hover: str
    accent_ink: str      # text on an accent fill (only the progress label inside a wide bar uses this)
    accent_soft: str     # selected row tint (rgba)
    # Live: recording / live stream only (Livestream splitter, a live processing run). Nothing else is this red.
    live: str
    # Alliances: never faded, never reused for anything else.
    red: str             # fills, bars, boxes on video
    red_text: str        # red as small text
    blue: str
    blue_text: str
    # Status: text, icons, dots and 12-14% tints. Never a filled button. Always with an icon and a word.
    success: str         # confirmed, done, passed
    success_text: str
    review: str          # needs review, low confidence (amber)
    review_text: str
    danger: str          # failed, error, destructive text
    danger_text: str
    scrollbar: str
    scrollbar_hover: str


DARK = Palette(
    name="dark",
    bg="#0a0a0b", surface_1="#0e0e10", surface_2="#141416", surface_3="#1b1b1e", canvas="#000000",
    line="rgba(255, 255, 255, 0.08)",          # Scout: 6%. Desktop: 8%.
    line_strong="rgba(255, 255, 255, 0.14)",   # Scout inputs: 12%. Desktop: 14%.
    ink="#ffffff",
    text="#f4f4f5", text_muted="#a1a1aa", text_faint="#71717a",
    accent="#a3b6e0", accent_hover="#b8c8ea", accent_ink="#141a2b", accent_soft="rgba(163, 182, 224, 0.10)",
    live="#f2555a",
    red="#f43f5e", red_text="#f43f5e", blue="#38bdf8", blue_text="#38bdf8",
    success="#34d399", success_text="#34d399",
    review="#fbbf24", review_text="#fbbf24",
    danger="#fb7185", danger_text="#fb7185",
    scrollbar="#2e2e35", scrollbar_hover="#3f3f47",
)

DIM = Palette(
    name="dim",
    bg="#1e1f23", surface_1="#232428", surface_2="#2a2b30", surface_3="#2d2e33", canvas="#000000",
    line="rgba(255, 255, 255, 0.10)",          # Scout Dim: 8%. Desktop: 10%.
    line_strong="rgba(255, 255, 255, 0.16)",
    ink="#ffffff",
    text="#e4e4e7", text_muted="#b4b4bd", text_faint="#8b8b94",  # Scout keeps #71717a: 2.8:1 on Dim's inputs.
    accent="#a3b6e0", accent_hover="#b8c8ea", accent_ink="#141a2b", accent_soft="rgba(163, 182, 224, 0.12)",
    live="#f76369",                            # Scout's #f2555a is 4.2:1 on Dim's menus; one step lighter.
    red="#f43f5e", red_text="#fb7185", blue="#38bdf8", blue_text="#38bdf8",
    success="#34d399", success_text="#34d399",
    review="#fbbf24", review_text="#fbbf24",
    danger="#fb7185", danger_text="#fb7185",
    scrollbar="#3a3b41", scrollbar_hover="#4a4b52",
)

LIGHT = Palette(
    name="light",
    bg="#fafafa", surface_1="#ffffff", surface_2="#ffffff", surface_3="#f4f4f5", canvas="#000000",
    line="rgba(0, 0, 0, 0.10)",                # Scout Light: 9%. Desktop: 10%.
    line_strong="rgba(0, 0, 0, 0.16)",
    ink="#18181b",
    text="#18181b", text_muted="#52525b", text_faint="#71717a",
    accent="#3f5a96", accent_hover="#344b7f", accent_ink="#ffffff", accent_soft="rgba(63, 90, 150, 0.10)",
    live="#c81e1e",
    red="#e11d48", red_text="#be123c", blue="#0284c7", blue_text="#0369a1",
    success="#059669", success_text="#047857",
    review="#d97706", review_text="#b45309",
    danger="#e11d48", danger_text="#be123c",
    scrollbar="#d4d4d8", scrollbar_hover="#a1a1aa",
)

PALETTES = {"dark": DARK, "dim": DIM, "light": LIGHT}


# ---- Meaning colours -----------------------------------------------------------------------------------------
# Phases (Scout's V8_PHASE). Two jobs, two sets:
# - PHASE_TEXT: a label, a dot, a KPI value. Scout's 300 steps on the dark themes, the deeper step on Light.
# - PHASE_FILL: a chart mark (stacked points by phase). Validated with the dataviz palette checker:
#   lightness band, chroma floor, CVD separation >= 8, normal-vision floor >= 15, 3:1 on the surface.
# Penalty is never a series in a stack; it is a red-text figure with a minus sign (and hatched if ever drawn).
PHASES = ("auto", "teleop", "endgame", "total")
PHASE_LABELS = {"auto": "Auto", "teleop": "TeleOp", "endgame": "Endgame", "total": "Total", "penalty": "Penalty"}
PHASE_TEXT = {
    "dark": {"auto": "#93c5fd", "teleop": "#fdba74", "endgame": "#6ee7b7", "total": "#c4b5fd", "penalty": "#fca5a5"},
    "dim": {"auto": "#93c5fd", "teleop": "#fdba74", "endgame": "#6ee7b7", "total": "#c4b5fd", "penalty": "#fca5a5"},
    "light": {"auto": "#2563eb", "teleop": "#c2410c", "endgame": "#047857", "total": "#7c3aed", "penalty": "#dc2626"},
}
PHASE_FILL = {
    "dark": {"auto": "#3b82f6", "teleop": "#ea580c", "endgame": "#059669", "total": "#8b5cf6"},
    "dim": {"auto": "#3b82f6", "teleop": "#ea580c", "endgame": "#059669", "total": "#8b5cf6"},
    "light": {"auto": "#2563eb", "teleop": "#c2410c", "endgame": "#047857", "total": "#7c3aed"},
}

# Status vocabulary. One table for the processing queue, review events and training runs, so the same word always
# has the same colour and icon. Icons are Lucide names (docs/DESIGN.md, Icons).
@dataclass(frozen=True)
class Status:
    label: str
    tone: str            # "neutral" | "accent" | "success" | "review" | "danger" | "live" | "faint"
    icon: str


STATUS = {
    "queued": Status("Queued", "faint", "clock"),
    "running": Status("Processing", "accent", "loader"),
    "paused": Status("Paused", "neutral", "pause"),
    "needs_review": Status("Needs review", "review", "flag"),
    "flagged": Status("Needs review", "review", "flag"),
    "done": Status("Done", "success", "check"),
    "confirmed": Status("Confirmed", "success", "check"),
    "rejected": Status("Rejected", "faint", "x"),
    "failed": Status("Failed", "danger", "circle-alert"),
    "cancelled": Status("Cancelled", "faint", "ban"),
    "live": Status("Live", "live", "radio"),
    "made": Status("Made", "success", "check"),
    "missed": Status("Missed", "neutral", "x"),
}


# ---- Type -------------------------------------------------------------------------------------------------------
# Families are bundled (SIL OFL 1.1) and registered with QFontDatabase at start-up; static instances, not the
# variable files, because Qt's variable-font weight handling differs between Windows and macOS.
FONT_UI = "Inter"                 # everything
FONT_DISPLAY = "Space Grotesk"    # wordmark, scores, team numbers in headers, KPI values. Never body text.
FONT_MONO = "JetBrains Mono"      # match codes (Q-12), keyboard hints, file hashes, log lines. Never decoration.
FONT_FALLBACK = ("Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "system-ui")


@dataclass(frozen=True)
class TypeRole:
    family: str
    size: int            # px (QFont.setPixelSize), before the user's text-size scale
    line: int            # px line height (used for row and label heights)
    weight: int          # 400 / 500 / 600 only (the wordmark alone is 700)
    tracking: float = 0.0  # px letter spacing (QFont.setLetterSpacing(AbsoluteSpacing, ...))
    tabular: bool = False  # QFont.setFeature("tnum", 1) — Qt 6.7+


TYPE = {
    "caption": TypeRole(FONT_UI, 11, 14, 500),
    "small": TypeRole(FONT_UI, 12, 16, 400),
    "label": TypeRole(FONT_UI, 12, 16, 500),          # form labels, table headers, sidebar group headers
    "body": TypeRole(FONT_UI, 13, 18, 400),
    "body_strong": TypeRole(FONT_UI, 13, 18, 500),
    "title": TypeRole(FONT_UI, 15, 20, 600),          # card titles, dialog titles
    "page_title": TypeRole(FONT_UI, 20, 26, 600, tracking=-0.2),
    "number": TypeRole(FONT_UI, 13, 18, 400, tabular=True),   # every number in a table or a status line
    "kpi": TypeRole(FONT_DISPLAY, 24, 28, 600, tabular=True),
    "score": TypeRole(FONT_DISPLAY, 32, 36, 600, tabular=True),
    "wordmark": TypeRole(FONT_DISPLAY, 15, 20, 700, tracking=-0.1),
    "code": TypeRole(FONT_MONO, 12, 16, 400),
}
TEXT_SIZES = {"s": 0.9, "m": 1.0, "l": 1.1, "xl": 1.2}   # the old Small / Medium / Large / XL presets
DEFAULT_TEXT_SIZE = "m"
# Settings > Appearance (brand pass): the user picks the UI/body family and the body size in px; every other role
# scales from the body (a role's size x body_px / 13). The default is Control Scout's: Inter at 13px.
BODY_PX = TYPE["body"].size
BODY_PX_RANGE = (11, 18)
TEXT_SIZE_PX = {"s": 12, "m": 13, "l": 14, "xl": 16}     # an old preset saved before the picker, as a body size
SCOUT_FONT_LABEL = "Inter (Control Scout)"               # the font picker's first, default item


# ---- Space, shape, sizes ----------------------------------------------------------------------------------------
SPACE = {"0": 0, "1": 4, "2": 8, "3": 12, "4": 16, "5": 20, "6": 24, "8": 32, "10": 40}
RADIUS = {"control": 6, "card": 12, "pill": 999}         # three radii, no others
SIZE = {
    "title_bar": 48,          # FluentWindow title bar, holds the breadcrumb and the badges
    "sidebar": 232,           # expanded
    "sidebar_compact": 48,
    "nav_item": 32,
    "control": 32, "control_sm": 28, "control_lg": 36,
    "icon_button": 32,
    "row": 32, "row_compact": 28, "row_header": 30,
    "pill": 20, "count_pill": 18, "chip": 28,
    "progress_inline": 4,     # the bar inside a queue row
    "progress_block": 6,      # a standalone progress bar
    "icon": 16, "icon_nav": 18,
    "focus_ring": 2, "focus_offset": 2,
    "page_pad_x": 24, "page_pad_top": 20, "page_pad_bottom": 32, "card_pad": 16,
    "readable": 1280,         # an overview or form page's content stops growing here on a wide window
    "form_field": 560,        # a form field's widest
    "form": 760,              # a form card's widest (label column + field + padding)
}


# ---- Motion -----------------------------------------------------------------------------------------------------
# Cubic-bezier control points for QEasingCurve(BezierSpline). No ease-in anywhere.
EASE = {
    "out": (0.23, 1.0, 0.32, 1.0),        # presses, menus, things entering
    "in_out": (0.77, 0.0, 0.175, 1.0),    # things moving on screen (tab marker, nav marker)
    "drawer": (0.32, 0.72, 0.0, 1.0),     # side sheets
    "rise": (0.22, 1.0, 0.36, 1.0),       # the wash's rise
}
DURATION_MS = {
    "hover": 150, "press": 150, "tooltip": 150, "menu_open": 180, "menu_close": 120,
    "marker": 200, "number": 200, "dialog": 220, "panel": 240, "progress": 240, "sheet": 380,
    "wash_rise": 1400, "spinner_turn": 600,
}
# The wash's drift: three glows, three lengths that never line up (Scout index.css wash-drift-a/b/c).
WASH_DRIFT = (
    {"seconds": 13, "delay": 0, "keys": ((0, 0, 1.00, 1.00), (7, 5, 1.10, 0.70), (-3, 3, 1.04, 0.92))},
    {"seconds": 16, "delay": -6, "keys": ((0, 0, 1.00, 0.92), (-6, 5, 1.12, 0.68), (4, 2, 1.03, 1.00))},
    {"seconds": 19, "delay": -11, "keys": ((0, 0, 1.03, 1.00), (-7, 4, 1.10, 0.72), (3, 5, 1.00, 0.90))},
)  # each key: (dx %, dy %, scale, opacity) at 0%, 50%, 100%, played alternate


# ---- The wash ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Wash:
    a: str = "#5a76ad"    # left  (slate)
    b: str = "#5f5785"    # middle (dusk violet)
    c: str = "#91689c"    # right (mauve)
    strength: float = 1.0
    # Three radial glows: (rx, ry, cx, cy) as fractions of the band's width and height, anchored to its top edge.
    glows: tuple = field(default=((0.48, 0.84, 0.12, 0.0), (0.44, 0.80, 0.52, 0.0), (0.48, 0.84, 0.90, 0.0)))


WASH = Wash()
WASH_MIX = {"dark": 1.0, "dim": 0.82, "light": 1.0}    # how much of each colour is laid over the page
WASH_GRAIN = {"dark": 0.12, "dim": 0.10, "light": 0.05}
WASH_HEIGHT = {"overview": (180, 0.28, 300), "inner": (0, 0, 0)}   # (min px, fraction of page height, max px)
# The glows are drawn on a layer 10% wider than the band on each side (Scout's Wash.tsx: -inset-x-[10%]), so the
# drift never shows a glow's edge, and as tall as the band with their centres on its top edge, as the table above
# says. (Scout's layer also starts half a band higher, which suits its 290-540 px band; on this 180-300 px band it
# left too little colour.) (left, top, width, height) as fractions of the band; the drift's translate is a fraction
# of this layer, as CSS's % is.
WASH_LAYER = (-0.10, 0.0, 1.20, 1.0)
# The band's fade to the page (Scout's WASH_FADE): (position, alpha) down the band.
WASH_FADE = ((0.0, 1.0), (0.20, 0.97), (0.40, 0.88), (0.55, 0.70), (0.70, 0.46), (0.84, 0.22), (0.94, 0.06), (1.0, 0.0))
WASH_FPS = 15            # drift frame rate (spec: at most 30). The glows move about a pixel a frame at 15, and they
                         # are soft, so it looks the same as 30 at half the cost (measured: docs/DESIGN.md as built)
WASH_RENDER_SCALE = 0.33  # the glows are drawn at a third of the size and scaled up: they are soft, so it cannot be seen
# The mark (ui/brand.py): solid white on Dark and Dim, Light's near-black text on Light; no coloured tile in the app.
MARK_INK = {"dark": "#ffffff", "dim": "#ffffff", "light": LIGHT.text}
# The app icon (taskbar, window, .exe, installer) is the Control family's app tile, the one Control Scout's v8 icon,
# Control Point and Control Scope share: Dark's page colour, the wash's three glows along the top edge in the icon's
# deeper shades, and the mark in soft white (white at the top to a cool grey-lilac at the bottom).
APP_ICON_TILE = DARK.bg
APP_ICON_WASH = ((0.12, "#44587f", 0.93), (0.52, "#4a4462", 0.87), (0.90, "#6e5076", 0.93))  # (centre x, colour, radius)
APP_ICON_WASH_DEPTH = 0.92   # the wash has faded out by this fraction of the tile's height
APP_ICON_MARK = "#ffffff"
APP_ICON_MARK_BOTTOM = "#dcd9e8"


def wash_falloff(steps: int = 11) -> list[tuple[float, float]]:
    """A glow's (position, alpha) stops: 1 - smoothstep, raised to 1.4, so neither centre nor rim reads as a ring.

    Scout's ``softStops`` (src/shared/wash.ts). Feed straight into QRadialGradient.setColorAt(position, colour with
    alpha). A two-stop gradient falls off linearly and the eye picks out its end as a circle (Mach bands)."""
    out = []
    for i in range(steps):
        t = i / (steps - 1)
        alpha = (1 - t * t * (3 - 2 * t)) ** 1.4
        out.append((round(t, 3), round(alpha, 3)))
    return out


# ---- Helpers ----------------------------------------------------------------------------------------------------
def palette(name: str) -> Palette:
    """The palette for ``name``; unknown names are Dark."""
    return PALETTES.get(name, DARK)


def hex_to_rgb(colour: str) -> tuple[int, int, int]:
    h = colour.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(colour: str, alpha: float) -> str:
    """``#rrggbb`` at ``alpha`` as a QSS rgba() string."""
    r, g, b = hex_to_rgb(colour)
    return f"rgba({r}, {g}, {b}, {alpha:g})"


def mix(fg: str, bg: str, alpha: float) -> str:
    """``fg`` at ``alpha`` over ``bg``, as a solid ``#rrggbb`` (for QPainter code that wants opaque colours)."""
    f, b = hex_to_rgb(fg), hex_to_rgb(bg)
    return "#" + "".join(f"{round(fc * alpha + bc * (1 - alpha)):02x}" for fc, bc in zip(f, b))


def _channel(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(colour: str) -> float:
    r, g, b = (_channel(v) for v in hex_to_rgb(colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio between two ``#rrggbb`` colours."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)
