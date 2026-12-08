---
name: Control Vision
description: Local-first FTC match video analyzer, in the Control Scout v8 family, sized for a dense desktop tool.
colors:
  bg: "#0a0a0b"
  surface-1: "#0e0e10"
  surface-2: "#141416"
  surface-3: "#1b1b1e"
  canvas: "#000000"
  line: "rgba(255, 255, 255, 0.08)"
  line-strong: "rgba(255, 255, 255, 0.14)"
  text: "#f4f4f5"
  text-muted: "#a1a1aa"
  text-faint: "#71717a"
  accent-slate: "#a3b6e0"
  accent-slate-hover: "#b8c8ea"
  accent-ink: "#141a2b"
  live: "#f2555a"
  red-alliance: "#f43f5e"
  blue-alliance: "#38bdf8"
  success: "#34d399"
  review-amber: "#fbbf24"
  danger: "#fb7185"
  phase-auto: "#93c5fd"
  phase-teleop: "#fdba74"
  phase-endgame: "#6ee7b7"
  phase-total: "#c4b5fd"
  phase-penalty: "#fca5a5"
  wash-slate: "#5a76ad"
  wash-dusk: "#5f5785"
  wash-mauve: "#91689c"
typography:
  caption: { fontFamily: "Inter", fontSize: "11px", fontWeight: 500, lineHeight: "14px" }
  small: { fontFamily: "Inter", fontSize: "12px", fontWeight: 400, lineHeight: "16px" }
  label: { fontFamily: "Inter", fontSize: "12px", fontWeight: 500, lineHeight: "16px" }
  body: { fontFamily: "Inter", fontSize: "13px", fontWeight: 400, lineHeight: "18px" }
  body-strong: { fontFamily: "Inter", fontSize: "13px", fontWeight: 500, lineHeight: "18px" }
  title: { fontFamily: "Inter", fontSize: "15px", fontWeight: 600, lineHeight: "20px" }
  page-title: { fontFamily: "Inter", fontSize: "20px", fontWeight: 600, lineHeight: "26px", letterSpacing: "-0.2px" }
  kpi: { fontFamily: "Space Grotesk", fontSize: "24px", fontWeight: 600, lineHeight: "28px", fontFeature: "tnum" }
  score: { fontFamily: "Space Grotesk", fontSize: "32px", fontWeight: 600, lineHeight: "36px", fontFeature: "tnum" }
  code: { fontFamily: "JetBrains Mono", fontSize: "12px", fontWeight: 400, lineHeight: "16px" }
rounded:
  control: "6px"
  card: "12px"
  pill: "999px"
spacing:
  "1": "4px"
  "2": "8px"
  "3": "12px"
  "4": "16px"
  "5": "20px"
  "6": "24px"
  "8": "32px"
components:
  button-primary: { backgroundColor: "rgba(255, 255, 255, 0.10)", textColor: "{colors.text}", rounded: "{rounded.control}", height: "32px", padding: "0 14px" }
  button-primary-hover: { backgroundColor: "rgba(255, 255, 255, 0.14)" }
  button-outline: { backgroundColor: "transparent", textColor: "{colors.text}", rounded: "{rounded.control}", height: "32px", padding: "0 14px" }
  button-plain: { backgroundColor: "transparent", textColor: "{colors.text-muted}", rounded: "{rounded.control}", height: "32px", padding: "0 14px" }
  button-danger: { backgroundColor: "transparent", textColor: "{colors.danger}", rounded: "{rounded.control}", height: "32px", padding: "0 14px" }
  nav-item: { backgroundColor: "transparent", textColor: "{colors.text-muted}", rounded: "{rounded.control}", height: "32px", padding: "0 8px 0 10px" }
  nav-item-selected: { backgroundColor: "rgba(255, 255, 255, 0.08)", textColor: "{colors.text}" }
  card: { backgroundColor: "{colors.surface-1}", rounded: "{rounded.card}", padding: "16px" }
  table-row: { height: "32px", padding: "0 12px" }
  table-header: { textColor: "{colors.text-faint}", typography: "{typography.label}", height: "30px" }
  pill-status: { backgroundColor: "transparent", rounded: "{rounded.pill}", height: "20px", padding: "0 8px" }
  count-pill: { backgroundColor: "rgba(255, 255, 255, 0.08)", textColor: "{colors.text-muted}", rounded: "{rounded.pill}", height: "18px", padding: "0 6px" }
  count-pill-review: { backgroundColor: "rgba(251, 191, 36, 0.14)", textColor: "{colors.review-amber}" }
  input: { backgroundColor: "{colors.surface-3}", textColor: "{colors.text}", rounded: "{rounded.control}", height: "32px", padding: "0 10px" }
  progress-inline: { backgroundColor: "rgba(255, 255, 255, 0.08)", rounded: "{rounded.pill}", height: "4px", width: "140px" }
---

# Control Vision design system

**Status:** spec, 2026-12-01. Phase 1 (foundations) is built: the palette, fonts, type roles, keyboard focus and
the appearance settings below drive the app through `control_vision/app/theme.py` and `control_vision/ui/theme.py`
(offscreen shots in [`docs/design/phase1/`](design/phase1/)). Phases 2 to 5 of the
[implementation plan](#implementation-plan) at the end are not built yet. The numbers in this file are the ones in [`control_vision/ui/tokens.py`](../control_vision/ui/tokens.py),
and `tests/test_design_tokens.py` keeps them honest (contrast in every theme, and parity with Control Scout).

**Read this with:** the mockups in [`docs/design/mockups/`](design/mockups/) (open any `.html` in a browser; the
pill in the corner switches Dark, Dim and Light), the rendered shots in [`docs/design/after/`](design/after/), and
today's app in [`docs/design/before/`](design/before/).

---

## Overview

### What Control Vision is, and what the UI is for

Control Vision is a desktop tool a scout runs at a laptop in a pit or at home: import match video, calibrate the
field, let it detect and track robots, then **review** what it proposes and export a score. Most of a session is
spent on three screens: the processing queue (waiting), the review queue (judging, at speed, with the keyboard)
and the match results (reading). It is an **Operate** surface: the visitor succeeds when they finish a task
quickly and trust the numbers. Brand lives in precise details, not in decoration.

### The family: Control Scout v8

Control Scout (controlscout.org) is the stats site from the same owner. Its v8 look took a lot of work and is
the reference. What makes it look the way it does, measured from its source (`src/index.css` `html[data-v8]`,
`src/shared/wash.ts`, `src/components/layout/Wash.tsx`, `src/lib/v8colour.ts`, `docs/design/v8-revamp-brief.md`):

1. **Near-black graphite, in four steps.** `#0a0a0b` page, `#0e0e10` cards and sidebar, `#141416` menus,
   `#1b1b1e` inputs. Separation is a surface step plus a 6% white hairline; there are no big shadows.
2. **Three text steps.** White-ish `#f4f4f5` for names and numbers, zinc `#a1a1aa` for labels, `#71717a` for
   captions and units. The data gets the contrast; frames and labels step back.
3. **One accent, earned.** A light slate blue, `#a3b6e0` (Light: `#3f5a96`). It marks progress, the selected
   tab, the #1 rank and the one number a page is about. It is **never a button fill** and never a chip fill.
4. **Fixed colour meanings.** Red `#f43f5e` and blue `#38bdf8` are the alliances and nothing else; green is a
   win/right; red `#f2555a` is "live" only; phase hues (Auto blue, TeleOp orange, Endgame green, Penalty red,
   total/OPR purple) appear only as small text, dots and thin marks.
5. **The wash.** A dusky slate → violet → mauve glow (`#5a76ad`, `#5f5785`, `#91689c`) across the top of a page:
   three wide radial glows with an eased fall-off (no visible ring), drifting slowly out of step (13 s, 16 s,
   19 s), rising in once on load over 1.4 s. It is the one expressive thing on the page.
6. **Type.** Inter for everything, Space Grotesk for big numbers and the wordmark, JetBrains Mono for match codes
   and key hints. Weights 400/500/600. Sentence case everywhere. Every number in tabular figures.
7. **Quiet controls.** Buttons are plain, outlined, or a white-10% fill with a hairline. 8px control radius,
   14px cards, pills fully round. Presses shrink to 0.97; keyboard focus gets a ring, mouse focus does not.
8. **Motion only when it explains something.** No page transitions. Hover is colour only, 150 ms. Strong
   ease-out curves, no ease-in anywhere. Reduced motion removes everything that moves.
9. **Sized at "90%".** The root is 0.9×, so the content breathes instead of the chrome.

### What carries over, and what changes for the desktop

| Scout v8 | Control Vision | Why |
|---|---|---|
| Surfaces `#0a0a0b / 0e0e10 / 141416 / 1b1b1e`, Dim and Light palettes | Same values | Family resemblance starts here |
| Hairline 6% white | **8%** (Dim 10%, Light 10%) | A desktop tool stacks panels on a flat page with no wash behind most of them; 6% disappears between two cards. The UI skill already requires visible borders |
| Slate-blue accent, never a fill | Same, same rule | Volt yellow is retired |
| Body 14px at a 0.9 root (≈12.6px effective) | **Body 13px**, px scale | Qt has no rem; 13px matches Scout's effective size and fits dense tables |
| 44px rows (touch) | **32px rows**, 28px compact | Mouse and keyboard only; the review list must show more at once |
| Wash on every top-level page, drifting always | Wash on **overview pages only**; drift **pauses while the queue is processing** and when the window is in the background | The GPU and CPU belong to the tracker; video panes must never sit under a tint |
| Lucide icons, 16/18px, stroke 1.75 | Same, bundled SVGs wrapped as a `FluentIconBase` | Fluent's default icons are a different family |
| Press: scale 0.97 | **Colour step only** (ink 10% → 18%) | Scaling a QWidget means a graphics effect per button; not worth it in a tool |
| Live dot red `#f2555a` | Same; Dim lifts it to `#f76369` | 4.2:1 on Dim's menus otherwise |
| Dim faint text `#71717a` | **`#8b8b94`** | 2.8:1 on Dim's inputs otherwise |
| Left "bracket" in a phase colour on stat tiles | **A 6px phase dot before the label** | A one-sided border on a rounded box is a costume; Qt also draws it badly at the corner |

### Calls made (judgment, recorded so they can be revisited)

- **The accent is slate blue `#a3b6e0`, not mint.** Scout's v8 brief named a mint `#7fd1ae`, and some comments in
  its source still say "mint", but what shipped (and what Control Point also adopted) is the wash's slate blue.
  The live site is the reference. Swapping to mint is one token change in `tokens.py` if wanted.
- **Primary buttons are not filled with the accent.** Scout's rule. The primary action is the white-10% button with
  a hairline and a leading icon; there is at most one per page. It still reads as a button (fill + edge + hover).
- **The review colour is amber `#fbbf24`**, not orange. Orange is TeleOp; a flagged event in the TeleOp band must
  not look like part of the band.
- **No Endgame period in BIOBUZZ.** The game is Auto 30 s → 8 s transition → TeleOp 120 s, with flowers opening
  for the last 60 s and an end-state assessment. Scout's green "Endgame" hue is used for **End state** points and
  the **Flowers open** marker.
- **Volt and the UI skill.** `docs/CONTROL_VISION_UI_SKILL.md` and `.claude/skills/control-vision-ui` still say
  "volt". This spec supersedes that line; phase 1 updates both files in the same PR that flips the theme.

### Personality in three words

Quiet, exact, trustworthy. The interface steps back so the video and the numbers can be judged.

---

## Colors

Hex values are canonical. `line`, `line-strong` and `accent-soft` are rgba because they sit over different
surfaces. `ink` is the colour hover and selected fills are mixed from (white on the dark themes, `#18181b` on
Light), so one rule ("ink at 8%") reads in every theme.

### Neutrals and surfaces

| Token | Dark | Dim | Light | Use |
|---|---|---|---|---|
| `bg` | `#0a0a0b` | `#1e1f23` | `#fafafa` | Window, page |
| `surface_1` | `#0e0e10` | `#232428` | `#ffffff` | Sidebar, title bar, cards, tables |
| `surface_2` | `#141416` | `#2a2b30` | `#ffffff` | Menus, popovers, dialogs, tooltips |
| `surface_3` | `#1b1b1e` | `#2d2e33` | `#f4f4f5` | Inputs, hover fill on solid areas |
| `canvas` | `#000000` | `#000000` | `#000000` | Video and frame canvases, always |
| `line` | white 8% | white 10% | black 10% | Hairlines between things, card edges |
| `line_strong` | white 14% | white 16% | black 16% | Inputs, outlined buttons, chips |
| `text` | `#f4f4f5` | `#e4e4e7` | `#18181b` | Names, numbers, headings |
| `text_muted` | `#a1a1aa` | `#b4b4bd` | `#52525b` | Labels, secondary lines |
| `text_faint` | `#71717a` | `#8b8b94` | `#71717a` | Captions, units, table headers, group headers |

### The accent

| Token | Dark / Dim | Light | Use |
|---|---|---|---|
| `accent` | `#a3b6e0` | `#3f5a96` | Progress fill, the nav selection marker, the playhead, focus ring (60%), the one number a page is about, the running spinner |
| `accent_hover` | `#b8c8ea` | `#344b7f` | Links on hover |
| `accent_ink` | `#141a2b` | `#ffffff` | Text on an accent fill (rare: a label inside a wide bar, text selection) |
| `accent_soft` | slate 10% (Dim 12%) | slate 10% | Selected table row |

**Never:** a button fill, a chip fill, a status, a chart's second series, a badge. If more than one thing on a
screen is slate blue besides progress, one of them is wrong.

### Meaning colours

| Meaning | Dark | Dim | Light fill / text | Where |
|---|---|---|---|---|
| Red alliance | `#f43f5e` | `#f43f5e` / text `#fb7185` | `#e11d48` / `#be123c` | Boxes on video, team chips, score, bars, lanes |
| Blue alliance | `#38bdf8` | `#38bdf8` | `#0284c7` / `#0369a1` | Same |
| Live | `#f2555a` | `#f76369` | `#c81e1e` | Livestream splitter's live source, a live run. Nothing else |
| Confirmed / done | `#34d399` | `#34d399` | `#059669` / `#047857` | Status text and icon, a done progress bar |
| Needs review | `#fbbf24` | `#fbbf24` | `#d97706` / `#b45309` | Status, the review count pill, the reviewed-event ring on the timeline, the focus box on video |
| Failed / destructive | `#fb7185` | `#fb7185` | `#e11d48` / `#be123c` | Status text, destructive button text |

Status colour goes on **text, icons, dots and 8–14% tints**, never on a filled control, and always with a word
and an icon (`tokens.STATUS` is the one table: queued, processing, paused, needs review, done, confirmed,
rejected, failed, cancelled, live). There is no "info" colour: an informational callout is a neutral surface
with an icon.

### Phase hues

Two sets, because a label and a chart mark have different jobs.

| Phase | Text / dot (Dark, Dim) | Text (Light) | Chart fill (Dark, Dim) | Chart fill (Light) |
|---|---|---|---|---|
| Auto | `#93c5fd` | `#2563eb` | `#3b82f6` | `#2563eb` |
| TeleOp | `#fdba74` | `#c2410c` | `#ea580c` | `#c2410c` |
| End state (Scout's Endgame) | `#6ee7b7` | `#047857` | `#059669` | `#047857` |
| Total / rating | `#c4b5fd` | `#7c3aed` | `#8b5cf6` | `#7c3aed` |
| Penalty | `#fca5a5` | `#dc2626` | not a series | not a series |

- Text/dot values are Scout's `V8_PHASE` steps. As fills they fail the dataviz checks (too light, Auto reads grey,
  pink and green collapse for deuteranopes), so charts use the fill set, which passes all six checks of the
  dataviz palette validator on `#0e0e10`, `#232428` and white (lightness band, chroma floor, CVD ΔE ≥ 10,
  normal-vision ΔE ≥ 25, 3:1 against the surface).
- Penalty is never stacked with the others. It is a figure with a sign, in penalty text, and "—" when it is a
  referee call the video cannot see.
- **Phase hue vs alliance hue.** Auto blue and the blue alliance are different jobs. On any surface that shows
  alliances (the timeline, the video, the score) colour belongs to the alliance; phases are neutral bands with a
  2px top rule and a dot in the phase hue.

### The wash

`#5a76ad` slate (left), `#5f5785` dusk violet (middle), `#91689c` mauve (right), mixed into the page at 100%
(Dark, Light) or 82% (Dim), grain 12% / 10% / 5%. Details under [Elevation & Depth](#the-wash-1).

### Retired

Volt `#DFFF1A` and its `#2D3311` selection; red-filled destructive buttons; the green-filled field map
(`#1a5c35`-ish tiles); the navy video placeholder; the amber recolour of the whole "Review queue (11)" row.

---

## Typography

### Families, and why

| Family | Weights bundled | Used for | Why |
|---|---|---|---|
| **Inter** (static 400, 500, 600) | 3 | Everything | Scout's face. Tall x-height and open apertures stay readable at 11–13px on Windows ClearType; true tabular figures (`tnum`) and a slashed-zero alternate |
| **Space Grotesk** (600, 700) | 2 | Wordmark, alliance scores, KPI values, big team numbers | Scout's display face. Its squarer numerals make a score read as a score, apart from the UI text |
| **JetBrains Mono** (400) | 1 | Match codes (`Q-12`), keyboard hints, log lines, file hashes | Code and measurement only, never decoration |

All three are SIL OFL 1.1. Space Grotesk's own 2.0.0 release ships static Light, Regular, Medium and Bold only, so
the static SemiBold (and, to match it, Bold) come from Google Fonts' build of the same family. Ship them under `control_vision/assets/fonts/` with their licence texts added to
`licenses/` and `docs/THIRD_PARTY_NOTICES.md`, and register them with `QFontDatabase.addApplicationFont` before
the first window. Use the **static** instances: Qt's variable-font weight axis behaves differently on Windows
(DirectWrite) and macOS (CoreText). Fallback: `Segoe UI Variable Text`, `Segoe UI`, `SF Pro Text`.

### Scale (px, before the user's text size)

| Role | Size / line | Weight | Tracking | Notes |
|---|---|---|---|---|
| `caption` | 11 / 14 | 500 | 0 | Units, hints under a KPI, timestamps in lists |
| `small` | 12 / 16 | 400 | 0 | Secondary lines in rows (file name, reason) |
| `label` | 12 / 16 | 500 | 0 | Form labels, table headers, sidebar group headers, pills |
| `body` | 13 / 18 | 400 | 0 | Everything else |
| `body_strong` | 13 / 18 | 500 | 0 | Selected nav item, event names, emphasised cells |
| `title` | 15 / 20 | 600 | 0 | Dialog titles. Card titles use body-strong 600 at 13 |
| `page_title` | 20 / 26 | 600 | −0.2px | One per page |
| `number` | 13 / 18 | 400 | 0 | Every number in a table or status line: `tnum` on |
| `kpi` | 24 / 28 | 600 Space Grotesk | 0 | Stat tiles, `tnum` |
| `score` | 32 / 36 | 600 Space Grotesk | −0.5px | Alliance scores, `tnum` |
| `wordmark` | 15 / 20 | 700 Space Grotesk | −0.1px | Title bar only |
| `code` | 12 / 16 | 400 JetBrains Mono | 0 | Match codes, kbd, log |

Text size in Settings → Appearance: S 0.9, M 1.0 (default), L 1.1, XL 1.2, multiplied into every role.

### Rules

- **Sentence case everywhere.** Group headers are "Match workflow", not "MATCH WORKFLOW"; table headers are
  "Added", not "ADDED". No letter-spaced uppercase labels (today's `role="label"` with `letter-spacing: 1px`
  goes).
- **Three weights.** 400, 500, 600. Today's 700 on titles, section labels, badges and every primary button goes
  to 600 or 500; only the wordmark keeps 700.
- **Tabular figures on every number**, in tables, timecodes, counts, progress percentages and scores:
  `font.setFeature(QFont.Tag("tnum"), 1)` (Qt 6.7+, available in the pinned 6.11). A table column that jitters
  when a value updates is a bug.
- **Numbers right-aligned** in tables; the header aligns with them.
- **Missing is "—"** (an em dash with a label beside it), never 0 and never blank.

---

## Layout

### Window anatomy

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ ◈ Control Vision   Worlds practice › Q-13 › Review queue   ●Model cells-v6  🔒Local only  [Search  Ctrl K]  ⚙  – □ × │ 48px title bar (surface_1, hairline below)
├───────────────┬──────────────────────────────────────────────────────────────────────┤
│ Projects      │  ░░░░░░░░░░░ wash (overview pages only, 180–300px, behind the header) ░░░░░░░░ │
│  ⌂ Home       │  Page title                                            [Outline] [Primary] │ 20px top padding
│  ▭ Projects   │  One plain sentence of context                                           │
│ Match setup   │                                                                          │
│  …            │  content: cards, tables, panes on a 4px grid, 12px gaps                 │ 24px side padding
│ Match workflow│                                                                          │
│ ▍⚑ Review  11 │                                                                          │
│  …            │                                                                          │
└───────────────┴──────────────────────────────────────────────────────────────────────┘
  232px sidebar (48px compact)
```

- **Shell:** `FluentWindow`. Its title bar (48px) carries the breadcrumb and the badges, so there is no second
  top bar: the old 48px `TopBar` frame merged into it. Insert widgets with `titleBar.hBoxLayout.insertWidget`
  (`VisionTitleBar.add_left` / `add_right` in `ui/shell.py`). FluentWindow starts its title bar 46px in, right of
  the compact sidebar; ours spans the whole width, with the sidebar below it, so the mark sits over the sidebar.
- **Sidebar:** `NavigationInterface`, `setExpandWidth(232)`, compact at 48px below a 1100px window width, groups
  under `NavigationItemHeader`s. Fluent's menu and back buttons are hidden: the sidebar follows the window width
  only, and a compact sidebar shows icons with tooltips.
- **Content:** `page_pad_x` 24, `page_pad_top` 20, bottom 32. Cards 16px padding. 12px between cards, 8px inside
  a card between rows of controls, 4px between a label and its control.
- **Page header:** title (page_title) + one sentence (body, muted) on the left; the page's own actions on the right,
  bottom-aligned with the sentence. Primary rightmost. No eyebrow above the title, no stat line in the header.
- **Minimum window:** 800 × 600 (was 1100 × 700; see "Responsive" below). Below 1100 the sidebar goes compact;
  side panels keep their width while they fit beside the video or table, and move under it when they don't.
- **Density:** 32px rows and controls by default; a "Compact" toggle in Settings drops rows to 28px for laptops.

### Spacing scale

4, 8, 12, 16, 20, 24, 32, 40. Nothing else. Tight inside a group (4–8), generous between groups (16–24), more
above a heading than below it.

---

## Elevation & Depth

### Surfaces, not shadows

Depth comes from the surface ladder (`bg` → `surface_1` → `surface_2` → `surface_3`) plus `line`. Cards have
no shadow. Menus, dialogs, tooltips and toasts get one soft shadow (Fluent's own: `0 8 24 −12 rgba(0,0,0,.6)`
on dark) and `surface_2`. Nothing is lifted on hover; hover is a fill.

### The wash

The one expressive element, carried over from Scout and kept to the places it belongs.

**Where:** Home, Projects, Match results, Cycles and stats, Models: overview pages a scout lands on. **Not**
behind the processing queue's live preview, the review queue, the scoring timeline, calibration, robots, or any
page whose top area is a video or canvas. The video is evidence; nothing tints it.

**Geometry** (`tokens.WASH`): a band across the top of the content area, height
`clamp(180px, 28% of the page, 300px)`, behind the page header, under the title bar. Three radial glows,
each anchored to the band's top edge:

| Glow | Colour | Radii (of band w × h) | Centre |
|---|---|---|---|
| a | `#5a76ad` | 48% × 84% | 12%, 0 |
| b | `#5f5785` | 44% × 80% | 52%, 0 |
| c | `#91689c` | 48% × 84% | 90%, 0 |

**Soft stops:** each glow fades with `alpha = (1 − smoothstep(t))^1.4` at 11 stops (`tokens.wash_falloff()`), so
neither the centre nor the rim shows as a ring. A two-stop gradient is linear and the eye finds its edge. The
band itself fades to the page with an eased mask (`#000` 0% → 97% at 20% → 88% at 40% → 70% at 55% → 46% at 70%
→ 22% at 84% → 6% at 94% → 0). Grain: a tiled 128px noise PNG at `WASH_GRAIN` opacity, so the gradient doesn't
band on 8-bit panels.

**Drift:** each glow on its own loop, alternating: 13 s, 16 s (−6 s), 19 s (−11 s). Translate up to 7% / 5%,
scale up to 1.12, opacity 0.68–1.0 (`tokens.WASH_DRIFT`). Never a pulse.

**Rise:** once, when the app opens, the band pours down from the top edge: opacity 0 → 1 and
`translateY(−4vh) scaleY(0.8)` → none, 1400 ms, `cubic-bezier(0.22, 1, 0.36, 1)`. Not on page changes; the
band just appears.

**In Qt:** a `WashLayer(QWidget)` sits under the page's widgets (pages paint no background of their own above
it). Render each glow once into a cached `QPixmap` per size and theme (`QRadialGradient` + the 11 stops, then the
fade mask with `CompositionMode_DestinationIn`). Drift moves and fades the three cached pixmaps with `QPainter`
transforms at **30 fps**, driven by one `QVariantAnimation`. Drift stops (and the band rests at its 0% frame)
when: reduced motion is on, the window is not active, the processing queue is running, or the page is scrolled
past the band. Cost target: under 1% CPU on a 2020 laptop while drifting.

---

## Shapes

- **Radii: three.** 6px controls and rows (buttons, inputs, nav items, chips' inner hit area), 12px cards,
  menus, dialogs, the video pane, 999px pills, count badges, avatars. Scout uses 8 / 14 at its 0.9 root
  (7.2 / 12.6px effective); 6 / 12 is the same proportion at desktop density.
- **Borders:** 1px `line` on cards and between rows; 1px `line_strong` on inputs, outlined buttons and chips.
  No dashed borders except two meanings: an absent thing (an unseeded robot slot, a drop zone) and a predicted
  thing on a canvas (the hive outline, an inferred zone). Disabled is not dashed.
- **Focus:** keyboard focus only. A 2px ring in `accent` at 60%. Web CSS draws it 2px outside the control; QSS
  has no outline or offset, so in Qt the ring replaces the control's 1px edge and the padding shrinks by 1px to
  keep the size. Qt QSS can't tell keyboard from mouse focus, so an application event filter sets a `focusVisible` property on
  `FocusIn` with reason `Tab`/`Backtab`/`Shortcut` and clears it on mouse press; QSS draws the ring on
  `[focusVisible="true"]`. Fluent's own widgets get it through `setCustomStyleSheet`.
- **Video boxes:** 2px stroke in the alliance colour, 2px radius, with a 16px label tab (R1, B2) filled in the
  alliance colour, white 600 11px. A box needing review is 2px `review` with a 4px radius and dims the rest of
  the frame to 35% black.

---

## Components

Library first. Every row names the `qfluentwidgets` class; overrides go through `setCustomStyleSheet` on that
class (never a hand-styled `QPushButton`, per the UI skill). Custom painting only for the five Vision canvases:
video player, field map, scoring timeline, labelling canvas, calibration canvas.

### Title bar

- Left: the mark (22px rounded square with the wash's three colours, a white aperture glyph) + "Control Vision"
  in the wordmark style. Then the breadcrumb: `Project › Match › Page`, muted, the last part in text 500.
  `BreadcrumbBar`.
- Right, in order: **Model pill** (`Model cells-v6`, a 6px dot: green when loaded, amber "No model" when none,
  clicking opens Models), **Local only pill** (lock icon, neutral; tooltip "Nothing leaves this computer"),
  search (`SearchLineEdit`, 240px, `Ctrl K` hint inside), settings icon button, then the window buttons.
- Pills are outlined: 24px tall in the title bar, 1px `line_strong`, label 12/500 muted with the value in text.
  They are status, not buttons: no hover fill unless clickable (the model pill is; it gets ink 6%).

### Sidebar navigation

- Superseded in part by "Simple flow" below: the main path (Home, Analyse video, Match results, Field map, Record,
  Projects, BIOBUZZ rules), then one **Advanced** row that opens the expert pages. Earlier design, kept for the
  row and pill styles: `NavigationInterface` with groups from `addItemHeader`: **Projects** (Home, Projects),
  **Match setup** (Import videos, Livestream splitter, Calibrate field, Robots), **Match workflow** (Processing
  queue, Review queue, Match results, Scoring timeline, Field map, Cycles and stats, Highlights, Score and export),
  **Training** (Datasets, Models), **Reference** (BIOBUZZ rules). "Set up and process" becomes the Processing
  queue plus a per-match setup checklist on Match results; "Current project" moves into the breadcrumb.
- Group header: caption role (11/500; the label role is 12/500), `text_faint`, sentence case, 14px above, 4px below.
- Item: 32px, 6px radius, 18px icon in `text_faint`, label 13 muted. Hover: ink 5%, text. Selected: ink 8% fill,
  text 500, icon in text, and Fluent's own 3 × 16px indicator pill in `accent` (a separate element inside the
  item, moved with `--ease-in-out` 200 ms).
- Disabled (no video processed yet): faint text, no hover, tooltip says what unlocks it.
- **Count pills** (`InfoBadge.custom`): right-aligned, 18px tall, min 18px wide, 6px side padding, 11/600 tabular.
  Neutral (ink 8%, muted text) for the processing queue's active count. **Review queue** uses the review tone:
  `review` at 14% fill, `review_text` number. The row's label never changes colour; today's amber
  "Review queue (11)" row becomes a normal row with an amber pill. Accessible name: "Review queue, 11 waiting".
- `Ctrl+1…9` shortcuts stay, shown in item tooltips. They go to the first nine rows in order, so they follow
  the rows: with Current project gone, Review queue is `Ctrl+8`. Fluent's own item tooltip shows only on a
  compact sidebar; ours (Fluent `ToolTipFilter`, 150 ms) shows on the expanded one too.

### Buttons

At most one primary per page. Order in a group: plain, outline, primary (primary rightmost). Leading icon 16px
on primary and outline buttons that start something.

| Variant | Fluent class | Rest | Hover | Pressed | Use |
|---|---|---|---|---|---|
| Primary | `PrimaryPushButton` + override | ink 10% fill, 1px ink 12% edge, text 600 | ink 14% | ink 18% | The page's one main action: Process 3 queued, Export for Scout |
| Outline | `PushButton` + override | transparent, 1px `line_strong`, text 500 | ink 6% | ink 10% | Every other action that is a button |
| Plain | `TransparentPushButton` | transparent, muted 500 | ink 6%, text | ink 10% | Toolbars, row actions, Shortcuts, Hide preview |
| Danger | `TransparentPushButton` + override | transparent, `danger_text` 500 | danger 10% | danger 14% | Delete, Discard, Remove. In a confirm dialog: danger 14% fill with `danger_text`, label says what is lost ("Delete 3 clips") |
| Icon | `TransparentToolButton` | 32 × 32 (28 small), muted icon | ink 6% | ink 10% | Transport, row actions, settings |

Sizes: 32px default (14px side padding), 28px small (10px, 12px text), 36px large (dialogs' main action only).
Disabled: 50% opacity, no hover, a tooltip saying why ("Score and export opens when the queue is empty").
Today's "Cancel" in solid red and "Process match" in volt side by side become a plain "Cancel" and a primary
"Process match".

### Chips and pills

- **Filter chips** (`PillPushButton`): 28px, full radius, 1px `line_strong`, 12px side padding, muted 500 label with
  the count in text 600 tabular. Selected: ink 10% fill + ink 12% edge, text. A status chip leads with its 6px
  dot. One row above the content they filter. No accent chip, ever.
- **Status pill:** 20px, outlined, dot + word, 12/500 in the status colour. In tables use the bare form: icon +
  word, no outline (`.st` in the mockups).
- **Keyboard hint** (`kbd`): 18px tall, 4px radius, 1px `line_strong`, JetBrains Mono 11, muted.

### Cards

`CardWidget`/`SimpleCardWidget` restyled: `surface_1`, 1px `line`, 12px radius, no shadow, no hover lift. Header
row 44px: title 13/600, an optional faint count, actions right; a hairline below. Body 16px padding. Cards never
nest; inside a card, group with hairlines and spacing. An interactive card (a project tile) gets ink 3% on hover
and its whole surface is the hit area.

### Tables

`TableView` (model/view; the processing queue and review lists are models, not `QTableWidget`s). One delegate,
`VisionTableDelegate`, draws every cell so tables look the same everywhere.

- Header: 30px, `surface_1`, label role in `text_faint`, sentence case, left-aligned text / right-aligned numbers,
  a hairline below, sticky. The sorted column's header turns `text` and shows a 12px chevron; nothing else marks it.
- Rows: 32px (compact 28; a row with a second line, like a failure reason, 52px). 12px cell padding. Hairline
  between rows, **no vertical grid, no zebra stripes**. Hover ink 3%. Selected `accent_soft` (no side bar).
- Text: first column text 500 for the row's name (`Q-14` in JetBrains Mono + file name in small faint); other
  text muted; numbers text, tabular, right-aligned, with a faint denominator (`6,065 / 9,480`).
- Row actions: icon buttons on the right, shown on hover and selection; a single needed action (Review, Retry) is
  always visible as a small outline button.
- Empty table: never an empty grid. The table is replaced by an empty-state card (below).
- `setBorderVisible(True)` with the card's 12px radius; the table is the card's body, not a card in a card.

### Progress

| Form | Spec |
|---|---|
| In a row | 140px × 4px track (ink 8%, full radius), `accent` fill, value 13 tabular right of it (36px column), then ETA in small faint ("about 2 min left"). Width eases 240 ms ease-out; updates come at most 4×/s |
| Done / needs review / failed | The same bar at 100% (or where it stopped) in `success` / `review` / `danger`, so a column of bars reads as a status column too |
| Standalone | 6px, full width of its card, label row above ("Reviewed · 4 of 15") |
| Unknown length | `IndeterminateProgressBar`, 4px, accent; or the 16px spinner (600 ms per turn) beside a word. Never a percentage that isn't real |
| Stages | A list of steps: done (green check), current (accent spinner + text 500 + %), pending (faint circle). Each with its duration, tabular faint |

The number is never drawn inside the bar. "—" until a run starts. A paused run keeps its bar and shows
"Paused" in muted with a pause icon.

### Review queue counts and the gate

- The count lives in three places, one meaning: the sidebar pill, the queue row's status ("Needs review · 11"),
  and the Review queue's own header ("Needs review 11"). All amber, all the same number, all from the one store.
- **The gate** (UI skill rule 4: a match can't be scored until its review queue is empty, and the UI says so).
  Score and export is a disabled outline button in the review page header with a tooltip; and a review-tone
  callout under the review panes: lock icon, "Score and export opens when the queue is empty. 11 events left in
  Q-13.", and a "Next event N" outline button. On the Score and export page itself the same callout replaces the
  form until the queue is empty.
- Progress: "Reviewed 4 of 15" with a 6px accent bar at the top of the list.

### Video pane (custom)

- `canvas` black, 16:9, 12px radius on its card, never on the wash, never tinted by the theme.
- Overlays: alliance boxes and labels (see Shapes); a match clock top-right on a 60% black chip, white 500 12
  tabular ("TeleOp 0:56 left"); a stamp bottom-left in JetBrains Mono 11 at 75% white when useful (frame number).
- Transport strip below (48px, `surface_1`, hairline above): back 5 s, previous frame, play/pause (the primary
  icon button), next frame, forward 5 s, timecode `1:42.30 / 2:38.00` (text + faint total, tabular), then speed
  chip, Loop event, boxes toggle. Keys: J K L, comma/period for frames, shown in tooltips.

### Scoring timeline (custom)

- Width = the match (158 s with the transition). Phase bands on top: 18px rows with a 2px top rule and a 6px dot in
  the phase hue, labelled "Auto", "TeleOp"; the 8 s transition is faint and labelled "8 s".
- Alliance lanes (22px, ink 3% fill, 4px radius), labelled Red and Blue in faint at the left.
- Events: 12px dots in the alliance colour with a 2px `surface_1` ring. **Needs review:** a hollow dot with a
  2px `review` ring. **Current:** an extra 2px `review` halo.
- Markers: "Flowers open · last 60 s" as a 1px dashed line in the End state hue with its label.
- Playhead: 2px `accent` with a 10px round head. Scrubbing follows the pointer 1:1, no easing.
- Ticks: 11 faint tabular at 0:00, 0:30, 0:38, then every 30 s.

### Field map (custom)

12 × 12 ft, six tiles a side drawn as `line` hairlines on ink 2%, 1px `line_strong` border, 6px radius. No green
fill. Structures (hive, flowers, gardens) in faint dashed outlines. Trails: 2px (at 1:1) alliance-coloured
paths, robot 1 at 90% opacity, robot 2 at 55%, each ending in a 4.4px dot ringed in `surface_1`. A legend row
below names every line (direct labels, never colour alone). Calibration uses the same drawing with the four
corner handles in `accent`.

### KPI tiles

Used sparingly (Match results, Cycles and stats), four at most in a row, never all zeros: before data exists the
row isn't shown. `surface_1` card, 12px radius, 12/16px padding. Label row: 14px icon in faint + label 12/500
muted (a phase tile gets a 6px phase dot instead of the icon). Value: kpi role in `text` (a phase tile's value
in its phase text hue). Hint: caption faint. The one number a page is about may take `accent`; on Match results
that number is the score, which is alliance-coloured, so no tile is accent.

### Charts

Follow the dataviz method. Zero-based bars, 12px thick with a 4px rounded data end; the value beside each bar
in text, tabular; axis labels 11 faint; gridlines `line`, no chart borders. Colour follows the entity: bars for
robots take their alliance colour; phase stacks take the phase fill set, in the fixed order Auto, TeleOp,
End state, Total, with a 2px surface gap between segments and direct labels. One axis only. A table view
("Show as table") on every chart. Hover: a tooltip in `surface_2` with the exact value.

### Inputs

`LineEdit`, `SearchLineEdit`, `ComboBox`, `SpinBox`: 32px, `surface_3`, 1px `line_strong`, 6px radius, 10px side
padding. Focus: 1px accent edge + the keyboard focus ring when focus came from the keyboard. Placeholder faint.
Label above (label role, muted), 4px gap; help text below in small faint; an error replaces the help text in
`danger_text` with an icon and says how to fix it.

### Menus, dialogs, tooltips, toasts

- `RoundMenu`: `surface_2`, 12px radius, one soft shadow, 32px items, 16px icons, shortcuts right in mono faint.
- `MessageBoxBase` dialogs: `surface_2`, 12px radius, title role, body, actions right (plain Cancel, then primary
  or danger). 420px wide by default.
- `ToolTip`: `surface_2`, 6px radius, small text, 150 ms delay, instant when moving from one to the next.
- `InfoBar` for toasts: bottom-right, `surface_2`, status icon in its colour, text in text. Success auto-hides at
  4 s; errors stay until dismissed and carry the action that fixes them ("Retry", "Open log").

### Empty, loading and error states

One pattern (UI skill rule 4: never a full-page centred box). A small card **at the top of the real layout**:
an icon (20px, faint), one line in body-strong saying what's missing in the project's own words, one line muted
saying what happens next, and **one** button. The rest of the page keeps its structure (headers, empty table
header row or skeleton) so nothing jumps when data arrives.

| Where | Line | Action |
|---|---|---|
| Home, no projects | No projects yet. A project holds the videos and calibration for one event. | New project (primary) |
| Match results, not processed | No results yet for Q-12. Process this match to see its score. | Set up and process |
| Review queue, empty | Nothing to review for Q-13. Every proposed event is confirmed or rejected. | Score and export |
| Processing queue, empty | The queue is empty. Add match videos to process them one after another. | Add videos |
| Models, none | No detector model yet. Add one to start processing. | Add model |

**Loading:** skeleton rows/blocks in ink 6%, a slow shimmer (1.6 s), none under reduced motion; nothing shown at
all for waits under 150 ms. **Error:** a danger-tone line with the icon, what failed in plain words, and the
recovery ("Frames stop at 0:05. The file may be cut short." → Retry, Open file location).

### Icons

Lucide (ISC licence), bundled as SVGs, 16px in rows and buttons, 18px in the sidebar, stroke 1.75, `currentColor`
recoloured per theme. Wrap them as `VisionIcon(FluentIconBase, Enum)` whose `path()` returns the SVG, so
`NavigationInterface` and every Fluent button accept them. Icons inherit text colour and are never decorative
colour. No emoji or unicode glyphs as icons (today's "⚑" and "✓" in status labels become the flag and check icons).

| Screen / thing | Icon |
|---|---|
| Home, Projects | `house`, `folder-open` |
| Import videos, Livestream splitter, Calibrate field, Robots | `file-video`, `scissors`, `scan`, `bot` |
| Processing queue, Review queue, Match results, Scoring timeline, Field map, Cycles and stats, Highlights, Score and export | `list-video`, `flag`, `trophy`, `chart-gantt`, `map`, `repeat`, `clapperboard`, `file-output` |
| Datasets, Models, BIOBUZZ rules | `database`, `box`, `book-open` |
| Status: queued, processing, paused, needs review, done, failed, live | `clock`, `loader-circle`, `pause`, `flag`, `check`, `circle-alert`, `radio` |

---

## Motion

### Tokens (`tokens.EASE`, `tokens.DURATION_MS`)

| Curve | Bezier | For |
|---|---|---|
| `out` | 0.23, 1, 0.32, 1 | Presses, menus, things appearing, progress width |
| `in_out` | 0.77, 0, 0.175, 1 | Things moving on screen: the nav indicator, a tab marker |
| `drawer` | 0.32, 0.72, 0, 1 | Side sheets (settings sheet, clip preview) |
| `rise` | 0.22, 1, 0.36, 1 | The wash's rise |

No ease-in anywhere. Durations: hover/press/tooltip 150, menu open 180 / close 120, marker and number 200,
dialog 220, panel and progress 240, sheet 380, wash rise 1400, spinner 600 per turn. Nothing else over 300 ms.
In Qt: `QEasingCurve(QEasingCurve.BezierSpline)` with `addCubicBezierSegment`; one helper `tokens_curve(name)`.

### What moves, and what never does

| Thing | How often | Motion |
|---|---|---|
| Page change | Constantly | **None.** The page appears |
| Hover on rows, nav, chips, buttons | Constantly | Colour only, 150 ms |
| Press | Often | Colour step, 150 ms |
| Nav indicator, tab marker | Often | Slides 200 ms `in_out` |
| Menus, combo popups | Often | Fluent's fade + slide, 180 ms; close 120 ms |
| Tooltips | Often | 150 ms after the delay; instant to the next one |
| Dialogs | Occasional | Fade + 0.96 → 1, 220 ms |
| Progress bar width | While processing | 240 ms `out`, at most 4 updates per second |
| Live counts during processing (frames, %) | Many times a second | **None.** Tabular figures so they don't jitter |
| A score or KPI changing after review | Occasional | 200 ms crossfade |
| Video, timeline scrubbing | Constantly | **None.** 1:1 with the pointer and the frame |
| Spinner | While working | 600 ms per turn |
| The wash | Once per launch, then ambient | Rise 1400 ms; drift 13/16/19 s, paused per the rules above |

### Reduced motion

A setting in Settings → Appearance: **System** (default), **Reduce**, **Full**. System reads Windows' "Show
animations" (`SystemParametersInfo(SPI_GETCLIENTAREAANIMATION)`) and macOS's
`NSWorkspace.accessibilityDisplayShouldReduceMotion`. Reduced: no wash rise or drift (the band rests still), no
indicator slide (it jumps), no dialog scale, spinners slow to 1.6 s, skeletons don't shimmer; opacity and colour
changes stay, under 150 ms. Every state change still happens; it just doesn't move.

---

## Do's and Don'ts

**Do**

- Use the tokens by name (`tokens.palette(theme).text_muted`), never a hex in a page file.
- Give every status a word and an icon as well as a colour.
- Show missing data as "—" with a label, and the official score next to ours, never merged.
- Keep one primary button per page, rightmost.
- Put tabular figures on every number and right-align them.
- Keep video and canvases pure black in every theme.
- Pause ambient motion whenever the machine is working.
- Check every new colour pair with `tokens.contrast()` and add it to `tests/test_design_tokens.py`.

**Don't**

- Fill a button, chip or badge with the accent, or use the accent for a status.
- Use red or blue for anything but the alliances (and live red for live only).
- Recolour a whole row or nav item to show a state; use a pill, an icon or a tint.
- Use ALL CAPS, letter-spaced labels, or weight 700 outside the wordmark.
- Put a coloured bar down one side of a card, row or callout.
- Centre an empty state in a full-page box, or show four zero-value stat tiles.
- Put the wash behind video, a canvas or the review queue.
- Animate a page change, a live counter or the scrubber.
- Use monospace for anything that isn't a code, a key or a log line.
- Use the phase text hues as chart fills, or a phase hue where alliances are shown.

---

## Screens: before and after

Before shots are the current app (offscreen Qt, 1440 × 900, no project open). After shots are the HTML mockups
in `docs/design/mockups/`, which use the exact token values; their data is illustrative and labelled as such.

### Shell (every screen)

| Before | After |
|---|---|
| ![Home today](design/before/before-home.png) | ![Processing queue](design/after/processing-queue-dark.png) |

- Grey `#0C0D0F` sidebar with ALL CAPS 700 group headers and no icons → `surface_1` sidebar, sentence-case faint
  headers, Lucide icons, ink 8% selection with the slate indicator pill.
- Volt-filled selected item → neutral fill + 3px accent pill.
- Separate 48px top bar with "No model" / "Local only" grey badges and three outlined text buttons (Settings,
  Rules, ?) → one Fluent title bar: mark + wordmark, breadcrumb, outlined Model and Local only pills with a dot
  and a lock, search with `Ctrl K`, a settings icon. Rules moves to the sidebar's Reference group; `?` becomes
  `F1` and the Shortcuts button on pages that have shortcuts.
- Status bar "No project open" → gone; the breadcrumb says it.

### Home

- Two volt buttons and a dashed disabled one in the header row → one primary ("New project"), one outline
  ("Import video"); "Resume last project" becomes the first project card's action instead of a disabled button.
- Four hero tiles showing 0 / — / 0.0 → hidden until there is data; then four KPI tiles in the spec above.
- Full-page centred "No projects yet — Create your first project" → the empty-state card at the top of the real
  layout, with the wash behind the header.

### Set up and process → Processing queue

| Before | After |
|---|---|
| ![Set up and process today](design/before/before-process.png) | ![Processing queue, Light](design/after/processing-queue-light.png) |

- Five numbered step cards with a grid of identical outlined buttons, a volt "Process match" beside a solid red
  "Cancel", a navy video box and a saturated green field grid → setup becomes a checklist on the match (calibrate,
  robots, zones), and processing becomes a queue: filter chips with counts, a table with inline progress, status
  with icon and word, a "Now processing" preview on black and a stage list with timings and a mono log.
- One video at a time is still true and said in the page's sentence.

### Review queue

| Before | After |
|---|---|
| ![Review queue today](design/before/before-review.png) | ![Review queue](design/after/review-queue-dark.png) |

- A full-width amber banner, an empty bold-header table and a form row ending in grey "Confirm" and solid red
  "Reject" → video on the left with the event under review boxed in amber and the rest of the frame dimmed;
  transport and a match timeline with phase bands, alliance lanes and amber review rings; a "Needs review 11"
  list on the right with "Reviewed 4 of 15", the current event expanded with Confirm `C`, Reject `X`,
  Change `E`, Skip `N`.
- The orange "Review queue (11)" sidebar row → a normal row with an amber count pill.
- The rule that unconfirmed events don't count moves from a warning banner into the page's one-line description;
  the gate to Score and export becomes the review-tone callout.

### Match results

![Match results](design/after/match-results-dark.png)

- Alliance scores in Space Grotesk 32 in their colours, each with the official score beside it and the difference
  explained in words ("5 more than ours: fouls are referee calls, not read from video").
- Four KPI tiles, points by phase with phase-dot headers and "—" for referee-only penalties, cycles per robot as
  alliance-coloured bars with direct values, and the field map with trails and a legend. Wash behind the header.

Dim variants: `design/after/processing-queue-dim.png`, `design/after/match-results-dim.png`.

---

## Implementation plan

Five phases, each one PR, each shippable on its own. Each keeps every feature and test that exists; the
smoke test and `tests/test_fluent_ui.py` / `tests/test_modern_ui.py` are updated, not deleted.

### Phase 1: Foundations (highest value, lowest risk)

- **Files:** `control_vision/ui/theme.py`, `control_vision/app/theme.py`, `control_vision/ui/tokens.py`,
  `control_vision/assets/fonts/*` (new), `licenses/`, `docs/THIRD_PARTY_NOTICES.md`,
  `docs/CONTROL_VISION_UI_SKILL.md`, `.claude/skills/control-vision-ui/SKILL.md`, `tests/test_fluent_ui.py`,
  `tests/test_modern_ui.py`, `control_vision/smoke_test.py` (it checks the Fluent accent against `theme.VOLT`),
  new `tests/test_no_stray_hex.py`, `control_vision.spec` (bundle fonts).
- **Does:** register Inter / Space Grotesk / JetBrains Mono; `ui.theme.apply()` sets `setThemeColor(accent)`;
  `app/theme.py` keeps its job of styling the whole app, but its DARK and LIGHT become views of
  `tokens.PALETTES` (adding Dim) through the [field mapping below](#phase-1-old-tokens-to-new), and
  `build_palette` / `build_stylesheet` read the new fields. The window background stays where it is today:
  `MainWindow` is still a `QMainWindow` until phase 2, so `FluentWindow.setCustomBackgroundColor` is not
  available to it yet. Phase 1 sets `QPalette.Window` to `bg` in `build_palette` and keeps the generated QSS rule
  `QMainWindow, QDialog { background: bg }`, the same two places that paint `window` now. Also: the type roles as
  `QFont` factories with `tnum`; the keyboard-only focus filter; the theme setting becomes Light / Dim / Dark /
  System; text size S–XL; motion System / Reduce / Full. Update the UI skill's "volt" line to point here.
- **Done when:** every existing page renders in the new palette in three themes; `app/theme.py` and
  `ui/theme.py` hold no hex, and the [stray-hex test](#the-stray-hex-test) passes with only the files later
  phases own still listed; `test_fluent_ui` and the smoke test assert the slate accent instead of volt;
  contrast tests green.

#### Phase 1: old tokens to new

Every field of today's `control_vision.app.theme.Tokens`, and what phase 1 reads instead. "Tint" means a solid
`tokens.mix(colour, p.surface_1, alpha)`: a `#rrggbb` that `QColor` and QSS both accept. `QColor` does not parse
the `rgba()` strings in `line`, `line_strong` and `accent_soft`, so a `QPalette` role or `QPainter` colour built
from one of those uses the solid `tokens.mix(p.ink, p.bg, alpha)` with the same alpha instead.

| `Tokens` field | Today (Dark) | New token | Notes |
|---|---|---|---|
| `name` | `"dark"` | `name` | Adds `"dim"`. `THEME_MODES` becomes `system`, `light`, `dim`, `dark`; an unknown saved mode still falls back to the default |
| `window` | `#111214` | `bg` | `QPalette.Window`, the `QMainWindow, QDialog`, `#Page` and `#PageScroll` backgrounds |
| `surface` | `#1A1C20` | `surface_1` | Cards, group boxes, tables, the buttons' base. Inputs move to `surface_3`; tooltips and combo pop-ups to `surface_2`, as [Colors](#neutrals-and-surfaces) says |
| `surface_alt` | `#24272D` | `surface_3` | It was the hover fill, table stripes and table headers. Hover fills take `surface_3`. Table headers become `surface_1` with `text_faint` labels ([Tables](#tables)). Zebra stripes are retired: `QPalette.AlternateBase` and `alternate-background-color` take `surface_1`, so a table that still asks for alternating rows draws none |
| `sidebar` | `#0C0D0F` | `surface_1` | Sidebar, top bar and status bar. Today they sit darker than the page; in v8 they sit one step lighter |
| `canvas` | `#000000` | `canvas` | Unchanged, black in every theme |
| `border` | `#3A3E46` | `line` | Hairlines and card edges. Inputs, outlined buttons and focusable edges take `line_strong`. `QPalette.Mid` takes the solid ink mix |
| `text` | `#FFFFFF` | `text` | |
| `text_muted` | `#B6BBC4` | `text_muted` | Placeholder and disabled text move to `text_faint` |
| `accent` | `#DFFF1A` | `accent` | Progress chunk, slider fill, the current step, the selected card's outline. It stops filling primary buttons: `variant="primary"` becomes the ink 10% fill with an ink 12% edge ([Buttons](#buttons)) |
| `accent_hover` | `#ECFF6B` | `accent_hover` | |
| `on_accent` | `#0B0B0B` | `accent_ink` | Text on an accent fill (the current step number, text selection) |
| `accent_text` | `#DFFF1A` | dropped, use `accent` | It existed because volt failed as text on Light. Slate passes 4.5:1 as text on every surface in every theme (`test_meaning_colours_read_as_small_text`) |
| `selection` | `#2D3311` | `accent_soft` (selected table and list rows); ink 8% (selected nav item, pressed button) | `QPalette.Highlight` takes the solid mix of `accent` at 10% (12% on Dim) over `surface_1`, with `HighlightedText` = `text` |
| `pending_fg` | `#FFB547` | `review_text` (text); `review` (icons, dots, rings) | `row_colours()` returns `review_text` for flagged and low-confidence rows |
| `pending_bg` | `#3A2A0C` | dropped, tint of `review` at 14% | The `row_colours()` background and `tone="pending"` callouts |
| `pending_border` | `#A86E12` | dropped | Callouts and badges lose their coloured edge; a tint plus an icon and a word carries the meaning ([Meaning colours](#meaning-colours)) |
| `success_fg` | `#4ADE80` | `success_text` (text); `success` (icons, a done progress bar) | |
| `success_bg` | `#0F2F1B` | dropped, tint of `success` at 14% | |
| `danger_fg` | `#FF7A7A` | `danger_text` (text); `danger` (icons) | |
| `danger_bg` | `#3A1416` | dropped, tint of `danger` at 14% | Also the danger button's pressed fill; its hover is 10% |
| `danger_fill` | `#DC2626` | dropped | Red-filled destructive buttons are retired: `variant="danger"` is transparent with `danger_text`. `ui.theme.DESTRUCTIVE` (below) keeps `VisionDestructiveButton` working until phase 3 restyles it |
| `info_bg` | `#24272D` | dropped, use `surface_2` | There is no info colour; an informational callout is a neutral surface with an icon |
| `red` | `#EF4444` | `red` (fills, bars, lanes); `red_text` (small text) | |
| `blue` | `#3B82F6` | `blue` (fills, bars, lanes); `blue_text` (small text) | |

New tokens with no old field: `surface_2`, `surface_3`, `line_strong`, `ink`, `text_faint`, `accent_soft`, `live`,
`review`, `scrollbar`, `scrollbar_hover`.

The literals inside today's `build_stylesheet` go too. `#FFFFFF` on the `red` and `blue` badges, the checked
alliance buttons and the danger fill, and `#000000` on the success button and the danger hover, all sit on solid
status or alliance fills, which v8 retires: those rules become a 14% tint of the colour with its `*_text` value
as the text, so no "text on a fill" literal survives. `#FFFFFF` on `QLabel#Thumbnail` sits on the black canvas
and takes `tokens.DARK.text` (the canvas is black in every theme, so text on it uses Dark's text in every theme).

`control_vision/ui/theme.py`'s aliases follow the same table: `TOKENS` becomes the active `tokens.Palette`;
`VOLT` is renamed `ACCENT` (= `accent`; the smoke test and `test_fluent_ui` switch to it); `ON_VOLT` →
`accent_ink`; `SURFACE` → `surface_1`; `WINDOW` → `bg`; `BORDER` → the solid mix for `line_strong`; `TEXT` →
`text`; `TEXT_MUTED` → `text_muted`; `RED` / `BLUE` / `ALLIANCE` → `red` / `blue`; `CONFIRMED` → `success`;
`NEEDS_REVIEW` → `review`; `DESTRUCTIVE` → `danger`.

#### The stray-hex test

`tests/test_no_stray_hex.py` reads every `.py` under `control_vision/app` and `control_vision/ui` except
`ui/tokens.py`, counts `#[0-9a-fA-F]{6}\b`, and compares the counts with a `HEX_PENDING = {path: count}` table in
the test. It fails when a file outside the table has a hex, when a listed file has more than its count, and when
a listed file has fewer (so the PR that removes a colour lowers or deletes its entry, and the table only
shrinks). Phase 1 clears `app/theme.py` (56 today) and starts the table with the files later phases own, counted
on `main` when this plan was written:

| File | Hex | What they are | Cleared by |
|---|---|---|---|
| `control_vision/app/main_window.py` | 20 | `FrameCanvas`: the navy placeholder stylesheet and the ROI and robot overlay colours (11). `FieldMap`: the green field fill and the zone, draft and trail colours (9) | Phase 4: the Review queue PR (item 2, the video pane) redraws `FrameCanvas`; the Field map PR (item 6) redraws `FieldMap`. Phase 2 edits only this file's shell and leaves the count alone |
| `control_vision/app/frameview.py` | 1 | `#FFFFFF` placeholder text on the black canvas | Phase 4 item 5 (Calibrate field, whose canvas subclasses `FrameView`) |
| `control_vision/app/pages/identity.py` | 1 | `#FFFFFF` robot number on the canvas | Phase 4 item 5 (Robots) |
| `control_vision/ui/components.py` | 1 | `#FFFFFF` on `VisionDestructiveButton`'s red fill | Phase 3 (the danger button becomes transparent with `danger_text`) |

Canvas colours are the same in every theme because the canvas is black in every theme, so the phase 4 PRs take
them from `tokens.DARK` (alliance `red` / `blue`, `review`, `accent`, `text`) and add a named canvas-overlay entry
to `tokens.py` for anything with no token yet. The table is empty after phase 4; from then on the test is the
plain rule "no hex outside `tokens.py`".

### Phase 2: Shell

- **Files:** `control_vision/app/main_window.py` (`_build_shell`, `_build_top_bar`, `NAV_ENTRIES`, the review
  count), `control_vision/ui/icons.py` (new, Lucide `VisionIcon`), `control_vision/ui/shell.py` (new: title bar,
  sidebar items, pills), `control_vision/assets/icons/*`, `licenses/ISC-Lucide.txt`,
  `docs/THIRD_PARTY_NOTICES.md`, `control_vision.spec` (bundle the SVGs).
- **Does:** move to `FluentWindow` + `NavigationInterface` with the groups above, `addItemHeader`, Lucide icons,
  count pills via `InfoBadge`; the window background moves to `FluentWindow.setCustomBackgroundColor(light, dark)`
  with Light's `bg` and the active dark theme's `bg` (Dark or Dim, re-applied when the theme changes), and the
  phase 1 `QMainWindow` QSS rule is removed; merge the top bar into the title bar (breadcrumb, Model and Local only pills,
  search); drop the status bar; keep `Ctrl+1…9`.
- **Done when:** navigation, shortcuts, disabled-until-processed behaviour and tooltips work as today
  (existing tests), and the review count is a pill, not a recoloured row.

#### Phase 2: as built

Where the shell could not follow the text above literally, and why:

- **Pages that don't exist yet.** The sidebar groups name Processing queue, Match results and Field map, which
  phase 4 builds. Until then the Match workflow group keeps "Set up and process" (with the processing queue's
  `list-video` icon) and today's pages; "Current project" leaves the sidebar now, as the Shell notes say, and is
  reached from the breadcrumb's project part (it highlights Projects).
- **Group headers** are a `NavigationItemHeader` subclass (`ui/shell.py` `NavHeader`) added with
  `NavigationInterface.addWidget`, not `addItemHeader`: Fluent's header centres its text in a 30px box in its own
  grey, and the spec wants `text_faint` with 14px above and 4px below. Items are a `NavigationPushButton`
  subclass (`NavItem`) for the same reason (32px rows, token fills, faint icons); Fluent still owns selection and
  the indicator pill.
- **The indicator's slide** is Fluent's (about 500 ms, its own curve), not 200 ms `in_out`; it is off under reduced
  motion. Phase 5 owns the easing.
- **No status bar.** Its three jobs moved: messages are `InfoBar` toasts at the bottom right (`MainWindow.notify`;
  info and success hide at 4 s, errors stay), still in Fluent's InfoBar colours until phase 3 restyles toasts;
  "No project open" and the project file are the breadcrumb and its tooltip (the event name and the project file
  name); processing progress is a 140px inline `ProgressBar` in the title bar, left of the pills, shown only while
  a match processes, plus the neutral count pill on Set up and process.
- **Breadcrumb.** Fluent's `BreadcrumbBar` draws every part in white or black at an opacity (0.79 / 0.61, the
  current part at 1.0) rather than `text_muted` / `text`, and clicking a part drops the parts after it. The window
  rebuilds the parts after a click and uses the click to navigate (project → its page, match → Set up and process).
  The exact token colours wait for phase 3.
- **Rules and `?`** left the title bar: Rules is the sidebar's Reference row and `?` is `F1` / the `?` key.
- **Window background** is `setCustomBackgroundColor(LIGHT.bg, dark.bg)` with `dark` the active palette while Dark
  or Dim shows and Dark's while Light shows (Fluent only knows one dark colour), re-applied on every theme change.
  Mica is turned off so Windows 11 doesn't tint it.
- **Page padding** is 24 / 20 at the sides and top as specified; the bottom stays 16, not 32, because today's
  pages were laid out for 16 at the 800px minimum height. Phase 4 takes 32 with each rebuilt page.
- **Re-styling cost.** A FluentWindow has many more styled widgets than the old QMainWindow, and every
  `app.setStyle`, `app.setStyleSheet`, `setTheme` and `setThemeColor` re-polishes all of them, so `apply_theme`
  and `ui.theme.apply` now skip the calls that would change nothing.
- Shots: `docs/design/phase2/` (1440 × 900, Dark, Dim, Light; `counts-*` shows the review and processing pills
  and the inline progress with illustrative values).

### Phase 3: Components

- **Files:** `control_vision/ui/components.py`, new `control_vision/ui/table.py` (`VisionTableDelegate`, status and
  progress cells), `control_vision/ui/states.py` (empty/loading/error card), `control_vision/app/widgets.py`.
- **Does:** the button variants (primary override, outline, plain, danger), chips, status pills, cards, the table
  delegate with inline progress, KPI tile, empty-state card, callout. Replace `set_badge`/`set_tone` callers.
- **Done when:** a `/preview`-style gallery window (`python -m control_vision --gallery`) shows every component in
  every state in three themes, and screenshots of it are attached to the PR.

#### Phase 3: as built

What exists: `ui/components.py` (the five button variants and the icon button, `FilterChip`, `StatusPill`, `Kbd`,
`VisionCard` with the 44px header, `KpiTile`, `Callout`, `style_input`, `toast`), `ui/table.py`
(`VisionTableDelegate`, `VisionHeaderView`, `style_table`), `ui/states.py` (`EmptyStateCard`, `SkeletonBlock`,
`LoadingState`, `error_callout`), `ui/gallery.py` (`python -m control_vision --gallery`; `--dim` / `--light` open it
in another theme), and the breadcrumb (`ui/shell.py` `VisionBreadcrumbBar`). `theme.set_tone` and
`theme.set_badge` are gone with their `QLabel[tone]` / `QLabel[badge]` rules: every status line is a `Callout` and
every badge a `StatusPill`. Where the text above could not be followed literally, and why:

- **Buttons keep only their own style sheet.** They are the library classes (`PrimaryPushButton`, `PushButton`,
  `TransparentPushButton`, `TransparentToolButton`, `PillPushButton`), but instead of `setCustomStyleSheet` on top
  of Fluent's sheet they leave Fluent's style-sheet manager and carry a ~15-rule token sheet for the active palette
  (`components._set_own_qss`). Fluent's `button.qss` is about 300 rules, and Qt parses a widget's sheet again each
  time it or an ancestor is re-parented: with Fluent's sheet kept, building the main window (~80 buttons) took
  twice as long. `theme.on_restyle` rebuilds these sheets when the palette or the text size changes, and only for
  the Vision components, never for every Fluent widget. Inputs and toasts, which are few, still use
  `setCustomStyleSheet` with a Light half and a half for the active dark palette.
- **The app style is set once, first.** A Fluent button calls `setStyle(QApplication.style())` when it is built,
  and Qt keeps a plain pointer to that style; `apply_theme` replacing the style later left those buttons pointing
  at a deleted one (a crash). `ui.theme.ensure_style()` sets Fusion once, from `apply_theme` or from the first
  component built, whichever comes first.
- **Disabled is not a literal 50% opacity.** QSS has no opacity, so a disabled button's text, fill and edge are each
  at half their alpha and its icon is drawn at 50%.
- **Small status pieces paint themselves.** Status pills, chips, kbd hints, callout fills, KPI and card surfaces
  (`CardWidget.paintEvent` is replaced: flat `surface_1`, a `line` edge, no Fluent hover lift) and `TokenLabel`
  text read `theme.TOKENS` when they draw, so a theme change needs only a repaint.
- **Tone names are kept.** `Callout` tones are the old `info` / `pending` / `success` / `danger` (`pending` draws
  the review tone), so pages and tests keep reading `property("tone")`; `info` is the neutral `surface_2` callout.
- **Page buttons.** `widgets.button()` now returns the component buttons. Its old `success` variant (a green fill)
  is an outline, since status colour never fills a control, and `danger-outline` is the danger button. The
  `QPushButton`s that `MainWindow` builds itself (Set up and process, the review form, Settings) stay plain
  `QPushButton`s styled by the app sheet, which mirrors the same tokens, until phase 4 rebuilds those pages.
- **Tables.** The delegate and header go on the existing `QTableWidget`s (the four result tables in `MainWindow`
  and Projects) with `style_table`, which keeps their resize modes, sizes and sort state; phase 4 moves them to
  models. Import videos' two tables keep the app-sheet look for now: they show video thumbnails and cell widgets
  the delegate does not draw, and phase 4 item 5 rebuilds that page. A checkable cell's box is the accent fill
  with an `accent_ink` check, as Fluent's check box is.
- **Progress.** The inline row bar (140 × 4, value, ETA, done / review / failed colours, "Paused", "—") is the table
  delegate's. The standalone bar is Fluent's `ProgressBar` with the app sheet, as before; the stage list arrives
  with the Processing queue (phase 4 item 1), the one page that uses it.
- **Toasts** are `VisionToast`, an `InfoBar` painted on `surface_2` with a 12px radius and a `line_strong` edge; the
  icon is a `TintedIcon` in the status colour. A `pending` toast hides at 4 s like info and success.
- **Icons added:** `x`, `ban`, `info`, `inbox`, `plus`, `chevron-down`, `chevron-up`, `chevron-right` (Lucide
  0.460.0, the same ISC files and layout as the phase 2 set): rejected and cancelled statuses, the info callout,
  empty states, sorted headers and the breadcrumb separator.
- **The gallery** shows hover and pressed side by side with a `demo` property that the button sheets and painters
  treat like the pointer state. Its spin box is Qt's `QSpinBox` (the one the pages use): Fluent's `SpinBox` lays
  its text field out 1px wide under the offscreen platform, so it would screenshot empty.
- **Empty states** are cards at the top of the area they stand in for (`widgets.EmptyState` wraps
  `EmptyStateCard`). Home still shows "New project" both in its header and in its empty card, and its KPI row
  before there is data; phase 4 item 4 rebuilds Home to the one-primary and no-zeros rules.
- **Build cost.** Even with the lean sheets, a window with ~80 component buttons builds about 30% slower than
  with Qt's bare `QPushButton` (each still carries a small sheet that Qt re-parses on re-parent); `test_modern_ui`
  went from ~13 s to ~19 s. Pages that build many buttons at once should reuse them rather than rebuild.
- Settings: the tracking-method combo no longer sizes the Settings window wider than its dialog.
- Shots: `docs/design/phase3/` (1440 × 900, Dark, Dim, Light): the seven pages, `gallery-*` at 1440 × 900 and
  `gallery-full-*` with every section.

### Phase 4: Screens, in order of use

1. **Processing queue** (new page from "Set up and process" + the run log), with the setup checklist.
2. **Review queue**: video pane, timeline, side list, keyboard flow, the gate.
3. **Match results** + Score and export gate.
4. **Home / Projects** with the wash and the empty state.
5. Calibrate field, Robots, Import videos, Livestream splitter.
6. Cycles and stats, Highlights, Scoring timeline, Field map.
7. Training: Datasets, Models.

One PR per item; each attaches before/after offscreen shots at 1440 × 900 in Dark and Light (the same
`QT_QPA_FONTDIR` offscreen approach used for `docs/design/before/`).

#### Phase 4: as built

Partway through, the priority changed: the app's core job is **a video goes in, the analysis comes out**. Phase 4
therefore built the pages that serve that flow and deferred the rest (listed below). Screenshots (1440 × 900, Dark,
Dim and Light, empty and with sample data, plus the real-clip run) are in `docs/design/phase4/`.

**Analyse video, end to end.**

- `control_vision/analytics/run.py` (Qt-free): `analyze_video(video, AnalysisOptions, …)` decodes the video once
  and per frame runs the ball/robot detector (`detect.detect_batch`, split out of `iter_detections`) into the shot
  engine (`MatchAnalyzer`); about once a second it also runs the CELL detector (`hive.cells_in_frame`, split out of
  `detect_cells`) and reads the FTC Live overlay. `build_report` then gives shots, tips and the robot table, and the
  result adds what a results screen needs: the score and its timeline, every shot with time and flight path. It runs
  over the whole video or a chosen start/end and needs no overlay or match timer: the overlay is looked for in the
  first 20 one-second samples and dropped if absent (phone and practice video), or when no OCR engine is installed.
  `progress(stage, fraction, detail)` and `cancelled()` hooks; `python -m control_vision.analytics.run VIDEO DETECTOR
  [CELL_MODEL]` runs it from a shell.
- **Score.** With the overlay, each alliance's score and its timeline are the overlay's (a running median of 5 drops
  misreads). Without it the score is an *estimate*, labelled as one everywhere it shows: 2 points per made shot
  (the end-state CELL value) and 20 per HIVE tip seen. Tips come only from the overlay, so a phone video shows none
  and says so. LEAVE, PARK, end-game elements and fouls are not seen.
- `control_vision/app/analysis.py`: `AnalysisSettings` (detector, CELL model, image size, frame stride) saved once
  for the app in `analysis.json` under the app config folder (`CONTROL_VISION_CONFIG_DIR` overrides it; tests use
  it), and `AnalysisWorker` (QThread worker, progress / done / failed, cancel). Device is CUDA, then MPS, then CPU.
- **Analyse video page** (`pages/analysis.py`, `AnalyzeVideoPage`, sidebar section "Analyse", Ctrl+3): Choose video
  (any of MP4, MOV, MKV, AVI, M4V, WebM, WMV; added to the project once, by path), Whole video or From/To in
  minutes:seconds, the two models and Frames (every, 2nd, 3rd), the run's `StageList` + progress bar + Cancel, a
  danger `Callout` that says what failed, and a success callout with the last run's score and an Open results action.
- **Match results** shows an analysed video's `AnalysisResultsView` in place of the review-based content: two
  alliance totals, KPI tiles (shots, made with rate, missed, tips), **Score over time** (`ScoreTimeline`: step lines
  in alliance colours, a rug of shots under it, filled = made, ring = missed; click to see the video there), the
  **Shots** table (time, robot, alliance, ball, Made/Missed via the new `made` / `missed` STATUS keys) with **Shot on
  video** beside it (`ShotView`: the frame where the shot lands, its flight drawn on it), **By robot** and **Hive tips**.
- **Field map** shows the analysed video's shots (`ShotView` with all flights on a frame from the middle of the run:
  dot = made landing spot, cross = miss). It opens for an analysed video even without a calibrated, processed match.
- Saved as `analysis/video-<id>.json` in the project folder (`save_result` / `load_result`, versioned); loading the
  video again shows it.
- **Record page** (`pages/record.py`, Ctrl+4): Qt Multimedia (`QMediaDevices`, `QCamera`, `QMediaCaptureSession`,
  `QVideoWidget`, `QMediaRecorder`, MPEG-4/H.264) into the project's `recordings/`; the camera runs only while the page
  is shown. Stop → the file is added to the project and, with "Analyse when I stop", analysed, then Match results
  opens. No camera → an empty state with Check again. Offscreen tests cover no camera, a (fake) camera's card and the
  stop → add → analyse path; the capture itself needs a real camera and was not exercised here (this laptop has none).
- **Real time** (stretch): not built. CPU detection runs at about 0.4 s per frame at 960 px, about 12× slower than
  real time, so a live overlay needs a GPU (or a smaller model) first. Recording then analysing is the path for now.

**On a real labelled clip** (USALATQ Q12 from `score_labels.py`'s labelled set: a 1280 × 720, 29.97 fps, 4:13
livestream clip; detector `biobuzz-0.5.0-s960/best.pt` at 960 px, CELL model `cells-v1/best.pt`), run through the app
offscreen (`AnalyzeVideoPage` → `AnalysisWorker` → saved → Match results), 0:50 to 1:30, which holds both labelled
windows (0:52–1:00 and 1:17–1:28):

| | App | Hand labels |
|---|---|---|
| Score at 1:30 | Red 6, Blue 31, read from the overlay; blue's timeline 0 → 3 (0:55) → 6 (0:56) → 11 (1:00) → 31 (1:29) | (not labelled) |
| Shots | 1: 1:23.3, pollen, **made**, credited to B2 / blue | 2, both by red 27305: 1:22.3 made into the **blue** CELL, 1:23.3 a miss (low confidence) |
| HIVE tips | 1 blue (the overlay's count; its time could not be read from 40 one-second samples) | 1, blue, 1:26.4 |
| Time | 1,199 frames in 487 s on this laptop's CPU (0.41 s per frame, 12 s per second of video) | |

The made shot is found; its alliance follows the CELL it lands in (blue), where the robot that shot it was red, and
the low-confidence miss is not found. These are the engine's known limits, unchanged here. Screenshots:
`docs/design/phase4/real-clip/` (Dark, Dim, Light).

**Video link → download → analyse** (`app/download.py`): `validate_url`, then `yt_dlp.YoutubeDL` (Python API, a
progress hook for percent / speed / ETA and cancel, best ≤ 1080p MP4 merged with the app's FFmpeg setting or the
bundled FFmpeg) in a `DownloadWorker`, into the project's `videos/`; the file is added to the project with its
title, uploader and URL (new `videos.source_*` columns, shown under the score on Match results) and the same
analysis starts (the stage list shows "Downloading video" first). Livestreams (`is_live`, upcoming, post-live) and
playlists are refused before anything downloads; errors are one plain sentence (private/removed, no network,
YouTube's bot check, disk full, sign-in only). yt-dlp 2026.10.26 is a pinned dependency (`requirements.in/.txt`),
listed in the PyInstaller spec, with its Unlicense in `licenses/Unlicense-yt-dlp.txt` and
`docs/THIRD_PARTY_NOTICES.md`. Tests mock `YoutubeDL`: success with progress, cancel, live and playlist refusal, the
bot check, other errors, and a finished download handing off to the analysis and results. A real run through the app
offscreen on a short public YouTube upload (19 s, the earliest YouTube video, not robot footage) downloaded, added the
file with its title, uploader and link, analysed 284 frames in 118 s and opened Match results (no shots, as expected):
`docs/design/phase4/link-download/`. The video itself is not committed.

**GPU.** `analytics.run.pick_device` uses CUDA GPU 0 in half precision when `torch.cuda.is_available()`, then
Apple's MPS, then the CPU; `describe_device` gives the Models card its line ("Using GPU: NVIDIA GeForce RTX 4050
Laptop GPU" / "Using CPU (slower)"), asked after the page first paints, and the result records it. The same Q12
0:50-1:30 window (1,199 frames):

| | Time | Per second of video |
|---|---|---|
| CPU (`.venv`, torch 2.15.0+cpu), through the app | 487 s | 12.2 s |
| GPU (`train-gpu-venv`, torch 2.15.0+cu132, RTX 4050 Laptop), pipeline only | 39.5 s | 1.0 s |
| GPU, through the app offscreen | 79 s | 2.0 s |

Same score, shots and tips on both. The in-app GPU run is slower than the bare pipeline: the UI thread shares the
GIL with the worker (progress signals, repaints, the offscreen script's polling); not investigated further here.
**Packaging follow-up:** the packaged exe stays CPU-only in this PR. CUDA torch's libraries are about 3.0 GB against
0.33 GB for the CPU build, so a GPU build would add roughly 2.6 GB to the bundle; it wants its own download or an
optional add-on. `docs/USER_GUIDE.md` "Use the GPU" says how to run from source with CUDA torch.

**Merged with the brand pass** (`claude/ui-brand-pass`, merge commit, no rebase). Conflicts and how both were kept:
`ui/tokens.py` (the brand pass's readable/form widths plus Phase 4's `page_pad_bottom` 32), `pages/home.py` (the
brand pass's accent KPI cards inside Phase 4's row that hides until there is data; Phase 4's header buttons),
`main_window.py` (both sets of imports; the brand pass's Settings page replaces Phase 4's rebuilt one; the brand
pass's page column and wash with Phase 4's header actions beside the title, and the 32 px bottom padding;
`_show_processing` freezes the wash and toggles Cancel). Match results opts into the wash (`page.overview`); Analyse
video, Field map and Record keep to the readable width (`page.readable`). Labels follow the brand pass's plain words
(file names in tooltips; "How many frames").

**The Phase 4 pages that support it.** Processing queue (queue table with status chips, setup checklist, the stage
list), Match results (review-based), Field map page; minimum window 1100 × 700 (800 × 600 since "Responsive"); page bottom padding 32; the last 20
hex colours out of `main_window.py` (`HEX_PENDING` is empty); canvas colours from `tokens.DARK`; Import videos' two
tables on the delegate; every `QPushButton` / `QGroupBox` / `QDialogButtonBox` `MainWindow` built itself replaced by
components; Home's second New project button hidden while the empty state shows it, KPI row hidden until there is data.

**Where the text above could not be followed literally, and why.**

- The page header sentence replaced the old "file · match" context line, so the match name lives in the breadcrumb.
- Robots in an analysis are named R1, R2, B1, B2 (alliance by bumper colour, in order of first sighting): the engine
  does not read team numbers. Shot alliance comes from the CELL a flight ends in (robots shoot at their own CELL in 95%
  of labelled made shots), so a robot scoring in the other alliance's CELL is credited to that alliance.
- Shot paths are drawn in video pixels on a video frame, not on the top-down field: the analysis needs no
  calibration, and mapping flights through the field homography would put balls in the air at the wrong place.
- `QTest.qWait` holds the GIL, which starves a Python worker thread; tests and the offscreen screenshot script wait
  with `processEvents()` + `time.sleep()`. The app's own event loop (`app.exec()`) releases it, so the app is unaffected.
- Window build time went from about 0.6–0.85 s (Phase 3) to about 1.0–1.2 s with the new pages; no widget leak was
  found. Not optimised in this phase.

**Deferred** (not serving the video-in, analysis-out flow, or out of focus):

- Review queue's video pane, event timeline and side list (only the C / X / N keys, the progress line and the gate
  were built); Score and export beyond the gate.
- Home / Projects wash and motion (Phase 5, and the brand pass); restyles of Calibrate field, Robots, Livestream
  splitter, Cycles and stats, Highlights, Scoring timeline; Datasets and Models pages.
- Livestreams: automatic livestream clipping and downloading live streams (the splitter keeps working; the Video
  link download takes uploaded videos only).
- Live detections and score while recording; HIVE tips without the score overlay (e.g. from CELL fill, `hive.py`);
  shots on the top-down field; robot-to-team mapping for an analysis; batch analysis of several videos from the queue.

### Phase 5: The wash and motion

- **Files:** `control_vision/ui/wash.py` (new `WashLayer`), `control_vision/ui/motion.py` (curves, reduced-motion
  detection, the shared animation helpers).
- **Does:** the wash on overview pages with cached glows, drift rules and the rise; nav indicator easing; the
  crossfade for changed scores.
- **Done when:** drifting costs under 1% CPU (measured, in the PR); drift stops while processing, when the
  window is inactive, and under reduced motion (tests drive the conditions); a short screen recording in the PR.

### Brand pass: as built

A pass between Phase 3 and Phase 4 for type, the mark, the wash, readable widths and an optional account. Where it
differs from the spec above:

- **Type.** Inter reaches every widget, Fluent's included: `ui/theme.apply_font_families()` sets qfluentwidgets'
  font families (not saved to its config) before the window is built, and lazily restyles only what is visible.
  The text-size presets became **Settings › Appearance › Font** ("Inter (Control Scout)" first, then the installed
  families) and **Text size** (11-18 px, default 13) with a live preview and "Reset to Control Scout defaults".
  Saved per computer as `appearance/font_family` and `appearance/body_px`; an old `appearance/text_size` preset is
  read once as its px. Space Grotesk (numbers) and JetBrains Mono (code) do not follow the picker.
- **The mark** (`ui/brand.py`) replaces the wash-coloured tile: a heavy ring with a gap at 1 o'clock and an
  off-centre pupil (a lens), no tile, white on Dark and Dim, `LIGHT.text` on Light. A glint is drawn from 32 px up.
  The app icon is the Control family's app tile, the one Control Scout's v8 icon, Control Point and Control Scope
  share: a rounded Dark tile with the wash's three glows along the top edge (slate `#44587f`, dusk violet
  `#4a4462`, mauve `#6e5076`, faded out by 92% of its height) and the mark in soft white (`#ffffff` to `#dcd9e8`)
  over a soft shadow (`assets/brand/control-vision.ico`, 16-256 px, built by `scripts/make_brand_icons.py` from
  `brand.icon_image`; the window and taskbar draw the same tile). It reads on light and dark taskbars.
- **The wash** (`ui/wash.py`, `WashLayer`) is Phase 5's, built early for Home, Projects and Models; a page opts in
  with `ui.page.overview(widget)`. Differences from the spec: the glow layer starts at the band's top with a 10%
  side overhang (Scout's -50% top left too little colour in a 760 px band), drift runs at **15 fps** (the spec
  allows 30; 15 is indistinguishable at this speed), and glows render at 0.33 scale into a cached opaque frame that
  is redrawn only where no card covers it. While processing or when the window is inactive it freezes where it is;
  under reduced motion it shows the 0% frame with no rise. There is no scroll-past rule: the page header doesn't
  scroll. **Cost:** about 10-15% of one core while drifting at 1440 × 900 (~1% of this 16-thread machine,
  noisy), 0% when frozen.
- **Colour.** Home's first KPI (videos) uses the accent; KPI tiles carry their icons.
- **Readable widths** (`ui/page.py`): `readable(widget)` caps a page column at `SIZE["readable"]` (1280); the
  New project form at `SIZE["form"]` (760) with 560 px fields and labels sized to content; the steps card is a
  compact 220 px. Applied to New project, Datasets, Settings tabs and Rules; the other setup pages are Phase 4's.
- **New project date** was a year ahead: `QDateEdit` took a mouse-wheel notch on the unfocused year section.
  `DateField` ignores the wheel unless focused and resets to today on the day section.
- **Plain words.** Settings and New project use sentence-case plain labels ("Detector model", "FFmpeg (leave blank
  to use the one on this computer)"); file names, model types and flags moved to tooltips. Saved keys unchanged.
- **Account.** The title bar "Local only" pill now shows account state (username and initials when signed in) and
  opens Settings › Account. A first-run welcome (mark, wash, one line, two buttons) shows once. The sign-in
  contract is `docs/SCOUT_SIGN_IN.md`; Control Scout does not serve it yet, so the button says so and nothing else
  changes. The Settings window is 780 px wide.
- **Settings file.** `CONTROL_VISION_SETTINGS=<path.ini>` points the app's settings at an INI file (tests, shots);
  otherwise the registry as before.
- Shots: `docs/design/brand/` (Dark, Dim, Light).

### Simple flow

The owner: the app was too hard to use, "and like calibrate and stuff it should be very easy to do". The main
path is now a video in, the analysis out, with nothing to set up first. Screenshots: `docs/design/simple-flow/`.

- **Home**'s one primary is **Analyse a video** (rightmost; New project is an outline beside it). It opens Analyse
  video.
- **Analyse video** shows three equal ways in, side by side (stacked below about 700 px): **Choose a file** (a
  video file can also be dropped anywhere on the page), **Paste a link** (Download and analyse) and **Record**.
  Once a video is chosen, one confirm row shows its name and length, an optional **Only part of it** (From / to)
  and the one **Analyse** button. Then the stages and progress, then Match results. The models sit folded under
  **Analysis settings**; that card opens by itself only when something must be set (no ball and robot model).
- **No project first.** With no project open, the first video makes one: named after the video's title or file
  name, in `Documents/Control Vision/<name>` (a number is added when the name or folder is taken), with a toast
  ("Made a project for this video: … Rename it any time in Projects."). Later videos go into the open project.
  A link downloaded with no project open lands in `Documents/Control Vision/Downloaded videos` first.
- **Calibration is optional and never a blocker.** The main path never says "Needs calibration". Field map offers
  it: "Want shots on the top-down field? Mark the 4 field corners." The app first looks for the corners itself
  (`analytics/field_corners.py`: the grey field mat as the largest convex four-sided shape, not touching the frame
  edges) and shows them for one click, **Looks right**, with each dot draggable and **Mark them myself**. When it
  finds nothing it goes straight to four clicks: a drawn field shows corners 1–4 in order (far left, far right,
  near right, near left, the camera's side at the bottom) with the next one highlighted, and **Undo**, **Start
  over** and **Cancel**. Saved corners become the video's calibration (the zones are kept) and Field map adds
  **On the field**: where each shot was taken from, from above. The floor is what is mapped, so a ball high above
  it (near a raised goal) cannot be placed; the card says how many were placed. On the Q12 frame the corner
  finder fails (people stand on the near edge), so four clicks it is; on a clear view it finds them.
- **Advanced.** Import videos, Livestream splitter, Calibrate field, Robots, Processing queue, Review queue, Scoring
  timeline, Cycles and stats, Highlights, Score and export, Datasets and Models are under one sidebar row,
  **Advanced** (a chevron, never selected), closed by default; opening or closing it is remembered
  (`sidebar/advanced_open`). A link or shortcut to an expert page opens the group for that window so its row shows.
  Every page is still reachable; `Ctrl+1…9` follow the rows (Home … BIOBUZZ rules, then Import videos and
  Livestream splitter).
- Import videos' link box hands the link to Analyse video's download instead of saying it is not available; its
  "To import" list is as tall as its rows (up to eight) and the empty line is short and centred.
- Plain words on the main path: no "holdout", "camera view", "manifest" or "mAP" (Home says **Model accuracy**,
  "on test videos"); Match results' empty states all lead to **Analyse a video**.
- **No first-run model step when a model is on the computer** (`app/model_finder.py`). Before asking, the app looks
  at `CONTROL_VISION_MODEL` / `CONTROL_VISION_CELL_MODEL`, the user's own choice, any `.pt` in
  `%LOCALAPPDATA%/Control Vision/models`, and in a developer checkout the highest-version
  `detector-v4/runs-v*/**/weights/best.pt` (by version number, so 0.10 beats 0.9) and
  `analytics-v1/cell_runs/cells-v1/weights/best.pt` in a folder above the code. The first found is used:
  "Using model: <run name> (found automatically)" with **Change**, and the title bar's model pill names it. With
  none found, one row replaces the settings card: "Control Vision needs its detection models (25 MB, one-time
  download). [Download] [Choose my own…]". Tests never search a real checkout or models folder (a temporary one
  under the unittest runner).
- **Download** (only after that click) fetches the models not found locally from `config/model_download.json`
  (`control-vision-detector-v0.9.0.pt`, 19,191,066 bytes, from the detector-v0.9.0 release, and
  `control-vision-cells-v1.pt`, 5,527,642 bytes, from the v0.5.0 release, each with its sha256) into the models folder, off the UI thread, with a progress bar on the row
  and **Cancel**. A file is written as `.part`, checked against its size and sha256, and deleted on a mismatch, an
  error or a cancel; the row then says why, in the danger tone, with **Try again**. **Choose my own…** copies a
  file into the models folder (a `best.pt` is named after its run; the same file is not copied twice). Either
  way the analysis or download the user started carries on.
- A first-time user, with a model on the computer, analyses a video in three clicks: Analyse a video, Choose a file
  (then pick it), Analyse.

### Robots: alliance only, numbers optional

The owner: "I just need to know which 2 robots are red alliance and which 2 robots are blue alliance… just have
robot 1, 2, 3, and 4… take a picture of that and show them, and then the user can tell you which number it is".

- Labels come from the bumper alliance the pipeline already assigns (slots R1, R2, B1, B2): **Red 1, Red 2, Blue 1,
  Blue 2**, with the alliance dot, everywhere on the main path (`app/robots.py`). A video showing one alliance only
  is a practice video: **Robot 1, Robot 2** in that colour. Slots the video never filled are not robots. Nothing
  blocks or warns about unknown team numbers, and nothing on the main path reads them by OCR.
- **Robot cards** on Match results (`app/pages/robot_cards.py`), 4 / 2 / 1 across: a snapshot of the robot from the
  frame where it is largest and sharpest (box area × Laplacian focus, padded so the bumpers show; collected during
  the analysis by `analytics/snapshots.py` from a pool of 24 candidates, then the best plus up to three alternates
  at least 1.5 s apart, stored in the result as small JPEGs), ‹ › to flick through them, the label, a one-click
  **Red / Blue** toggle and **Team number (optional)**.
- What the user sets is saved beside the result, `analysis/video-<id>-robots.json`, so it survives re-analysing
  the same video. `apply_robot_info` gives the result as shown: a fixed robot's shots follow it to the other
  alliance and the estimated score and timeline are recomputed (a score read from the overlay stays as read; tips
  keep the overlay's alliance). With a team number the label reads **Red 1 · 27305** in the shot and robot
  tables, the shot caption, Field map's robots line and the CSV export (**Export CSV**: `<video>-shots.csv` and
  `<video>-robots.csv`).
- Above the cards: what was found ("2 red robots, 2 blue robots", "1 red robot, 1 blue robot"). When it is not two
  of each, the note says that is fine for a practice video and to use Red or Blue on a card if a colour is wrong.

### Shot fixes

Everything is automatic and the user only adjusts (the owner, 2026-12-02). The shot finder is right most of the time
but not always (USALATQ Q12: a made shot credited to the CELL's alliance, not the red robot that shot it), so a
wrong shot is fixed where it is seen, on Match results, in one click.

- **Under "Shot on video"**, once a shot is chosen: "Wrong?", then **Made** and **Missed** (the current one is
  disabled), a **Shot by** list (every seen robot by its label, and **Robot not seen**), and **Undo my fix** once
  it was changed (the label then reads "Fixed by you."). Keys on the shots table: **M**, **X**, **U**.
- **Shown everywhere.** The Result cell reads "Made · fixed", with a tooltip of what the analysis found. Counts,
  the by-robot table (shots, made, missed, accuracy recounted from the shots), an estimated score and its timeline,
  Field map and the CSV export use the fixed shots; a score read from the overlay stays as read. The score card's
  note says how many shots were fixed. The chosen shot stays chosen after a fix.
- **Saved** beside the result, `analysis/video-<id>-shots.json` (`app/shot_fixes.py`), keyed by the shot's start
  time to 0.01 s, so a re-analysis that finds the same shot keeps the fix; one that finds it at another time drops
  it. Fixes are applied after the robot cards' alliance fixes (`MainWindow.shown_analysis`). The saved result
  never changes. A fixed robot that the result doesn't have is ignored.
- Not built: adding a shot the analysis missed, deleting a false one, and fixing a tip.

### Responsive

The owner ran the brand-pass build in a small window (about 520 × 560, compact sidebar) and everything clipped or
overlapped: the wordmark under the model pill, the search over the settings button, cut-off buttons ("New proje"),
four KPI tiles squeezed into one row, clipped filter labels and project cards as fixed black tiles with a sideways
scroll. What changed:

- **Minimum window 800 × 600.** 800 is the narrowest width at which the video pages (Processing queue, Calibrate,
  Robots) still show a usable frame with their controls, and the long-standing smallest desktop size (SVGA)
  that projectors and old laptops fall back to; 600 leaves 552 px under the title bar. Below 1100 the sidebar is
  compact (48 px), so the page gets 704 px at the minimum. Measured offscreen with a project open, the layouts held the
  window at about 1270 × 880 or more before: the page stack's minimum was the largest of all 22 pages, hidden ones included. Now a
  hidden page's size policy is Ignored, so the stack's minimum is the shown page's.
- **Pages scroll down, never sideways.** The page stack sits in one vertical scroll area (`page_scroll`, no
  horizontal bar). Every page fits 704 px; a page taller than the window scrolls as a whole instead of squashing
  its tables.
- **Layouts** (`ui/responsive.py`), all with height-for-width:
  - `FlowLayout`: buttons, chips and filters at their natural width, wrapping to a new line. A button is never
    narrower than its text.
  - `ReflowLayout`: side by side while every item fits at its minimum (or, for a `whole` item, its natural width),
    else stacked. Used for page headers (actions move under the sentence), heading-plus-filters rows (filters move
    under the heading), the queue's setup column and preview (`row_width=296`: exactly 296 px in a row, full width
    stacked), import list and preview, results tables and map, and the Analyse video cards.
  - `GridFlowLayout`: equal tiles in as many columns as fit. KPI rows go 4 → 2 → 1 (Home 200 px tiles, Match
    results and Analyse 180 px); robot cards 4 → 2 → 1; project cards any count up to 3 at 240 px or more.
  - `ElidedLabel` and `TokenLabel(elide=True)`: one line ending in "…" with the full text as a tooltip, for card
    counts, project-card lines and the stream name, instead of clipping mid-word.
- **Title bar** collapses in a fixed order until its parts fit without overlapping (`VisionTitleBar.fit`): the
  wordmark hides (the mark stays), then the search field becomes a search button (it opens Projects with its search
  focused; Ctrl+K does the same), then the Model and account pills become dots (`TitlePill.set_compact`) whose
  tooltips carry their words. The breadcrumb hides its leading parts behind "…" (Fluent's own). At 1440 × 900 it
  is as before; at 1024 × 700 the wordmark is hidden; at 800 × 600 the search is a button too.
- **Project cards** keep a 16:9 thumbnail (the video still, or the canvas colour with the name) at whatever width
  the column gives them (`widgets.Thumbnail`, at least 160 px); the grid reflows instead of scrolling sideways.
- **Forms.** Settings rows put a long label above its field when the window is narrow (`WrapLongRows`); the
  Settings window opens at 780 × 720 or the screen's size less 32 px, whichever is smaller. The review card's
  fields wrap as label-over-field groups.
- **Test:** `tests/test_responsive.py` builds the window with a project at 800 × 600 and 1440 × 900 and checks, on
  Home, Projects, New project, Analyse video, Match results, Field map, Record, Settings, the queue and the setup
  pages, that no visible button is narrower than its text, nothing reaches past the page's right edge, no inner
  scroll area needs a sideways scroll, and the title bar's parts don't overlap or stick out; plus the collapse order,
  KPI 4/2/1 and 16:9 cards.
- Shots: `docs/design/responsive/` (Dark) at 800 × 600, 1024 × 700 and 1440 × 900, with sample data, and the
  Settings window at 780 × 720 and 600 × 540.
- **Not changed:** tables keep their own sideways scroll and elide cells (Qt's own "…") when a column is narrow;
  the Livestream splitter, Calibrate and Robots video panes have a 320 × 180 / 400 × 225 minimum.


**Match results' tables** (2026-12-07). Header cells used Stretch, so every column got the same width and, on a
narrow window, short ones and long ones alike were cut to "…" ("Allia…", "Accu…", "Shots since la…", "Mi…").
`fit_card_to_table` (`app/pages/analysis.py`) now measures each column (header text + 24 px of padding, or its
widest cell) and gives the card that minimum width, so the cards stack instead of squeezing; `_ColumnFitter` keeps
each column at its need and shares spare width in proportion. A card asks for at most 640 px (`MAX_CARD_MIN`), the
page column of an 800 × 600 window, so even the largest text size never pushes the page sideways (the table
scrolls inside its card instead). Shots in `docs/design/results-tables/`; `tests/test_results_tables.py`.

### Not in scope

Packaging, Tauri, any change to analysis, scoring or exports. The UI never invents data; this spec doesn't
change that.
