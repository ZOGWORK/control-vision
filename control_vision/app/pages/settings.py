"""Settings, in plain words (docs/DESIGN.md "Brand pass: as built").

Four groups, each a short form whose labels are only as wide as they need to be and whose fields stop at
``tokens.SIZE["form_field"]``: Appearance (theme, font, text size, motion; saved for this computer), Account (the
optional Control Scout account), Processing (saved with the open project, under the same keys as before), and
Keyboard shortcuts. Technical detail lives in tooltips and the faint help lines, not in the labels.

``build(window)`` makes the page and puts its controls on ``window`` under the names ``MainWindow`` has always used
(``theme_combo``, ``model_path_edit``...), plus ``font_combo``, ``text_size_slider`` and ``account_section``.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QSizePolicy, QSlider, QVBoxLayout, QWidget)

from control_vision.app.pages.account import AccountSection
from control_vision.ui import components, tokens
from control_vision.ui import theme as ui_theme

FIELD = tokens.SIZE["form_field"]
PREVIEW_TEXT = "Q-14 · Red 1001 scored 3 cycles in TeleOp, 0:42 left"
TRACKING_MODES = (
    ("Detector model (recommended)", "yolo",
     "Finds robots with the trained YOLO11 detector model below. Use this for scoring."),
    ("Follow robots I mark (no model)", "seeded_optical_flow",
     "Seeded optical flow: follows robots you click on. A preview only; not accurate enough for scoring."),
)


def font_families() -> list[str]:
    """The font picker's families after Inter: what this computer has, without vertical (@) and duplicate names."""
    seen, families = {tokens.FONT_UI}, []
    for family in QFontDatabase.families():
        if family.startswith("@") or family in seen or QFontDatabase.isPrivateFamily(family):
            continue
        seen.add(family)
        families.append(family)
    return families


def _form(box: QGroupBox) -> QFormLayout:
    form = QFormLayout(box)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    # A narrow dialog puts a long label above its field instead of clipping the row (docs/DESIGN.md "Responsive").
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(10)
    form.setContentsMargins(16, 16, 16, 16)
    return form


def _field(widget: QWidget) -> QWidget:
    widget.setMaximumWidth(FIELD)
    return widget


def _help(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "muted")
    label.setWordWrap(True)
    label.setMaximumWidth(FIELD)
    return label


def _path_row(edit: QLineEdit, browse) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(edit, 1)
    layout.addWidget(browse)
    return _field(row)


def _labelled(text: str, buddy: QWidget, tooltip: str = "") -> QLabel:
    label = QLabel(text)
    label.setBuddy(buddy)
    if tooltip:
        label.setToolTip(tooltip)
        buddy.setToolTip(tooltip)
    return label


def build(window, shortcuts_html: str = "") -> QWidget:
    page = QWidget()
    page.setObjectName("Page")
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 8, 0)
    outer.setSpacing(16)

    # ---- Appearance (this computer) ----
    appearance = QGroupBox("Appearance")
    form = _form(appearance)
    window.theme_combo = QComboBox()
    for text, mode in (("Light", "light"), ("Dim", "dim"), ("Dark", "dark"), ("Match Windows", "system")):
        window.theme_combo.addItem(text, mode)
    window.theme_combo.setCurrentIndex(max(0, window.theme_combo.findData(window._theme_mode)))
    window.theme_combo.setAccessibleName("Theme")
    form.addRow(_labelled("&Theme", _field(window.theme_combo)), window.theme_combo)

    window.font_combo = QComboBox()
    window.font_combo.addItem(tokens.SCOUT_FONT_LABEL, tokens.FONT_UI)
    for family in font_families():
        window.font_combo.addItem(family, family)
    window.font_combo.setMaxVisibleItems(18)
    window.font_combo.setAccessibleName("Font")
    index = window.font_combo.findData(window._font_family)
    window.font_combo.setCurrentIndex(max(0, index))
    form.addRow(_labelled("&Font", _field(window.font_combo),
                          "The font for everything you read. Scores and big numbers keep Space Grotesk, and match "
                          "codes keep JetBrains Mono."), window.font_combo)

    size_row = QWidget()
    size_layout = QHBoxLayout(size_row)
    size_layout.setContentsMargins(0, 0, 0, 0)
    size_layout.setSpacing(12)
    window.text_size_slider = QSlider(Qt.Orientation.Horizontal)
    window.text_size_slider.setRange(*tokens.BODY_PX_RANGE)
    window.text_size_slider.setPageStep(1)
    window.text_size_slider.setTracking(False)   # apply on release; the preview follows the drag
    window.text_size_slider.setValue(window._body_px)
    window.text_size_slider.setAccessibleName("Text size in pixels")
    window.text_size_slider.setMaximumWidth(280)
    window.text_size_value = QLabel(f"{window._body_px} px")
    window.text_size_value.setMinimumWidth(48)
    size_layout.addWidget(window.text_size_slider, 1)
    size_layout.addWidget(window.text_size_value)
    size_layout.addStretch(1)
    form.addRow(_labelled("Te&xt size", window.text_size_slider,
                          "The size of body text, 11 to 18 px. Titles, labels and numbers grow with it."),
                _field(size_row))

    window.font_preview = QLabel(PREVIEW_TEXT)
    window.font_preview.setAccessibleName("Font preview")
    window.font_preview.setMaximumWidth(FIELD)
    window.font_preview.setWordWrap(True)
    form.addRow(_labelled("Preview", window.font_preview), window.font_preview)
    window.font_reset_btn = components.make_button("Reset to Control Scout defaults", "link", size="sm")
    window.font_reset_btn.setToolTip(f"{tokens.FONT_UI}, {tokens.BODY_PX} px")
    reset_row = QHBoxLayout()
    reset_row.setContentsMargins(0, 0, 0, 0)
    reset_row.addWidget(window.font_reset_btn)
    reset_row.addStretch(1)
    form.addRow("", reset_row)

    window.motion_combo = QComboBox()
    for text, motion in (("Match Windows", "system"), ("Reduce", "reduce"), ("Full", "full")):
        window.motion_combo.addItem(text, motion)
    window.motion_combo.setCurrentIndex(max(0, window.motion_combo.findData(window._motion)))
    window.motion_combo.setAccessibleName("Motion")
    form.addRow(_labelled("&Motion", _field(window.motion_combo),
                          "Match Windows follows its \"Show animations\" setting. Reduce stops the colour drift "
                          "and other movement."), window.motion_combo)
    form.addRow("", _help("Saved for this computer, not with the project."))
    outer.addWidget(appearance)

    # ---- Account (optional) ----
    account_box = QGroupBox("Account")
    account_layout = QVBoxLayout(account_box)
    account_layout.setContentsMargins(16, 16, 16, 16)
    window.account_section = AccountSection(window.account)
    window.account_section.setMaximumWidth(FIELD + 120)
    account_layout.addWidget(window.account_section)
    outer.addWidget(account_box)

    # ---- Processing (saved with the open project; same keys as before) ----
    processing = QGroupBox("Processing")
    form = _form(processing)
    window.tracking_mode = QComboBox()
    for text, mode, tip in TRACKING_MODES:
        window.tracking_mode.addItem(text, mode)
        window.tracking_mode.setItemData(window.tracking_mode.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
    window.tracking_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    window.tracking_mode.setMinimumContentsLength(24)
    window.tracking_mode.setAccessibleName("How robots are found")
    form.addRow(_labelled("How robots are found", _field(window.tracking_mode),
                          "Detector model: the trained YOLO11 detector (recommended). Follow robots I mark: "
                          "seeded optical flow, a preview only."), window.tracking_mode)

    window.model_path_edit, window.reid_path_edit, window.ffmpeg_path_edit = QLineEdit(), QLineEdit(), QLineEdit()
    window.model_browse_btn = components.make_button("Browse…")
    window.reid_browse_btn = components.make_button("Browse…")
    window.ffmpeg_browse_btn = components.make_button("Browse…")
    window.model_path_edit.setAccessibleName("Detector model")
    window.reid_path_edit.setAccessibleName("Robot re-identification model (optional)")
    window.ffmpeg_path_edit.setAccessibleName("FFmpeg")
    window.reid_path_edit.setPlaceholderText("Optional")
    window.ffmpeg_path_edit.setPlaceholderText("Use the one on this computer")
    form.addRow(_labelled("Detector model", window.model_path_edit,
                          "A YOLO11n model exported to ONNX (.onnx), trained to find this game's robots."),
                _path_row(window.model_path_edit, window.model_browse_btn))
    form.addRow(_labelled("Robot re-identification model (optional)", window.reid_path_edit,
                          "A local ReID embedding model (ONNX), or a compatible YOLO .pt, that helps tell robots "
                          "apart after they cross. Blank: robots are followed by motion and overlap only."),
                _path_row(window.reid_path_edit, window.reid_browse_btn))
    form.addRow(_labelled("FFmpeg (leave blank to use the one on this computer)", window.ffmpeg_path_edit,
                          "FFmpeg cuts highlight clips. Blank uses ffmpeg on PATH, or the copy that comes with "
                          "Control Vision."), _path_row(window.ffmpeg_path_edit, window.ffmpeg_browse_btn))
    window.confidence_spin = QDoubleSpinBox()
    window.confidence_spin.setRange(0.05, 0.95)
    window.confidence_spin.setSingleStep(0.05)
    window.confidence_spin.setValue(0.25)
    window.confidence_spin.setAccessibleName("Minimum detection confidence")
    window.confidence_spin.setMaximumWidth(120)
    form.addRow(_labelled("Minimum confidence", window.confidence_spin,
                          "Detections the model is less sure of than this are ignored (0.05 to 0.95). 0.25 suits "
                          "most matches."), window.confidence_spin)
    window.settings_save_btn = components.make_button("Save", "primary")
    window.settings_save_btn.setAccessibleName("Save processing settings")
    save_row = QHBoxLayout()
    save_row.setContentsMargins(0, 0, 0, 0)
    save_row.addWidget(window.settings_save_btn)
    save_row.addStretch(1)
    form.addRow("", _help("Saved with the open project, with the sample rate from Set up and process."))
    form.addRow("", save_row)
    outer.addWidget(processing)

    # ---- Models and shortcuts ----
    models = QGroupBox("Models")
    models_layout = QVBoxLayout(models)
    models_layout.setContentsMargins(16, 16, 16, 16)
    models_layout.addWidget(_help(f"The list of model versions is kept in {window.model_store.file}."))
    outer.addWidget(models)
    shortcuts = QGroupBox("Keyboard shortcuts")
    shortcuts_layout = QVBoxLayout(shortcuts)
    shortcuts_layout.setContentsMargins(16, 16, 16, 16)
    shortcuts_label = QLabel(shortcuts_html)
    shortcuts_label.setTextFormat(Qt.TextFormat.RichText)
    shortcuts_layout.addWidget(shortcuts_label)
    outer.addWidget(shortcuts)
    outer.addStretch(1)
    for box in (appearance, account_box, processing, models, shortcuts):
        box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
    refresh_preview(window)
    return page


def refresh_preview(window, px: int | None = None, family: str | None = None) -> None:
    """Show the preview line in ``family`` at ``px`` (default: what is applied now)."""
    px = px if px is not None else window._body_px
    family = family if family is not None else window._font_family
    old = ui_theme.ui_family()
    ui_theme.set_ui_family(family)
    font = ui_theme.font("body", px / tokens.BODY_PX)
    ui_theme.set_ui_family(old)
    window.font_preview.setFont(font)
    window.text_size_value.setText(f"{px} px")

