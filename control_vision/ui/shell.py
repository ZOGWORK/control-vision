"""The window shell's own widgets (docs/DESIGN.md "Title bar" and "Sidebar navigation").

``MainWindow`` is a qfluentwidgets ``FluentWindow``; this module holds the few pieces it customises:

- ``VisionTitleBar``: Fluent's 48px title bar on ``surface_1`` with a hairline below, carrying the mark and the
  wordmark on the left (the breadcrumb, pills and search are inserted by the window).
- ``NavItem`` and ``NavHeader``: ``NavigationInterface`` items and group headers drawn from the active palette
  (32px rows, 18px icons in ``text_faint``, ink fills, Fluent's own 3 x 16 indicator pill in the accent).
- ``TitlePill``: the outlined status pills in the title bar (Model, Local only).
- ``count_badge``: the sidebar count pill, an ``InfoBadge`` styled per the spec.
- ``VisionBreadcrumbBar``: the title bar's breadcrumb, its parts muted and the current one in text 500.

Every colour is read from ``control_vision.ui.theme.TOKENS`` when the widget paints, so a theme change only needs a
repaint. Nothing here holds a hex.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget
from qfluentwidgets import (BreadcrumbBar, InfoBadge, InfoBadgePosition, NavigationItemHeader, NavigationPushButton,
                            setCustomStyleSheet)
from qfluentwidgets.components.navigation.breadcrumb import BreadcrumbItem
from qfluentwidgets.window.fluent_window import FluentTitleBar

from control_vision.ui import brand, theme, tokens
from control_vision.ui.icons import VisionIcon

NAV_ITEM_HEIGHT = tokens.SIZE["nav_item"]
NAV_ICON = tokens.SIZE["icon_nav"]
TITLE_BAR_HEIGHT = tokens.SIZE["title_bar"]
MARK_SIZE = 22


def _qcolor(colour: str) -> QColor:
    """A ``QColor`` for a token: rgba() tokens become the solid ink mix, as ``QColor`` cannot parse them."""
    if colour.startswith("rgba("):
        return QColor(theme.solid(theme.TOKENS, colour))
    return QColor(colour)


def mark_pixmap(size: int = MARK_SIZE, ratio: float = 1.0) -> QPixmap:
    """The Control Vision mark (``ui/brand.py``) for the active theme: solid white on Dark and Dim, near-black on
    Light, no tile."""
    return brand.mark_pixmap(size, ratio, brand.mark_colour(theme.TOKENS.name))


class VisionTitleBar(FluentTitleBar):
    """Fluent's title bar, painted on ``surface_1`` with a hairline below, with the mark and the wordmark.

    Fluent's own icon and title labels are hidden (the window title still names the window for the OS); the mark
    and wordmark sit in a block as wide as the expanded sidebar, so the breadcrumb lines up with the page."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedHeight(TITLE_BAR_HEIGHT)
        self.iconLabel.hide()
        self.titleLabel.hide()
        self.brand = QWidget(self)
        self.brand.setObjectName("TitleBrand")
        self.brand.setFixedWidth(tokens.SIZE["sidebar"])
        brand_layout = QHBoxLayout(self.brand)
        # The mark centres over the 48px compact sidebar: (48 - 22) / 2 = 13.
        brand_layout.setContentsMargins((tokens.SIZE["sidebar_compact"] - MARK_SIZE) // 2, 0, 0, 0)
        brand_layout.setSpacing(10)
        self.mark = QLabel(self.brand)
        self.mark.setFixedSize(MARK_SIZE, MARK_SIZE)
        self.mark.setAccessibleName("Control Vision")
        self.wordmark = QLabel("Control Vision", self.brand)
        self.wordmark.setObjectName("Wordmark")
        brand_layout.addWidget(self.mark)
        brand_layout.addWidget(self.wordmark)
        brand_layout.addStretch(1)
        self.hBoxLayout.insertWidget(2, self.brand, 0, Qt.AlignmentFlag.AlignVCenter)
        self.refresh()

    def refresh(self):
        """Re-read the palette and the text size (fonts, mark)."""
        ratio = self.devicePixelRatioF() if self.isVisible() else 2.0
        self.mark.setPixmap(mark_pixmap(MARK_SIZE, ratio))
        self.wordmark.setFont(theme.wordmark())
        self.wordmark.setStyleSheet(f"color: {theme.TOKENS.text}; background: transparent;")
        self.update()

    def add_left(self, widget: QWidget, stretch: int = 0):
        """Add ``widget`` after the brand block (the breadcrumb), 24px in so it lines up with the page."""
        index = self.hBoxLayout.indexOf(self.brand) + 1
        self.hBoxLayout.insertSpacing(index, tokens.SIZE["page_pad_x"])
        self.hBoxLayout.insertWidget(index + 1, widget, stretch, Qt.AlignmentFlag.AlignVCenter)
        if stretch:
            # The base title bar's own stretch would take half the free width; this widget takes it all.
            for i in range(self.hBoxLayout.count()):
                if self.hBoxLayout.itemAt(i).spacerItem() is not None:
                    self.hBoxLayout.setStretch(i, 0)

    def add_right(self, widget: QWidget):
        """Add ``widget`` on the right, before the window buttons, 8px after the previous one."""
        self.hBoxLayout.insertWidget(self.hBoxLayout.count() - 1, widget, 0, Qt.AlignmentFlag.AlignVCenter)
        self.hBoxLayout.insertSpacing(self.hBoxLayout.count() - 1, tokens.SPACE["2"])

    # ----- Fitting a narrow window (docs/DESIGN.md "Responsive") -----
    # The title bar gives way in a fixed order until everything fits without overlapping: the wordmark hides (the
    # mark stays), the search field becomes a search button, then the status pills become dots (tooltips keep
    # their words). The breadcrumb takes whatever width is left and hides its leading parts behind "…".
    STAGES = ("full", "no_wordmark", "search_button", "dots")

    def set_collapsible(self, search: QWidget, search_button: QWidget, pills: list["TitlePill"]):
        self._search, self._search_button, self._pills = search, search_button, list(pills)
        search_button.hide()
        self.fit()

    def stage(self) -> str:
        return getattr(self, "_stage", "full")

    def _apply_stage(self, stage: str):
        level = self.STAGES.index(stage)
        self.wordmark.setVisible(level < 1)
        self.brand.setFixedWidth(tokens.SIZE["sidebar"] if level < 1 else tokens.SIZE["sidebar_compact"])
        if getattr(self, "_search", None) is not None:
            self._search.setVisible(level < 2)
            self._search_button.setVisible(level >= 2)
            for pill in self._pills:
                pill.set_compact(level >= 3)
        self._stage = stage

    def needed_width(self) -> int:
        self.hBoxLayout.invalidate()
        return self.hBoxLayout.minimumSize().width()

    def fit(self):
        """Pick the fullest stage whose content fits the bar's width (a hidden bar has no real width yet: full)."""
        if not self.isVisible():
            self._apply_stage("full")
            return
        width = self.width()
        for stage in self.STAGES:
            self._apply_stage(stage)
            if self.needed_width() <= width:
                break

    def resizeEvent(self, event):  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        self.fit()

    def showEvent(self, event):  # noqa: N802 (Qt name)
        super().showEvent(event)
        self.fit()

    def paintEvent(self, event):
        painter = QPainter(self)
        t = theme.TOKENS
        painter.fillRect(self.rect(), QColor(t.surface_1))
        painter.setPen(QPen(_qcolor(t.line), 1))
        painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)


class NavItem(NavigationPushButton):
    """A sidebar row: 32px, 6px radius, 18px icon in ``text_faint``, label 13 muted.

    Hover: ink 5% and text. Selected: ink 8%, text 500, icon in text, and Fluent's indicator pill in the accent.
    Disabled: faint, no hover. The panel animates the indicator between items; this draws it once settled."""

    def __init__(self, icon: VisionIcon, text: str, parent=None):
        super().__init__(icon, text, True, parent)
        self.setFixedSize(40, NAV_ITEM_HEIGHT)
        self.setFont(theme.body())
        self.setAccessibleName(text)

    def setCompacted(self, isCompacted: bool):  # noqa: N802, N803 (Qt names)
        if isCompacted == self.isCompacted:
            return
        self.isCompacted = isCompacted
        self.setFixedSize(40 if isCompacted else self.EXPAND_WIDTH, NAV_ITEM_HEIGHT)
        self.update()

    def indicatorRect(self):  # noqa: N802 (Qt name)
        return QRectF(0, (NAV_ITEM_HEIGHT - 16) / 2, 3, 16)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        enabled = self.isEnabled()
        selected = self._canDrawIndicator()
        hovered = enabled and (self.isEnter or self.isAboutSelected)
        radius = tokens.RADIUS["control"]
        if selected:
            painter.setBrush(QColor(theme.ink(t, 0.08)))
            painter.drawRoundedRect(QRectF(self.rect()), radius, radius)
            painter.setBrush(QColor(t.accent))
            painter.drawRoundedRect(self.indicatorRect(), 1.5, 1.5)
        elif hovered:
            painter.setBrush(QColor(theme.ink(t, 0.05)))
            painter.drawRoundedRect(QRectF(self.rect()), radius, radius)
        if not enabled:
            icon_colour, text_colour = t.text_faint, t.text_faint
        elif selected or hovered:
            icon_colour, text_colour = t.text, t.text
        else:
            icon_colour, text_colour = t.text_faint, t.text_muted
        top = (NAV_ITEM_HEIGHT - NAV_ICON) / 2
        self._icon.render(painter, QRectF(11, top, NAV_ICON, NAV_ICON), stroke=icon_colour)
        if self.isCompacted:
            return
        font = theme.body_strong() if selected else theme.body()
        painter.setFont(font)
        painter.setPen(QColor(text_colour))
        left = 11 + NAV_ICON + 10
        painter.drawText(QRectF(left, 0, self.width() - left - 8, self.height()),
                         Qt.AlignmentFlag.AlignVCenter, self.text())


class NavGroupToggle(NavItem):
    """A sidebar row that opens and closes a group of rows below it ("Advanced"): a chevron, never selected."""

    toggled = Signal(bool)

    def __init__(self, text: str, parent=None):
        super().__init__(VisionIcon.CHEVRON_RIGHT, text, parent)
        self.isSelectable = False
        self._open = False
        self.clicked.connect(lambda *_: self.set_open(not self._open))

    def is_open(self) -> bool:
        return self._open

    def set_open(self, open_: bool, emit: bool = True) -> None:
        self._open = bool(open_)
        self._icon = VisionIcon.CHEVRON_DOWN if self._open else VisionIcon.CHEVRON_RIGHT
        self.setAccessibleName(f"{self.text()}, {'open' if self._open else 'closed'}")
        self.update()
        if emit:
            self.toggled.emit(self._open)


class NavHeader(NavigationItemHeader):
    """A sidebar group header: 11/500 in ``text_faint``, sentence case, 14px above and 4px below."""

    ABOVE, BELOW = 14, 4

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setFont(theme.caption())
        self._targetHeight = self.ABOVE + self.fontMetrics().height() + self.BELOW
        self.setAccessibleName(text)

    def paintEvent(self, event):
        if self.height() == 0 or not self.isVisible() or self.isCompacted:
            return
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        painter.setOpacity(min(1.0, self.height() / max(1, self._targetHeight)))
        painter.setFont(self.font())
        painter.setPen(QColor(theme.TOKENS.text_faint))
        painter.drawText(QRectF(12, 0, self.width() - 12, self.height() - self.BELOW),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, self.text())


class BreadcrumbPart(BreadcrumbItem):
    """One part of the title bar's breadcrumb: muted, the current (last) part in text 500, a faint chevron between.

    Fluent's item draws in white or black at an opacity; this one draws in the palette's text colours."""

    def _strong(self) -> QFont:
        font = QFont(self.font())
        font.setWeight(QFont.Weight.Medium)
        return font

    def setText(self, text: str):  # noqa: N802 (Fluent's name)
        # Measured in the 500 weight so the part never clips when it becomes the current one.
        self.text = text
        metrics = QFontMetrics(self._strong())
        width = metrics.horizontalAdvance(text) + 2 + (0 if self.isRoot() else self.spacing * 2)
        self.setFixedWidth(width)
        self.setFixedHeight(metrics.height())
        self.update()

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        gap = self.spacing * 2
        if not self.isRoot():
            side = 12
            VisionIcon.CHEVRON_RIGHT.render(painter, QRectF((gap - side) / 2, (self.height() - side) / 2, side, side),
                                            stroke=t.text_faint)
        painter.setFont(self._strong() if self.isSelected else self.font())
        painter.setPen(QColor(t.text if (self.isSelected or self.isHover) else t.text_muted))
        rect = QRectF(self.rect()) if self.isRoot() else QRectF(gap, 0, self.width() - gap, self.height())
        painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text)


class VisionBreadcrumbBar(BreadcrumbBar):
    """Fluent's ``BreadcrumbBar`` whose parts are ``BreadcrumbPart``s (token colours)."""

    def addItem(self, routeKey: str, text: str):  # noqa: N802, N803 (Fluent's names)
        if routeKey in self.itemMap:
            return
        item = BreadcrumbPart(routeKey, text, len(self.items), self)
        item.setFont(self.font())
        item.setSpacing(self.spacing)
        item.clicked.connect(lambda: self.setCurrentItem(routeKey))
        self.itemMap[routeKey] = item
        self.items.append(item)
        self.setFixedHeight(max(i.height() for i in self.items))
        self.setCurrentItem(routeKey)
        self.updateGeometry()


def count_badge(item: NavItem, text: str, tone: str = "neutral") -> InfoBadge:
    """A count pill at the right of a sidebar row (``InfoBadge.custom``), restyled by ``style_count_badge``."""
    badge = InfoBadge.custom(text, QColor(), QColor(), parent=item.parent(), target=item,
                             position=InfoBadgePosition.NAVIGATION_ITEM)
    style_count_badge(badge, tone)
    return badge


def style_count_badge(badge: InfoBadge, tone: str) -> None:
    """Neutral: ink 8% with muted text. Review: ``review`` at 14% with the ``review_text`` number. 18px tall,
    at least 18px wide, 6px side padding, 11/600 tabular."""
    t = theme.TOKENS
    if tone == "review":
        fill, text = theme.tint(t, t.review), t.review_text
    else:
        fill, text = theme.ink(t, 0.08), t.text_muted
    badge.setProperty("tone", tone)
    badge.setCustomBackgroundColor(fill, fill)
    font = theme.caption()
    font.setWeight(font.Weight.DemiBold)
    badge.setFont(font)
    qss = (f"InfoBadge {{ color: {text}; padding: 0 6px; min-width: 6px; font-size: {font.pixelSize()}px;"
           f" font-weight: 600; }}")
    setCustomStyleSheet(badge, qss, qss)
    badge.setFixedHeight(tokens.SIZE["count_pill"])
    badge.adjustSize()
    badge.setMinimumWidth(tokens.SIZE["count_pill"])


class TitlePill(QWidget):
    """An outlined status pill for the title bar: 24px, 1px ``line_strong``, label 12/500 muted, value in text.

    An optional 6px dot (in a status colour) or a 14px icon leads. Pills are status, not buttons: only a clickable
    pill gets a hover fill (ink 6%) and a pointing cursor."""

    clicked = Signal()
    HEIGHT = 24

    def __init__(self, label: str = "", value: str = "", *, icon: VisionIcon | None = None,
                 clickable: bool = False, parent=None):
        super().__init__(parent)
        self._label, self._value, self._icon, self._dot = label, value, icon, None
        self._avatar: str | None = None
        self._clickable, self._hover = clickable, False
        self._compact = False
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._resize()

    def label(self) -> str:
        return self._label

    def value(self) -> str:
        return self._value

    def text(self) -> str:
        return " ".join(part for part in (self._label, self._value) if part)

    def dot(self) -> str | None:
        """The dot's tone (``"success"``, ``"review"``...) or None."""
        return self._dot

    def set_content(self, label: str, value: str = "", dot: str | None = None):
        self._label, self._value, self._dot = label, value, dot
        self._resize()
        self.update()

    def avatar(self) -> str | None:
        """The initials drawn in a 16px circle before the label (a signed-in account), or None."""
        return self._avatar

    def set_avatar(self, initials: str | None, icon: VisionIcon | None = None):
        """Lead with ``initials`` in a small circle (instead of the icon), or go back to ``icon``."""
        self._avatar = initials or None
        if icon is not None or initials is None:
            self._icon = icon if icon is not None else self._icon
        self._resize()
        self.update()

    def is_compact(self) -> bool:
        return self._compact

    def set_compact(self, compact: bool):
        """Compact: only the dot (or the icon, or the initials) in a 24px circle; the words move to the tooltip."""
        if compact != self._compact:
            self._compact = compact
            self._resize()
            self.update()

    def toolTip(self) -> str:  # noqa: N802 (Qt name; read by Fluent's ToolTipFilter)
        tip = super().toolTip()
        if not self._compact:
            return tip
        return f"{self.text()}. {tip}" if tip and tip != self.text() else self.text()

    def _resize(self):
        if self._compact:
            self.setFixedWidth(self.HEIGHT)
            return
        metrics = QFontMetrics(theme.label())
        width = 10 + 10
        if self._avatar:
            width += 16 + 6 - 4
        elif self._dot or self._icon:
            width += (6 if self._dot else 14) + 6
        if self._label:
            width += metrics.horizontalAdvance(self._label)
        if self._value:
            width += (4 if self._label else 0) + metrics.horizontalAdvance(self._value)
        self.setFixedWidth(width)

    def enterEvent(self, event):
        self._hover = True
        self.update()

    def leaveEvent(self, event):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, event):
        if self._clickable and event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()

    def keyPressEvent(self, event):
        if self._clickable and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = rect.height() / 2
        focus = bool(self.property("focusVisible"))
        painter.setBrush(QColor(theme.ink(t, 0.06)) if self._clickable and self._hover else Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(t.accent) if focus else _qcolor(t.line_strong), 1))
        painter.drawRoundedRect(rect, radius, radius)
        if self._compact:
            self._paint_compact(painter, t)
            return
        x = 10.0
        if self._avatar:
            x = 4.0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.ink(t, 0.14)))
            circle = QRectF(x, (self.height() - 16) / 2, 16, 16)
            painter.drawEllipse(circle)
            font = theme.caption()
            font.setPixelSize(9)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(QColor(t.text))
            painter.drawText(circle, Qt.AlignmentFlag.AlignCenter, self._avatar)
            x += 16 + 6
        elif self._dot:
            colour = {"success": t.success, "review": t.review, "danger": t.danger}.get(self._dot, t.text_faint)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawEllipse(QRectF(x, (self.height() - 6) / 2, 6, 6))
            x += 6 + 6
        elif self._icon:
            self._icon.render(painter, QRectF(x, (self.height() - 14) / 2, 14, 14), stroke=t.text_muted)
            x += 14 + 6
        painter.setFont(theme.label())
        if self._label:
            painter.setPen(QColor(t.text_muted))
            width = painter.fontMetrics().horizontalAdvance(self._label)
            painter.drawText(QRectF(x, 0, width + 1, self.height()), Qt.AlignmentFlag.AlignVCenter, self._label)
            x += width + 4
        if self._value:
            painter.setPen(QColor(t.text))
            painter.drawText(QRectF(x, 0, self.width() - x, self.height()), Qt.AlignmentFlag.AlignVCenter, self._value)

    def _paint_compact(self, painter: QPainter, t):
        """The pill as a dot: its status dot, else its icon, else the account initials, centred."""
        centre = QRectF(self.rect()).center()
        if self._avatar:
            font = theme.caption()
            font.setPixelSize(9)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(QColor(t.text))
            painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self._avatar)
        elif self._dot or not self._icon:
            colour = {"success": t.success, "review": t.review, "danger": t.danger}.get(self._dot, t.text_faint)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawEllipse(QRectF(centre.x() - 4, centre.y() - 4, 8, 8))
        else:
            self._icon.render(painter, QRectF(centre.x() - 7, centre.y() - 7, 14, 14), stroke=t.text_muted)
