"""The wash (docs/DESIGN.md "The wash"): Control Scout's dusky slate, violet and mauve glow across the top of an
overview page, drifting slowly, rising in once when the app opens.

``WashLayer`` is a child of the page area, lowered under the page's own widgets (which paint no background of
their own while it shows: ``page.has_wash``). It follows Scout's ``Wash.tsx`` and ``index.css``:

- three radial glows (``tokens.WASH``), centred on the band's top edge, each fading on the eased 11-stop curve
  (``tokens.wash_falloff``), drawn on a layer 10% wider than the band on each side (``tokens.WASH_LAYER``) so the
  drift never shows an edge; each colour is mixed into the page by ``tokens.WASH_MIX``;
- the band fades to the page on Scout's eased mask (``tokens.WASH_FADE``), and a fixed grain sits over it in
  overlay at ``tokens.WASH_GRAIN``, so the gradient does not band on 8-bit panels;
- drift: each glow on its own alternating loop (13 s, 16 s, 19 s; ``tokens.WASH_DRIFT``), at most
  ``tokens.WASH_FPS`` frames a second;
- the rise: once per app run, the band pours down from the top over 1400 ms on the ``rise`` curve.

Cost: the glows are cached as pixmaps per band size and theme and drawn at ``tokens.WASH_RENDER_SCALE`` into a
small buffer that is scaled up (they are soft, so the scale cannot be seen). The drift stops, and the band holds
still, while the window is inactive or minimised, while the app is processing (``set_busy``), and when the page
does not want the wash; under reduced motion there is no rise and no drift, and the band rests at its first frame.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPixmap, QRadialGradient, QRegion
from PySide6.QtWidgets import QWidget
from qfluentwidgets import CardWidget

from control_vision.ui import theme, tokens

GRAIN_TILE = 128
_risen = False   # the rise plays once per app run, on the first wash shown


def band_height(page_height: int) -> int:
    """``clamp(180px, 28% of the page, 300px)`` (``tokens.WASH_HEIGHT["overview"]``)."""
    low, fraction, high = tokens.WASH_HEIGHT["overview"]
    return int(max(low, min(high, round(page_height * fraction))))


def _bezier(points: tuple[float, float, float, float]) -> QEasingCurve:
    curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
    x1, y1, x2, y2 = points
    curve.addCubicBezierSegment(QPointF(x1, y1), QPointF(x2, y2), QPointF(1, 1))
    return curve


_EASE_IN_OUT = _bezier((0.42, 0.0, 0.58, 1.0))      # CSS ease-in-out, as Scout's drift keyframes run
_RISE = _bezier(tokens.EASE["rise"])


@dataclass(frozen=True)
class GlowState:
    dx: float        # fraction of the glow layer's width
    dy: float        # fraction of its height
    scale: float
    opacity: float


def drift_state(index: int, seconds: float | None) -> GlowState:
    """Where glow ``index`` is ``seconds`` into the drift (None: the resting 0% frame).

    Each glow plays its three keys (0%, 50%, 100%) eased in-out, then back (CSS ``alternate``), starting
    ``delay`` seconds in (Scout's negative animation-delay)."""
    spec = tokens.WASH_DRIFT[index]
    keys = spec["keys"]
    if seconds is None:
        dx, dy, scale, opacity = keys[0]
        return GlowState(dx / 100, dy / 100, scale, opacity)
    duration = spec["seconds"]
    u = ((seconds - spec["delay"]) / duration) % 2.0
    if u > 1.0:
        u = 2.0 - u
    first, last, s = (keys[0], keys[1], u / 0.5) if u < 0.5 else (keys[1], keys[2], (u - 0.5) / 0.5)
    e = _EASE_IN_OUT.valueForProgress(min(1.0, max(0.0, s)))
    dx, dy, scale, opacity = (a + (b - a) * e for a, b in zip(first, last))
    return GlowState(dx / 100, dy / 100, scale, opacity)


def _tint(colour: str, palette: tokens.Palette) -> QColor:
    return QColor(tokens.mix(colour, palette.bg, tokens.WASH_MIX[palette.name]))


def _glow_image(index: int, size: QSize, palette: tokens.Palette) -> QImage:
    """Glow ``index`` on its layer (``size`` px, already at the render scale): an elliptical radial gradient
    (``radial-gradient(rx ry at cx 0, softStops)``) of the theme's tint, transparent outside."""
    width, height = size.width(), size.height()
    image = QImage(max(1, width), max(1, height), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    rx_f, ry_f, cx_f, cy_f = tokens.WASH.glows[index]
    rx, ry = rx_f * width, ry_f * height
    colour = _tint((tokens.WASH.a, tokens.WASH.b, tokens.WASH.c)[index], palette)
    gradient = QRadialGradient(QPointF(0, 0), rx)
    for position, alpha in tokens.wash_falloff():
        stop = QColor(colour)
        stop.setAlphaF(alpha)
        gradient.setColorAt(position, stop)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(cx_f * width, cy_f * height)
    painter.scale(1.0, ry / rx if rx else 1.0)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawEllipse(QPointF(0, 0), rx, rx)
    painter.end()
    return image


def _fade(height: float) -> QLinearGradient:
    """The band's eased fade to the page, top to bottom, as an alpha gradient (black at each stop's alpha)."""
    gradient = QLinearGradient(QPointF(0, 0), QPointF(0, height))
    for position, alpha in tokens.WASH_FADE:
        stop = QColor(0, 0, 0)
        stop.setAlphaF(alpha)
        gradient.setColorAt(position, stop)
    return gradient


def _grain_tile() -> QImage:
    """A fixed 128 px grey noise tile with soft alpha (Scout's saturate(0) fractal noise is grey, around half)."""
    rng = random.Random(8)
    image = QImage(GRAIN_TILE, GRAIN_TILE, QImage.Format.Format_ARGB32)
    for y in range(GRAIN_TILE):
        for x in range(GRAIN_TILE):
            grey = max(0, min(255, int(rng.gauss(128, 40))))
            image.setPixel(x, y, (128 << 24) | (grey << 16) | (grey << 8) | grey)
    return image


class WashLayer(QWidget):
    """The wash band at the top of its parent, under the parent's other children. Call ``set_active`` when the
    page shown changes, ``set_busy`` while processing runs, ``set_reduced_motion`` when the setting changes; the
    layer follows its parent's width and window activation itself."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("Wash")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)   # the frame is opaque: nothing under it is drawn
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._active = False
        self._busy = False
        self._reduced = False
        self._clock = QElapsedTimer()
        self._drift_ms = 0.0           # drift time played so far, kept while paused
        self._rise_clock: QElapsedTimer | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(round(1000 / tokens.WASH_FPS))
        self._timer.timeout.connect(self._tick)
        self._frame: QImage | None = None
        self._ticks = 0
        self._gaps: QRegion | None = None
        self._cache_key: tuple | None = None
        self._glows: list[QPixmap] = []
        self._grain: QPixmap | None = None
        self._grain_tile = None
        self._watched = None
        self.frames = 0                # painted frames, for tests and the CPU measurement
        self.hide()
        parent.installEventFilter(self)
        self.lower()

    # ---- state ---------------------------------------------------------------------------------------------------
    def is_active(self) -> bool:
        return self._active

    def is_drifting(self) -> bool:
        return self._timer.isActive()

    def is_rising(self) -> bool:
        return self._rise_clock is not None

    def set_active(self, active: bool) -> None:
        """Show the band (the page shown wants the wash) or hide it. The first band shown in a run rises in."""
        global _risen
        self._active = bool(active)
        self.setVisible(self._active)
        self._gaps = None
        if self._active:
            self._fit()
            self.lower()
            if not _risen and not self._reduced:
                self._rise_clock = QElapsedTimer()
                self._rise_clock.start()
            _risen = True
        self._sync()

    def set_busy(self, busy: bool) -> None:
        """Processing is running: hold the band still, so the CPU and GPU go to the tracker."""
        self._busy = bool(busy)
        self._sync()

    def set_reduced_motion(self, reduced: bool) -> None:
        """Reduced motion: no rise and no drift; the band rests at its first frame."""
        self._reduced = bool(reduced)
        if self._reduced:
            self._rise_clock = None
        self._sync()
        self.update()

    def _window_active(self) -> bool:
        window = self.window()
        return window.isActiveWindow() and not window.isMinimized()

    def _should_drift(self) -> bool:
        return (self._active and not self._busy and not self._reduced and self.isVisible()
                and self._window_active())

    def _sync(self) -> None:
        if "_timer" not in self.__dict__ or "_active" not in self.__dict__:
            return   # a show or hide event while the layer is being built or torn down
        if self._should_drift():
            if not self._timer.isActive():
                self._clock.start()
                self._timer.start()
        elif self._timer.isActive():
            self._drift_ms += self._clock.elapsed()
            self._timer.stop()
            self.update()

    def drift_seconds(self) -> float | None:
        """Seconds of drift played (None under reduced motion: the resting frame)."""
        if self._reduced:
            return None
        live = self._clock.elapsed() if self._timer.isActive() else 0
        return (self._drift_ms + live) / 1000.0

    # ---- geometry and events -------------------------------------------------------------------------------------
    def _fit(self) -> None:
        parent = self.parentWidget()
        if parent is not None:
            self.setGeometry(0, 0, parent.width(), band_height(parent.height()))

    def eventFilter(self, watched, event):  # noqa: N802 (Qt name)
        kind = event.type()
        if watched is self.parentWidget() and kind == QEvent.Type.Resize:
            self._fit()
            self._gaps = None
        elif kind in (QEvent.Type.ActivationChange, QEvent.Type.WindowStateChange):
            self._sync()
        return False

    def showEvent(self, event):  # noqa: N802 (Qt name)
        window = self.window()
        if window is not self._watched:
            if self._watched is not None:
                self._watched.removeEventFilter(self)
            window.installEventFilter(self)
            self._watched = window
        self._sync()
        super().showEvent(event)

    def hideEvent(self, event):  # noqa: N802 (Qt name)
        self._sync()
        super().hideEvent(event)

    # ---- painting ------------------------------------------------------------------------------------------------
    def _layer_rect(self, width: float, height: float) -> QRectF:
        left, top, w, h = tokens.WASH_LAYER
        return QRectF(left * width, top * height, w * width, h * height)

    def _ensure_cache(self, width: int, height: int, palette: tokens.Palette) -> None:
        key = (width, height, palette.name, palette.bg)
        if key == self._cache_key:
            return
        self._cache_key = key
        k = tokens.WASH_RENDER_SCALE
        layer = self._layer_rect(width, height)
        size = QSize(max(1, round(layer.width() * k)), max(1, round(layer.height() * k)))
        self._glows = [QPixmap.fromImage(_glow_image(i, size, palette)) for i in range(3)]
        if self._grain_tile is None:
            self._grain_tile = QPixmap.fromImage(_grain_tile())
        grain = QPixmap(QSize(width, height))
        grain.fill(Qt.GlobalColor.transparent)
        painter = QPainter(grain)
        painter.drawTiledPixmap(0, 0, width, height, self._grain_tile)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.fillRect(QRectF(0, 0, width, height), _fade(height))
        painter.end()
        self._grain = grain

    def _rise(self) -> tuple[float, float, float]:
        """(opacity, translate y in px, scale y) of the rise now; (1, 0, 1) once it has finished."""
        if self._rise_clock is None:
            return 1.0, 0.0, 1.0
        elapsed = self._rise_clock.elapsed()
        duration = tokens.DURATION_MS["wash_rise"]
        if elapsed >= duration:
            self._rise_clock = None
            return 1.0, 0.0, 1.0
        e = _RISE.valueForProgress(elapsed / duration)
        lift = -0.04 * self.window().height()
        return e, lift * (1 - e), 0.8 + 0.2 * e

    def render_frame(self) -> QImage:
        """The band now, composed opaque over the page colour: glows (drawn small, scaled up), fade, grain."""
        width, height = max(1, self.width()), max(1, self.height())
        palette = theme.TOKENS
        self._ensure_cache(width, height, palette)
        k = tokens.WASH_RENDER_SCALE
        buffer = QImage(max(1, round(width * k)), max(1, round(height * k)), QImage.Format.Format_ARGB32_Premultiplied)
        buffer.fill(Qt.GlobalColor.transparent)
        rise_opacity, rise_y, rise_scale = self._rise()
        seconds = self.drift_seconds()
        layer = self._layer_rect(width, height)
        painter = QPainter(buffer)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.scale(k, k)
        # The rise: from opacity 0, 4% of the window higher and squashed to 80% (origin 50% 33% of the layer).
        origin = QPointF(layer.center().x(), layer.top() + 0.33 * layer.height())
        painter.translate(origin.x(), origin.y() + rise_y)
        painter.scale(1.0, rise_scale)
        painter.translate(-origin.x(), -origin.y())
        for index in (2, 1, 0):   # right, middle, left: the left glow on top where they overlap, as in Scout
            state = drift_state(index, seconds)
            painter.save()
            painter.setOpacity(state.opacity * rise_opacity)
            painter.translate(layer.center().x() + state.dx * layer.width(), layer.center().y() + state.dy * layer.height())
            painter.scale(state.scale, state.scale)
            painter.drawPixmap(QRectF(-layer.width() / 2, -layer.height() / 2, layer.width(), layer.height()),
                               self._glows[index], QRectF(self._glows[index].rect()))
            painter.restore()
        painter.resetTransform()
        painter.setOpacity(1.0)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.fillRect(QRectF(0, 0, buffer.width(), buffer.height()), _fade(buffer.height()))
        painter.end()
        frame = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        frame.fill(QColor(palette.bg))
        out = QPainter(frame)
        out.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        out.drawImage(QRectF(0, 0, width, height), buffer)
        out.setOpacity(tokens.WASH_GRAIN[palette.name] * rise_opacity / 0.5)   # the tile's own alpha is half
        out.setCompositionMode(QPainter.CompositionMode.CompositionMode_Overlay)
        out.drawPixmap(0, 0, self._grain)
        out.end()
        self.frames += 1
        return frame

    def _tick(self) -> None:
        """One drift frame: draw it once, then repaint only the band's gaps between the solid cards on top of it
        (their rounded corners catch up once a second), so a frame never repaints a card's text."""
        self._frame = self.render_frame()
        self._ticks += 1
        if self._gaps is None or self._ticks % max(1, tokens.WASH_FPS) == 0:
            # Once a second: repaint everything, and look again for the cards over the band (the page may have
            # changed under it). Searching every frame cost more than drawing the frame.
            self._gaps = QRegion(self.rect())
            for widget in self._covering():
                self._gaps -= QRegion(QRect(widget.mapTo(self.parentWidget(), QPoint(0, 0)), widget.size()))
            self.update()
            return
        self.update(self._gaps)

    def _covering(self) -> list:
        """The visible cards over the band (they paint their own solid surface)."""
        parent = self.parentWidget()
        band = self.geometry()
        found = []
        for widget in parent.findChildren(QWidget):
            if (isinstance(widget, CardWidget) or widget.property("card")) and widget.isVisible():
                if QRect(widget.mapTo(parent, QPoint(0, 0)), widget.size()).intersects(band):
                    found.append(widget)
        return found

    def paintEvent(self, event):  # noqa: N802 (Qt name)
        if self.width() <= 0 or self.height() <= 0:
            return
        frame = self._frame
        if frame is None or frame.size() != self.size() or not self._timer.isActive():
            frame = self._frame = self.render_frame()
        painter = QPainter(self)
        painter.drawImage(event.rect(), frame, event.rect())
        painter.end()
        if self._rise_clock is not None and not self._timer.isActive():
            QTimer.singleShot(round(1000 / tokens.WASH_FPS), self.update)   # finish the rise while drift is held
