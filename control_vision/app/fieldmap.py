"""The field from above (docs/DESIGN.md "Field map"), and the Field map page.

12 x 12 ft, six 2 ft tiles a side drawn as ``line`` hairlines on ink 2%, a 1px ``line_strong`` border, 6px radius,
no green fill. User zones are faint dashed outlines with their name; a zone being drawn is a dashed ``accent`` line.
Trails are 2px alliance-coloured paths, the alliance's first robot at 90% opacity and its second at 55%, each
ending in a dot ringed in ``surface_1``; a legend row below names every line, so colour is never the only cue.

The map sits on the page surface (it is not video), so it follows the active palette.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QSlider, QVBoxLayout, QWidget

from control_vision.ui import theme, tokens
from control_vision.ui.components import MISSING, Callout, FilterChip, TokenLabel, VisionCard, make_button, qcolor
from control_vision.ui.icons import VisionIcon
from control_vision.ui.states import EmptyStateCard

FIELD_FEET = 12.0
TILES = 6
MARGIN = 12
LEGEND = 24
TRAIL_S = 8.0
ROBOT_OPACITY = (0.9, 0.55)


def format_clock(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


class FieldMap(QWidget):
    """Top-down field. ``tracks`` maps a track index to ``[(t_s, x_ft, y_ft), ...]`` (y up); ``alliances`` and
    ``labels`` name each track. Clicks inside the field report feet (``clicked``); a double click ends a zone
    (``finished``). ``trail_s`` is how many seconds of trail end at ``current_time`` (None: the whole match)."""

    clicked = Signal(float, float)
    finished = Signal()

    def __init__(self, *, legend: bool = True, minimum: int = 176):
        super().__init__()
        self.setMinimumSize(minimum, minimum + (LEGEND if legend else 0))
        self.tracks: dict[int, list[tuple[float, float, float]]] = {}
        self.alliances: dict[int, str] = {}
        self.labels: dict[int, str] = {}
        self.current_time = 0.0
        self.trail_s: float | None = TRAIL_S
        self.zones: dict = {}
        self.draft: list[list[float]] = []
        self.show_legend = legend
        # Where shots were taken, in feet (x, y up, alliance, outcome): a dot for made, a cross for missed.
        self.landings: list[tuple[float, float, str, str]] = []
        # The video frame seen from above (a QImage of the field, far side at the top), drawn faintly under the
        # tiles when the field's corners are known: it shows at a glance whether the corners are right.
        self.background = None

    # ---- geometry
    def _field_rect(self) -> QRectF:
        legend = LEGEND if self.show_legend else 0
        side = max(10.0, min(self.width() - 2 * MARGIN, self.height() - 2 * MARGIN - legend))
        return QRectF((self.width() - side) / 2, MARGIN, side, side)

    def to_widget(self, x_ft: float, y_ft: float) -> QPointF:
        rect = self._field_rect()
        return QPointF(rect.left() + x_ft / FIELD_FEET * rect.width(), rect.bottom() - y_ft / FIELD_FEET * rect.height())

    # ---- what is drawn
    def legend_entries(self) -> list[tuple[int, str, str, float]]:
        """(track, label, alliance, opacity) for every track, in alliance then track order."""
        entries, seen = [], {"red": 0, "blue": 0}
        for index in sorted(self.tracks, key=lambda i: (self.alliances.get(i) != "red", i)):
            alliance = self.alliances.get(index)
            order = seen.get(alliance, 0)
            if alliance in seen:
                seen[alliance] += 1
            opacity = ROBOT_OPACITY[min(order, len(ROBOT_OPACITY) - 1)]
            entries.append((index, self.labels.get(index, f"Robot {index + 1}"), alliance or "", opacity))
        return entries

    def visible_points(self, index: int) -> list[tuple[float, float, float]]:
        points = self.tracks.get(index, [])
        start = None if self.trail_s is None else self.current_time - self.trail_s
        end = None if self.trail_s is None else self.current_time
        return [(t_s, x, y) for t_s, x, y in points
                if (start is None or start <= t_s <= end) and 0 <= x <= FIELD_FEET and 0 <= y <= FIELD_FEET]

    def _track_colour(self, alliance: str, opacity: float):
        t = theme.TOKENS
        return qcolor({"red": t.red, "blue": t.blue}.get(alliance, t.text_muted), opacity)

    def paintEvent(self, event):
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._field_rect()
        outline = QPainterPath()
        outline.addRoundedRect(rect, tokens.RADIUS["control"], tokens.RADIUS["control"])
        painter.fillPath(outline, qcolor(t.ink, 0.02))
        if self.background is not None:
            painter.save()
            painter.setClipPath(outline)
            painter.setOpacity(0.55)
            painter.drawImage(rect, self.background)
            painter.restore()
        painter.setPen(QPen(qcolor(t.line), 1))
        # The official field surface is six 24-inch tiles across.
        for i in range(1, TILES):
            x = rect.left() + rect.width() * i / TILES
            y = rect.top() + rect.height() * i / TILES
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QPen(qcolor(t.line_strong), 1))
        painter.drawPath(outline)

        painter.setFont(theme.caption())
        for name, zone in self.zones.items():
            if str(zone.get("type", "")).endswith("_roi") or str(name).endswith("_roi"):
                continue
            points = zone.get("points", [])
            if len(points) < 3:
                continue
            polygon = QPolygonF([self.to_widget(x, y) for x, y in points])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(qcolor(t.text_faint), 1, Qt.PenStyle.DashLine))
            painter.drawPolygon(polygon)
            painter.setPen(qcolor(t.text_muted))
            box = polygon.boundingRect()
            painter.drawText(QPointF(box.left() + 4, box.top() + painter.fontMetrics().ascent() + 2), str(name))
        if len(self.draft) > 1:
            painter.setPen(QPen(qcolor(t.accent), 2, Qt.PenStyle.DashLine))
            painter.drawPolyline(QPolygonF([self.to_widget(x, y) for x, y in self.draft]))
        elif len(self.draft) == 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(t.accent))
            painter.drawEllipse(self.to_widget(*self.draft[0]), 3, 3)

        for index, _, alliance, opacity in self.legend_entries():
            visible = self.visible_points(index)
            if not visible:
                continue
            mapped = [self.to_widget(x, y) for _, x, y in visible]
            colour = self._track_colour(alliance, opacity)
            pen = QPen(colour, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if len(mapped) > 1:
                painter.drawPolyline(QPolygonF(mapped))
            painter.setPen(QPen(qcolor(t.surface_1), 1.5))
            painter.setBrush(colour)
            painter.drawEllipse(mapped[-1], 4.4, 4.4)

        for x, y, alliance, outcome in self.landings:
            point = self.to_widget(min(FIELD_FEET, max(0.0, x)), min(FIELD_FEET, max(0.0, y)))
            colour = self._track_colour(alliance, 0.95)
            if outcome == "missed":
                painter.setPen(QPen(colour, 2))
                r = 4.5
                painter.drawLine(QPointF(point.x() - r, point.y() - r), QPointF(point.x() + r, point.y() + r))
                painter.drawLine(QPointF(point.x() - r, point.y() + r), QPointF(point.x() + r, point.y() - r))
            else:
                painter.setPen(QPen(qcolor(t.surface_1), 1.5))
                painter.setBrush(colour if outcome == "made" else Qt.BrushStyle.NoBrush)
                if outcome != "made":
                    painter.setPen(QPen(colour, 1.5))
                painter.drawEllipse(point, 5, 5)

        if self.show_legend:
            self._paint_legend(painter, rect)

    def _paint_legend(self, painter: QPainter, field: QRectF) -> None:
        t = theme.TOKENS
        entries = self.legend_entries()
        y = field.bottom() + 8
        x = field.left()
        painter.setFont(theme.small())
        metrics = painter.fontMetrics()
        if not entries:
            painter.setPen(qcolor(t.text_faint))
            painter.drawText(QRectF(x, y, field.width(), 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             "No trails yet")
            return
        for _, label, alliance, opacity in entries:
            colour = self._track_colour(alliance, opacity)
            pen = QPen(colour, 2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(QPointF(x, y + 8), QPointF(x + 12, y + 8))
            x += 16
            painter.setPen(qcolor(t.text_muted))
            width = metrics.horizontalAdvance(label)
            if x + width > self.width() - MARGIN:
                break
            painter.drawText(QRectF(x, y, width + 2, 16), Qt.AlignmentFlag.AlignVCenter, label)
            x += width + 12

    # ---- input
    def mousePressEvent(self, event):
        rect = self._field_rect()
        pos = event.position()
        if rect.contains(pos):
            x = (pos.x() - rect.left()) / rect.width() * FIELD_FEET
            y = (rect.bottom() - pos.y()) / rect.height() * FIELD_FEET
            self.clicked.emit(x, y)

    def mouseDoubleClickEvent(self, event):
        self.finished.emit()


class FieldMapPage(QWidget):
    """The Field map page: an analysed video's shots on a frame and, once its four corners are marked, on the field
    from above; a processed match's trails, the whole match or the 8 s up to a moment you scrub to.

    Marking the corners is optional and offered, never required (docs/DESIGN.md "Simple flow"). Normally there is
    nothing to mark: the field model finds the corners when the video is added or analysed (docs/FIELD_CALIBRATION.md),
    the outline is drawn on the frame with "Field found automatically · Adjust", and Adjust opens the corners panel
    with them in place. Only when the model was not sure does the page ask for four clicks, and it says so."""

    open_queue = Signal()
    corners_saved = Signal(list)   # four [x, y] video pixels
    download_field_model = Signal()   # "Download" on the prompt: the published field model, then find the field

    AUTO_UNSURE_TEXT = ("We couldn't find this field's edges by ourselves: the field finder wasn't sure on this video. "
                        "Click its 4 corners instead. It takes a few seconds.")

    def __init__(self):
        super().__init__()
        self.setObjectName("Page")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.empty = EmptyStateCard("Nothing to show yet", "Analyse a video to see its shots here.",
                                    "Analyse a video", self.open_queue.emit)
        layout.addWidget(self.empty)
        # Optional: the four corners put the shots on the field from above.
        self.frame_for_calibration = None   # set by the window: () -> a BGR frame of the video, or None
        self.calibrate_prompt = Callout("Want shots on the top-down field? Mark the 4 field corners. It takes a "
                                        "few seconds, and we try to find them for you.", "info", icon=VisionIcon.MAP)
        self.calibrate_prompt.set_action("Mark the corners", self.start_calibration)
        self.calibrate_prompt.hide()
        layout.addWidget(self.calibrate_prompt)
        # What the field model said about this video: None (not run / no model), "running", "found", "unsure".
        self.auto_state: str | None = None
        self.auto_confidence: float | None = None
        self.source: dict | None = None        # how the saved corners were made (None: by hand)
        self.download_offer: str | None = None  # "Download the field finder (19 MB)" when it can be downloaded
        self.last_save_mode = "manual"          # "adjust" when the saved corners were the model's, nudged
        from control_vision.app.field_calibration import FieldCalibration
        self.calibration = FieldCalibration()
        self.calibration.saved.connect(self._corners_saved)
        self.calibration.cancelled.connect(self._calibration_closed)
        self.calibration.hide()
        layout.addWidget(self.calibration)
        self.top_card = VisionCard(title="On the field")
        self.top_card.set_count("Where each shot was taken from, seen from above")
        self.auto_note = TokenLabel("Field found automatically", "caption", "text_muted")
        self.auto_note.setAccessibleName("Where the field's corners came from")
        self.top_card.add_action(self.auto_note)
        self.redo_btn = make_button("Redo corners", "plain", size="sm")
        self.redo_btn.clicked.connect(lambda *_: self.start_calibration())
        self.top_card.add_action(self.redo_btn)
        self.top_map = FieldMap(legend=False, minimum=260)
        self.top_map.setAccessibleName("Where shots were taken on the field")
        self.top_card.body.addWidget(self.top_map, 1)
        self.top_card.hide()
        layout.addWidget(self.top_card, 2)
        self._result: dict | None = None
        self._corners: list | None = None
        self._frame_bgr = None
        from control_vision.app.pages.analysis import ShotView  # the page module imports this one's FieldMap users
        self.shots_card = VisionCard(title="Shots")
        self.shots_auto_note = TokenLabel("Field found automatically", "caption", "text_muted")
        self.shots_card.add_action(self.shots_auto_note)
        self.adjust_btn = make_button("Adjust", "plain", size="sm")
        self.adjust_btn.setToolTip("Drag the field's corners if the outline is off")
        self.adjust_btn.clicked.connect(lambda *_: self.start_calibration())
        self.shots_card.add_action(self.adjust_btn)
        self.shot_view = ShotView(minimum=320)
        self.shot_view.setAccessibleName("Shot paths and landing spots")
        self.shots_card.body.addWidget(self.shot_view, 1)
        self.shots_note = TokenLabel("Each flight in its alliance's colour, on a frame of the video. A dot is where a "
                                     "made shot landed, a cross where a miss came down.", "caption", "text_faint",
                                     wrap=True)
        self.shots_card.body.addWidget(self.shots_note)
        self.robots_line = TokenLabel("", "caption", "text_muted", wrap=True)
        self.robots_line.setAccessibleName("Robots in this video")
        self.shots_card.body.addWidget(self.robots_line)
        self.shots_card.hide()
        layout.addWidget(self.shots_card, 2)
        self.card = VisionCard(title="Trails")
        self.whole = FilterChip("Whole match")
        self.whole.setCheckable(True)
        self.whole.setChecked(True)
        self.whole.toggled.connect(self._mode_changed)
        self.card.add_action(self.whole)
        self.map = FieldMap(legend=True, minimum=280)
        self.map.trail_s = None
        self.map.setAccessibleName("Field map, whole match")
        self.card.body.addWidget(self.map, 1)
        scrub = QHBoxLayout()
        scrub.setSpacing(12)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setAccessibleName("Match time")
        self.slider.valueChanged.connect(self._scrubbed)
        self.time = TokenLabel(MISSING, "number", "text_muted")
        scrub.addWidget(self.slider, 1)
        scrub.addWidget(self.time)
        self.card.body.addLayout(scrub)
        layout.addWidget(self.card, 1)
        self.duration = 0.0
        self._has_tracks = False
        self._has_shots = False
        self.set_match(None, {}, {}, {}, {}, 0.0)

    def set_shots(self, result: dict | None, frame=None) -> None:
        """An analysed video's shot paths and landing spots, drawn on `frame` (BGR) from that video."""
        self._has_shots = bool(result)
        self._result = result
        if result:
            made = sum(s["outcome"] == "made" for s in result["shots"])
            self.shot_view.set_shots(result["shots"], result["size"])
            self.shot_view.set_frame(frame)
            self._frame_bgr = frame if frame is not None and not hasattr(frame, "isNull") else None
            count = len(result["shots"])
            self.shots_card.set_count(f"{count} shot{'' if count == 1 else 's'}, {made} made")
            labels = result.get("robot_labels") or {}
            per = []
            for name, label in sorted(labels.items(), key=lambda kv: kv[1]):
                n = sum(1 for shot in result["shots"] if shot.get("robot") == name)
                per.append(f"{label}: {n} shot{'' if n == 1 else 's'}")
            self.robots_line.setText(", ".join(per) if per else "")
            self.robots_line.setVisible(bool(per))
        self.shots_card.setVisible(self._has_shots)
        self._sync_cards()

    def _sync_cards(self) -> None:
        # Trails need a processed match; with only an analysis the shots card stands alone.
        calibrating = not self.calibration.isHidden()
        self.empty.setVisible(not self._has_tracks and not self._has_shots)
        self.card.setVisible(self._has_tracks)
        self._show_landings()
        self.calibrate_prompt.setVisible(self._has_shots and not self._corners and not calibrating
                                         and self.auto_state != "running")
        self.top_card.setVisible(self._has_shots and bool(self._corners) and not calibrating)
        self.shots_card.setVisible(self._has_shots and not calibrating)
        self._sync_auto()

    def _sync_auto(self) -> None:
        """The words that say where the corners came from, and the prompt's text when there are none."""
        source = (self.source or {}).get("source")
        note = {"model": "Field found automatically", "adjusted": "Field found automatically, adjusted by you"}.get(
            source, "Field corners marked by you" if self._corners else "")
        if self.auto_state == "running" and not self._corners:
            note = "Finding the field…"
        for label in (self.auto_note, self.shots_auto_note):
            label.setText(note)
            label.setVisible(bool(note))
        self.adjust_btn.setVisible(bool(self._corners))
        self.redo_btn.setText("Adjust" if source in ("model", "adjusted") else "Redo corners")
        self.shot_view.field_outline = self._corners
        self.shot_view.update()
        if self._corners:
            return
        if self.auto_state == "unsure":
            self.calibrate_prompt.setText(self.AUTO_UNSURE_TEXT)
            self.calibrate_prompt.set_tone("pending")
            self.calibrate_prompt.set_action("Mark the corners", self.start_calibration)
        elif self.download_offer:
            self.calibrate_prompt.setText("Want shots on the top-down field? Download the field finder once and every "
                                          "video's field is found by itself.")
            self.calibrate_prompt.set_tone("info")
            self.calibrate_prompt.set_action(self.download_offer, self.download_field_model.emit)
        else:
            self.calibrate_prompt.setText("Want shots on the top-down field? Mark the 4 field corners. It takes a "
                                          "few seconds, and we try to find them for you.")
            self.calibrate_prompt.set_tone("info")
            self.calibrate_prompt.set_action("Mark the corners", self.start_calibration)

    # ---- the optional corners
    def set_calibration(self, corners: list | None, source: dict | None = None) -> None:
        """The video's saved field corners (four [x, y]), or None, and how they were made (None: by hand)."""
        self._corners = [list(point) for point in corners] if corners and len(corners) == 4 else None
        self.source = source if self._corners else None
        self._sync_cards()

    def set_auto_state(self, state: str | None, confidence: float | None = None) -> None:
        """What the field model said: None, "running", "found" or "unsure" (asks for clicks, and says why)."""
        self.auto_state, self.auto_confidence = state, confidence
        self._sync_cards()

    def _show_landings(self) -> None:
        from control_vision.app.field_calibration import project_landings
        landings = []
        if self._result and self._corners:
            try:
                landings = project_landings(self._result, self._corners)
            except ValueError:
                landings = []
        self.top_map.landings = landings
        self.top_map.background = self._top_down_frame()
        made = sum(outcome == "made" for *_, outcome in landings)
        total = len((self._result or {}).get("shots", []))
        text = f"{len(landings)} of {total} shot{'' if total == 1 else 's'} placed, {made} made"
        if len(landings) < total:
            text += " · a ball high above the floor (near a raised goal) can't be placed"
        self.top_card.set_count(text)
        self.top_map.update()

    def _top_down_frame(self):
        """The shots' frame warped onto the field (QImage, far side at the top), or None."""
        frame = self.shot_view.image
        if frame is None or not self._corners:
            return None
        try:
            import cv2
            import numpy as np
            from control_vision.pipeline.homography import matrix_from_corners
            from control_vision.app.pages.analysis import _bgr_to_qimage
            source = self._frame_bgr
            if source is None:
                return None
            side = 480
            scale = np.diag([side / FIELD_FEET, side / FIELD_FEET, 1.0])
            matrix = scale @ matrix_from_corners(self._corners)
            return _bgr_to_qimage(cv2.warpPerspective(source, matrix, (side, side)))
        except (ValueError, ImportError):
            return None

    def start_calibration(self) -> bool:
        """Open the corners panel on a frame of the video: with the saved corners in place to adjust, with four
        clicks when the field model was not sure (saying so), else trying the outline finder. Returns whether
        corners are in place."""
        frame = self.frame_for_calibration() if self.frame_for_calibration is not None else None
        self.calibration.show()
        if self._corners:
            self.calibration.start_adjust(frame, self._corners)
            found = True
        elif self.auto_state == "unsure":
            self.calibration.start_manual(frame, "The field finder wasn't sure on this video.")
            found = False
        else:
            found = self.calibration.start(frame)
        self._sync_cards()
        return found

    def _corners_saved(self, corners: list) -> None:
        self.last_save_mode = ("adjust" if self.calibration.mode == "adjust"
                               and (self.source or {}).get("source") in ("model", "adjusted") else "manual")
        self.calibration.hide()
        self._corners = corners
        self._sync_cards()
        self.corners_saved.emit(corners)

    def _calibration_closed(self) -> None:
        self.calibration.hide()
        self._sync_cards()

    def set_match(self, name: str | None, tracks: dict, alliances: dict, labels: dict, zones: dict,
                  duration: float) -> None:
        self.duration = float(duration or 0.0)
        self.map.tracks, self.map.alliances, self.map.labels, self.map.zones = tracks, alliances, labels, zones
        if name is None:
            self.empty.set_text("Nothing to show yet", "Analyse a video to see its shots here.")
        elif not tracks:
            self.empty.set_text(f"Nothing to show yet for {name}", "Analyse it to see its shots here.")
        self._has_tracks = name is not None and bool(tracks)
        self._sync_cards()
        self.card.set_count(name or None)
        self._mode_changed(self.whole.isChecked())

    def _mode_changed(self, whole: bool):
        self.slider.setEnabled(not whole and self.duration > 0)
        self.map.trail_s = None if whole else TRAIL_S
        self.map.current_time = self.duration if whole else self.duration * self.slider.value() / 1000
        self.map.setAccessibleName("Field map, whole match" if whole else "Field map, 8 seconds of trail")
        self._show_time()
        self.map.update()

    def _scrubbed(self, value: int):
        if self.whole.isChecked():
            return
        self.map.current_time = self.duration * value / 1000
        self._show_time()
        self.map.update()

    def _show_time(self):
        if not self.duration:
            self.time.setText(MISSING)
        elif self.whole.isChecked():
            self.time.setText(f"0:00 – {format_clock(self.duration)}")
        else:
            self.time.setText(f"{format_clock(self.map.current_time)} / {format_clock(self.duration)}")
