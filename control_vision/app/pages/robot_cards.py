"""Robot cards on Match results for an analysed video: one card per robot the video showed.

Each card has a snapshot of the robot (the frame where it is largest and sharpest, alternates one click away), its
label (Red 1 … Blue 2, or Robot 1, Robot 2 for a one-alliance video) with the alliance dot, a Red/Blue toggle to fix
its alliance, and an optional team number. Nothing here is required: the analysis is complete without any of it.
``changed`` emits the robots' info ({slot: {"alliance", "team"}}) after an edit."""
from __future__ import annotations

import base64

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QSizePolicy, QVBoxLayout, QWidget

from control_vision.analytics import annotate
from control_vision.app import robots as robot_info
from control_vision.ui.components import Dot, TokenLabel, VisionCard, make_button
from control_vision.ui.responsive import GridFlowLayout, holder

SNAPSHOT_HEIGHT = 150


def pixmap_from_b64(data: str) -> QPixmap:
    pixmap = QPixmap()
    try:
        pixmap.loadFromData(base64.b64decode(data), "JPG")
    except (ValueError, TypeError):
        pass
    return pixmap


def stats_text(st: dict | None) -> str:
    """One robot's shooting, as on its card: "12 shots: 9 made, 2 missed, 1 unknown · 82% accuracy · cycle 6.9 s".
    Accuracy is made / (made + missed); the cycle is the median time between the starts of its volleys."""
    if not st or not st["shots"]:
        return "No shots"
    parts = [f"{st['made']} made", f"{st['missed']} missed"] + ([f"{st['unknown']} unknown"] if st["unknown"] else [])
    text = f"{st['shots']} shot{'' if st['shots'] == 1 else 's'}: " + ", ".join(parts)
    if st["accuracy"] is not None:
        text += f" · {100 * st['accuracy']:.0f}% accuracy"
    if st["cycle_s"] is not None:
        text += f" · cycle {st['cycle_s']:.1f} s"
    return text


class RobotCard(VisionCard):
    changed = Signal()

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.snapshots: list[dict] = []
        self.index = 0
        self.alliance: str | None = None
        self.body.setSpacing(8)
        self.photo = QLabel()
        self.photo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo.setFixedHeight(SNAPSHOT_HEIGHT)
        self.photo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.photo.setObjectName("RobotSnapshot")
        self.body.addWidget(self.photo)
        flick = QHBoxLayout()
        flick.setSpacing(4)
        self.prev_btn = make_button("‹", "plain", size="sm")
        self.prev_btn.setAccessibleName("Previous picture")
        self.prev_btn.clicked.connect(lambda *_: self.show_snapshot(self.index - 1))
        self.next_btn = make_button("›", "plain", size="sm")
        self.next_btn.setAccessibleName("Next picture")
        self.next_btn.clicked.connect(lambda *_: self.show_snapshot(self.index + 1))
        self.snap_note = TokenLabel("", "caption", "text_faint")
        flick.addWidget(self.prev_btn)
        flick.addWidget(self.snap_note, 1, Qt.AlignmentFlag.AlignCenter)
        flick.addWidget(self.next_btn)
        self.flick = holder(flick)
        self.body.addWidget(self.flick)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.dot = Dot("text_faint", 10)
        head.addWidget(self.dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.title = TokenLabel("", "title", "text", elide=True)
        head.addWidget(self.title, 1)
        self.red_btn = make_button("Red", "plain", size="sm")
        self.red_btn.setCheckable(True)
        self.red_btn.setAccessibleName("Red alliance")
        self.red_btn.clicked.connect(lambda *_: self.set_alliance("red", emit=True))
        self.blue_btn = make_button("Blue", "plain", size="sm")
        self.blue_btn.setCheckable(True)
        self.blue_btn.setAccessibleName("Blue alliance")
        self.blue_btn.clicked.connect(lambda *_: self.set_alliance("blue", emit=True))
        head.addWidget(self.red_btn)
        head.addWidget(self.blue_btn)
        self.body.addWidget(holder(head))
        self.stats = TokenLabel("", "caption", "text_muted", wrap=True)
        self.body.addWidget(self.stats)
        self.team = QLineEdit()
        self.team.setPlaceholderText("Team number (optional)")
        self.team.setAccessibleName("Team number (optional)")
        self.team.setMaxLength(8)
        self.team.editingFinished.connect(lambda: self.changed.emit())
        self.body.addWidget(self.team)
        self.setMinimumWidth(200)

    def show_snapshot(self, index: int) -> None:
        if not self.snapshots:
            self.photo.setPixmap(QPixmap())
            self.photo.setText("No picture")
            self.flick.hide()
            return
        self.index = index % len(self.snapshots)
        pixmap = pixmap_from_b64(self.snapshots[self.index]["jpg"])
        if not pixmap.isNull():
            pixmap = pixmap.scaledToHeight(SNAPSHOT_HEIGHT, Qt.TransformationMode.SmoothTransformation)
        self.photo.setPixmap(pixmap)
        self.flick.setVisible(len(self.snapshots) > 1)
        self.snap_note.setText(f"Picture {self.index + 1} of {len(self.snapshots)}")

    def set_alliance(self, alliance: str | None, emit: bool = False) -> None:
        self.alliance = alliance
        self.red_btn.setChecked(alliance == "red")
        self.blue_btn.setChecked(alliance == "blue")
        self.dot._colour = alliance or "text_faint"
        self.dot.update()
        if emit:
            self.changed.emit()


class RobotCards(QWidget):
    """The heading ("Robots", what was found) and the cards in a reflowing grid (4 across, 2, then 1)."""

    changed = Signal(dict)
    export = Signal()

    def __init__(self):
        super().__init__()
        self.cards: dict[str, RobotCard] = {}
        self.info: dict = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(TokenLabel("Robots", "title", "text"))
        self.found = TokenLabel("", "body", "text_muted")
        self.found.setAccessibleName("Robots found")
        head.addWidget(self.found)
        head.addStretch(1)
        self.export_btn = make_button("Export CSV", "outline")
        self.export_btn.setToolTip("Save the shots and robots, with labels and team numbers, as CSV files")
        self.export_btn.clicked.connect(lambda *_: self.export.emit())
        head.addWidget(self.export_btn)
        layout.addWidget(holder(head))
        self.note = TokenLabel("", "caption", "text_faint", wrap=True)
        layout.addWidget(self.note)
        self.grid = GridFlowLayout(spacing=12, min_tile=200, columns=(4, 2, 1))
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)   # as tall as the cards need at this width (they reflow 4 / 2 / 1)
        self.setSizePolicy(policy)
        layout.addWidget(holder(self.grid))

    def show_result(self, result: dict, info: dict) -> None:
        """``result`` as shown (robot info applied); ``info`` what the user set."""
        self.info = {name: dict(entry) for name, entry in (info or {}).items()}
        names = robot_info.seen_robots(result)
        for name in list(self.cards):
            if name not in names:
                card = self.cards.pop(name)
                self.grid.removeWidget(card)
                card.deleteLater()
        plain = robot_info.labels(result, self.info, with_team=False)
        snaps = result.get("robot_snapshots") or {}
        per_robot = annotate.robot_stats(result.get("shots") or [])
        for name in names:
            card = self.cards.get(name)
            if card is None:
                card = self.cards[name] = RobotCard(name)
                card.changed.connect(lambda n=name: self._card_changed(n))
                self.grid.addWidget(card)
                card.show()   # a child added to a shown widget stays hidden until shown
            card.snapshots = snaps.get(name) or []
            card.show_snapshot(0)
            card.set_alliance(robot_info.alliance_of(result, name, self.info))
            card.title.setText(plain.get(name, name))
            card.setAccessibleName(f"Robot card {plain.get(name, name)}")
            team = self.info.get(name, {}).get("team", "")
            if card.team.text() != team and not card.team.hasFocus():
                card.team.setText(team)
            card.stats.setText(stats_text(per_robot.get(name)))
        self.grid.invalidate()   # cards added or removed: the grid's height for this width changes
        self._fit_height()
        self.found.setText(robot_info.found_text(result, self.info))
        if not names:
            self.note.setText("No robots were seen in this video.")
        elif robot_info.is_full_match(result, self.info):
            self.note.setText("Named by alliance from their bumpers. A team number is optional: it shows beside the "
                              "robot everywhere and is kept for this video.")
        else:
            self.note.setText("Not two red and two blue robots, which is fine for a practice video. If a robot's "
                              "colour is wrong, press Red or Blue on its card.")

    def _fit_height(self) -> None:
        """Never squeezed below what the cards need at this width (a page column of fixed cards around it would
        otherwise shrink it and clip the cards)."""
        width = self.width() if self.width() > 0 else self.sizeHint().width()
        self.setMinimumHeight(self.heightForWidth(width))
        self.updateGeometry()

    def resizeEvent(self, event):  # noqa: N802 (Qt name)
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_height()

    def _card_changed(self, name: str) -> None:
        card = self.cards[name]
        entry = self.info.setdefault(name, {})
        if card.alliance in robot_info.ALLIANCES:
            entry["alliance"] = card.alliance
        team = robot_info.clean_team(card.team.text())
        if team:
            entry["team"] = team
        else:
            entry.pop("team", None)
        if not entry:
            self.info.pop(name, None)
        self.changed.emit({n: dict(e) for n, e in self.info.items()})
