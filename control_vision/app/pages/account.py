"""The optional Control Scout account in the app: the controller, Settings > Account and the first-run welcome.

Everything works with no account. The welcome shows once, on the first launch, with "Continue with Control Scout"
and "Continue without an account"; Settings > Account links or unlinks later. The title bar's account pill reads
"Local only" until someone signs in, then their username. The flow itself is ``control_vision.scout.account``.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QRectF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from control_vision.scout import account as scout
from control_vision.ui import brand, components, theme, tokens
from control_vision.ui.wash import WashLayer

LINK_LINE = ("Link your Control Scout account to sync videos and predictions later. A Control Point account works "
             "too. Everything works without one.")
WELCOME_LINE = "Analyse FTC match video on this computer: find the robots, count the cycles, check the score."


def open_in_browser(url: str) -> bool:
    return QDesktopServices.openUrl(QUrl(url))


class AccountController(QObject):
    """One source of truth for the account: ``state()`` is ``"signed_out"``, ``"signing_in"`` or ``"signed_in"``.

    ``changed`` fires on every state change; ``failed(message)`` when a sign-in did not finish (the message is
    already in plain words). The flow runs on a Python thread; its result comes back through queued signals."""

    changed = Signal()
    failed = Signal(str)
    _finished = Signal(object, object)
    _errored = Signal(str, bool)

    def __init__(self, store: scout.AccountStore | None = None, open_browser=open_in_browser, base: str | None = None,
                 timeout: float = scout.TIMEOUT_S, parent: QObject | None = None):
        super().__init__(parent)
        self.store = store or scout.AccountStore()
        self.open_browser = open_browser
        self.base = base
        self.timeout = timeout
        self._account = self.store.account()
        self._flow: scout.SignInFlow | None = None
        self.last_error = ""
        self._finished.connect(self._on_finished, Qt.ConnectionType.QueuedConnection)
        self._errored.connect(self._on_error, Qt.ConnectionType.QueuedConnection)

    def account(self) -> scout.Account | None:
        return self._account

    def state(self) -> str:
        if self._flow is not None:
            return "signing_in"
        return "signed_in" if self._account is not None else "signed_out"

    def sign_in(self) -> None:
        if self._flow is not None:
            return
        self.last_error = ""
        flow = scout.SignInFlow(self.open_browser, base=self.base, timeout=self.timeout)
        self._flow = flow
        self.changed.emit()

        def work():
            try:
                token, account = flow.run()
            except scout.SignInError as exc:
                self._errored.emit(str(exc), isinstance(exc, scout.Cancelled))
            except Exception:  # noqa: BLE001 - never let a thread take the app down; say it in plain words
                self._errored.emit("Sign-in did not finish. Try again.", False)
            else:
                self._finished.emit(token, account)

        threading.Thread(target=work, name="scout-sign-in", daemon=True).start()

    def cancel(self) -> None:
        if self._flow is not None:
            self._flow.cancel()

    def sign_out(self) -> None:
        token = self.store.token()
        self.store.clear()
        self._account = None
        self.changed.emit()
        if token is not None:
            threading.Thread(target=scout.revoke, args=(token, self.base), daemon=True).start()

    def _on_finished(self, token, account):
        self._flow = None
        self.store.save(token, account)
        self._account = account
        self.changed.emit()

    def _on_error(self, message: str, cancelled: bool):
        self._flow = None
        self.last_error = "" if cancelled else message
        self.changed.emit()
        if not cancelled:
            self.failed.emit(message)


class Avatar(QWidget):
    """A round avatar with the account's initials, ink 14% behind text 600."""

    def __init__(self, size: int = 36, parent: QWidget | None = None):
        super().__init__(parent)
        self._initials = ""
        self.setFixedSize(size, size)

    def set_initials(self, initials: str) -> None:
        self._initials = initials
        self.update()

    def initials(self) -> str:
        return self._initials

    def paintEvent(self, event):  # noqa: N802 (Qt name)
        t = theme.TOKENS
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.ink(t, 0.14)))
        painter.drawEllipse(QRectF(self.rect()))
        font = theme.body_strong()
        font.setPixelSize(max(9, round(self.height() * 0.38)))
        font.setWeight(font.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(t.text))
        painter.drawText(QRectF(self.rect()), Qt.AlignmentFlag.AlignCenter, self._initials)


class AccountSection(QWidget):
    """Settings > Account. Signed out: the button and one line on what linking does. Signing in: a line and Cancel.
    Signed in: the avatar, the username and Sign out."""

    def __init__(self, controller: AccountController, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        # Signed out
        self.signed_out = QWidget()
        out = QVBoxLayout(self.signed_out)
        out.setContentsMargins(0, 0, 0, 0)
        out.setSpacing(8)
        self.line = components.TokenLabel(LINK_LINE, "body", "text_muted", wrap=True)
        self.sign_in_btn = components.make_button("Continue with Control Scout", "outline")
        self.sign_in_btn.setAccessibleName("Continue with Control Scout")
        self.sign_in_btn.clicked.connect(controller.sign_in)
        row = QHBoxLayout()
        row.addWidget(self.sign_in_btn)
        row.addStretch(1)
        out.addWidget(self.line)
        out.addLayout(row)
        # Signing in
        self.waiting = QWidget()
        wait = QHBoxLayout(self.waiting)
        wait.setContentsMargins(0, 0, 0, 0)
        self.waiting_text = components.TokenLabel("Finish signing in in your browser…", "body", "text_muted")
        self.cancel_btn = components.make_button("Cancel", "plain")
        self.cancel_btn.clicked.connect(controller.cancel)
        wait.addWidget(self.waiting_text)
        wait.addStretch(1)
        wait.addWidget(self.cancel_btn)
        # Signed in
        self.signed_in = QWidget()
        signed = QHBoxLayout(self.signed_in)
        signed.setContentsMargins(0, 0, 0, 0)
        signed.setSpacing(12)
        self.avatar = Avatar(36)
        names = QVBoxLayout()
        names.setSpacing(0)
        self.username = components.TokenLabel("", "body_strong", "text")
        self.detail = components.TokenLabel("", "small", "text_faint")
        names.addWidget(self.username)
        names.addWidget(self.detail)
        self.sign_out_btn = components.make_button("Sign out", "outline")
        self.sign_out_btn.clicked.connect(controller.sign_out)
        signed.addWidget(self.avatar)
        signed.addLayout(names, 1)
        signed.addWidget(self.sign_out_btn)
        # Errors (not switched on yet, offline, cancelled in the browser...)
        self.error = components.Callout("", "info", wrap=True)
        self.error.hide()
        for widget in (self.signed_out, self.waiting, self.signed_in, self.error):
            layout.addWidget(widget)
        controller.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        state = self.controller.state()
        self.signed_out.setVisible(state == "signed_out")
        self.waiting.setVisible(state == "signing_in")
        self.signed_in.setVisible(state == "signed_in")
        account = self.controller.account()
        if account is not None:
            self.avatar.set_initials(account.initials())
            self.username.setText(account.username)
            linked = " · Control Point linked" if account.control_point_linked else ""
            self.detail.setText(f"Control Scout account{linked}")
        message = self.controller.last_error
        self.error.setText(message)
        self.error.set_tone("info" if message == scout.NOT_SWITCHED_ON else "danger")
        self.error.setVisible(bool(message) and state == "signed_out")


class WelcomeScreen(QWidget):
    """The first-run welcome, over the whole window: the wash, the white mark, one line about the app, "Continue
    with Control Scout" and "Continue without an account". ``done`` fires when either is chosen (or sign-in
    finishes); the window then records that it was seen and closes it."""

    done = Signal()

    def __init__(self, controller: AccountController, parent: QWidget):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("Welcome")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.wash = WashLayer(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(2)
        column = QWidget()
        column.setFixedWidth(440)
        inner = QVBoxLayout(column)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(16)
        self.mark = QLabel()
        self.mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mark.setFixedHeight(72)
        self.mark.setAccessibleName("Control Vision")
        self.title = components.TokenLabel("Control Vision", "score", "text")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.line = components.TokenLabel(WELCOME_LINE, "body", "text_muted", wrap=True)
        self.line.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.continue_btn = components.make_button("Continue with Control Scout", "primary", size="lg")
        self.continue_btn.clicked.connect(controller.sign_in)
        self.skip_btn = components.make_button("Continue without an account", "plain", size="lg")
        self.skip_btn.clicked.connect(self.done.emit)
        self.note = components.TokenLabel("A Control Point account works too. You can link one later in Settings.",
                                          "small", "text_faint", wrap=True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error = components.Callout("", "info", wrap=True)
        self.error.hide()
        self.waiting = components.TokenLabel("Finish signing in in your browser…", "small", "text_muted")
        self.waiting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cancel_btn = components.make_button("Cancel", "plain", size="sm")
        self.cancel_btn.clicked.connect(controller.cancel)
        inner.addWidget(self.mark)
        inner.addWidget(self.title)
        inner.addWidget(self.line)
        inner.addSpacing(8)
        inner.addWidget(self.continue_btn)
        inner.addWidget(self.skip_btn)
        inner.addWidget(self.waiting)
        inner.addWidget(self.cancel_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        inner.addWidget(self.error)
        inner.addWidget(self.note)
        outer.addWidget(column, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(3)
        controller.changed.connect(self._refresh)
        self.restyle()
        self._refresh()

    def restyle(self):
        t = theme.TOKENS
        self.setStyleSheet(f"QWidget#Welcome {{ background: {t.bg}; }}")
        self.mark.setPixmap(brand.mark_pixmap(64, max(1.0, self.devicePixelRatioF()), brand.mark_colour(t.name)))
        self.update()

    def _refresh(self):
        state = self.controller.state()
        self.continue_btn.setVisible(state == "signed_out")
        self.waiting.setVisible(state == "signing_in")
        self.cancel_btn.setVisible(state == "signing_in")
        message = self.controller.last_error
        self.error.setText(message)
        self.error.set_tone("info" if message == scout.NOT_SWITCHED_ON else "danger")
        self.error.setVisible(bool(message))
        if state == "signed_in":
            self.done.emit()

    def showEvent(self, event):  # noqa: N802 (Qt name)
        self.raise_()
        self.wash.set_active(True)
        super().showEvent(event)

    def hideEvent(self, event):  # noqa: N802 (Qt name)
        self.wash.set_active(False)
        super().hideEvent(event)

    def keyPressEvent(self, event):  # noqa: N802 (Qt name)
        if event.key() == Qt.Key.Key_Escape:
            self.done.emit()
            return
        super().keyPressEvent(event)
