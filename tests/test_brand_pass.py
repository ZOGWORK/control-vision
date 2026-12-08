"""The brand pass (docs/DESIGN.md "Brand pass: as built"): Control Scout's font everywhere, the font picker and text
size, the white mark, the wash, readable widths, the New project date, plain-word Settings and the optional Control
Scout account (against a fake local server; no network)."""
import hashlib
import http.server
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def wait_until(predicate, timeout=10.0):
    from PySide6.QtTest import QTest
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        QTest.qWait(20)
    return predicate()


class IsolatedSettings:
    """Point the app's settings at an INI file in a temporary folder for the class (CONTROL_VISION_SETTINGS), so
    the tests never write this computer's real settings, and back afterwards."""

    @classmethod
    def isolate(cls):
        cls._settings_dir = tempfile.mkdtemp(prefix="cv-settings-")
        cls._previous = os.environ.get("CONTROL_VISION_SETTINGS")
        os.environ["CONTROL_VISION_SETTINGS"] = str(Path(cls._settings_dir) / "settings.ini")

    @classmethod
    def restore(cls):
        if cls._previous is None:
            os.environ.pop("CONTROL_VISION_SETTINGS", None)
        else:
            os.environ["CONTROL_VISION_SETTINGS"] = cls._previous


def close_window(window):
    from PySide6.QtCore import QCoreApplication, QEvent
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class MarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_the_mark_is_one_solid_colour_with_no_tile(self):
        from PySide6.QtGui import QColor
        from control_vision.ui import brand, tokens
        for size in (16, 22, 48, 256):
            image = brand.mark_pixmap(size).toImage()
            self.assertEqual(image.width(), size)
            self.assertEqual(image.pixelColor(0, 0).alpha(), 0, "no tile behind the mark")
            self.assertEqual(image.pixelColor(size - 1, size - 1).alpha(), 0)
            # The ring's left side, halfway down, is solid white.
            ring = image.pixelColor(round(size * 0.12), size // 2)
            self.assertEqual((ring.red(), ring.green(), ring.blue(), ring.alpha()), (255, 255, 255, 255))
        light = brand.mark_pixmap(48, 1.0, brand.mark_colour("light")).toImage().pixelColor(6, 24)
        self.assertEqual(light.name(), QColor(tokens.LIGHT.text).name())
        self.assertEqual(brand.mark_colour("dim"), "#ffffff")

    def test_the_title_bar_mark_follows_the_theme(self):
        from control_vision.ui import shell, theme, tokens
        theme.apply(tokens.LIGHT)
        try:
            pixel = shell.mark_pixmap(22).toImage().pixelColor(3, 11)
            self.assertEqual(pixel.name(), tokens.LIGHT.text)
        finally:
            theme.apply(tokens.DARK)
        self.assertEqual(shell.mark_pixmap(22).toImage().pixelColor(3, 11).name(), "#ffffff")

    def test_app_icon_has_every_size_and_the_ico_is_bundled(self):
        from control_vision.ui import brand
        icon = brand.app_icon()
        sizes = {size.width() for size in icon.availableSizes()}
        self.assertTrue({16, 32, 48, 256} <= sizes)
        root = Path(__file__).resolve().parents[1]
        ico = root / "control_vision" / "assets" / "brand" / "control-vision.ico"
        self.assertTrue(ico.is_file())
        self.assertEqual(ico.read_bytes()[:4], b"\x00\x00\x01\x00")   # ICO header
        count = int.from_bytes(ico.read_bytes()[4:6], "little")
        self.assertGreaterEqual(count, 4)
        self.assertIn("control-vision.ico", (root / "control_vision.spec").read_text(encoding="utf-8"))

    def test_app_icon_is_the_family_tile_with_the_wash(self):
        """The family app tile (Scout, Point, Scope): coloured glows along the top edge, Dark's page colour at the
        bottom, and transparent corners. A flat tile fails here."""
        from control_vision.ui import brand
        image = brand.icon_image(256)
        top_left, top_right = image.pixelColor(70, 6), image.pixelColor(200, 6)
        bottom = image.pixelColor(128, 248)
        self.assertGreater(top_left.blue() - top_left.red(), 12)     # slate: bluer than it is red
        self.assertGreater(top_right.red() - top_right.green(), 12)  # mauve: redder than it is green
        self.assertLess(max(bottom.red(), bottom.green(), bottom.blue()), 0x16)
        self.assertEqual(image.pixelColor(1, 1).alpha(), 0)


class WashTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_band_height_and_drift_keys(self):
        from control_vision.ui import tokens, wash
        self.assertEqual(wash.band_height(400), 180)
        self.assertEqual(wash.band_height(800), 224)
        self.assertEqual(wash.band_height(2000), 300)
        for index in range(3):
            rest = wash.drift_state(index, None)
            dx, dy, scale, opacity = tokens.WASH_DRIFT[index]["keys"][0]
            self.assertEqual((rest.scale, rest.opacity), (scale, opacity))
            for seconds in (0.0, 3.3, 9.0, 40.0):
                state = wash.drift_state(index, seconds)
                self.assertLessEqual(state.scale, 1.12 + 1e-9)
                self.assertGreaterEqual(state.opacity, 0.68 - 1e-9)
        # Out of step: the three glows are never at the same point of their loops.
        self.assertNotEqual(wash.drift_state(0, 5.0), wash.drift_state(1, 5.0))

    def test_drift_holds_while_busy_inactive_or_reduced(self):
        from PySide6.QtWidgets import QWidget
        from control_vision.ui import wash
        parent = QWidget()
        parent.resize(1200, 800)
        layer = wash.WashLayer(parent)
        parent.show()
        parent.activateWindow()
        layer.set_active(True)
        self.assertTrue(layer.isVisible())
        self.assertEqual(layer.height(), wash.band_height(800))
        drifting = layer.is_drifting()
        if parent.isActiveWindow():     # offscreen windows activate; if not, inactive holds the drift
            self.assertTrue(drifting)
        layer.set_busy(True)
        self.assertFalse(layer.is_drifting())
        layer.set_busy(False)
        layer.set_reduced_motion(True)
        self.assertFalse(layer.is_drifting())
        self.assertIsNone(layer.drift_seconds())
        self.assertFalse(layer.is_rising())
        layer.set_reduced_motion(False)
        layer.set_active(False)
        self.assertFalse(layer.isVisible())
        self.assertFalse(layer.is_drifting())
        with unittest.mock.patch.object(layer, "_window_active", return_value=False):
            layer.set_active(True)
            self.assertFalse(layer.is_drifting())

    def test_glows_are_cached_per_size_and_theme(self):
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QWidget
        from control_vision.ui import theme, tokens, wash
        parent = QWidget()
        parent.resize(900, 700)
        layer = wash.WashLayer(parent)
        layer.set_reduced_motion(True)
        layer.set_active(True)
        image = QImage(900, 300, QImage.Format.Format_ARGB32)
        layer.render(image)
        first = layer._glows[0].cacheKey()
        layer.render(image)
        self.assertEqual(layer._glows[0].cacheKey(), first, "same size and theme: the cached glow is reused")
        self.assertGreaterEqual(layer.frames, 2)
        theme.apply(tokens.LIGHT)
        try:
            layer.render(image)
            self.assertNotEqual(layer._glows[0].cacheKey(), first)
        finally:
            theme.apply(tokens.DARK)


class DateFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def test_the_date_defaults_to_today_and_ignores_a_stray_wheel(self):
        from PySide6.QtCore import QDate, QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QApplication
        from control_vision.app.pages.wizard import NewProjectWizard
        wizard = NewProjectWizard()
        today = QDate.currentDate()
        self.assertEqual(wizard.date.date(), today)
        self.assertEqual(wizard.spec().event_date, today.toString("yyyy-MM-dd"))
        # Scrolling the page over the field (no focus) used to step its year: 2026-12-02 became 2027-12-02.
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(wizard.date, event)
        self.assertEqual(wizard.date.date(), today)
        wizard.date.setDate(today.addYears(1))
        wizard.reset()
        self.assertEqual(wizard.date.date(), today)


class AccountFlowTests(IsolatedSettings, unittest.TestCase):
    """The whole "Continue with Control Scout" flow against a fake Scout on 127.0.0.1."""

    @classmethod
    def setUpClass(cls):
        cls.app = _app()
        cls.isolate()

    @classmethod
    def tearDownClass(cls):
        cls.restore()

    def setUp(self):
        self.server = FakeScout()
        self.base = self.server.base

    def tearDown(self):
        self.server.stop()

    def browser(self, url):
        """The system browser: Scout signs the user in and redirects back to the loopback listener."""
        threading.Thread(target=lambda: urllib.request.urlopen(url, timeout=10).read(), daemon=True).start()
        return True

    def test_pkce_matches_rfc_7636(self):
        from control_vision.scout import account
        self.assertEqual(account.challenge_for("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
                         "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")
        verifier = account.new_verifier()
        self.assertTrue(43 <= len(verifier) <= 128)

    def test_sign_in_end_to_end(self):
        from control_vision.scout import account
        flow = account.SignInFlow(self.browser, base=self.base, timeout=10)
        token, who = flow.run()
        self.assertEqual(token.access_token, "access-1")
        self.assertEqual(who.username, "sample_scout")
        self.assertEqual(who.initials(), "SS")
        start = self.server.start_params
        self.assertEqual(start["code_challenge_method"], "S256")
        self.assertEqual(start["client_id"], "control-vision")
        self.assertTrue(start["redirect_uri"].startswith("http://127.0.0.1:"))
        self.assertTrue(start["redirect_uri"].endswith("/callback"))
        self.assertEqual(start["scope"], "profile")
        self.assertEqual(self.server.token_form["grant_type"], "authorization_code")

    def test_not_switched_on_is_said_plainly_before_any_browser_opens(self):
        from control_vision.scout import account
        self.server.enabled = False
        opened = []
        with self.assertRaises(account.NotAvailable) as caught:
            account.SignInFlow(opened.append, base=self.base, timeout=5).run()
        self.assertEqual(str(caught.exception),
                         "Signing in with Control Scout isn't switched on yet. Everything works without an account.")
        self.assertEqual(opened, [])
        self.server.missing = True
        with self.assertRaises(account.NotAvailable):
            account.check_available(self.base)

    def test_a_wrong_state_is_refused(self):
        from control_vision.scout import account
        self.server.tamper_state = True
        with self.assertRaises(account.SignInError) as caught:
            account.SignInFlow(self.browser, base=self.base, timeout=10).run()
        self.assertIn("did not come from this window", str(caught.exception))
        self.assertIsNone(self.server.token_form)

    def test_cancel_and_timeout(self):
        from control_vision.scout import account
        flow = account.SignInFlow(lambda url: True, base=self.base, timeout=10)
        threading.Timer(0.3, flow.cancel).start()
        with self.assertRaises(account.Cancelled):
            flow.run()
        with self.assertRaises(account.SignInError) as caught:
            account.SignInFlow(lambda url: True, base=self.base, timeout=0.3).run()
        self.assertIn("timed out", str(caught.exception))

    def test_token_store_and_refresh(self):
        from PySide6.QtCore import QSettings
        from control_vision.scout import account
        store = account.AccountStore(QSettings(str(Path(self._settings_dir) / "store.ini"), QSettings.Format.IniFormat))
        token = account.Token("a", expires_at=time.time() + 3600, refresh_token="r1")
        who = account.Account(id="7", username="sample_scout", display_name="Sample Scout")
        store.save(token, who)
        self.assertEqual(store.token().access_token, "a")
        self.assertEqual(store.account().username, "sample_scout")
        raw = store.settings.value(account.SETTINGS_TOKEN_KEY)
        self.assertNotIn('"a"', raw, "the token is never stored as readable JSON")
        renewed = account.refresh(token, self.base)
        self.assertEqual(renewed.access_token, "access-2")
        store.clear()
        self.assertIsNone(store.account())

    def test_controller_and_window(self):
        from control_vision.app.pages.account import AccountController, AccountSection
        from control_vision.scout import account
        store = account.AccountStore()
        store.clear()
        controller = AccountController(store, self.browser, base=self.base, timeout=10)
        section = AccountSection(controller)
        self.assertEqual(controller.state(), "signed_out")
        self.assertEqual(section.sign_in_btn.text(), "Continue with Control Scout")
        controller.sign_in()
        self.assertEqual(controller.state(), "signing_in")
        self.assertTrue(wait_until(lambda: controller.state() == "signed_in"))
        self.assertEqual(section.username.text(), "sample_scout")
        self.assertFalse(section.signed_out.isVisibleTo(section))
        controller.sign_out()
        self.assertEqual(controller.state(), "signed_out")
        self.server.enabled = False
        failures = []
        controller.failed.connect(failures.append)
        controller.sign_in()
        self.assertTrue(wait_until(lambda: controller.state() == "signed_out" and failures))
        self.assertEqual(failures, [account.NOT_SWITCHED_ON])
        self.assertEqual(section.error.text(), account.NOT_SWITCHED_ON)


class WindowTests(IsolatedSettings, unittest.TestCase):
    """The built window: fonts, settings in plain words, the readable width, the wash's pages, the account pill."""

    @classmethod
    def setUpClass(cls):
        cls.app = _app()
        cls.isolate()
        cls._home = tempfile.TemporaryDirectory()
        os.environ["CONTROL_VISION_HOME"] = cls._home.name
        from control_vision.app import main_window as mw
        from control_vision.app import theme
        theme.save_mode("dark")
        cls.mw = mw
        cls.window = mw.MainWindow()
        cls.window.resize(1440, 900)
        cls.window.show()

    @classmethod
    def tearDownClass(cls):
        close_window(cls.window)
        os.environ.pop("CONTROL_VISION_HOME", None)
        cls._home.cleanup()
        cls.restore()

    def visible_widgets(self, root):
        from PySide6.QtWidgets import QWidget
        return [w for w in [root, *root.findChildren(QWidget)] if w.isVisible()]

    def test_no_fluent_widget_falls_back_to_segoe_ui(self):
        from PySide6.QtGui import QFontInfo
        from qfluentwidgets import qconfig
        from control_vision.ui import tokens
        self.assertEqual(qconfig.get(qconfig.fontFamilies)[0], tokens.FONT_UI)
        self.window.open_settings()
        try:
            checked = 0
            for root in (self.window, self.window.settings_dialog):
                for widget in self.visible_widgets(root):
                    widget.ensurePolished()
                    font = widget.font()
                    resolved = QFontInfo(font).family()
                    self.assertNotEqual(resolved, "Segoe UI", f"{type(widget).__name__} {widget.objectName()}")
                    self.assertNotIn(font.families()[0] if font.families() else font.family(),
                                     ("Segoe UI", "Microsoft YaHei"), type(widget).__name__)
                    checked += 1
            self.assertGreater(checked, 100)
        finally:
            self.window.settings_dialog.reject()

    def test_font_picker_and_text_size(self):
        from qfluentwidgets import qconfig
        from control_vision.app import theme
        from control_vision.ui import theme as ui_theme
        from control_vision.ui import tokens
        window = self.window
        self.assertEqual(window.font_combo.itemText(0), "Inter (Control Scout)")
        self.assertEqual(window.font_combo.currentData(), "Inter")
        self.assertEqual((window.text_size_slider.minimum(), window.text_size_slider.maximum()), (11, 18))
        self.assertEqual(window.text_size_slider.value(), 13)
        other = next(window.font_combo.itemData(i) for i in range(1, window.font_combo.count())
                     if window.font_combo.itemData(i) not in ("Inter", "Segoe UI"))
        window.font_combo.setCurrentIndex(window.font_combo.findData(other))
        try:
            self.assertEqual(theme.saved_font_family(), other)
            self.assertEqual(ui_theme.ui_family(), other)
            self.assertEqual(qconfig.get(qconfig.fontFamilies)[0], other)
            self.assertEqual(self.app.font().families()[0], other)
            self.assertEqual(window.font_preview.font().families()[0], other)
            # Big numbers and codes keep their own families.
            self.assertEqual(ui_theme.kpi().families()[0], tokens.FONT_DISPLAY)
            self.assertEqual(ui_theme.code().families()[0], tokens.FONT_MONO)
            window.text_size_slider.setValue(16)
            self.assertEqual(theme.saved_body_px(), 16)
            self.assertEqual(self.app.font().pixelSize(), 16)
            self.assertEqual(ui_theme.font("page_title").pixelSize(), round(20 * 16 / 13))
        finally:
            window.font_reset_btn.click()
        self.assertEqual((theme.saved_font_family(), theme.saved_body_px()), ("Inter", 13))
        self.assertEqual(window.font_combo.currentData(), "Inter")
        self.assertEqual(window.text_size_slider.value(), 13)
        self.assertEqual(self.app.font().pixelSize(), 13)
        self.assertEqual(qconfig.get(qconfig.fontFamilies)[0], "Inter")

    def test_settings_speak_plain_words_and_keep_their_keys(self):
        from PySide6.QtWidgets import QLabel
        window = self.window
        texts = {label.text() for label in window.settings_dialog.findChildren(QLabel)}
        for plain in ("Detector model", "Robot re-identification model (optional)",
                      "FFmpeg (leave blank to use the one on this computer)"):
            self.assertIn(plain, texts)
        for jargon in ("YOLO11n ONNX model", "Optional local ReID embeddings (ONNX) or compatible YOLO .pt",
                       "FFmpeg executable (blank uses PATH)"):
            self.assertNotIn(jargon, texts)
        self.assertIn("ONNX", window.model_path_edit.toolTip())
        self.assertEqual([window.tracking_mode.itemData(i) for i in range(window.tracking_mode.count())],
                         ["yolo", "seeded_optical_flow"])
        with tempfile.TemporaryDirectory() as folder:
            with unittest.mock.patch.object(window, "project_dir", return_value=Path(folder)):
                window.model_path_edit.setText("m.onnx")
                window.save_settings()
            saved = json.loads((Path(folder) / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(set(saved), {"model_path", "reid_model_path", "ffmpeg_path", "confidence", "sample_fps",
                                      "tracking_mode"})

    def test_overview_pages_get_the_wash_and_a_readable_width(self):
        from control_vision.ui import page
        window, mw = self.window, self.mw
        window.tabs.setCurrentIndex(mw.HOME_TAB)
        self.assertTrue(window.wash.is_active())
        self.assertTrue(window.home_page.property("washed"))
        self.assertEqual(window.page_column.maximumWidth(), page.READABLE_WIDTH)
        window.tabs.setCurrentIndex(mw.PROJECTS_TAB)
        self.assertTrue(window.wash.is_active())
        self.assertFalse(window.home_page.property("washed"))
        window.tabs.setCurrentIndex(mw.WIZARD_TAB)
        self.assertFalse(window.wash.is_active())
        self.assertEqual(window.page_column.maximumWidth(), page.READABLE_WIDTH)
        self.assertLessEqual(window.wizard.form_column.maximumWidth(), 760)
        window.tabs.setCurrentIndex(1)   # Set up and process: video, full width, no wash
        self.assertFalse(window.wash.is_active())
        self.assertGreater(window.page_column.maximumWidth(), 10000)
        window._show_processing(True)
        self.assertFalse(window.wash.is_drifting())
        window._show_processing(False)
        window.tabs.setCurrentIndex(mw.HOME_TAB)

    def test_wizard_steps_are_a_compact_card(self):
        window = self.window
        window.show_new_project_wizard()
        wait_until(lambda: window.wizard.steps_card.height() > 0, 2)
        self.assertLess(window.wizard.steps_card.height(), 320)
        window.tabs.setCurrentIndex(self.mw.HOME_TAB)

    def test_account_pill_and_welcome(self):
        from control_vision.scout import account
        window = self.window
        self.assertEqual(window.top_scout.text(), "Local only")
        window.account._account = account.Account(id="1", username="sample_scout", display_name="Sample Scout")
        with unittest.mock.patch.object(window.account.store, "token", return_value=account.Token("x")):
            window.account.changed.emit()
            self.assertEqual(window.top_scout.value(), "sample_scout")
            self.assertEqual(window.top_scout.avatar(), "SS")
        window.account._account = None
        window.account.changed.emit()
        self.assertEqual(window.top_scout.text(), "Local only")
        self.assertIsNone(window.top_scout.avatar())
        window.account.store.settings.remove(account.SETTINGS_WELCOME_KEY)
        self.assertTrue(window.maybe_show_welcome())
        self.assertEqual(window.welcome.skip_btn.text(), "Continue without an account")
        self.assertEqual(window.welcome.continue_btn.text(), "Continue with Control Scout")
        window.welcome.skip_btn.click()
        self.assertIsNone(window.welcome)
        self.assertFalse(window.maybe_show_welcome(), "the welcome shows once")


class FakeScout:
    """A tiny Control Scout with the app sign-in endpoints of docs/SCOUT_SIGN_IN.md, on 127.0.0.1."""

    def __init__(self):
        fake = self
        self.enabled, self.missing, self.tamper_state = True, False, False
        self.start_params = None
        self.token_form = None
        self.codes = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def json(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                url = urllib.parse.urlsplit(self.path)
                query = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
                if fake.missing:
                    return self.json(404, {"error": "not_found"})
                if url.path == "/api/auth/app":
                    return self.json(200, {"enabled": fake.enabled, "scopes": ["profile"]})
                if url.path == "/api/auth/app/start":
                    fake.start_params = query
                    fake.codes["code-1"] = query["code_challenge"]
                    state = "forged" if fake.tamper_state else query["state"]
                    target = f"{query['redirect_uri']}?{urllib.parse.urlencode({'code': 'code-1', 'state': state})}"
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.end_headers()
                    return None
                if url.path == "/api/auth/me":
                    if self.headers.get("Authorization") not in ("Bearer access-1", "Bearer access-2"):
                        return self.json(401, {"error": "unauthorized"})
                    return self.json(200, {"user": {"id": 7, "username": "sample_scout", "displayName": "Sample Scout",
                                                    "avatarUrl": None, "controlPointLinked": True}})
                return self.json(404, {"error": "not_found"})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                form = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(length).decode()).items()}
                if self.path == "/api/auth/app/token":
                    if form.get("grant_type") == "refresh_token":
                        ok = form.get("refresh_token") == "r1"
                        return self.json(200 if ok else 400, {"access_token": "access-2", "token_type": "Bearer",
                                                              "expires_in": 3600, "refresh_token": "r2"}
                                         if ok else {"error": "invalid_grant"})
                    fake.token_form = form
                    challenge = fake.codes.pop(form.get("code"), None)
                    import base64
                    digest = base64.urlsafe_b64encode(
                        hashlib.sha256(form.get("code_verifier", "").encode()).digest()).rstrip(b"=").decode()
                    if challenge is None or digest != challenge:
                        return self.json(400, {"error": "invalid_grant"})
                    return self.json(200, {"access_token": "access-1", "token_type": "Bearer", "expires_in": 3600,
                                           "refresh_token": "r1", "scope": "profile"})
                if self.path == "/api/auth/app/revoke":
                    return self.json(200, {})
                return self.json(404, {"error": "not_found"})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


import unittest.mock  # noqa: E402  (used by the tests above)

if __name__ == "__main__":
    unittest.main()
