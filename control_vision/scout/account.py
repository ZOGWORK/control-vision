"""An optional Control Scout account: "Continue with Control Scout" (docs/SCOUT_SIGN_IN.md has the contract).

Control Vision works entirely without an account. Linking one (Control Scout's own, or a Control Point account,
which Scout accepts) is for later features: syncing videos and predictions online. Nothing here runs unless the
user presses the button, and nothing is sent anywhere else.

The flow is OAuth 2.0 authorization code with PKCE (RFC 7636) and a loopback redirect (RFC 8252):

1. ``GET {base}/api/auth/app`` says whether app sign-in is switched on. A 404, a page that is not JSON, or
   ``"enabled": false`` means it is not, and the user is told so before any browser opens.
2. A one-shot HTTP listener starts on ``127.0.0.1`` at a random port; the system browser opens
   ``{base}/api/auth/app/start?...`` with the PKCE challenge, a random ``state`` and
   ``redirect_uri=http://127.0.0.1:<port>/callback``.
3. Scout signs the user in (its own page, Google, Control Point...) and redirects to the listener with ``code`` and
   ``state``. A wrong ``state`` is refused; the listener answers one request and closes; the wait times out and can
   be cancelled.
4. ``POST {base}/api/auth/app/token`` swaps the code (with the PKCE verifier) for a bearer token, and
   ``GET {base}/api/auth/me`` with it says who signed in.

The token is kept on this computer only: in Windows it is encrypted for the signed-in Windows user with DPAPI
(``CryptProtectData``) before it goes into the app's settings; elsewhere it is stored as is in the settings
(``keyring`` is not a dependency, and adding one for this is not worth it yet). The base URL is
``https://controlscout.org``, or ``CONTROL_VISION_SCOUT_URL`` for testing.
"""
from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable

DEFAULT_BASE_URL = "https://controlscout.org"
BASE_URL_ENV = "CONTROL_VISION_SCOUT_URL"
CLIENT_ID = "control-vision"
SCOPES = ("profile",)                 # "sync" comes with syncing
TIMEOUT_S = 300                       # how long the browser has to come back
HTTP_TIMEOUT_S = 15
NOT_SWITCHED_ON = "Signing in with Control Scout isn't switched on yet. Everything works without an account."
SETTINGS_TOKEN_KEY = "account/token"
SETTINGS_PROFILE_KEY = "account/profile"
SETTINGS_WELCOME_KEY = "account/welcome_seen"

CALLBACK_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Control Vision</title>
<style>body{{font-family:Inter,"Segoe UI",system-ui,sans-serif;background:#0a0a0b;color:#f4f4f5;display:grid;
place-items:center;height:100vh;margin:0}}main{{max-width:28rem;text-align:center}}p{{color:#a1a1aa}}</style>
</head><body><main><h1>{title}</h1><p>{text}</p></main></body></html>"""


class SignInError(Exception):
    """Sign-in did not finish; the message is for the user, in plain words."""


class NotAvailable(SignInError):
    """Scout does not offer app sign-in (yet)."""

    def __init__(self, message: str = NOT_SWITCHED_ON):
        super().__init__(message)


class Cancelled(SignInError):
    def __init__(self, message: str = "Sign-in was cancelled."):
        super().__init__(message)


def base_url() -> str:
    """Scout's address: ``CONTROL_VISION_SCOUT_URL`` when set (testing), else https://controlscout.org."""
    return (os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")


# ---- PKCE ------------------------------------------------------------------------------------------------------------
def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def new_verifier() -> str:
    """A PKCE code verifier: 64 random bytes as base64url, 86 characters (RFC 7636 allows 43-128)."""
    return _b64url(secrets.token_bytes(64))


def challenge_for(verifier: str) -> str:
    """The S256 challenge: base64url(sha256(verifier)), no padding."""
    return _b64url(hashlib.sha256(verifier.encode("ascii")).digest())


# ---- Tokens and the account ------------------------------------------------------------------------------------------
@dataclass
class Token:
    access_token: str
    token_type: str = "Bearer"
    expires_at: float | None = None     # seconds since the epoch; None: no stated lifetime
    refresh_token: str | None = None
    scope: str = ""

    @classmethod
    def from_response(cls, data: dict, now: float | None = None) -> "Token":
        if not isinstance(data, dict) or not isinstance(data.get("access_token"), str) or not data["access_token"]:
            raise SignInError("Control Scout sent back a sign-in answer this version cannot read.")
        if str(data.get("token_type", "Bearer")).lower() != "bearer":
            raise SignInError("Control Scout sent back a kind of token this version cannot use.")
        expires_in = data.get("expires_in")
        now = time.time() if now is None else now
        expires_at = now + float(expires_in) if isinstance(expires_in, (int, float)) and expires_in > 0 else None
        refresh = data.get("refresh_token") if isinstance(data.get("refresh_token"), str) else None
        return cls(data["access_token"], "Bearer", expires_at, refresh, str(data.get("scope", "")))

    def expired(self, now: float | None = None, margin: float = 60.0) -> bool:
        return self.expires_at is not None and (time.time() if now is None else now) >= self.expires_at - margin


@dataclass
class Account:
    id: str
    username: str
    display_name: str = ""
    avatar_url: str | None = None
    control_point_linked: bool = False
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_me(cls, data: dict) -> "Account":
        user = data.get("user") if isinstance(data, dict) else None
        if not isinstance(user, dict) or user.get("id") in (None, ""):
            raise SignInError("Control Scout did not accept the sign-in. Try again.")
        username = user.get("username") or user.get("displayName") or user.get("email") or "Signed in"
        return cls(id=str(user["id"]), username=str(username), display_name=str(user.get("displayName") or ""),
                   avatar_url=user.get("avatarUrl") if isinstance(user.get("avatarUrl"), str) else None,
                   control_point_linked=bool(user.get("controlPointLinked")))

    def initials(self) -> str:
        """One or two letters for the avatar: the display name's first and last words, else the username's start."""
        words = [w for w in (self.display_name or self.username).replace("_", " ").replace("-", " ").split() if w]
        if not words:
            return "?"
        letters = words[0][0] + (words[-1][0] if len(words) > 1 else "")
        return letters.upper()


# ---- HTTP --------------------------------------------------------------------------------------------------------
def _request(url: str, *, data: dict | None = None, token: str | None = None, timeout: float = HTTP_TIMEOUT_S):
    """(status, parsed JSON or None) for a GET, or a form POST when ``data`` is given. Never raises on 4xx/5xx."""
    body = urllib.parse.urlencode(data).encode("ascii") if data is not None else None
    request = urllib.request.Request(url, data=body, method="POST" if data is not None else "GET")
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", "ControlVision")
    if body is not None:
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (https or the test URL)
            status, raw, kind = response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        status, raw, kind = exc.code, exc.read() or b"", exc.headers.get("Content-Type", "") if exc.headers else ""
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise SignInError("Control Scout could not be reached. Check the internet connection and try again.") from exc
    if "json" not in kind.lower():
        return status, None
    try:
        return status, json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return status, None


def check_available(base: str | None = None) -> dict:
    """Scout's app sign-in settings, or ``NotAvailable`` when it is not switched on (404, not JSON, disabled)."""
    base = base or base_url()
    status, data = _request(f"{base}/api/auth/app")
    if status != 200 or not isinstance(data, dict) or not data.get("enabled"):
        raise NotAvailable()
    return data


def fetch_me(token: Token, base: str | None = None) -> Account:
    status, data = _request(f"{(base or base_url())}/api/auth/me", token=token.access_token)
    if status == 401:
        raise SignInError("Control Scout signed this computer out. Sign in again.")
    if status != 200 or data is None:
        raise SignInError("Control Scout could not say who signed in. Try again.")
    return Account.from_me(data)


def exchange_code(code: str, verifier: str, redirect_uri: str, base: str | None = None) -> Token:
    status, data = _request(f"{(base or base_url())}/api/auth/app/token", data={
        "grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
        "client_id": CLIENT_ID, "code_verifier": verifier})
    if status == 404:
        raise NotAvailable()
    if status != 200 or data is None:
        reason = data.get("error_description") or data.get("error") if isinstance(data, dict) else None
        raise SignInError(f"Control Scout did not finish the sign-in{f' ({reason})' if reason else ''}. Try again.")
    return Token.from_response(data)


def refresh(token: Token, base: str | None = None) -> Token:
    """A new token from ``token``'s refresh token (the old refresh token stops working: they rotate)."""
    if not token.refresh_token:
        raise SignInError("Sign in again to keep using your Control Scout account.")
    status, data = _request(f"{(base or base_url())}/api/auth/app/token", data={
        "grant_type": "refresh_token", "refresh_token": token.refresh_token, "client_id": CLIENT_ID})
    if status != 200 or data is None:
        raise SignInError("Sign in again to keep using your Control Scout account.")
    return Token.from_response(data)


def revoke(token: Token, base: str | None = None) -> None:
    """Tell Scout to forget this computer's token (RFC 7009). Best effort: signing out never waits on it."""
    secret = token.refresh_token or token.access_token
    try:
        _request(f"{(base or base_url())}/api/auth/app/revoke", data={"token": secret, "client_id": CLIENT_ID},
                 timeout=5)
    except SignInError:
        pass


# ---- The loopback listener --------------------------------------------------------------------------------------------
class _Callback(http.server.BaseHTTPRequestHandler):
    server: "_LoopbackServer"

    def do_GET(self):  # noqa: N802 (http.server name)
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/callback":
            self.send_error(404)
            return
        params = {key: values[0] for key, values in urllib.parse.parse_qs(parsed.query).items()}
        ok = self.server.receive(params)
        title, text = (("Signed in", "You can close this tab and go back to Control Vision.") if ok else
                       ("Sign-in did not finish", "Go back to Control Vision and try again."))
        page = CALLBACK_PAGE.format(title=title, text=text).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(page)

    def log_message(self, *args):  # the app has no console; keep the listener quiet
        pass


class _LoopbackServer(http.server.HTTPServer):
    """Answers one ``/callback`` and remembers its parameters."""

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Callback)
        self.params: dict | None = None
        self.done = threading.Event()

    def receive(self, params: dict) -> bool:
        if self.params is None:
            self.params = params
            self.done.set()
        return "code" in params and "error" not in params

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/callback"


# ---- The whole flow ---------------------------------------------------------------------------------------------------
class SignInFlow:
    """One "Continue with Control Scout": ``run()`` blocks until signed in, failed, cancelled or timed out.

    ``open_browser(url)`` opens the system browser (QDesktopServices in the app; tests pass a fake that follows the
    redirect itself). ``cancel()`` may be called from another thread."""

    def __init__(self, open_browser: Callable[[str], object], base: str | None = None, timeout: float = TIMEOUT_S,
                 scopes: tuple[str, ...] = SCOPES):
        self.open_browser = open_browser
        self.base = (base or base_url()).rstrip("/")
        self.timeout = timeout
        self.scopes = scopes
        self.verifier = new_verifier()
        self.state = secrets.token_urlsafe(24)
        self._cancel = threading.Event()
        self._server: _LoopbackServer | None = None

    def cancel(self) -> None:
        self._cancel.set()
        server = self._server
        if server is not None:
            server.done.set()

    def start_url(self, redirect_uri: str) -> str:
        query = urllib.parse.urlencode({
            "response_type": "code", "client_id": CLIENT_ID, "redirect_uri": redirect_uri,
            "code_challenge": challenge_for(self.verifier), "code_challenge_method": "S256",
            "state": self.state, "scope": " ".join(self.scopes)})
        return f"{self.base}/api/auth/app/start?{query}"

    def run(self) -> tuple[Token, Account]:
        check_available(self.base)
        if self._cancel.is_set():
            raise Cancelled()
        server = _LoopbackServer()
        self._server = server
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        try:
            if self.open_browser(self.start_url(server.redirect_uri)) is False:
                raise SignInError("The browser could not be opened.")
            if not server.done.wait(self.timeout):
                raise SignInError("Sign-in timed out. Try again when you're ready.")
            if self._cancel.is_set():
                raise Cancelled()
            params = server.params or {}
        finally:
            server.shutdown()
            server.server_close()
            self._server = None
        if params.get("state") != self.state:
            raise SignInError("That sign-in did not come from this window, so it was ignored. Try again.")
        if "error" in params:
            if params["error"] == "access_denied":
                raise Cancelled("Sign-in was cancelled in the browser.")
            raise SignInError("Control Scout did not finish the sign-in. Try again.")
        code = params.get("code")
        if not code:
            raise SignInError("Control Scout did not finish the sign-in. Try again.")
        token = exchange_code(code, self.verifier, server.redirect_uri, self.base)
        account = fetch_me(token, self.base)
        return token, account


# ---- Keeping it on this computer ------------------------------------------------------------------------------------
def _dpapi(data: bytes, protect: bool) -> bytes | None:
    """Encrypt (or decrypt) ``data`` for the current Windows user; None where DPAPI is not available."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        buffer = ctypes.create_string_buffer(data, len(data))
        source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
        result = Blob()
        crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
        call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
        if not call(ctypes.byref(source), None, None, None, None, 0x1, ctypes.byref(result)):  # UI_FORBIDDEN
            return None
        try:
            return ctypes.string_at(result.pbData, result.cbData)
        finally:
            kernel32.LocalFree(result.pbData)
    except (AttributeError, OSError, ValueError):
        return None


class AccountStore:
    """The signed-in account and its token, in the app's settings (``QSettings``) on this computer.

    The token is DPAPI-encrypted on Windows ("dpapi:" prefix); elsewhere it is kept as base64 ("plain:")."""

    def __init__(self, settings=None):
        if settings is None:
            from control_vision.app.theme import settings as app_settings
            settings = app_settings()
        self.settings = settings

    def save(self, token: Token, account: Account) -> None:
        raw = json.dumps(asdict(token)).encode("utf-8")
        sealed = _dpapi(raw, protect=True)
        value = "dpapi:" + base64.b64encode(sealed).decode() if sealed else "plain:" + base64.b64encode(raw).decode()
        self.settings.setValue(SETTINGS_TOKEN_KEY, value)
        self.settings.setValue(SETTINGS_PROFILE_KEY, json.dumps(asdict(account)))
        self.settings.sync()

    def token(self) -> Token | None:
        value = self.settings.value(SETTINGS_TOKEN_KEY, "")
        if not isinstance(value, str) or ":" not in value:
            return None
        kind, _, payload = value.partition(":")
        try:
            raw = base64.b64decode(payload)
            raw = _dpapi(raw, protect=False) if kind == "dpapi" else raw
            return Token(**json.loads(raw.decode("utf-8"))) if raw else None
        except (ValueError, TypeError):
            return None

    def account(self) -> Account | None:
        """The account last signed in on this computer, read without going online."""
        value = self.settings.value(SETTINGS_PROFILE_KEY, "")
        if not value or self.token() is None:
            return None
        try:
            return Account(**json.loads(value))
        except (ValueError, TypeError):
            return None

    def clear(self) -> None:
        self.settings.remove(SETTINGS_TOKEN_KEY)
        self.settings.remove(SETTINGS_PROFILE_KEY)
        self.settings.sync()

    def welcome_seen(self) -> bool:
        return str(self.settings.value(SETTINGS_WELCOME_KEY, "")).lower() in ("true", "1")

    def set_welcome_seen(self) -> None:
        self.settings.setValue(SETTINGS_WELCOME_KEY, True)
        self.settings.sync()
