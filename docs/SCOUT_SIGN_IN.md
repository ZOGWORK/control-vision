# Continue with Control Scout: the app sign-in contract

**Status:** the Control Vision client is built (`control_vision/scout/account.py`, `control_vision/app/pages/account.py`)
and tested against a fake server (`tests/test_brand_pass.py`, `FakeScout`). **Control Scout does not have these
endpoints yet.** Its server has cookie sessions, Google and Control Point sign-in (`server/auth/routes.ts`). Until the
endpoints below exist, the app says "Signing in with Control Scout isn't switched on yet. Everything works without
an account." and carries on. This file is the spec for the server side.

## What it is for

An account is optional. Control Vision does everything locally with no account and never asks twice: the first-run
welcome offers "Continue with Control Scout" and "Continue without an account", and Settings › Account links or
unlinks later. A Control Scout account, or a Control Point account (Scout already accepts Control Point sign-in), can
be linked. Today linking only shows who is signed in (the title bar pill shows the username instead of "Local only").
Later it will sync videos and predictions; that needs the `sync` scope below and its own endpoints.

## The flow

OAuth 2.0 authorization code grant ([RFC 6749 §4.1](https://www.rfc-editor.org/rfc/rfc6749#section-4.1)) with PKCE
([RFC 7636](https://www.rfc-editor.org/rfc/rfc7636), S256 only) for a native app with a loopback redirect
([RFC 8252 §7.3](https://www.rfc-editor.org/rfc/rfc8252#section-7.3)). The app is a public client: it has no secret.

```
Control Vision                         System browser                     Control Scout
  GET /api/auth/app  ───────────────────────────────────────────────────▶ {"enabled": true, ...}
  listen on 127.0.0.1:<random port>
  open browser ─────────▶ GET /api/auth/app/start?...  ───────────────────▶ sign in (Scout / Google / Control Point),
                                                                           ask to link "Control Vision" (first time)
                          ◀── 302 http://127.0.0.1:<port>/callback?code=…&state=…
  ◀── GET /callback?code&state (one request, then the listener closes)
  POST /api/auth/app/token (code + code_verifier) ─────────────────────────▶ {"access_token", "refresh_token", ...}
  GET /api/auth/me  (Authorization: Bearer …) ─────────────────────────────▶ {"user": {...}}
```

Base URL: `https://controlscout.org`; the app reads `CONTROL_VISION_SCOUT_URL` instead when it is set (testing).
`client_id` is `control-vision`. All JSON responses are `Content-Type: application/json`.

### 1. `GET /api/auth/app`: is app sign-in on?

```json
200 {"enabled": true, "scopes": ["profile"]}
```

The app checks this before opening a browser. A 404, a response that is not JSON (the SPA's HTML) or `"enabled":
false` means "not switched on": the app shows the message above and opens nothing. This lets Scout turn the feature
off without breaking older apps.

### 2. `GET /api/auth/app/start`: the browser page

| Query | Value |
|---|---|
| `response_type` | `code` |
| `client_id` | `control-vision` |
| `redirect_uri` | `http://127.0.0.1:<port>/callback`. The server must accept **any port** on `127.0.0.1` with exactly the path `/callback` (RFC 8252 §7.3), and nothing else: not `localhost`, not another host or path |
| `code_challenge` | base64url (no padding) of SHA-256 of the verifier, 43 characters |
| `code_challenge_method` | `S256` (the only one accepted) |
| `state` | an opaque random string; return it unchanged |
| `scope` | space-separated; `profile` today |

The page signs the user in the usual ways (a Scout session cookie counts; Google; Control Point), then shows a
one-time consent the first time: "Control Vision on this computer wants to see your username and picture." On
**Allow** it redirects `302` to `redirect_uri?code=<code>&state=<state>`. On **Cancel**, `redirect_uri?error=
access_denied&state=<state>`. A bad request (unknown client, bad redirect URI, missing challenge) shows an error page
and does **not** redirect.

The code: single use, bound to `client_id`, `redirect_uri` and `code_challenge`, valid for **60 seconds**.

The app's listener answers the callback with a small page ("Signed in. You can close this tab and go back to
Control Vision."), answers only once, refuses a `state` it did not send, and gives up after 5 minutes or when the
user presses Cancel.

### 3. `POST /api/auth/app/token`: code for tokens

`Content-Type: application/x-www-form-urlencoded`

| Field | Value |
|---|---|
| `grant_type` | `authorization_code` |
| `code` | from the redirect |
| `redirect_uri` | the same one as in step 2 |
| `client_id` | `control-vision` |
| `code_verifier` | 43-128 characters; the app sends 86 |

```json
200 {"access_token": "…", "token_type": "Bearer", "expires_in": 3600,
     "refresh_token": "…", "scope": "profile"}
```

Errors are RFC 6749 §5.2 JSON with status 400: `{"error": "invalid_grant", "error_description": "…"}` for a wrong,
used or expired code or a verifier that does not match; `invalid_request`, `invalid_client`, `unsupported_grant_type`.

**Refresh** (same endpoint): `grant_type=refresh_token`, `refresh_token`, `client_id`. Returns the same shape with a
**new** refresh token; the old one stops working (rotation). Reusing an old refresh token revokes the whole grant.

Lifetimes: access token **1 hour**; refresh token **90 days since last use**, rotated on every refresh. Tokens are
opaque random strings (store only their hashes); they are not cookies and never set one.

### 4. `GET /api/auth/me` with `Authorization: Bearer <access_token>`

The existing endpoint, accepting a bearer token as well as the session cookie, with the same answer:

```json
200 {"user": {"id": 7, "username": "sample_scout", "displayName": "Sample Scout", "avatarUrl": null,
              "controlPointLinked": true, ...}}
```

The app reads `id`, `username` (falling back to `displayName`, then `email`), `displayName`, `avatarUrl` and
`controlPointLinked`. An invalid or expired token: `401 {"error": "unauthorized"}`. `{"user": null}` is treated as
"not accepted". A bearer request must not also need a CSRF token, and must not set or refresh a cookie.

### 5. `POST /api/auth/app/revoke`: sign out

RFC 7009: form fields `token` (the refresh token, or the access token) and `client_id`. Always `200 {}`. Revokes the
grant on the server. The app forgets its tokens first and calls this in the background; it never waits on it.

## Scopes

| Scope | Gives | When |
|---|---|---|
| `profile` | `GET /api/auth/me` | Now |
| `sync` | Upload and list the user's match videos and predictions (endpoints to be specified) | Later. The app will ask for it with a second consent, never silently |

A token is accepted only for the endpoints its scopes cover; `/api/auth/me` with a `sync`-only token is a 403.

## On the app's side

- Storage: the token (access, refresh, expiry, scope) is kept in the app's settings on this computer only. On
  Windows it is encrypted for the signed-in Windows user with DPAPI (`CryptProtectData`); elsewhere it is stored
  as is (`keyring` is not a dependency yet). The profile (username, display name) is cached next to it so the title
  bar can show the username at start without going online.
- The app makes no network call at start. It talks to Scout only when the user presses the button, signs out, or
  (later) syncs.
- Rate limits and abuse: per-IP limits on `/start` and `/token` like the existing email sign-in (20 per 15 minutes)
  are fine; the app never retries on its own.
