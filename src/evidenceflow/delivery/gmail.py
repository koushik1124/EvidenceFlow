"""Stdlib Gmail API OAuth2 client, MIME construction, secret redaction, and Desktop OAuth."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.policy import SMTP as SMTP_POLICY
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from evidenceflow.observability.sanitizer import redact_secrets_text
from evidenceflow.schemas import EmailPayload

GMAIL_SEND_ENDPOINT = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
GOOGLE_OAUTH_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_OAUTH_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
DEFAULT_TOKEN_PATH = Path(".secrets/gmail_token.json")
DEFAULT_CREDENTIALS_PATH = Path(".secrets/credentials.json")

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_CONFIRMED_REJECT_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422, 429})

HttpTransport = Callable[[str, dict[str, str], bytes, float], tuple[int, str]]


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub OAuth tokens, client secrets, auth codes, and Bearer credentials."""
    return redact_secrets_text(text, extra_secrets=extra_secrets)


class GmailError(Exception):
    """Base error for Gmail OAuth and delivery failures."""


class GmailRejectedError(GmailError):
    """Confirmed pre-acceptance rejection (bad auth/request/rate-limit); safe to classify FAILED."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class GmailAuthError(GmailRejectedError):
    """Pre-dispatch OAuth/credential configuration failure (never uncertain delivery)."""


class GmailConfigError(GmailRejectedError):
    """Invalid OAuth credentials file or loopback callback configuration."""


class GmailUncertainSendError(GmailError):
    """Post-dispatch timeout, network reset, or ambiguous 5xx/malformed 200 outcome."""


@runtime_checkable
class EmailSender(Protocol):
    """Protocol interface for confirmed email transport implementations."""

    def send_email(self, payload: EmailPayload) -> str:
        """Send payload and return the confirmed Gmail message ID."""
        ...


def _restrict_file_permissions(path: Path) -> None:
    if os.name != "nt" and path.exists():
        os.chmod(path, 0o600)


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    body_bytes: bytes,
    timeout_seconds: float,
) -> tuple[int, str]:
    """Stdlib urllib POST transport returning (status_code, decoded_body)."""
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read().decode("utf-8", errors="replace")
            return status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        return int(exc.code), body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GmailUncertainSendError(
            redact_secrets(f"Network or timeout failure during HTTP request: {exc}")
        ) from exc


def build_mime_email_message(payload: EmailPayload) -> EmailMessage:
    """Build a UTF-8 plain-text or multipart/alternative (plain + HTML) EmailMessage."""
    recipient = payload.recipient.strip()
    subject = payload.subject.strip()
    if any(ch in recipient for ch in ("\r", "\n")) or any(ch in subject for ch in ("\r", "\n")):
        raise GmailRejectedError("Email headers must not contain CR/LF characters.")

    msg = EmailMessage()
    msg["To"] = recipient
    msg["Subject"] = subject
    msg.set_content(payload.body, subtype="plain", charset="utf-8")
    if payload.html_body is not None:
        msg.add_alternative(payload.html_body, subtype="html", charset="utf-8")
    return msg


def encode_gmail_raw_message(payload: EmailPayload) -> str:
    """Serialize RFC 2822 MIME EmailMessage to URL-safe Base64 string."""
    mime_msg = build_mime_email_message(payload)
    raw_bytes = mime_msg.as_bytes(policy=SMTP_POLICY)
    return base64.urlsafe_b64encode(raw_bytes).decode("ascii")


def _parse_expiry_iso(raw_value: object) -> datetime | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return datetime.fromtimestamp(float(raw_value), tz=timezone.utc)
    if isinstance(raw_value, str) and raw_value.strip():
        dt = datetime.fromisoformat(raw_value.strip())
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return None


def _is_token_expired(
    expires_at: datetime | None,
    *,
    now: datetime,
    skew_seconds: int = 60,
) -> bool:
    if expires_at is None:
        return False
    return now + timedelta(seconds=skew_seconds) >= expires_at


def _save_token_file(token_path: Path, data: dict[str, Any]) -> None:
    """Atomically write token JSON via temp file + fsync + os.replace."""
    token_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{token_path.name}.",
        suffix=".tmp",
        dir=str(token_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        _restrict_file_permissions(tmp_path)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, token_path)
        _restrict_file_permissions(token_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_json_dict(path: Path, *, label: str) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GmailConfigError(redact_secrets(f"Failed to read {label} at {path}: {exc}")) from exc
    if not isinstance(loaded, dict):
        raise GmailConfigError(f"{label} at {path} must contain a JSON object.")
    return loaded


def refresh_access_token(
    *,
    client_id: str,
    client_secret: str,
    refresh_token: str,
    http_transport: HttpTransport | None = None,
    token_endpoint: str = GOOGLE_OAUTH_TOKEN_ENDPOINT,
    timeout_seconds: float = 15.0,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    token_path: Path | None = None,
) -> dict[str, Any]:
    """Refresh an OAuth2 access token via form-encoded POST and optionally save token JSON."""
    secrets_list = [client_id, client_secret, refresh_token]
    if not client_id.strip() or not client_secret.strip() or not refresh_token.strip():
        raise GmailAuthError(
            "Missing client_id, client_secret, or refresh_token for OAuth refresh."
        )

    form_bytes = urllib.parse.urlencode(
        {
            "client_id": client_id.strip(),
            "client_secret": client_secret.strip(),
            "refresh_token": refresh_token.strip(),
            "grant_type": "refresh_token",
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    transport = http_transport or _default_http_transport

    try:
        status_code, raw_body = transport(token_endpoint, headers, form_bytes, timeout_seconds)
    except GmailError as exc:
        raise GmailAuthError(
            redact_secrets(f"OAuth token refresh request failed: {exc}", secrets_list)
        ) from exc
    except Exception as exc:
        raise GmailAuthError(
            redact_secrets(f"OAuth token refresh transport failure: {exc}", secrets_list)
        ) from exc

    if status_code != 200:
        err_code = ""
        try:
            err_json = json.loads(raw_body)
            if isinstance(err_json, dict) and err_json.get("error"):
                err_code = f" ({err_json['error']})"
        except json.JSONDecodeError:
            pass
        raise GmailAuthError(
            redact_secrets(
                f"OAuth token refresh rejected with HTTP {status_code}{err_code}.",
                [*secrets_list, raw_body],
            )
        )

    try:
        token_data = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise GmailAuthError("OAuth token refresh returned malformed JSON.") from exc

    if not isinstance(token_data, dict):
        raise GmailAuthError("OAuth token refresh response must be a JSON object.")

    access_token = token_data.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise GmailAuthError("OAuth token refresh response missing non-empty access_token.")

    secrets_list.append(access_token)
    now_dt = now_fn()
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    result: dict[str, Any] = {
        "access_token": access_token.strip(),
        "refresh_token": (
            str(token_data["refresh_token"]).strip()
            if isinstance(token_data.get("refresh_token"), str)
            and str(token_data["refresh_token"]).strip()
            else refresh_token.strip()
        ),
        "token_type": str(token_data.get("token_type", "Bearer")),
        "scope": str(token_data.get("scope", GMAIL_SEND_SCOPE)),
        "client_id": client_id.strip(),
        "client_secret": client_secret.strip(),
    }
    expires_in = token_data.get("expires_in")
    if isinstance(expires_in, (int, float)) and not isinstance(expires_in, bool):
        result["expires_at"] = (
            now_dt.astimezone(timezone.utc) + timedelta(seconds=float(expires_in))
        ).isoformat()

    if token_path is not None:
        _save_token_file(token_path, result)
    return result


def load_desktop_client_credentials(
    credentials_path: Path | str = DEFAULT_CREDENTIALS_PATH,
) -> tuple[str, str, str]:
    """Read (client_id, client_secret, redirect_base) from Google Desktop OAuth JSON."""
    path = Path(credentials_path)
    if not path.exists():
        raise GmailConfigError(f"Desktop OAuth credentials file not found at {path}.")
    data = _load_json_dict(path, label="credentials")
    section = data.get("installed") or data.get("web") or data
    if not isinstance(section, dict):
        raise GmailConfigError("OAuth credentials JSON has invalid structure.")

    client_id = str(section.get("client_id", "")).strip()
    client_secret = str(section.get("client_secret", "")).strip()
    if not client_id or not client_secret:
        raise GmailConfigError("OAuth credentials JSON missing client_id or client_secret.")

    redirect_uris = section.get("redirect_uris")
    redirect_base = "http://127.0.0.1"
    if isinstance(redirect_uris, list) and redirect_uris and isinstance(redirect_uris[0], str):
        parsed = urllib.parse.urlparse(redirect_uris[0])
        if parsed.hostname and parsed.hostname in _LOOPBACK_HOSTS:
            redirect_base = f"http://{parsed.hostname}"
    return client_id, client_secret, redirect_base


def build_desktop_auth_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    auth_endpoint: str = GOOGLE_OAUTH_AUTH_ENDPOINT,
) -> str:
    """Construct the Google OAuth2 authorization URL scoped strictly to gmail.send."""
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": GMAIL_SEND_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return f"{auth_endpoint}?{urllib.parse.urlencode(params)}"


def _compute_pkce_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def authorize_gmail_desktop(
    *,
    credentials_path: Path | str = DEFAULT_CREDENTIALS_PATH,
    token_path: Path | str = DEFAULT_TOKEN_PATH,
    bind_host: str = "127.0.0.1",
    port: int = 0,
    timeout_seconds: float = 120.0,
    open_browser_fn: Callable[[str], object] = webbrowser.open,
    http_transport: HttpTransport | None = None,
    token_endpoint: str = GOOGLE_OAUTH_TOKEN_ENDPOINT,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Run loopback Desktop OAuth2 PKCE flow with constant-time state validation."""
    if bind_host not in _LOOPBACK_HOSTS:
        raise GmailConfigError(
            f"OAuth callback server must bind exclusively to a loopback interface, "
            f"got {bind_host!r}."
        )

    client_id, client_secret, _ = load_desktop_client_credentials(credentials_path)
    expected_state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = _compute_pkce_challenge(code_verifier)
    secrets_list = [client_id, client_secret, expected_state, code_verifier]

    callback_done = threading.Event()
    callback_result: dict[str, str | None] = {"code": None, "state": None, "error": None}

    class _OAuthCallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Not Found")
                return

            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
            received_state = (query.get("state") or [""])[0]
            received_error = (query.get("error") or [""])[0]
            received_code = (query.get("code") or [""])[0]

            if not received_state or not hmac.compare_digest(received_state, expected_state):
                callback_result["error"] = "Invalid or missing OAuth state parameter."
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<html><body>Invalid OAuth state.</body></html>")
                callback_done.set()
                return

            if received_error:
                callback_result["error"] = f"OAuth authorization error: {received_error}"
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<html><body>Authorization rejected.</body></html>")
                callback_done.set()
                return

            if not received_code:
                callback_result["error"] = "Missing authorization code in OAuth callback."
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"<html><body>Missing authorization code.</body></html>")
                callback_done.set()
                return

            callback_result["code"] = received_code
            callback_result["state"] = received_state
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b"<html><body>EvidenceFlow authorization complete. "
                b"You may close this tab.</body></html>"
            )
            callback_done.set()

        def log_message(self, format: str, *args: object) -> None:
            # Suppress BaseHTTPRequestHandler stderr logging so callback URLs are never logged.
            del format, args

    server = HTTPServer((bind_host, port), _OAuthCallbackHandler)
    actual_port = int(server.server_address[1])
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    redirect_uri = f"http://{url_host}:{actual_port}/callback"
    auth_url = build_desktop_auth_url(
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=expected_state,
        code_challenge=code_challenge,
    )

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        open_browser_fn(auth_url)
        if not callback_done.wait(timeout=timeout_seconds):
            raise GmailAuthError("Timed out waiting for Desktop OAuth2 callback.")
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5.0)

    if callback_result["error"] is not None:
        raise GmailAuthError(redact_secrets(callback_result["error"], secrets_list))

    auth_code = callback_result["code"]
    if not auth_code:
        raise GmailAuthError("Desktop OAuth2 flow ended without an authorization code.")
    secrets_list.append(auth_code)

    form_bytes = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "code": auth_code,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")
    transport = http_transport or _default_http_transport

    try:
        status_code, raw_body = transport(
            token_endpoint,
            {"Content-Type": "application/x-www-form-urlencoded"},
            form_bytes,
            15.0,
        )
    except Exception as exc:
        raise GmailAuthError(
            redact_secrets(f"OAuth authorization code exchange failed: {exc}", secrets_list)
        ) from exc

    if status_code != 200:
        raise GmailAuthError(
            redact_secrets(
                f"OAuth authorization code exchange rejected with HTTP {status_code}.",
                [*secrets_list, raw_body],
            )
        )

    try:
        token_data = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise GmailAuthError("OAuth token endpoint returned malformed JSON.") from exc

    if not isinstance(token_data, dict):
        raise GmailAuthError("OAuth token response must be a JSON object.")
    access_token = token_data.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise GmailAuthError("OAuth token response missing non-empty access_token.")

    now_dt = now_fn()
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    saved: dict[str, Any] = {
        "access_token": access_token.strip(),
        "refresh_token": str(token_data.get("refresh_token", "")).strip() or None,
        "token_type": str(token_data.get("token_type", "Bearer")),
        "scope": str(token_data.get("scope", GMAIL_SEND_SCOPE)),
        "client_id": client_id,
        "client_secret": client_secret,
    }
    expires_in = token_data.get("expires_in")
    if isinstance(expires_in, (int, float)) and not isinstance(expires_in, bool):
        saved["expires_at"] = (
            now_dt.astimezone(timezone.utc) + timedelta(seconds=float(expires_in))
        ).isoformat()

    _save_token_file(Path(token_path), saved)
    return saved


@dataclass
class GmailApiSender:
    """Stdlib Gmail API v1 client implementing EmailSender with OAuth2 token resolution."""

    access_token: str | None = field(
        default_factory=lambda: os.getenv("GMAIL_ACCESS_TOKEN") or None
    )
    client_id: str | None = field(default_factory=lambda: os.getenv("GMAIL_CLIENT_ID") or None)
    client_secret: str | None = field(
        default_factory=lambda: os.getenv("GMAIL_CLIENT_SECRET") or None
    )
    refresh_token: str | None = field(
        default_factory=lambda: os.getenv("GMAIL_REFRESH_TOKEN") or None
    )
    token_path: Path = field(
        default_factory=lambda: Path(os.getenv("GMAIL_TOKEN_PATH") or DEFAULT_TOKEN_PATH)
    )
    credentials_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("GMAIL_CREDENTIALS_PATH") or DEFAULT_CREDENTIALS_PATH
        )
    )
    send_endpoint: str = GMAIL_SEND_ENDPOINT
    token_endpoint: str = GOOGLE_OAUTH_TOKEN_ENDPOINT
    timeout_seconds: float = 15.0
    http_transport: HttpTransport | None = None
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc)

    def _collect_known_secrets(self) -> list[str]:
        return [
            s
            for s in (
                self.access_token,
                self.client_secret,
                self.refresh_token,
            )
            if s
        ]

    def _resolve_access_token(self) -> tuple[str, list[str]]:
        """Resolve a valid non-expired OAuth access token and any file-loaded secrets."""
        loaded_secrets: list[str] = self._collect_known_secrets()
        if self.access_token and self.access_token.strip():
            tok = self.access_token.strip()
            loaded_secrets.append(tok)
            return tok, loaded_secrets

        now_dt = self.now_fn()
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)

        # Check env refresh-token credentials first if configured.
        if self.client_id and self.client_secret and self.refresh_token:
            refreshed = refresh_access_token(
                client_id=self.client_id,
                client_secret=self.client_secret,
                refresh_token=self.refresh_token,
                http_transport=self.http_transport,
                token_endpoint=self.token_endpoint,
                timeout_seconds=self.timeout_seconds,
                now_fn=self.now_fn,
                token_path=None,
            )
            tok = str(refreshed["access_token"])
            loaded_secrets.extend([tok, str(refreshed.get("refresh_token") or "")])
            return tok, [s for s in loaded_secrets if s]

        # Fall back to saved token JSON file.
        if self.token_path.exists():
            token_data = _load_json_dict(self.token_path, label="Gmail token file")
            file_access = token_data.get("access_token")
            file_refresh = str(token_data.get("refresh_token") or self.refresh_token or "").strip()
            file_client_id = str(token_data.get("client_id") or self.client_id or "").strip()
            file_client_secret = str(
                token_data.get("client_secret") or self.client_secret or ""
            ).strip()
            for sec in (
                str(file_access or ""),
                file_refresh,
                file_client_secret,
            ):
                if sec:
                    loaded_secrets.append(sec)

            expires_at = _parse_expiry_iso(token_data.get("expires_at") or token_data.get("expiry"))
            if (
                isinstance(file_access, str)
                and file_access.strip()
                and not _is_token_expired(expires_at, now=now_dt)
            ):
                return file_access.strip(), loaded_secrets

            if (not file_client_id or not file_client_secret) and self.credentials_path.exists():
                file_client_id, file_client_secret, _ = load_desktop_client_credentials(
                    self.credentials_path
                )
                if file_client_secret:
                    loaded_secrets.append(file_client_secret)

            if file_refresh and file_client_id and file_client_secret:
                refreshed = refresh_access_token(
                    client_id=file_client_id,
                    client_secret=file_client_secret,
                    refresh_token=file_refresh,
                    http_transport=self.http_transport,
                    token_endpoint=self.token_endpoint,
                    timeout_seconds=self.timeout_seconds,
                    now_fn=self.now_fn,
                    token_path=self.token_path,
                )
                tok = str(refreshed["access_token"])
                loaded_secrets.append(tok)
                return tok, [s for s in loaded_secrets if s]

            raise GmailAuthError(
                redact_secrets(
                    "Saved Gmail token is expired or incomplete and cannot be refreshed.",
                    loaded_secrets,
                )
            )

        raise GmailAuthError(
            "No Gmail OAuth credentials available. Set GMAIL_ACCESS_TOKEN, refresh credentials, "
            "or run authorize_gmail_desktop()."
        )

    def send_email(self, payload: EmailPayload) -> str:
        """Construct RFC 2822 MIME payload, submit via Gmail API, and return message ID."""
        token, known_secrets = self._resolve_access_token()
        raw_message = encode_gmail_raw_message(payload)
        body_bytes = json.dumps({"raw": raw_message}).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "EvidenceFlow/0.1.0",
        }
        transport = self.http_transport or _default_http_transport

        try:
            status_code, response_body = transport(
                self.send_endpoint,
                headers,
                body_bytes,
                self.timeout_seconds,
            )
        except GmailError:
            raise
        except (TimeoutError, OSError) as exc:
            raise GmailUncertainSendError(
                redact_secrets(
                    f"Post-dispatch network/timeout failure calling Gmail API: {exc}",
                    known_secrets,
                )
            ) from exc
        except Exception as exc:
            raise GmailUncertainSendError(
                redact_secrets(
                    f"Unexpected post-dispatch failure calling Gmail API: {exc}",
                    known_secrets,
                )
            ) from exc

        if status_code == 200:
            try:
                parsed = json.loads(response_body)
            except json.JSONDecodeError as exc:
                raise GmailUncertainSendError(
                    "Gmail API returned HTTP 200 with malformed JSON response; "
                    "delivery outcome is uncertain."
                ) from exc
            if not isinstance(parsed, dict):
                raise GmailUncertainSendError(
                    "Gmail API returned HTTP 200 with non-object JSON payload; "
                    "delivery outcome is uncertain."
                )
            message_id = parsed.get("id")
            if not isinstance(message_id, str) or not message_id.strip():
                raise GmailUncertainSendError(
                    "Gmail API returned HTTP 200 without a confirmed message ID; "
                    "delivery outcome is uncertain."
                )
            return message_id.strip()

        safe_body = redact_secrets(response_body[:300], known_secrets)
        if status_code in _CONFIRMED_REJECT_CODES:
            retryable = status_code == 429
            raise GmailRejectedError(
                f"Gmail API rejected delivery with HTTP {status_code}: {safe_body}",
                status_code=status_code,
                retryable=retryable,
            )

        if 400 <= status_code < 500:
            raise GmailRejectedError(
                f"Gmail API client error HTTP {status_code}: {safe_body}",
                status_code=status_code,
                retryable=False,
            )

        # Conservative handling for 5xx / unexpected status codes after submission.
        raise GmailUncertainSendError(
            f"Gmail API returned ambiguous HTTP {status_code} after dispatch; "
            f"message delivery cannot be ruled out: {safe_body}"
        )
