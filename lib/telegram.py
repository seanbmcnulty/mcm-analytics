"""
MCM Analytics — Telegram integration for report blasting.

Reads bot_token and chat_id from secrets.toml (placeholder until configured).
Provides rate-limited posting with retry logic.
"""

import os
import struct
import threading
import time
import io
from datetime import datetime, timezone
import streamlit as st
import requests

# ---------------------------------------------------------------------------
# Credential loading
# ---------------------------------------------------------------------------

def _load_credentials() -> tuple[str, str]:
    """Load Telegram credentials from Streamlit secrets or config files."""
    import os
    import toml
    from pathlib import Path

    # 1. Streamlit secrets (native)
    try:
        token = st.secrets.get("telegram", {}).get("bot_token", "")
        chat_id = st.secrets.get("telegram", {}).get("chat_id", "")
        if token and chat_id and "YOUR_" not in token:
            return token, chat_id
    except Exception:
        pass

    # 2. Config file (~/.config/mcm-analytics/secrets.toml)
    config_path = Path.home() / ".config" / "mcm-analytics" / "secrets.toml"
    if config_path.exists():
        try:
            data = toml.load(config_path)
            tg = data.get("telegram", {})
            token = tg.get("bot_token", "")
            chat_id = tg.get("chat_id", "")
            if token and "YOUR_" not in token:
                return token, chat_id
        except Exception:
            pass

    # 3. Environment variables
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if token and chat_id:
        return token, chat_id

    return "", ""


def credentials() -> tuple[str, str]:
    """
    Resolve (token, chat_id) fresh on every call.

    These used to be resolved once at import time, which meant that on
    Streamlit Cloud — where the module is imported before the secrets store is
    necessarily readable — a miss was cached for the life of the process and
    the app claimed Telegram was unconfigured forever.
    """
    try:
        return _load_credentials()
    except Exception:
        return "", ""


def __getattr__(name):
    """Keep TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID working as live lookups."""
    if name == "TELEGRAM_BOT_TOKEN":
        return credentials()[0]
    if name == "TELEGRAM_CHAT_ID":
        return credentials()[1]
    raise AttributeError(name)

# Rate limiting — Telegram's Bot API caps outgoing messages to a single
# chat at roughly 1/second, and specifically caps *group* chats at 20/min
# (see https://core.telegram.org/bots/faq#my-bot-is-hitting-limits-how-do-i-avoid-this).
# The dashboard's "Send all" can queue 100+ photos to one chat_id, and if
# that chat is a group, 20/min is the binding constraint — 1.5s spacing
# (40/min) blew straight through it, which is why a few images went
# missing. 3.2s spacing keeps every send under the group cap with a
# buffer, at the cost of a slower "Send all" (worth it for completeness
# over speed here).
_last_send_time = 0.0
_MIN_SEND_INTERVAL = 3.2  # seconds between sends to the same chat
_MAX_429_RETRIES = 3      # extra retries if Telegram still says slow down


def is_configured() -> bool:
    """True when a usable bot token and chat id are available right now."""
    token, chat_id = credentials()
    return bool(token and chat_id and "YOUR_" not in token)


def config_status() -> str:
    """Human-readable reason Telegram is unavailable (for the UI)."""
    token, chat_id = credentials()
    if not token and not chat_id:
        return "No credentials found in secrets, config file or environment."
    if not token:
        return "chat_id found but bot_token is missing."
    if not chat_id:
        return "bot_token found but chat_id is missing."
    if "YOUR_" in token:
        return "bot_token is still the placeholder value."
    return "Configured."


# One pooled session avoids a new TCP/TLS handshake for every chart in a blast.
# No automatic adapter retries: Telegram has no idempotency key for sending.
_session = None
_session_pid = None
_session_lock = threading.Lock()
_diagnostics = threading.local()
_MAX_CONNECT_RETRIES = 2
_PHOTO_MAX_BYTES = 10_000_000
_DOCUMENT_MAX_BYTES = 50_000_000


def _telegram_session() -> requests.Session:
    global _session, _session_pid
    with _session_lock:
        if _session is None or _session_pid != os.getpid():
            _session = requests.Session()
            _session_pid = os.getpid()
        return _session


def _chain(exc: BaseException) -> list[BaseException]:
    out, todo = [], [exc]
    while todo:
        e = todo.pop(0)
        if not isinstance(e, BaseException) or any(e is x for x in out):
            continue
        out.append(e)
        todo.extend(a for a in e.args if isinstance(a, BaseException))
        for name in ("__cause__", "__context__", "reason", "original_error"):
            v = getattr(e, name, None)
            if isinstance(v, BaseException):
                todo.append(v)
    return out


def _failed_before_upload(exc: BaseException) -> bool:
    """Only errors proving that no request was sent are safe to retry."""
    import urllib3

    if isinstance(exc, (requests.exceptions.ReadTimeout, requests.exceptions.SSLError,
                        requests.exceptions.ProxyError)):
        return False
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    if isinstance(exc, requests.exceptions.ConnectionError):
        chain = _chain(exc)
        if any(isinstance(e, (urllib3.exceptions.ReadTimeoutError,
                              urllib3.exceptions.ProtocolError,
                              urllib3.exceptions.SSLError,
                              urllib3.exceptions.ProxyError)) for e in chain):
            return False
        return any(isinstance(e, (urllib3.exceptions.NewConnectionError,
                                  urllib3.exceptions.ConnectTimeoutError)) for e in chain)
    return False


def _describe_error(exc: BaseException) -> str:
    # requests exception messages contain the URL, including the bot token.
    parts = []
    for e in _chain(exc):
        name = type(e).__name__
        code = getattr(e, "errno", None)
        if isinstance(code, int):
            name += f"(errno={code})"
        if name not in parts:
            parts.append(name)
    return " -> ".join(parts)


def _photo_timeout(size: int) -> tuple[float, float]:
    # urllib3 also uses the connect timeout while writing the upload, so keep
    # it at least as long as the previous 30 s. The read timeout covers waiting
    # for Telegram to confirm the upload.
    upload = min(90.0, 30.0 + 5.0 * size / 1_000_000)
    response = min(150.0, 60.0 + 5.0 * size / 1_000_000)
    return upload, response


def _png_dimensions(data: bytes):
    if data and len(data) >= 24 and bytes(data[:8]) == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    return None


def _needs_document(data: bytes) -> bool:
    if len(data) > _PHOTO_MAX_BYTES:
        return True
    dims = _png_dimensions(data)
    if dims:
        w, h = dims
        if w > 0 and h > 0:
            return w + h > 10000 or max(w, h) / min(w, h) > 20
    return False


def last_send_error():
    """Diagnostic for the most recent failed send on this thread, if any."""
    return getattr(_diagnostics, "error", None)


def clear_send_error() -> None:
    _diagnostics.error = None
    _diagnostics.context = ""


def _begin_send(context: str = "") -> None:
    _diagnostics.error = None
    _diagnostics.context = context
    _diagnostics.started = time.monotonic()


def _post_with_backoff(request_fn):
    """Call a zero-arg thunk returning a requests.Response.

    On 429, retry after Telegram's retry_after, up to _MAX_429_RETRIES times.
    Connection failures before the request is sent are retried up to twice.
    Read timeouts and other failures that may have occurred after sending
    started are never retried, because Telegram may already have published
    the message.

    Returns the final Response, or None if the request itself raised.
    """
    attempt = 0
    connect_retries = 0
    while True:
        try:
            resp = request_fn()
        except Exception as exc:
            if _failed_before_upload(exc) and connect_retries < _MAX_CONNECT_RETRIES:
                connect_retries += 1
                print(f"Telegram connection failed before upload ({_describe_error(exc)}); "
                      f"retrying {connect_retries}/{_MAX_CONNECT_RETRIES}.")
                time.sleep(float(connect_retries))
                continue
            error = _describe_error(exc)
            if not _failed_before_upload(exc) and isinstance(exc, requests.exceptions.RequestException):
                error += "; delivery unknown, not retried"
            _diagnostics.error = error
            return None
        if resp.status_code != 429:
            return resp
        if attempt >= _MAX_429_RETRIES:
            return resp
        attempt += 1
        try:
            retry_after = float(resp.json().get("parameters", {}).get("retry_after", 5))
        except Exception:
            retry_after = 5.0
        time.sleep(retry_after + 0.5)


def _log_failure(kind: str, resp) -> None:
    """Print the failure reason to Streamlit Cloud's app logs."""
    context = getattr(_diagnostics, "context", "")
    started = getattr(_diagnostics, "started", None)
    if started is not None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        context = f" [{stamp}, {time.monotonic() - started:.1f}s{', ' + context if context else ''}]"
    if resp is None:
        error = getattr(_diagnostics, "error", None)
        detail = f": {error}" if error else ""
        print(f"Telegram {kind}: request failed (network error/timeout){detail}{context}.")
        return
    try:
        body = resp.json()
    except Exception:
        body = resp.text[:300] if hasattr(resp, "text") else ""
    _diagnostics.error = f"HTTP {resp.status_code}"
    print(f"Telegram {kind} failed: HTTP {resp.status_code} — {body}{context}")


def send_message(text: str, parse_mode: str | None = "HTML") -> bool:
    """Send a text message to the configured Telegram chat.

    If `parse_mode` is set and Telegram rejects the message with a 400
    (almost always "can't parse entities" — an unescaped '<' or '&' in
    the text), automatically retries once as plain text rather than
    losing the message outright. 429s are handled separately by
    `_post_with_backoff`."""
    token, chat_id = credentials()
    if not (token and chat_id):
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    def _data(pm):
        d = {"chat_id": chat_id, "text": text}
        if pm:
            d["parse_mode"] = pm
        return d

    _throttle()
    _begin_send()
    resp = _post_with_backoff(lambda: _telegram_session().post(url, data=_data(parse_mode), timeout=10))

    if parse_mode and resp is not None and resp.status_code == 400:
        _throttle()
        resp = _post_with_backoff(lambda: _telegram_session().post(url, data=_data(None), timeout=10))

    if resp is None or resp.status_code != 200:
        _log_failure("sendMessage", resp)
        return False
    clear_send_error()
    return True


def send_photo(image_bytes: bytes, caption: str = "", parse_mode: str | None = "HTML") -> bool:
    """Send a photo (PNG bytes) to the configured Telegram chat.

    Same 400 -> plain-text-caption downgrade as send_message, for the
    same reason: a caption built from a Plotly chart title can carry
    Plotly's own markup (<br>, <span style=...>) plus literal characters
    like the "<=" in "excludes <=3DTE" that aren't markup at all — sent
    verbatim under parse_mode=HTML, Telegram's parser chokes on that
    every single time (not a rate limit, which is why spacing/429
    handling alone didn't fix it). Callers should still sanitize captions
    up front (see _caption_from_title in pages/01_MCM_Bot.py) — this is
    the safety net for whatever that doesn't catch."""
    token, chat_id = credentials()
    if not (token and chat_id):
        return False
    # Choose the delivery method before uploading. Never send a second copy
    # as a document after an ambiguous network failure.
    document = _needs_document(image_bytes)
    method = "sendDocument" if document else "sendPhoto"
    field = "document" if document else "photo"
    url = f"https://api.telegram.org/bot{token}/{method}"
    dims = _png_dimensions(image_bytes)
    title = str(caption or "").split("\n", 1)[0][:160]
    context = f"{len(image_bytes)} bytes"
    if dims:
        context += f", {dims[0]}x{dims[1]}"
    if title:
        context += f", {title}"

    if len(image_bytes) > _DOCUMENT_MAX_BYTES:
        _begin_send(context)
        _diagnostics.error = "image exceeds Telegram's 50 MB upload limit"
        _log_failure(method, None)
        return False

    def _data(pm):
        d = {"chat_id": chat_id}
        if caption:
            d["caption"] = caption[:1024]
            if pm:
                d["parse_mode"] = pm
        return d

    timeout = _photo_timeout(len(image_bytes))

    def _post(pm):
        # Rebuilt fresh on every attempt — a BytesIO consumed by one POST
        # can't be replayed on a retry.
        files = {field: ("chart.png", io.BytesIO(image_bytes), "image/png")}
        return _telegram_session().post(url, files=files, data=_data(pm), timeout=timeout)

    _throttle()
    _begin_send(context)
    resp = _post_with_backoff(lambda: _post(parse_mode))

    if parse_mode and resp is not None and resp.status_code == 400:
        _throttle()
        resp = _post_with_backoff(lambda: _post(None))

    if resp is None or resp.status_code != 200:
        _log_failure(method, resp)
        return False
    clear_send_error()
    return True


def _throttle():
    """Enforce minimum interval between sends."""
    global _last_send_time
    now = time.time()
    elapsed = now - _last_send_time
    if elapsed < _MIN_SEND_INTERVAL:
        time.sleep(_MIN_SEND_INTERVAL - elapsed)
    _last_send_time = time.time()
