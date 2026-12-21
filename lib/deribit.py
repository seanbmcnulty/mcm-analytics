"""
Deribit Public API Client — shared across all MCM Analytics pages.

Public endpoints work without a key. When ``DERIBIT_CLIENT_ID`` and
``DERIBIT_CLIENT_SECRET`` are set (Streamlit secrets first, then env vars),
every ``/api/v2`` call is sent with ``Authorization: Bearer <token>`` so
hosts on shared IPs (e.g. Streamlit Cloud) can get past Cloudflare. If the
keys are absent or auth fails, calls fall back to unauthenticated behaviour.

Also provides:
- In-memory LRU cache with configurable TTL
- Automatic retry with exponential backoff
- Rate limiting (10 req/s default)
- Common fetcher functions for all pages
"""

import os
import time
import threading
from typing import Any

import requests
import pandas as pd

from lib import deribit_relay
from lib.constants import (
    TTL_FAST, TTL_QUICK, TTL_MEDIUM, TTL_LONG, TTL_SLOW,
)

BASE_URL = "https://www.deribit.com/api/v2/public"

# Rate limiting
_rate_lock = threading.Lock()
_last_request_time = 0.0
_MIN_INTERVAL = 0.1  # 10 req/s

# Simple TTL cache
_cache: dict[str, tuple[float, Any]] = {}
_cache_lock = threading.Lock()

# Single-flight: when several worker threads miss the cache on the same key at
# once (the MCM Bot page runs commands 4-wide), only the first one hits the
# network; the rest wait for its result instead of firing duplicate requests.
_inflight: dict[str, threading.Event] = {}
_inflight_lock = threading.Lock()

# One process-wide keep-alive HTTPS session (per header set), shared by every
# thread. A bare requests.get() opens a new TCP + TLS connection (and rebuilds
# the SSL context) on every call, which measured ~340 ms/call to Deribit vs
# ~175 ms on a reused connection. The connection pool is capped at
# POOL_MAXSIZE and blocks when full, so however many worker threads a page
# runs (TBRV uses 16) this process never holds more than POOL_MAXSIZE sockets
# to Deribit -- well under Deribit's 32-connections-per-IP limit. Request
# starts are still paced by ``_rate_limit`` (10 req/s).
POOL_MAXSIZE = 8
_sessions: dict[int, requests.Session] = {}
_sessions_lock = threading.Lock()


# A descriptive User-Agent instead of requests' default "python-requests/x.y"
# (Cloudflare in front of Deribit is more likely to challenge the bare default).
USER_AGENT = "Mozilla/5.0 (compatible; mcm-analytics/1.0; +https://mcm-analytics.streamlit.app)"
HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
# Full browser header set, tried when Cloudflare answers 403 to the plain one.
BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.deribit.com/",
    "Origin": "https://www.deribit.com",
}
_header_sets = [HEADERS, BROWSER_HEADERS]
_header_idx = 0  # which set new sessions use; bumped by probe() on a 403


def _new_session(idx: int) -> requests.Session:
    from requests.adapters import HTTPAdapter
    s = requests.Session()
    s.headers.update(_header_sets[idx])
    adapter = HTTPAdapter(pool_connections=2, pool_maxsize=POOL_MAXSIZE, pool_block=True)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _session() -> requests.Session:
    """The shared pooled session for the current header set (created once)."""
    idx = _header_idx
    s = _sessions.get(idx)
    if s is None:
        with _sessions_lock:
            s = _sessions.get(idx)
            if s is None:
                s = _sessions[idx] = _new_session(idx)
    return s

# (connect, read) seconds. A short connect timeout so a blocked / black-holed
# route fails in seconds instead of hanging the page; reads can take longer
# (full option books are a few MB).
DEFAULT_TIMEOUT = (4.0, 12.0)
_TOTAL_TIMEOUT = sum(DEFAULT_TIMEOUT)
# Backoff between attempts (3 attempts total -> waits 0.5s, then 1.5s; a third
# entry is used if retries is raised above 3).
RETRY_BACKOFF_S = (0.5, 1.5, 4.0)

# Optional client-credentials auth. Tokens live only in this process.
AUTH_URL = "https://www.deribit.com/api/v2/public/auth"
TOKEN_SKEW_S = 60.0          # re-auth shortly before expires_in elapses
AUTH_FAIL_COOLDOWN_S = 60.0  # after a failed auth, don't hammer /public/auth
# Always request a read-only scope. Deribit lets unrequested families inherit
# the API key's rights, so a key with trade:read_write would otherwise mint a
# write-capable token. If the preferred string is rejected, try the shorter
# fallback (verified against Deribit). Never fall back to an unscoped auth.
AUTH_SCOPE = "account:read trade:read block_trade:read wallet:none block_rfq:none"
AUTH_SCOPE_FALLBACKS = (
    AUTH_SCOPE,
    "account:read trade:read block_trade:read",
)
# Deribit JSON-RPC codes that mean the access token was rejected.
TOKEN_ERROR_CODES = {13004, 13009, 13010}
_token_lock = threading.Lock()
_token: dict | None = None           # access_token, refresh_token, expires_at
_auth_fail_until = 0.0
_auth_configured: bool | None = None  # memo of whether both secrets are present
_auth_last = "no auth attempt yet"    # short reason of the latest /public/auth call (no secrets)


def _usable_secret(v) -> str:
    v = str(v or "").strip()
    return "" if (not v or "YOUR_" in v.upper() or v.lower().startswith("paste")) else v


def _streamlit_secrets():
    """Return ``st.secrets`` or None. Never raises."""
    try:
        import streamlit as st
        return st.secrets
    except Exception:  # noqa: BLE001
        return None


def _credentials() -> tuple[str, str] | None:
    """Read the client id and secret, in this order:

    1. ``st.secrets["deribit"]["client_id"]`` / ``["client_secret"]``
       (also accepts ``DERIBIT_CLIENT_ID`` / ``DERIBIT_CLIENT_SECRET`` in that table)
    2. Top-level ``st.secrets["DERIBIT_CLIENT_ID"]`` / ``["DERIBIT_CLIENT_SECRET"]``
    3. The same names as environment variables

    Placeholders such as ``YOUR_...`` are ignored.
    """
    cid = secret = ""
    secrets = _streamlit_secrets()
    if secrets is not None:
        try:
            raw = secrets.get("deribit", {}) or {}
            section = dict(raw)
        except Exception:  # noqa: BLE001
            section = {}
        cid = _usable_secret(section.get("client_id") or section.get("DERIBIT_CLIENT_ID"))
        secret = _usable_secret(section.get("client_secret") or section.get("DERIBIT_CLIENT_SECRET"))
        if not (cid and secret):
            try:
                cid = cid or _usable_secret(secrets.get("DERIBIT_CLIENT_ID"))
                secret = secret or _usable_secret(secrets.get("DERIBIT_CLIENT_SECRET"))
            except Exception:  # noqa: BLE001
                pass
    cid = cid or _usable_secret(os.environ.get("DERIBIT_CLIENT_ID"))
    secret = secret or _usable_secret(os.environ.get("DERIBIT_CLIENT_SECRET"))
    if cid and secret:
        return cid, secret
    return None


def credentials_configured() -> bool:
    """True when both client id and secret are set. Never returns their values."""
    global _auth_configured
    if _auth_configured is None:
        _auth_configured = _credentials() is not None
    return _auth_configured


def auth_status() -> dict:
    """Yes/no flags for System Status. Never includes secrets or tokens.

    Never raises: a failure here must not take down the Home page. If a
    token is already cached, report working from that and skip a second
    secrets lookup.
    """
    try:
        with _token_lock:
            tok = _token if isinstance(_token, dict) else None
        working = False
        if tok:
            try:
                working = time.time() < float(tok.get("expires_at") or 0)
            except (TypeError, ValueError):
                working = False
        configured = working
        if not configured:
            try:
                configured = bool(credentials_configured())
            except Exception:  # noqa: BLE001
                configured = False
        return {"configured": bool(configured), "working": bool(working)}
    except Exception:  # noqa: BLE001
        return {"configured": False, "working": False}


def reset_auth():
    """Drop the cached token and credential memo (tests / 'Clear data cache')."""
    global _token, _auth_fail_until, _auth_configured
    with _token_lock:
        _token = None
        _auth_fail_until = 0.0
        _auth_configured = None


def _is_token_error(resp) -> bool:
    if getattr(resp, "status_code", None) == 401:
        return True
    try:
        data = resp.json()
    except Exception:  # noqa: BLE001
        return False
    err = data.get("error") if isinstance(data, dict) else None
    if not isinstance(err, dict):
        return False
    if err.get("code") in TOKEN_ERROR_CODES:
        return True
    msg = str(err.get("message") or "").lower()
    return any(s in msg for s in ("unauthorized", "invalid token", "token has expired", "invalid_token"))


def _scope_is_read_only(scope) -> bool:
    """True when the granted scope string contains no ``read_write`` family."""
    return "read_write" not in str(scope or "")


def _auth_call(params: dict) -> dict | None:
    """GET /public/auth. On failure return None; never log params or tokens.

    A 200 whose granted scope still includes ``read_write`` is treated as
    failure — we would rather go unauthenticated than hold a write token.
    The short reason (HTTP status or exception class, never the request
    parameters) is kept in ``_auth_last`` for ``diagnostics()``.
    """
    global _auth_last
    try:
        resp = _session().get(AUTH_URL, params=params, timeout=DEFAULT_TIMEOUT)
        if resp.status_code != 200:
            _auth_last = _describe_response(resp)
            return None
        data = resp.json()
        result = data.get("result") if isinstance(data, dict) else None
        if isinstance(result, dict) and result.get("access_token"):
            if not _scope_is_read_only(result.get("scope")):
                _auth_last = "granted scope was not read-only"
                return None
            _auth_last = "ok"
            return result
        err = data.get("error") if isinstance(data, dict) else None
        _auth_last = (f"{err.get('message', 'error')} (code {err.get('code', '?')})"[:120]
                      if isinstance(err, dict) else "200 without a token")
    except Exception as e:  # noqa: BLE001
        _auth_last = _exc_reason(e) if isinstance(e, requests.RequestException) else type(e).__name__
        return None
    return None


def _store_token(result: dict) -> str:
    global _token, _auth_fail_until
    expires_in = 0
    try:
        expires_in = int(result.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_in = 0
    _token = {
        "access_token": result["access_token"],
        "refresh_token": result.get("refresh_token") or "",
        "expires_at": time.time() + max(expires_in - TOKEN_SKEW_S, 0),
        "scope": result.get("scope") or "",
    }
    _auth_fail_until = 0.0
    return _token["access_token"]


def _authenticate(force: bool = False) -> str | None:
    """Return a valid access token, or None to proceed unauthenticated."""
    global _token, _auth_fail_until
    creds = _credentials()
    if not creds:
        return None
    with _token_lock:
        now = time.time()
        if not force and _token and now < _token["expires_at"]:
            return _token["access_token"]
        if not force and now < _auth_fail_until:
            return None
        result = None
        if _token and _token.get("refresh_token"):
            result = _auth_call({
                "grant_type": "refresh_token",
                "refresh_token": _token["refresh_token"],
            })
        if result is None:
            cid, secret = creds
            for scope in AUTH_SCOPE_FALLBACKS:
                result = _auth_call({
                    "grant_type": "client_credentials",
                    "client_id": cid,
                    "client_secret": secret,
                    "scope": scope,
                })
                if result:
                    break
        if result:
            return _store_token(result)
        _token = None
        _auth_fail_until = now + AUTH_FAIL_COOLDOWN_S
        return None


def _direct_get(url, params, timeout, headers, kwargs):
    """The original Deribit request: Bearer token when configured, one re-auth retry."""
    hdrs = dict(headers or {})
    token = _authenticate()
    if token and "Authorization" not in hdrs:
        hdrs["Authorization"] = f"Bearer {token}"
    resp = _session().get(url, params=params, timeout=timeout or DEFAULT_TIMEOUT,
                          headers=hdrs, **kwargs)
    if token and _is_token_error(resp):
        token = _authenticate(force=True)
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
            resp = _session().get(url, params=params, timeout=timeout or DEFAULT_TIMEOUT,
                                  headers=hdrs, **kwargs)
    return resp


def deribit_get(url, params=None, timeout=None, headers=None, **kwargs):
    """GET a Deribit ``/api/v2`` URL, adding a Bearer token when configured.

    Drop-in for ``requests.get`` so pages that still pass a ``get=`` hook
    (Daily Shot, VIX vs DVOL) pick this up as the default. Auth failure, or
    no secrets, means the request is sent unauthenticated -- the same as
    before. A 401 or token error triggers one re-auth and one retry. The
    token is never attached to the ``/public/auth`` call itself.

    Route: Deribit direct; if that is refused (403/451/503, as Cloudflare does to
    Streamlit Cloud) or unreachable, the same public request via our Render relay
    (lib/deribit_relay.py) when DERIBIT_RELAY_URL / DERIBIT_RELAY_TOKEN are set. After a
    refusal the relay is tried first for a few minutes, so calls don't each pay for a
    failed direct attempt. With no relay configured this is exactly the direct call.
    """
    path = deribit_relay.route(url)
    relay_on = bool(path) and deribit_relay.configured()
    if relay_on and deribit_relay.prefer_relay():
        resp = deribit_relay.fetch(path, params, None)
        if resp is not None:
            return resp
    try:
        resp = _direct_get(url, params, timeout, headers, kwargs)
    except requests.RequestException:
        if not relay_on:
            raise
        deribit_relay.note_direct_blocked()
        resp = deribit_relay.fetch(path, params, None)
        if resp is not None:
            return resp
        raise
    if path:
        if resp.status_code in deribit_relay.BLOCK_STATUSES and relay_on:
            deribit_relay.note_direct_blocked()
            alt = deribit_relay.fetch(path, params, None)
            if alt is not None:
                return alt
        elif resp.status_code == 200:
            deribit_relay.note_direct_ok()
    return resp


# Circuit breaker: after a request fails on every attempt with a network-level
# error (timeout / connection refused / reset) or a block (403/451/503), skip
# the network for BREAKER_S so the next dozen calls on the page fail at once
# instead of each waiting out its own timeouts. Any success closes it.
BREAKER_S = 30.0
_breaker_until = 0.0

# Last outcome of a real network call, for the Home "System Status" box.
_status_lock = threading.Lock()
_last_status: dict = {"ok": None, "reason": "no request yet", "at": 0.0}


def _describe_response(resp) -> str:
    """Short, human reason for a non-200 / non-result Deribit response."""
    code = getattr(resp, "status_code", None)
    bits = [f"HTTP {code}"]
    headers = getattr(resp, "headers", None) or {}
    try:
        if str(headers.get("cf-mitigated", "")).lower() == "challenge":
            bits.append("Cloudflare challenge")
        server = str(headers.get("server", ""))
    except Exception:  # noqa: BLE001
        server = ""
    msg = ""
    try:
        data = resp.json()
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg = f"{err.get('message', '')} (code {err.get('code', '?')})".strip()
    except Exception:  # noqa: BLE001
        text = (getattr(resp, "text", "") or "")[:2000]
        low = text.lower()
        if "cloudflare" in low or "cloudflare" in server.lower():
            if "access denied" in low or "error 1020" in low:
                msg = "Cloudflare access denied"
            elif "attention required" in low or "just a moment" in low:
                msg = "Cloudflare bot check"
            elif "error 1009" in low:
                msg = "Cloudflare country block"
            else:
                msg = "Cloudflare"
        elif "maintenance" in low:
            msg = "maintenance page"
    if msg:
        bits.append(msg[:120])
    return " · ".join(bits)


def _set_status(ok: bool, reason: str, elapsed: float | None = None):
    with _status_lock:
        _last_status.update(ok=ok, reason=reason, at=time.time(), elapsed=elapsed)


def last_status() -> dict:
    """Outcome of the most recent Deribit network call: ``ok``, ``reason``,
    ``at`` (epoch s), ``elapsed`` (s), ``breaker_open``."""
    with _status_lock:
        out = dict(_last_status)
    out["breaker_open"] = time.time() < _breaker_until
    return out


def cloudflare_blocked() -> bool:
    """True when Deribit (or Cloudflare in front of it) has just refused us.

    Used to skip further Deribit attempts and go straight to the spot fallback,
    so a 403 does not stall a page that already has a working alternative.
    Looks at the circuit breaker, the last HTTP reason, and the last auth
    outcome (never tokens or keys)."""
    if time.time() < _breaker_until:
        return True
    st = last_status()
    text = f"{st.get('reason') or ''} {_auth_last or ''}"
    return any(k in text for k in ("403", "451", "Cloudflare", "access denied"))


def diagnostics() -> str:
    """One line for page alerts: the real reason Deribit calls are failing.

    Auth state and the last network outcome only; never keys, tokens or URLs."""
    st = last_status()
    try:
        configured = credentials_configured()
    except Exception:  # noqa: BLE001
        configured = False
    auth = ("no API key set" if not configured else
            "API key token ok" if auth_status().get("working") else
            f"API key set but no token (last auth: {_auth_last})")
    last = st.get("reason") or "no request yet"
    extra = " · breaker open" if st.get("breaker_open") else ""
    src = deribit_relay.source_label()
    extra += f" · {src}" if src else ""
    return f"{auth}; last call: {last}{extra}"


def reset_breaker():
    global _breaker_until
    _breaker_until = 0.0


def probe(index_name: str = "btc_usd", timeout: tuple = (4.0, 6.0)) -> tuple[bool, str, float | None]:
    """One uncached, un-breakered call for the status box.

    Returns ``(ok, reason, index_price)``; ``reason`` is e.g. ``"200 in 180 ms"``,
    ``"HTTP 403 · Cloudflare access denied"`` or ``"ConnectTimeout"``.
    """
    global _header_idx
    ok, reason, px = _probe_once(index_name, timeout)
    if not ok and reason.startswith("HTTP 403"):
        # Cloudflare block on this header set: try the other one once and keep
        # whichever works for the rest of the process.
        prev = _header_idx
        _header_idx = (prev + 1) % len(_header_sets)
        ok2, reason2, px2 = _probe_once(index_name, timeout)
        if ok2:
            return True, f"{reason2} (browser headers; plain UA got {reason})" if _header_idx else reason2, px2
        _header_idx = prev
        reason = f"{reason}; alt headers: {reason2}"
        _set_status(False, reason)
    return ok, reason, px


def _probe_once(index_name: str, timeout: tuple) -> tuple[bool, str, float | None]:
    global _breaker_until
    t0 = time.time()
    try:
        resp = deribit_get(f"{BASE_URL}/get_index_price",
                           params={"index_name": index_name}, timeout=timeout)
    except requests.RequestException as e:
        reason = _exc_reason(e)
        _set_status(False, reason, time.time() - t0)
        return False, reason, None
    elapsed = time.time() - t0
    if resp.status_code == 200:
        try:
            data = resp.json()
        except ValueError:
            data = None
        res = data.get("result") if isinstance(data, dict) else None
        if isinstance(res, dict) and res.get("index_price"):
            _breaker_until = 0.0
            reason = f"200 in {elapsed * 1000:.0f} ms"
            _set_status(True, reason, elapsed)
            return True, reason, res["index_price"]
    reason = _describe_response(resp)
    if resp.status_code == 200:
        reason += " · no result in body"
    _set_status(False, reason, elapsed)
    return False, reason, None


def _exc_reason(e: Exception) -> str:
    name = type(e).__name__
    text = str(e)
    # requests wraps urllib3 errors; keep the most informative tail, short.
    for key in ("Name or service not known", "Temporary failure in name resolution",
                "Connection refused", "Connection reset", "certificate verify failed",
                "timed out", "Max retries exceeded"):
        if key in text:
            return f"{name} ({key})"
    return name


def _rate_limit():
    """Enforce minimum interval between requests."""
    global _last_request_time
    with _rate_lock:
        now = time.time()
        elapsed = now - _last_request_time
        if elapsed < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - elapsed)
        _last_request_time = time.time()


def _cache_get(key: str, ttl: float) -> Any | None:
    """Return cached value if still fresh, else None."""
    with _cache_lock:
        entry = _cache.get(key)
        if entry and (time.time() - entry[0]) < ttl:
            return entry[1]
    return None


def _cache_set(key: str, value: Any):
    """Store value in cache with current timestamp."""
    with _cache_lock:
        _cache[key] = (time.time(), value)
        # Prune if too large (simple LRU-ish: drop oldest 25%)
        if len(_cache) > 200:
            sorted_keys = sorted(_cache, key=lambda k: _cache[k][0])
            for k in sorted_keys[:len(_cache) - 150]:
                del _cache[k]


# Time-window endpoints whose callers pass ``end_timestamp=now`` (ms). With the
# raw millisecond value in the cache key, no two calls ever shared a cache
# entry (basis_run re-fetched the same perp candles once per future). Widen the
# window to whole ``ttl`` buckets instead -- start floored, end ceiled -- so
# every call within one bucket gets one key and one fetch, and no candle that
# the caller asked for is ever dropped. Not applied to paginated endpoints
# (e.g. get_last_trades_by_currency_and_time), whose start is a cursor.
_WINDOW_ENDPOINTS = {
    "get_tradingview_chart_data",
    "get_volatility_index_data",
    "get_funding_rate_history",
}
_MIN_BUCKET_MS = 60_000


def _bucket_window(endpoint: str, params: dict | None, ttl: float) -> dict | None:
    if (not params or endpoint not in _WINDOW_ENDPOINTS
            or "end_timestamp" not in params or "start_timestamp" not in params):
        return params
    try:
        b = max(int(float(ttl) * 1000), _MIN_BUCKET_MS)
        start, end = int(params["start_timestamp"]), int(params["end_timestamp"])
    except (TypeError, ValueError):
        return params
    out = dict(params)
    out["start_timestamp"] = (start // b) * b
    out["end_timestamp"] = -(-end // b) * b
    return out


def _request(endpoint: str, params: dict | None = None, ttl: float = 60.0,
             retries: int = 3) -> dict | None:
    """
    Make a GET request to Deribit public API with caching and retry.
    Returns the JSON response dict, or None on failure.
    """
    url = f"{BASE_URL}/{endpoint}"
    params = _bucket_window(endpoint, params, ttl)
    cache_key = f"{endpoint}|{sorted(params.items()) if params else ''}"

    # Check cache
    cached = _cache_get(cache_key, ttl)
    if cached is not None:
        return cached

    with _inflight_lock:
        event = _inflight.get(cache_key)
        leader = event is None
        if leader:
            event = threading.Event()
            _inflight[cache_key] = event
    if not leader:
        # Another thread is already fetching this exact request.
        event.wait(timeout=_TOTAL_TIMEOUT * retries + sum(RETRY_BACKOFF_S))
        cached = _cache_get(cache_key, ttl)
        if cached is not None:
            return cached
        # Leader failed or returned an uncacheable body: fetch ourselves.
        return _fetch(url, params, cache_key, retries)
    try:
        return _fetch(url, params, cache_key, retries)
    finally:
        with _inflight_lock:
            _inflight.pop(cache_key, None)
        event.set()


def _fetch(url: str, params: dict | None, cache_key: str, retries: int):
    """Network part of ``_request``: rate limit, GET with retry, cache."""
    global _breaker_until
    if time.time() < _breaker_until:
        return None  # Deribit just failed hard; don't stack more timeouts
    _rate_limit()

    reason, blocked = "", False
    for attempt in range(retries):
        retryable = False
        t0 = time.time()
        try:
            resp = deribit_get(url, params=params, timeout=DEFAULT_TIMEOUT)
            if resp.status_code == 200:
                data = resp.json()
                if "result" in data:
                    _cache_set(cache_key, data["result"])
                    _breaker_until = 0.0
                    _set_status(True, f"200 in {(time.time() - t0) * 1000:.0f} ms",
                                time.time() - t0)
                    return data["result"]
                # 200 with a JSON-RPC error body (bad params, or Deribit's
                # maintenance error): hand it back, but record why.
                _set_status(False, _describe_response(resp), time.time() - t0)
                return data
            reason = _describe_response(resp)
            # 429 (rate limit) and 5xx (Deribit hiccup) are transient; other
            # 4xx are our fault and won't get better on retry.
            retryable = resp.status_code == 429 or resp.status_code >= 500
            blocked = resp.status_code in (403, 451) or resp.status_code >= 500
        except requests.RequestException as e:
            reason, retryable, blocked = _exc_reason(e), True, True
        except ValueError:
            reason, retryable = "HTTP 200 · body is not JSON", True
        if not retryable or attempt >= retries - 1:
            break
        time.sleep(RETRY_BACKOFF_S[min(attempt, len(RETRY_BACKOFF_S) - 1)])
    if reason:
        _set_status(False, reason)
    if blocked:
        _breaker_until = time.time() + BREAKER_S
    return None


# ---------------------------------------------------------------------------
# Public API fetchers
# ---------------------------------------------------------------------------

def get_index_price(index_name: str) -> float | None:
    """Get current index price. index_name: btc_usd, eth_usd, sol_usdc, hype_usdc"""
    result = _request("get_index_price", {"index_name": index_name}, ttl=TTL_FAST)
    if result and "index_price" in result:
        return result["index_price"]
    return None


def get_option_chain(currency: str, kind: str = "option") -> list[dict] | None:
    """
    Get full book summary for a currency.
    currency: BTC, ETH, USDC (for SOL/HYPE linear options)
    kind: option, future
    Returns list of instrument summaries.
    """
    result = _request("get_book_summary_by_currency",
                      {"currency": currency, "kind": kind}, ttl=TTL_LONG)
    return result if isinstance(result, list) else None


def get_instruments(currency: str, kind: str = "option",
                    expired: bool = False) -> list[dict] | None:
    """Get list of active instruments."""
    result = _request("get_instruments",
                      {"currency": currency, "kind": kind, "expired": str(expired).lower()},
                      ttl=TTL_SLOW)
    return result if isinstance(result, list) else None


def get_tradingview_ohlc(instrument_name: str, resolution: str | int,
                         start_ms: int, end_ms: int, fallback: bool = False) -> pd.DataFrame | None:
    """
    Get OHLC candles from Deribit's tradingview endpoint.
    resolution: 1, 3, 5, 10, 15, 30, 60, 120, 180, 360, 720, 1D
    Returns DataFrame with columns: timestamp, open, high, low, close, volume

    ``fallback=True`` (opt-in) makes a failed Deribit call for BTC-PERPETUAL or
    ETH-PERPETUAL fall back to free spot candles (``lib.spot_fallback``:
    Bitstamp, Coinbase, Kraken) for every tradingview resolution (1m through 1D)
    over at most 120 days. If Cloudflare has already refused us (HTTP 403 / the
    breaker is open), Deribit is skipped entirely so the page does not stall.
    The frame then carries ``df.attrs["source"]``; real Deribit candles never do.
    """
    skip = fallback and cloudflare_blocked()
    df = None if skip else _tradingview_ohlc(instrument_name, resolution, start_ms, end_ms)
    if df is not None or not fallback:
        return df
    try:
        from lib import spot_fallback
        return spot_fallback.ohlc(instrument_name, resolution, start_ms, end_ms)
    except Exception as ex:  # noqa: BLE001 - the fallback must never raise into a page
        try:
            from lib import spot_fallback
            spot_fallback.record_error(f"{type(ex).__name__}: {str(ex)[:120]}")
        except Exception:  # noqa: BLE001
            pass
        return None


def _tradingview_ohlc(instrument_name: str, resolution: str | int,
                      start_ms: int, end_ms: int) -> pd.DataFrame | None:
    result = _request("get_tradingview_chart_data", {
        "instrument_name": instrument_name,
        "resolution": str(resolution),
        "start_timestamp": start_ms,
        "end_timestamp": end_ms,
    }, ttl=TTL_MEDIUM)

    if not result or "ticks" not in result:
        return None

    df = pd.DataFrame({
        "timestamp": result["ticks"],
        "open": result["open"],
        "high": result["high"],
        "low": result["low"],
        "close": result["close"],
        "volume": result.get("volume", [0] * len(result["ticks"])),
    })
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def get_dvol(currency: str, resolution: str | int = "1D",
             start_ms: int | None = None, end_ms: int | None = None) -> pd.DataFrame | None:
    """
    Get DVOL (Deribit Volatility Index) history. BTC and ETH only.
    resolution: 1, 60, 3600, 43200, 1D
    Returns DataFrame with columns: timestamp, open, high, low, close
    """
    if end_ms is None:
        end_ms = int(time.time() * 1000)
    if start_ms is None:
        start_ms = end_ms - 90 * 24 * 3600 * 1000  # 90 days default

    result = _request("get_volatility_index_data", {
        "currency": currency,
        "resolution": str(resolution),
        "start_timestamp": start_ms,
        "end_timestamp": end_ms,
    }, ttl=TTL_SLOW)

    if not result or "data" not in result:
        return None

    rows = result["data"]
    if not rows:
        return None

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def get_dvol_page(currency: str, resolution: str | int, start_ms: int, end_ms: int,
                  ttl: float = TTL_SLOW) -> dict:
    """One raw ``get_volatility_index_data`` result (``data`` rows + ``continuation``).

    Goes through ``_request`` so it shares the process cache, the 10 req/s
    limiter, the pooled session and the read-only auth token. Raises
    ``RuntimeError`` when Deribit gives nothing usable (callers paginate).
    """
    result = _request("get_volatility_index_data", {
        "currency": currency,
        "resolution": str(resolution),
        "start_timestamp": int(start_ms),
        "end_timestamp": int(end_ms),
    }, ttl=ttl)
    if not isinstance(result, dict) or "data" not in result:
        err = (result or {}).get("error") if isinstance(result, dict) else None
        raise RuntimeError(f"Deribit DVOL {currency} {resolution}: "
                           f"{err or last_status().get('reason') or 'no result'} ({diagnostics()})")
    return result


def dvol_history(currency: str, resolution: str | int, start_ms: int, end_ms: int,
                 max_pages: int = 120, ttl: float = TTL_SLOW) -> pd.DataFrame:
    """Every DVOL candle in [start_ms, end_ms], following Deribit's ``continuation``
    (newest page first). -> DataFrame[ts, open, high, low, close], de-duplicated."""
    rows: list = []
    end = int(end_ms)
    seen: set = set()
    for _ in range(max_pages):
        res = get_dvol_page(currency, resolution, start_ms, end, ttl=ttl)
        data = res.get("data") or []
        rows.extend(data)
        cont = res.get("continuation")
        if not data or not cont or cont <= start_ms or cont >= end or cont in seen:
            break
        seen.add(cont)
        end = int(cont)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).drop_duplicates("ts")
    df = df[(df["ts"] >= int(start_ms)) & (df["ts"] <= int(end_ms))] if len(df) else df
    return df.sort_values("ts").reset_index(drop=True)


def get_last_trades_by_currency_and_time(
    currency: str,
    kind: str = "option",
    start_ms: int | None = None,
    end_ms: int | None = None,
    count: int = 1000,
    sorting: str = "asc",
    ttl: float = TTL_MEDIUM,
) -> dict | None:
    """One page of ``get_last_trades_by_currency_and_time``.

    Returns Deribit's result dict (``trades``, ``has_more``, …) so callers
    that need pagination — notably ``pages/02_Block_Trades_-_Deribit.py`` —
    can advance ``start_timestamp`` without bypassing this module's shared
    rate budget and TTL cache. Prefer this over raw ``requests.get``.
    """
    if end_ms is None:
        end_ms = int(time.time() * 1000)
    if start_ms is None:
        start_ms = end_ms - 24 * 3600 * 1000

    result = _request("get_last_trades_by_currency_and_time", {
        "currency": currency,
        "kind": kind,
        "start_timestamp": start_ms,
        "end_timestamp": end_ms,
        "count": count,
        "sorting": sorting,
    }, ttl=ttl)
    return result if isinstance(result, dict) else None


_FUNDING_HISTORY_MAX_SPAN_MS = 30 * 24 * 3600 * 1000  # Deribit caps this endpoint at ~31d/request


def get_funding_history(instrument_name: str,
                        start_ms: int | None = None,
                        end_ms: int | None = None) -> pd.DataFrame | None:
    """
    Get funding rate history for a perpetual instrument.
    Returns DataFrame with columns: timestamp, interest_1h, index_price

    Deribit's get_funding_rate_history endpoint silently caps each request
    to ~31 days of history regardless of the requested start_timestamp, so
    a wide range is paginated here into <=30-day chunks and concatenated
    (each chunk still goes through the shared TTL cache/rate limiter).
    """
    if end_ms is None:
        end_ms = int(time.time() * 1000)
    if start_ms is None:
        start_ms = end_ms - 30 * 24 * 3600 * 1000  # 30 days default

    chunks = []
    chunk_end = end_ms
    while chunk_end > start_ms:
        chunk_start = max(start_ms, chunk_end - _FUNDING_HISTORY_MAX_SPAN_MS)
        result = _request("get_funding_rate_history", {
            "instrument_name": instrument_name,
            "start_timestamp": chunk_start,
            "end_timestamp": chunk_end,
        }, ttl=TTL_SLOW)
        if result and isinstance(result, list):
            chunks.append(pd.DataFrame(result))
        chunk_end = chunk_start

    if not chunks:
        return None

    df = pd.concat(chunks, ignore_index=True)
    if "timestamp" in df.columns:
        df = df.drop_duplicates(subset="timestamp").sort_values("timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.reset_index(drop=True)


def get_ticker(instrument_name: str) -> dict | None:
    """Get ticker data for an instrument (mark price, funding, OI, etc.).

    The public endpoint is ``public/ticker`` -- there is no ``get_ticker``
    (Deribit answers HTTP 400 "Method not found"), which silently made every
    caller see None: no PERPETUAL row in /basis_run, no PERP pill in the
    /vol_run header, no funding delta on the Home page.
    """
    return _request("ticker", {"instrument_name": instrument_name}, ttl=TTL_QUICK)


def get_expirations(currency: str, kind: str = "option") -> list[int] | None:
    """Get list of available expiration timestamps for a currency."""
    # Deribit doesn't have a direct expirations endpoint for all currencies;
    # derive from instruments list.
    instruments = get_instruments(currency, kind)
    if not instruments:
        return None
    expirations = sorted(set(i["expiration_timestamp"] for i in instruments))
    return expirations


# ---------------------------------------------------------------------------
# Higher-level helpers
# ---------------------------------------------------------------------------

_cache_gen = 0


def cache_generation() -> int:
    """Bumped by ``clear_cache`` so derived memos elsewhere can tell that a
    "Clear data cache" / refresh happened and drop their own copies."""
    return _cache_gen


def clear_cache():
    """Clear the entire request cache."""
    global _cache_gen
    with _cache_lock:
        _cache.clear()
        _cache_gen += 1
    reset_breaker()
