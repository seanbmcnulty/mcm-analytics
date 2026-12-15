"""Second route to Deribit's public API: our relay on Render (relay/app.py).

Cloudflare answers HTTP 403 to Streamlit Community Cloud's servers, so ``lib.deribit.deribit_get`` tries
Deribit direct first and, when that is refused or unreachable, retries the same request through the relay.
The relay is optional: with no URL / token configured every function here is a no-op and the app behaves
exactly as before (recorded-copy fallbacks still apply further down).

Configuration, in this order, never logged:
    st.secrets["DERIBIT_RELAY_URL"] / ["DERIBIT_RELAY_TOKEN"]   (also the table [deribit_relay] url / token)
    environment variables of the same names

The Render free tier sleeps after ~15 minutes idle and takes about a minute to wake, so the first relay
call after a quiet spell goes through a one-at-a-time warm-up (``/health`` with a long timeout); the real
calls then use a normal timeout. A failing relay is skipped for ``RELAY_COOLDOWN_S`` so a dead relay can't
stall every call.
"""
from __future__ import annotations

import os
import threading
import time
from urllib.parse import urlsplit

import requests

DIRECT_BLOCK_S = 300.0       # after Deribit refuses us, go relay-first this long, then re-test direct
RELAY_COOLDOWN_S = 30.0      # after a relay failure, don't try it again for this long
WARM_TTL_S = 600.0           # relay counts as awake for this long after its last success
COLD_TIMEOUT = (5.0, 80.0)   # render free-tier wake-up
WARM_TIMEOUT = (5.0, 30.0)
BLOCK_STATUSES = (403, 451, 503)
HOST_KEYS = {"www.deribit.com": "www", "history.deribit.com": "history"}

_lock = threading.Lock()
_warm_lock = threading.Lock()
_state = {"direct_blocked_until": 0.0, "relay_skip_until": 0.0, "relay_ok_at": 0.0,
          "direct_ok": 0, "relay_ok": 0, "relay_fail": 0, "last": None, "last_at": 0.0, "last_error": ""}
_session = requests.Session()


def _usable(v) -> str:
    v = str(v or "").strip()
    return "" if (not v or "YOUR_" in v.upper() or v.lower().startswith("paste")) else v


def config() -> tuple[str, str] | None:
    """(base_url, token) when a relay is configured, else None. Never raises."""
    url = tok = ""
    try:
        import streamlit as st
        s = st.secrets
        try:
            sec = dict(s.get("deribit_relay", {}) or {})
        except Exception:  # noqa: BLE001
            sec = {}
        url = _usable(s.get("DERIBIT_RELAY_URL") or sec.get("url") or sec.get("DERIBIT_RELAY_URL"))
        tok = _usable(s.get("DERIBIT_RELAY_TOKEN") or sec.get("token") or sec.get("DERIBIT_RELAY_TOKEN"))
    except Exception:  # noqa: BLE001
        pass
    url = url or _usable(os.environ.get("DERIBIT_RELAY_URL"))
    tok = tok or _usable(os.environ.get("DERIBIT_RELAY_TOKEN"))
    if not url or not tok:
        return None
    if "://" not in url:
        url = "https://" + url
    return url.rstrip("/"), tok


def route(url: str) -> str | None:
    """'www/get_index_price' for a Deribit public-API URL the relay can serve, else None."""
    p = urlsplit(url)
    host = HOST_KEYS.get((p.hostname or "").lower())
    prefix = "/api/v2/public/"
    if not host or not p.path.startswith(prefix):
        return None
    method = p.path[len(prefix):]
    if not method or "/" in method or method == "auth":
        return None
    return f"{host}/{method}"


def configured() -> bool:
    return config() is not None


def prefer_relay(now: float | None = None) -> bool:
    """True while direct Deribit is known blocked (so skip it) and the relay is not in cooldown."""
    now = time.time() if now is None else now
    with _lock:
        return now < _state["direct_blocked_until"] and now >= _state["relay_skip_until"]


def relay_usable(now: float | None = None) -> bool:
    now = time.time() if now is None else now
    with _lock:
        return now >= _state["relay_skip_until"]


def note_direct_ok() -> None:
    with _lock:
        _state.update(direct_blocked_until=0.0, last="direct", last_at=time.time())
        _state["direct_ok"] += 1


def note_direct_blocked(now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _lock:
        _state["direct_blocked_until"] = now + DIRECT_BLOCK_S


def _warm(base: str, token: str) -> bool:
    """One thread wakes the relay; the others wait here, then see it warm."""
    with _warm_lock:
        with _lock:
            if time.time() - _state["relay_ok_at"] < WARM_TTL_S:
                return True
        try:
            r = _session.get(base + "/health", timeout=COLD_TIMEOUT)
            ok = r.status_code == 200
        except requests.RequestException as e:
            _fail(f"warm-up {type(e).__name__}")
            return False
        if ok:
            with _lock:
                _state["relay_ok_at"] = time.time()
        else:
            _fail(f"warm-up HTTP {r.status_code}")
        return ok


def _fail(why: str) -> None:
    with _lock:
        _state["relay_fail"] += 1
        _state["relay_skip_until"] = time.time() + RELAY_COOLDOWN_S
        _state["last_error"] = why[:120]


def fetch(route_path: str, params=None, timeout=None):
    """GET through the relay. Returns a ``requests.Response`` (Deribit's body and status, passed through)
    or None if the relay is unconfigured, cooling down, unreachable or itself failed (5xx / bad token)."""
    cfg = config()
    if cfg is None or not relay_usable():
        return None
    base, token = cfg
    if not _warm(base, token):
        return None
    try:
        r = _session.get(f"{base}/relay/{route_path}", params=params, headers={"X-Relay-Token": token},
                         timeout=timeout or WARM_TIMEOUT)
    except requests.RequestException as e:
        _fail(type(e).__name__)
        return None
    if r.status_code in (401, 502, 503, 504) and "X-Relay-Cache" not in r.headers:
        _fail(f"relay HTTP {r.status_code}")
        return None
    with _lock:
        _state.update(relay_ok_at=time.time(), last="relay", last_at=time.time(), last_error="")
        _state["relay_ok"] += 1
    return r


def source() -> str | None:
    """'direct' / 'relay' for the most recent live Deribit call (None before any)."""
    with _lock:
        return _state["last"]


def source_label() -> str:
    """One short line for page notes and the Home status box. Empty when nothing was fetched yet."""
    with _lock:
        s = dict(_state)
    if s["last"] == "relay":
        return "Deribit data via the MCM relay (Deribit blocks Streamlit Cloud directly)"
    if s["last"] == "direct":
        return "Deribit data direct from Deribit"
    if configured() and s["relay_fail"]:
        return f"Deribit relay unavailable ({s['last_error'] or 'unknown'})"
    return ""


def stats() -> dict:
    with _lock:
        return dict(_state)


def reset() -> None:
    with _lock:
        _state.update(direct_blocked_until=0.0, relay_skip_until=0.0, relay_ok_at=0.0, direct_ok=0,
                      relay_ok=0, relay_fail=0, last=None, last_at=0.0, last_error="")
