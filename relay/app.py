"""Deribit public-API relay for the MCM Analytics Streamlit app (15 Dec 2026).

Cloudflare in front of Deribit answers HTTP 403 to Streamlit Community Cloud's servers. This tiny
service runs on Render, forwards only GET requests for an allowlist of Deribit ``/api/v2/public/*``
methods, keeps responses in a short in-memory store and requires a token header. Standard library
plus ``requests`` only (no web framework), so the Render build is one pip install.

    GET /health                              no auth; {"ok": true}
    GET /relay/www/<method>?<query>          -> https://www.deribit.com/api/v2/public/<method>
    GET /relay/history/<method>?<query>      -> https://history.deribit.com/api/v2/public/<method>
    GET /diag                                token; one live Deribit call and its HTTP status / timing

Every request except /health needs ``X-Relay-Token: <RELAY_TOKEN env var>``. Responses carry
``X-Relay-Cache: hit|miss``. Deribit errors are passed through with Deribit's status code; a failure to
reach Deribit is HTTP 502 with ``{"relay_error": ...}``. Public data only: no Deribit credentials are
held or forwarded here.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlencode, urlsplit

import requests

HOSTS = {
    "www": "https://www.deribit.com/api/v2/public",
    "history": "https://history.deribit.com/api/v2/public",
    "binance_eapi": "https://eapi.binance.com/eapi/v1",
    "binance_fapi": "https://fapi.binance.com/fapi/v1",
    "bybit": "https://api.bybit.com/v5/market",
}
# Per-host allowlists of public GET endpoints and their cache TTLs (seconds).
ALLOWED = {
    "get_last_trades_by_currency_and_time": 8,
    "get_tradingview_chart_data": 15,
    "get_volatility_index_data": 30,
    "get_index_price": 5,
    "get_book_summary_by_currency": 10,
    "get_funding_rate_history": 60,
    "get_instruments": 300,
    "ticker": 5,
}
ALLOWED_BY_HOST = {
    "www": ALLOWED,
    "history": ALLOWED,
    "binance_eapi": {
        "blockTrades": 8,
        "exchangeInfo": 300,
        "index": 5,
    },
    "binance_fapi": {
        "indexPriceKlines": 15,
    },
    "bybit": {
        "recent-trade": 8,
        "tickers": 5,
        "index-price-kline": 15,
        "instruments-info": 300,
    },
}
MAX_CACHE = 400
MAX_BODY = 25 * 1024 * 1024
UPSTREAM_TIMEOUT = (5, 25)
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
UPSTREAM_HEADERS = {"User-Agent": UA, "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "en-US,en;q=0.9"}

_cache: dict[str, tuple[float, int, bytes]] = {}
_lock = threading.Lock()
_session = requests.Session()
_session.headers.update(UPSTREAM_HEADERS)


def token_ok(sent: str | None, expected: str | None) -> bool:
    return bool(expected) and bool(sent) and hmac.compare_digest(sent.encode(), expected.encode())


def cache_key(host: str, method: str, query: str) -> str:
    return f"{host}|{method}|{'&'.join(sorted(query.split('&')))}"


def cache_get(key: str, now: float | None = None):
    now = time.time() if now is None else now
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1], hit[2]
        if hit:
            _cache.pop(key, None)
    return None


def cache_put(key: str, status: int, body: bytes, ttl: float, now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _lock:
        if len(_cache) >= MAX_CACHE:
            for k in sorted(_cache, key=lambda k: _cache[k][0])[: MAX_CACHE // 4]:
                _cache.pop(k, None)
        _cache[key] = (now + ttl, status, body)


def forward(host: str, method: str, query: str, get=None) -> tuple[int, bytes, str]:
    """-> (status, body, cache 'hit'|'miss'). Caches only successful (HTTP 200) responses."""
    key = cache_key(host, method, query)
    hit = cache_get(key)
    if hit:
        return hit[0], hit[1], "hit"
    get = get or _session.get
    url = f"{HOSTS[host]}/{method}"
    params = parse_qsl(query, keep_blank_values=True)
    r = get(url, params=params, timeout=UPSTREAM_TIMEOUT)
    body = r.content[:MAX_BODY]
    if r.status_code == 200:
        cache_put(key, 200, body, ALLOWED_BY_HOST[host][method])
    return r.status_code, body, "miss"


class Handler(BaseHTTPRequestHandler):
    server_version = "mcm-deribit-relay/1"
    get_upstream = None            # tests inject a stub

    def log_message(self, fmt, *args):          # one short line, no query strings (no secrets there anyway)
        print(f"{self.command} {urlsplit(self.path).path} -> {args[1] if len(args) > 1 else ''}", flush=True)

    def _send(self, status: int, body: bytes, ctype="application/json", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj, extra=None):
        self._send(status, json.dumps(obj).encode(), extra=extra)

    def do_GET(self):  # noqa: N802
        parts = urlsplit(self.path)
        path = parts.path.rstrip("/") or "/"
        if path == "/health":
            return self._json(200, {"ok": True, "service": "mcm-deribit-relay"})
        expected = os.environ.get("RELAY_TOKEN", "")
        if not expected:
            return self._json(503, {"relay_error": "RELAY_TOKEN is not set on the relay"})
        if not token_ok(self.headers.get("X-Relay-Token"), expected):
            return self._json(401, {"relay_error": "bad or missing X-Relay-Token"})
        if path == "/diag":
            t0 = time.time()
            try:
                r = (self.get_upstream or _session.get)(
                    f"{HOSTS['www']}/get_index_price", params={"index_name": "btc_usd"},
                    timeout=UPSTREAM_TIMEOUT)
                ok = r.status_code == 200
                price = (r.json().get("result") or {}).get("index_price") if ok else None
                return self._json(200, {"deribit_status": r.status_code, "ms": round((time.time() - t0) * 1000),
                                        "btc_index": price, "cache_entries": len(_cache)})
            except Exception as exc:  # noqa: BLE001
                return self._json(200, {"deribit_status": None, "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
        segs = path.strip("/").split("/")
        if len(segs) != 3 or segs[0] != "relay" or segs[1] not in HOSTS:
            return self._json(404, {"relay_error": "unknown path"})
        host, method = segs[1], segs[2]
        if method not in ALLOWED_BY_HOST[host]:
            return self._json(403, {"relay_error": f"method {method!r} is not on the allowlist"})
        try:
            status, body, cache = forward(host, method, parts.query, get=self.get_upstream)
        except Exception as exc:  # noqa: BLE001
            return self._json(502, {"relay_error": f"{type(exc).__name__}: {str(exc)[:160]}"})
        self._send(status, body, extra={"X-Relay-Cache": cache})

    def do_POST(self):  # noqa: N802 - GET only
        self._json(405, {"relay_error": "GET only"}, extra={"Allow": "GET"})

    do_PUT = do_DELETE = do_PATCH = do_POST


def make_server(host="0.0.0.0", port=0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "10000"))
    print(f"mcm-deribit-relay listening on {port}; token {'set' if os.environ.get('RELAY_TOKEN') else 'NOT set'}",
          flush=True)
    make_server(port=port).serve_forever()
