"""relay/app.py: the Render-hosted Deribit relay. Upstream HTTP is stubbed; the server itself is real."""
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("relay_app", Path(__file__).resolve().parent.parent / "relay" / "app.py")
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)


class Up:
    def __init__(self, status=200, payload=None):
        self.status_code, self._p = status, payload if payload is not None else {"result": {"index_price": 90000.5}}
        self.content = json.dumps(self._p).encode()

    def json(self):
        return self._p


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("RELAY_TOKEN", "tok")
    relay._cache.clear()
    calls = []
    resp = {"r": Up()}

    def get(url, params=None, timeout=None):
        calls.append((url, list(params or [])))
        if isinstance(resp["r"], Exception):
            raise resp["r"]
        return resp["r"]

    monkeypatch.setattr(relay.Handler, "get_upstream", staticmethod(get))
    srv = relay.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, calls, resp
    srv.shutdown()


def fetch(url, token="tok", method="GET"):
    req = urllib.request.Request(url, method=method, headers={"X-Relay-Token": token} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_health_needs_no_token(server):
    base, _, _ = server
    assert fetch(base + "/health", token=None)[0] == 200


def test_token_required_and_checked(server):
    base, calls, _ = server
    u = base + "/relay/www/get_index_price?index_name=btc_usd"
    assert fetch(u, token=None)[0] == 401
    assert fetch(u, token="nope")[0] == 401
    assert calls == []


def test_forwards_allowlisted_method_and_caches(server):
    base, calls, _ = server
    u = base + "/relay/www/get_index_price?index_name=btc_usd"
    s, body, h = fetch(u)
    assert s == 200 and json.loads(body)["result"]["index_price"] == 90000.5 and h["X-Relay-Cache"] == "miss"
    s, body, h = fetch(u)
    assert s == 200 and h["X-Relay-Cache"] == "hit"
    assert len(calls) == 1
    assert calls[0] == ("https://www.deribit.com/api/v2/public/get_index_price", [("index_name", "btc_usd")])


def test_history_host(server):
    base, calls, _ = server
    fetch(base + "/relay/history/get_last_trades_by_currency_and_time?currency=BTC&kind=option")
    assert calls[0][0] == "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"


def test_blocks_other_methods_hosts_and_verbs(server):
    base, calls, _ = server
    assert fetch(base + "/relay/www/auth?client_id=x")[0] == 403
    assert fetch(base + "/relay/www/private/get_account_summary")[0] == 404
    assert fetch(base + "/relay/evil/get_index_price")[0] == 404
    assert fetch(base + "/relay/www/get_index_price", method="POST")[0] == 405
    assert calls == []


def test_upstream_error_not_cached_and_failure_is_502(server):
    base, calls, resp = server
    u = base + "/relay/www/get_index_price?index_name=btc_usd"
    resp["r"] = Up(403, {"error": "blocked"})
    assert fetch(u)[0] == 403
    assert fetch(u)[0] == 403 and len(calls) == 2
    resp["r"] = RuntimeError("boom")
    s, body, _ = fetch(u)
    assert s == 502 and "relay_error" in json.loads(body)


def test_diag_reports_status(server):
    base, _, resp = server
    d = json.loads(fetch(base + "/diag")[1])
    assert d["deribit_status"] == 200 and d["btc_index"] == 90000.5


def test_no_token_configured_refuses(server, monkeypatch):
    base, _, _ = server
    monkeypatch.delenv("RELAY_TOKEN")
    assert fetch(base + "/diag")[0] == 503


def test_cache_expiry_and_eviction():
    relay._cache.clear()
    relay.cache_put("a", 200, b"x", ttl=5, now=100.0)
    assert relay.cache_get("a", now=104.0) == (200, b"x")
    assert relay.cache_get("a", now=106.0) is None
    for i in range(relay.MAX_CACHE + 5):
        relay.cache_put(f"k{i}", 200, b"x", ttl=60, now=100.0 + i)
    assert len(relay._cache) <= relay.MAX_CACHE
