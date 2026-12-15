"""lib/deribit_relay.py + the relay hop in lib.deribit.deribit_get. All HTTP is stubbed."""
import time

import pytest
import requests

from lib import deribit, deribit_relay as dr

URL = "https://www.deribit.com/api/v2/public/get_index_price"


class R:
    def __init__(self, status=200, headers=None):
        self.status_code, self.headers = status, headers or {}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("DERIBIT_RELAY_URL", raising=False)
    monkeypatch.delenv("DERIBIT_RELAY_TOKEN", raising=False)
    monkeypatch.setattr(dr, "config", dr.config)           # real config(), env-driven (no streamlit secrets in tests)
    dr.reset()
    yield
    dr.reset()


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setenv("DERIBIT_RELAY_URL", "https://relay.example")
    monkeypatch.setenv("DERIBIT_RELAY_TOKEN", "tok")
    log = {"direct": [], "relay": [], "health": 0}
    state = {"direct": R(403), "relay": R(200, {"X-Relay-Cache": "miss"}), "health": R(200)}

    def direct(url, params, timeout, headers, kwargs):
        log["direct"].append(url)
        if isinstance(state["direct"], Exception):
            raise state["direct"]
        return state["direct"]

    def get(url, params=None, headers=None, timeout=None):
        if url.endswith("/health"):
            log["health"] += 1
            return state["health"]
        log["relay"].append((url, headers["X-Relay-Token"]))
        if isinstance(state["relay"], Exception):
            raise state["relay"]
        return state["relay"]

    monkeypatch.setattr(deribit, "_direct_get", direct)
    monkeypatch.setattr(dr._session, "get", get)
    return log, state


def test_route():
    assert dr.route(URL) == "www/get_index_price"
    assert dr.route("https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time?x=1") \
        == "history/get_last_trades_by_currency_and_time"
    assert dr.route("https://www.deribit.com/api/v2/public/auth") is None
    assert dr.route("https://www.deribit.com/api/v2/private/get_positions") is None
    assert dr.route("https://example.com/api/v2/public/get_index_price") is None


def test_not_configured_is_plain_direct(monkeypatch):
    seen = []
    monkeypatch.setattr(deribit, "_direct_get", lambda *a: seen.append(1) or R(403))
    assert deribit.deribit_get(URL).status_code == 403 and seen == [1]
    assert dr.config() is None and dr.source_label() == ""


def test_direct_ok_never_touches_relay(wired):
    log, state = wired
    state["direct"] = R(200)
    assert deribit.deribit_get(URL).status_code == 200
    assert log["relay"] == [] and dr.source() == "direct"
    assert "direct from Deribit" in dr.source_label()


def test_403_falls_back_to_relay_then_prefers_it(wired):
    log, _ = wired
    r = deribit.deribit_get(URL, params={"index_name": "btc_usd"})
    assert r.status_code == 200 and r.headers["X-Relay-Cache"] == "miss"
    assert log["relay"] == [("https://relay.example/relay/www/get_index_price", "tok")] and log["health"] == 1
    assert dr.source() == "relay" and "relay" in dr.source_label()
    deribit.deribit_get(URL)                       # direct is known blocked: relay only, no second direct try
    assert len(log["direct"]) == 1 and len(log["relay"]) == 2 and log["health"] == 1


def test_direct_retried_after_block_window(wired, monkeypatch):
    log, state = wired
    deribit.deribit_get(URL)
    dr._state["direct_blocked_until"] = time.time() - 1
    state["direct"] = R(200)
    deribit.deribit_get(URL)
    assert len(log["direct"]) == 2 and dr.source() == "direct" and not dr.prefer_relay()


def test_network_error_uses_relay(wired):
    log, state = wired
    state["direct"] = requests.ConnectTimeout("t")
    assert deribit.deribit_get(URL).status_code == 200 and len(log["relay"]) == 1


def test_relay_down_returns_direct_answer_and_cools_down(wired):
    log, state = wired
    state["relay"] = requests.ConnectionError("x")
    assert deribit.deribit_get(URL).status_code == 403
    assert "unavailable" in dr.source_label()
    deribit.deribit_get(URL)
    assert len(log["relay"]) == 1                  # cooldown: relay not hammered


def test_relay_down_and_direct_exception_reraises(wired):
    _, state = wired
    state["direct"] = requests.ConnectTimeout("t")
    state["relay"] = requests.ConnectionError("x")
    with pytest.raises(requests.ConnectTimeout):
        deribit.deribit_get(URL)


def test_bad_token_counts_as_failure(wired):
    _, state = wired
    state["relay"] = R(401)
    assert deribit.deribit_get(URL).status_code == 403
    assert dr.stats()["relay_fail"] == 1


def test_relay_passes_deribit_status_through(wired):
    _, state = wired
    state["relay"] = R(429, {"X-Relay-Cache": "miss"})
    assert deribit.deribit_get(URL).status_code == 429


def test_url_without_scheme_and_placeholder(monkeypatch):
    monkeypatch.setenv("DERIBIT_RELAY_URL", "relay.example/")
    monkeypatch.setenv("DERIBIT_RELAY_TOKEN", "tok")
    assert dr.config() == ("https://relay.example", "tok")
    monkeypatch.setenv("DERIBIT_RELAY_TOKEN", "YOUR_TOKEN")
    assert dr.config() is None
