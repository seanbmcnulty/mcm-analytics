"""Optional Deribit client-credentials auth (mocked network only)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib import deribit  # noqa: E402

CLIENT_ID = "test-client-id"
CLIENT_SECRET = "test-client-secret"
ACCESS_A = "test-access-token-aaa"
ACCESS_B = "test-access-token-bbb"
REFRESH_A = "test-refresh-token-aaa"
REFRESH_B = "test-refresh-token-bbb"

# Values that must never appear in status text, exceptions we raise, or
# stringified results of the public helpers under test.
_SECRETS = (CLIENT_SECRET, ACCESS_A, ACCESS_B, REFRESH_A, REFRESH_B)


class _Resp:
    def __init__(self, status_code=200, body=None, text="", headers=None):
        self.status_code = status_code
        self._body = body
        self.text = text
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


READ_SCOPE = "account:read trade:read block_trade:read wallet:none block_rfq:none"
WRITE_SCOPE = "account:read trade:read_write block_trade:read_write"

def _auth_result(access=ACCESS_A, refresh=REFRESH_A, expires_in=3600, scope=READ_SCOPE):
    return {"result": {
        "access_token": access,
        "refresh_token": refresh,
        "expires_in": expires_in,
        "token_type": "bearer",
        "scope": scope,
    }}


def _data_result(value=None):
    return {"result": value if value is not None else {"index_price": 61000.0}}


def _set_creds(monkeypatch, cid=CLIENT_ID, secret=CLIENT_SECRET):
    monkeypatch.setenv("DERIBIT_CLIENT_ID", cid)
    monkeypatch.setenv("DERIBIT_CLIENT_SECRET", secret)
    deribit.reset_auth()


def _assert_no_secrets(obj):
    blob = repr(obj)
    for s in _SECRETS:
        assert s not in blob


class _Recorder:
    """Session mock that records urls/params/headers and returns a script of responses."""

    def __init__(self, responses):
        self.calls = []
        self._responses = list(responses)

    def get(self, url, params=None, timeout=None, headers=None, **kwargs):
        headers = dict(headers or {})
        self.calls.append({"url": url, "params": dict(params or {}),
                           "headers": headers, "timeout": timeout})
        if not self._responses:
            raise AssertionError("unexpected extra request")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def auth_calls(self):
        return [c for c in self.calls if "/public/auth" in c["url"]]

    def data_calls(self):
        return [c for c in self.calls if "/public/auth" not in c["url"]]


def _install(monkeypatch, recorder):
    monkeypatch.setattr(deribit, "_session", lambda: recorder)
    deribit.clear_cache()
    deribit.reset_auth()
    deribit.reset_breaker()


def test_no_secret_passthrough_skips_auth_and_header(monkeypatch):
    rec = _Recorder([_Resp(body=_data_result())])
    _install(monkeypatch, rec)
    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.auth_calls() == []
    assert len(rec.data_calls()) == 1
    assert "Authorization" not in rec.data_calls()[0]["headers"]
    assert deribit.auth_status() == {"configured": False, "working": False}


def test_auth_header_added_and_token_cached(monkeypatch):
    rec = _Recorder([
        _Resp(body=_auth_result()),
        _Resp(body=_data_result()),
        _Resp(body=_data_result({"index_price": 62000.0})),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    first = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=1)
    # Expire the data cache but keep the token.
    deribit._cache.clear()
    second = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=1)

    assert first == {"index_price": 61000.0}
    assert second == {"index_price": 62000.0}
    assert len(rec.auth_calls()) == 1
    auth = rec.auth_calls()[0]
    assert auth["params"]["grant_type"] == "client_credentials"
    assert auth["params"]["client_id"] == CLIENT_ID
    assert auth["params"]["client_secret"] == CLIENT_SECRET
    assert auth["params"]["scope"] == deribit.AUTH_SCOPE
    assert "read_write" not in auth["params"]["scope"]
    assert "Authorization" not in auth["headers"]
    data = rec.data_calls()
    assert len(data) == 2
    assert all(c["headers"].get("Authorization") == f"Bearer {ACCESS_A}" for c in data)
    st = deribit.auth_status()
    assert st == {"configured": True, "working": True}
    _assert_no_secrets(st)
    _assert_no_secrets(deribit.last_status())


def test_reauth_via_refresh_token_on_expiry(monkeypatch):
    rec = _Recorder([
        _Resp(body=_auth_result(ACCESS_A, REFRESH_A, expires_in=10)),
        _Resp(body=_data_result()),
        _Resp(body=_auth_result(ACCESS_B, REFRESH_B, expires_in=3600)),
        _Resp(body=_data_result({"index_price": 63000.0})),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)
    monkeypatch.setattr(deribit, "TOKEN_SKEW_S", 0)

    assert deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=1)
    # Token still cached as valid; jump past expires_at.
    with deribit._token_lock:
        deribit._token["expires_at"] = time.time() - 1
    deribit._cache.clear()

    got = deribit._request("get_index_price", {"index_name": "eth_usd"}, ttl=1)
    assert got == {"index_price": 63000.0}
    auths = rec.auth_calls()
    assert len(auths) == 2
    assert auths[0]["params"]["grant_type"] == "client_credentials"
    assert auths[1]["params"] == {"grant_type": "refresh_token", "refresh_token": REFRESH_A}
    assert rec.data_calls()[0]["headers"]["Authorization"] == f"Bearer {ACCESS_A}"
    assert rec.data_calls()[1]["headers"]["Authorization"] == f"Bearer {ACCESS_B}"
    assert deribit.auth_status()["working"] is True


def test_reauth_on_http_401(monkeypatch):
    rec = _Recorder([
        _Resp(body=_auth_result(ACCESS_A, REFRESH_A)),
        _Resp(status_code=401, text="unauthorized"),
        # force=True still tries refresh first, then would client_credentials
        # if refresh failed. Here refresh succeeds.
        _Resp(body=_auth_result(ACCESS_B, REFRESH_B)),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    auths = rec.auth_calls()
    assert auths[0]["params"]["grant_type"] == "client_credentials"
    assert auths[1]["params"] == {"grant_type": "refresh_token", "refresh_token": REFRESH_A}
    # First data call used token A and got 401; retry used token B.
    data = rec.data_calls()
    assert [c["headers"]["Authorization"] for c in data] == [
        f"Bearer {ACCESS_A}", f"Bearer {ACCESS_B}",
    ]


def test_reauth_on_jsonrpc_token_error(monkeypatch):
    rec = _Recorder([
        _Resp(body=_auth_result(ACCESS_A, REFRESH_A)),
        _Resp(body={"error": {"code": 13009, "message": "unauthorized"}}),
        _Resp(body=_auth_result(ACCESS_B, REFRESH_B)),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    got = deribit._request("ticker", {"instrument_name": "BTC-PERPETUAL"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.data_calls()[-1]["headers"]["Authorization"] == f"Bearer {ACCESS_B}"


def test_auth_failure_falls_back_unauthenticated(monkeypatch):
    rec = _Recorder([
        _Resp(status_code=403, text="blocked"),
        _Resp(status_code=403, text="blocked"),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.auth_calls() and "/public/auth" in rec.auth_calls()[0]["url"]
    assert "Authorization" not in rec.data_calls()[0]["headers"]
    st = deribit.auth_status()
    assert st == {"configured": True, "working": False}
    _assert_no_secrets(st)
    _assert_no_secrets(deribit.last_status())


def test_secrets_from_streamlit_top_level_keys(monkeypatch):
    class _Secrets(dict):
        pass

    secrets = _Secrets(DERIBIT_CLIENT_ID=CLIENT_ID, DERIBIT_CLIENT_SECRET=CLIENT_SECRET)
    monkeypatch.setattr(deribit, "_streamlit_secrets", lambda: secrets)
    rec = _Recorder([
        _Resp(body=_auth_result()),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)

    assert deribit.credentials_configured() is True
    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.auth_calls()[0]["params"]["client_id"] == CLIENT_ID
    assert rec.data_calls()[0]["headers"]["Authorization"] == f"Bearer {ACCESS_A}"


def test_secrets_from_deribit_section(monkeypatch):
    """The Streamlit Cloud format: a [deribit] table next to [telegram]."""
    class _Secrets(dict):
        pass

    secrets = _Secrets()
    secrets["telegram"] = {"bot_token": "tg", "chat_id": "1"}
    secrets["deribit"] = {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    monkeypatch.setattr(deribit, "_streamlit_secrets", lambda: secrets)
    rec = _Recorder([
        _Resp(body=_auth_result()),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)

    assert deribit.credentials_configured() is True
    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.auth_calls()[0]["params"]["client_id"] == CLIENT_ID
    assert rec.data_calls()[0]["headers"]["Authorization"] == f"Bearer {ACCESS_A}"


def test_deribit_section_preferred_over_toplevel_and_env(monkeypatch):
    """[deribit] client_id/client_secret wins over top-level keys and env vars."""
    class _Secrets(dict):
        pass

    section_id, section_secret = "section-client-id", "section-client-secret"
    secrets = _Secrets(
        DERIBIT_CLIENT_ID="toplevel-id",
        DERIBIT_CLIENT_SECRET="toplevel-secret",
    )
    secrets["deribit"] = {"client_id": section_id, "client_secret": section_secret}
    monkeypatch.setattr(deribit, "_streamlit_secrets", lambda: secrets)
    monkeypatch.setenv("DERIBIT_CLIENT_ID", "env-id")
    monkeypatch.setenv("DERIBIT_CLIENT_SECRET", "env-secret")
    rec = _Recorder([
        _Resp(body=_auth_result()),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)

    assert deribit._credentials() == (section_id, section_secret)
    deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    params = rec.auth_calls()[0]["params"]
    assert params["client_id"] == section_id
    assert params["client_secret"] == section_secret


def test_placeholder_secrets_are_ignored(monkeypatch):
    monkeypatch.setenv("DERIBIT_CLIENT_ID", "YOUR_DERIBIT_CLIENT_ID")
    monkeypatch.setenv("DERIBIT_CLIENT_SECRET", "YOUR_DERIBIT_CLIENT_SECRET")
    deribit.reset_auth()
    rec = _Recorder([_Resp(body=_data_result())])
    _install(monkeypatch, rec)
    assert deribit.credentials_configured() is False
    deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert rec.auth_calls() == []
    assert "Authorization" not in rec.data_calls()[0]["headers"]


def test_write_capable_token_is_refused(monkeypatch):
    """A 200 with trade:read_write must not be cached or sent as Bearer."""
    rec = _Recorder([
        _Resp(body=_auth_result(scope=WRITE_SCOPE)),
        _Resp(body=_auth_result(scope=WRITE_SCOPE)),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    assert rec.auth_calls()  # tried (and may retry fallbacks)
    assert "Authorization" not in rec.data_calls()[0]["headers"]
    assert deribit.auth_status() == {"configured": True, "working": False}


def test_scope_fallback_when_preferred_is_rejected(monkeypatch):
    rec = _Recorder([
        _Resp(status_code=400, body={"error": {"code": -32602, "message": "Invalid params"}}),
        _Resp(body=_auth_result(scope="account:read trade:read block_trade:read")),
        _Resp(body=_data_result()),
    ])
    _install(monkeypatch, rec)
    _set_creds(monkeypatch)

    got = deribit._request("get_index_price", {"index_name": "btc_usd"}, ttl=30)
    assert got == {"index_price": 61000.0}
    auths = rec.auth_calls()
    assert len(auths) == 2
    assert auths[0]["params"]["scope"] == deribit.AUTH_SCOPE_FALLBACKS[0]
    assert auths[1]["params"]["scope"] == deribit.AUTH_SCOPE_FALLBACKS[1]
    assert rec.data_calls()[0]["headers"]["Authorization"] == f"Bearer {ACCESS_A}"
    assert deribit.auth_status()["working"] is True


def test_auth_status_never_raises(monkeypatch):
    monkeypatch.setattr(deribit, "credentials_configured", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    deribit._token = "not-a-dict"
    assert deribit.auth_status() == {"configured": False, "working": False}
    deribit._token = {"expires_at": time.time() + 60}
    # Cached token is enough to report working without touching secrets again.
    assert deribit.auth_status() == {"configured": True, "working": True}


def teardown_function(_fn):
    deribit._set_status(True, "test reset")
    deribit.reset_breaker()
    deribit.reset_auth()
    deribit._header_idx = 0
