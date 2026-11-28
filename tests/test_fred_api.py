"""Official FRED API path in lib/data_hub (HTTP mocked; the key below is a dummy)."""
import pandas as pd
import pytest
import requests

from lib import data_hub as dh
from lib import ecoinometrics as eco

KEY = "DUMMYKEY0123456789abcdef01234567"


class Resp:
    def __init__(self, payload=None, text="", status=200, url=""):
        self._p, self.text, self.status_code, self.url = payload, text, status, url
        self.content = text.encode()

    def raise_for_status(self):
        if self.status_code >= 400:
            # like requests: the message carries the full URL, key included
            raise requests.HTTPError(f"{self.status_code} Client Error for url: {self.url}")

    def json(self):
        return self._p


def obs(*pairs):
    return {"observations": [{"date": d, "value": v} for d, v in pairs]}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    dh.store_clear()
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(dh, "_API_CALLS", [])
    yield
    dh.store_clear()


def api_get(table, calls=None, fail=None):
    def get(url, params=None, **kw):
        assert url == dh.FRED_API_URL and params["api_key"] == KEY and params["file_type"] == "json"
        if calls is not None:
            calls.append(dict(params))
        sid = params["series_id"]
        if fail and sid in fail:
            return Resp(status=fail[sid], url=f"{url}?series_id={sid}&api_key={params['api_key']}")
        return Resp(table[sid])
    return get


def test_parse_fred_api_dot_is_nan_then_dropped():
    s = dh.parse_fred_api(obs(("2026-01-01", "1.5"), ("2026-01-02", "."), ("2026-01-05", "2")), "X")
    assert s.index.name == "date" and s.tolist() == [1.5, 2.0] and s.name == "X"
    with pytest.raises(ValueError):
        dh.parse_fred_api(obs(("2026-01-01", ".")), "X")
    with pytest.raises(ValueError):
        dh.parse_fred_api({"error_message": "x"}, "X")


def test_fetch_one_sends_observation_start_and_returns_series():
    calls = []
    s = dh.fetch_fred_api_one("A", KEY, api_get({"A": obs(("2026-01-01", "3"))}, calls), start="2020-02-03")
    assert s.tolist() == [3.0] and calls[0]["observation_start"] == "2020-02-03"


def test_many_uses_api_one_request_per_id_in_order():
    table = {"A": obs(("2026-01-01", "1")), "B": obs(("2026-01-01", "2")), "C": obs(("2026-01-01", "3"))}
    calls = []
    got, errors = dh.fetch_fred_many(["C", "A", "B"], get=api_get(table, calls), api_key=KEY)
    assert errors == [] and list(got) == ["C", "A", "B"] and got["B"].iloc[0] == 2.0
    assert sorted(c["series_id"] for c in calls) == ["A", "B", "C"]


def test_api_failure_for_some_ids_falls_back_to_fredgraph_for_those():
    seen = []

    def get(url, params=None, **kw):
        seen.append(url)
        if url == dh.FRED_API_URL:
            if params["series_id"] == "B":
                return Resp(status=400, url=f"{url}?api_key={KEY}")
            return Resp(obs(("2026-01-01", "1")))
        return Resp(text="observation_date,B\n2026-01-01,9\n")
    got, errors = dh.fetch_fred_many(["A", "B"], get=get, api_key=KEY)
    assert errors == [] and got["A"].iloc[0] == 1.0 and got["B"].iloc[0] == 9.0
    assert dh.FRED_URL in seen


def test_api_down_skips_rest_after_probe_then_uses_fredgraph():
    api_calls = []

    def get(url, params=None, **kw):
        if url == dh.FRED_API_URL:
            api_calls.append(params["series_id"])
            raise requests.ConnectTimeout(f"timeout for {url}?api_key={KEY}")
        return Resp(text="observation_date,A,B,C\n2026-01-01,1,2,3\n")
    got, errors = dh.fetch_fred_many(["A", "B", "C"], get=get, api_key=KEY)
    assert api_calls == ["A"] and set(got) == {"A", "B", "C"} and errors == []


def test_everything_down_returns_errors_without_key():
    def get(url, params=None, **kw):
        raise requests.ConnectTimeout(f"timeout {url}?api_key={KEY}&series_id=A")
    got, errors = dh.fetch_fred_many(["A", "B"], get=get, api_key=KEY)
    assert got == {} and errors and KEY not in " ".join(errors)


def test_exceptions_and_stats_never_contain_the_key():
    get = api_get({}, fail={"A": 400})
    with pytest.raises(dh.FredApiError) as ei:
        dh.fetch_fred_api_one("A", KEY, get)
    assert KEY not in str(ei.value) and KEY not in repr(ei.value) and "***" in str(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__
    assert KEY not in dh._redact(f"https://x?series_id=A&api_key={KEY}&file_type=json", None)
    assert dh.fred_api_stats()["failed"] >= 1


def test_no_key_means_no_api_call(monkeypatch):
    urls = []

    def get(url, params=None, **kw):
        urls.append(url)
        return Resp(text="observation_date,A\n2026-01-01,1\n")
    got, _ = dh.fetch_fred_many(["A"], get=get)       # injected get + no key arg -> legacy path
    assert urls == [dh.FRED_URL] and "A" in got
    monkeypatch.setenv("FRED_API_KEY", KEY)           # env key is ignored while a test ``get`` is injected
    urls.clear()
    dh.fetch_fred_many(["A"], get=get)
    assert urls == [dh.FRED_URL]


def test_key_lookup_order_and_guarded_secrets(monkeypatch):
    class Secrets(dict):
        pass

    class FakeSt:
        secrets = Secrets()
    monkeypatch.setattr(dh, "st", FakeSt)
    assert dh.fred_api_key() is None
    monkeypatch.setenv("FRED_API_KEY", " envkey ")
    assert dh.fred_api_key() == "envkey"
    FakeSt.secrets["FRED_API_KEY"] = "topkey"
    assert dh.fred_api_key() == "topkey"
    FakeSt.secrets["fred"] = {"api_key": "tablekey"}
    assert dh.fred_api_key() == "tablekey"

    class Boom:                                        # st.secrets raising (no secrets.toml) must not crash
        @property
        def secrets(self):
            raise FileNotFoundError("no secrets")
    monkeypatch.setattr(dh, "st", Boom())
    assert dh.fred_api_key() == "envkey"
    monkeypatch.delenv("FRED_API_KEY")
    assert dh.fred_api_key() is None


def test_rate_limiter_blocks_over_the_window(monkeypatch):
    monkeypatch.setattr(dh, "FRED_API_LIMIT", 3)
    monkeypatch.setattr(dh, "FRED_API_WINDOW", 0.3)
    import time
    t0 = time.monotonic()
    for _ in range(4):
        dh._api_wait()
    assert time.monotonic() - t0 >= 0.25


def test_fred_many_store_uses_api(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", KEY)
    calls = []
    monkeypatch.setattr(requests, "get", api_get({"A": obs(("2026-01-01", "7"))}, calls))
    got, errors = dh.fred_many(["A"])
    assert got["A"].iloc[0] == 7.0 and errors == [] and len(calls) == 1
    dh.fred_many(["A"])
    assert len(calls) == 1          # second call served from the store


def test_ecoinometrics_series_result_uses_api(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", KEY)
    monkeypatch.setattr(requests, "get", api_get({"DFF": obs(("2026-01-01", "4.5"), ("2026-01-02", "."))}))
    r = eco.fred_series_result("DFF", start="2025-01-01")
    assert len(r.df) == 1 and r.df["value"].iloc[0] == 4.5
    assert KEY not in repr(r) and "api_key" not in repr(r)


def test_ecoinometrics_falls_back_when_api_fails(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", KEY)

    def get(url, params=None, **kw):
        if url == dh.FRED_API_URL:
            raise requests.ConnectTimeout(f"{url}?api_key={KEY}")
        return Resp(text="observation_date,DFF\n2026-01-01,4.25\n")
    monkeypatch.setattr(requests, "get", get)
    r = eco.fred_series_result("DFF", start="2025-01-01")
    assert r.df["value"].iloc[0] == 4.25 and KEY not in repr(r)


def test_macro_calendar_fred_api_path(monkeypatch, capsys):
    import sys
    sys.path.insert(0, "tools")
    import build_macro_calendar as bmc
    monkeypatch.setenv("FRED_API_KEY", KEY)
    monkeypatch.setattr(bmc, "_fred_cache", {})
    monkeypatch.setattr(requests, "get", api_get({"PAYEMS": obs(("2026-09-01", "100"), ("2026-10-01", "."))}))
    assert bmc.fred_series("PAYEMS") == {"2026-09": 100.0}

    def boom(url, params=None, **kw):
        raise requests.ConnectTimeout(f"{url}?api_key={KEY}")
    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(bmc, "fetch", lambda *a, **k: None)
    assert bmc.fred_series("CPIAUCNS") == {}
    assert KEY not in capsys.readouterr().err
