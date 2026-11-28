"""Offline tests for the shared fetch hub (lib/data_hub.py): FRED batching and ZIP
answers, the process-wide store, Treasury / Yahoo helpers and CSV-first top-up jobs."""
import io
import threading
import time
import zipfile

import pandas as pd
import pytest
import requests

from lib import data_hub as dh


class Resp:
    def __init__(self, text="", content=None, payload=None, status=200):
        self.text = text
        self.content = content if content is not None else text.encode()
        self._payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _clean():
    dh.store_clear()
    dh.clear_jobs()
    yield
    dh.store_clear()
    dh.clear_jobs()


def _fred_csv(ids, value=1.0):
    return "observation_date," + ",".join(ids) + "\n2026-01-01," + ",".join(str(value) for _ in ids) + "\n"


def test_parse_fred_response_zip_of_frequencies():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("README.txt", "notes")
        z.writestr("monthly.csv", "observation_date,CPIAUCSL\n2026-09-01,320.1\n")
        z.writestr("daily.csv", "observation_date,DGS10\n2026-09-01,4.1\n2026-09-02,4.2\n")
    df = dh.parse_fred_response(buf.getvalue())
    assert set(df.columns) == {"CPIAUCSL", "DGS10"}
    assert df.loc["2026-09-02", "DGS10"] == 4.2 and df["CPIAUCSL"].dropna().tolist() == [320.1]


def test_chunks_are_balanced_and_at_most_12():
    ids = [f"S{i}" for i in range(35)]
    chunks = dh._chunks(ids)
    assert [len(c) for c in chunks] == [12, 12, 11] and sum(chunks, []) == ids
    assert [len(c) for c in dh._chunks(ids[:13])] == [7, 6]
    assert dh._chunks([]) == []


def test_fetch_fred_many_sends_one_request_per_12_ids():
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        return Resp(_fred_csv(params["id"].split(",")))

    ids = [f"S{i}" for i in range(30)]
    got, errors = dh.fetch_fred_many(ids, get=get)
    assert sorted(got) == sorted(ids) and errors == []
    assert len(calls) == 3 and all(len(c.split(",")) <= 12 for c in calls)


def test_fetch_fred_many_batch_refused_retries_per_id():
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        if "," in params["id"]:
            return Resp(status=400)          # FRED answered: retry per id, no probe
        return Resp(_fred_csv([params["id"]]))

    got, errors = dh.fetch_fred_many(["A", "B", "C"], get=get)
    assert sorted(got) == ["A", "B", "C"] and errors == [] and calls[0] == "A,B,C"
    assert list(got) == ["A", "B", "C"]      # returned in the order asked


def test_fred_many_store_reuse_and_injected_get_bypass(monkeypatch):
    calls = []

    def fake(url, params=None, **kw):
        calls.append(params["id"])
        return Resp(_fred_csv(params["id"].split(",")))

    monkeypatch.setattr(dh.requests, "get", fake)
    got1, _ = dh.fred_many(["A", "B"])
    got2, _ = dh.fred_many(["B", "C"])          # B from the store, only C requested
    assert calls == ["A,B", "C"] and set(got2) == {"B", "C"}
    dh.fred_many(["A"], get=fake)               # injected get: no store
    assert calls[-1] == "A"
    dh.store_clear()
    dh.fred_many(["A"])
    assert calls[-1] == "A" and len(calls) == 4


def test_yahoo_many_store_and_errors(monkeypatch):
    calls = []
    t0 = int(pd.Timestamp("2026-01-02 15:00", tz="UTC").timestamp())

    def fake(url, params=None, **kw):
        sym = url.rsplit("/", 1)[-1]
        calls.append(sym)
        if sym == "BAD":
            return Resp(status=404)
        return Resp(payload={"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"},
                                                   "timestamp": [t0], "indicators": {"quote": [{"close": [5.0]}]}}]}})

    monkeypatch.setattr(dh.requests, "get", fake)
    got, errors = dh.yahoo_many(["X", "BAD", "X"])
    assert list(got) == ["X"] and errors == ["BAD: HTTPError"] and got["X"].iloc[0] == 5.0
    dh.yahoo_many(["X"])                       # cached
    assert sorted(calls) == ["BAD", "X"]


def test_treasury_years_parse_and_store(monkeypatch):
    calls = []

    def fake(url, params=None, **kw):
        calls.append(url)
        return Resp('Date,"1 Mo","10 Yr"\n11/25/2026,4.27,4.85\n11/24/2026,4.2,\n')

    monkeypatch.setattr(dh.requests, "get", fake)
    got, errors = dh.treasury_years([2026, 2026])
    assert errors == [] and list(got) == [2026] and len(calls) == 1
    df = got[2026]
    assert df.loc["2026-11-25", "10 Yr"] == 4.85 and pd.isna(df.loc["2026-11-24", "10 Yr"])
    dh.treasury_years([2026])
    assert len(calls) == 1


def test_topup_states_background_then_fresh():
    gate = threading.Event()

    def slow():
        gate.wait(5)
        return {"v": 1}

    value, state = dh.topup("t", slow, ttl=60)
    assert value is None and state == "started" and dh.job_running("t")
    assert dh.topup("t", slow, ttl=60) == (None, "running")
    gate.set()
    for _ in range(50):
        if not dh.job_running("t"):
            break
        time.sleep(0.05)
    assert dh.topup("t", slow, ttl=60) == ({"v": 1}, "fresh")


def test_topup_failure_backs_off_and_wait_runs_inline():
    def boom():
        raise RuntimeError("down")

    assert dh.topup("f", boom, wait=True) == (None, "failed")
    assert dh.topup("f", lambda: 1)[1] == "failed"            # within FAIL_RETRY_S: no new thread
    assert "RuntimeError" in dh.job_info("f")["error"]
    assert dh.topup("g", lambda: 2, wait=True) == (2, "fresh")


def test_clear_jobs_drops_a_result_that_lands_after_the_clear():
    gate = threading.Event()
    dh.topup("c", lambda: gate.wait(5) or "old", ttl=60)
    dh.clear_jobs()
    gate.set()
    time.sleep(0.2)
    assert dh.job_info("c") == {}


def test_as_of_text():
    s = pd.Series([1.0, None], index=pd.to_datetime(["2026-11-27", "2026-11-28"]))
    assert dh.as_of_text(s) == "27 Nov 2026"
    assert dh.as_of_text(pd.Series(dtype=float)) is None
