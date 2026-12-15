"""Recorded Deribit option-trade tapes for Block Trades - Deribit (lib/block_tape.py). All HTTP is stubbed."""
import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from lib import block_tape as bt

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 15, 6, 30, tzinfo=timezone.utc)


def trade(i, ts, name="BTC-25DEC26-90000-C", amount=20.0):
    return {"trade_id": str(i), "timestamp": ts, "instrument_name": name, "direction": "buy" if i % 2 else "sell",
            "amount": amount, "price": 0.01, "mark_price": 0.011, "iv": 55.0, "index_price": 90000.0,
            "trade_seq": i, "tick_direction": 1}


class Resp:
    def __init__(self, payload=None, status=200, content=b""):
        self._p, self.status_code, self.content = payload, status, content

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def paged_get(pages):
    calls = []

    def get(url, params=None, timeout=None, headers=None):
        calls.append(dict(params))
        return Resp({"result": pages[len(calls) - 1]})
    get.calls = calls
    return get


def test_fetch_trades_walks_pages_and_dedupes():
    base = int(NOW.timestamp() * 1000)
    p1 = {"trades": [trade(1, base), trade(2, base + 10)], "has_more": True}
    p2 = {"trades": [trade(2, base + 10), trade(3, base + 20)], "has_more": False}
    get = paged_get([p1, p2])
    out = bt.fetch_trades("BTC", base - 1000, base + 1000, get=get)
    assert [t["trade_id"] for t in out] == ["1", "2", "3"]
    assert get.calls[1]["start_timestamp"] == base + 11 and get.calls[0]["sorting"] == "asc"


def test_encode_decode_roundtrip_keeps_only_needed_fields():
    blob = bt.encode("BTC", [trade(1, 1000)], NOW)
    rec = bt.decode(blob)
    assert rec["currency"] == "BTC" and rec["fields"] == list(bt.FIELDS)
    assert "trade_seq" not in rec["fields"] and rec["rows"][0][0] == "1"
    with pytest.raises(Exception):
        bt.decode(gzip.compress(json.dumps({"version": 99}).encode()))


def test_record_writes_files_named_for_the_workflow_copy_and_survives_errors(tmp_path):
    base = int(NOW.timestamp() * 1000)

    def get(url, params=None, timeout=None, headers=None):
        if params["currency"] == "ETH":
            raise ConnectionError("down")
        return Resp({"result": {"trades": [trade(1, base)], "has_more": False}})
    st = bt.record([tmp_path], get=get, now_ms=base + 5)
    assert "error" in st["ETH"] and "1 trades" in st["BTC"]
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["relay_trades_BTC.json", "relay_trades_USDC.json"]
    # the publish step copies relay_*.json
    import fnmatch
    assert all(fnmatch.fnmatch(n, "relay_*.json") for n in names)
    wf = (ROOT / ".github" / "workflows" / "record_snapshots.yml").read_text()
    assert "relay_*.json" in wf


def test_record_keeps_previous_tape_when_deribit_returns_nothing(tmp_path):
    (tmp_path / bt.filename("BTC")).write_bytes(b"old")
    st = bt.record([tmp_path], get=lambda *a, **k: Resp({"result": {"trades": [], "has_more": False}}))
    assert "previous tape kept" in st["BTC"] and (tmp_path / bt.filename("BTC")).read_bytes() == b"old"


@pytest.fixture
def tape(monkeypatch):
    bt.reset_cache()
    base = int(NOW.timestamp() * 1000)
    blob = bt.encode("BTC", [trade(1, base - 5 * 3600_000), trade(2, base - 3600_000)], NOW - timedelta(minutes=10))
    monkeypatch.setattr(bt, "_download", lambda currency, get=None: bt.decode(blob) if currency == "BTC" else None)
    yield base
    bt.reset_cache()


def test_tape_trades_filters_by_start_and_reports_recorded_time(tape):
    trades, recorded = bt.tape_trades("BTC", NOW - timedelta(hours=2), now=NOW)
    assert [t["trade_id"] for t in trades] == ["2"] and recorded == pd.Timestamp(NOW - timedelta(minutes=10))
    trades, _ = bt.tape_trades("BTC", NOW - timedelta(hours=12), now=NOW)
    assert len(trades) == 2


def test_tape_missing_or_stale_is_not_served(tape):
    assert bt.tape_trades("ETH", NOW - timedelta(hours=2), now=NOW) == (None, None)
    assert bt.tape_trades("BTC", NOW - timedelta(hours=2), now=NOW + timedelta(hours=7)) == (None, None)


def test_page_and_recorder_are_wired():
    page = (ROOT / "pages" / "02_Block_Trades_-_Deribit.py").read_text(encoding="utf-8")
    assert "block_tape.tape_trades" in page and "fallback=True" in page and "_recorded_dvol" in page
    assert "recorded {_rec_at:%d %b %H:%M} SGT" in page
    rec = (ROOT / "scripts" / "record_snapshot.py").read_text(encoding="utf-8")
    assert "block_tape.record(relay_dirs())" in rec
