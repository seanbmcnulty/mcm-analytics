"""7 Dec 2026 health-check fixes: OKX panel Deribit side from the relay, Fear &
Greed perp closes fallback, Ecoinometrics refresh staging its own outputs."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lib import cmd_relay, deribit, venue_vol  # noqa: E402

NOW = datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc)


def _dm():
    exp = [pd.Timestamp("2026-12-11 08:00", tz="UTC"), pd.Timestamp("2026-12-25 08:00", tz="UTC"),
           pd.Timestamp("2027-01-29 08:00", tz="UTC"), pd.Timestamp("2027-03-26 08:00", tz="UTC")]
    return pd.DataFrame({"expiry": exp, "dte": [4.3, 18.3, 53.3, 109.3],
                         "atm": [1.10, 1.02, 0.92, 0.85], "rr25": [-0.15, -0.12, -0.08, -0.06],
                         "fly10": [0.14, 0.11, 0.08, 0.07]})


def _relay_rec(at):
    dm = _dm()
    return {"version": cmd_relay.FORMAT_VERSION, "asset": "BTC", "timestamp": at.isoformat(),
            "commands": {}, "errors": {},
            "extras": {"venue_metrics": {"at": at.isoformat(), "value": {
                "dm": json.loads(dm.to_json(orient="split", date_format="iso")),
                "meta": {"spot": 46248.16, "n_contracts": 1202.0, "n_expiries": 12.0}}}}}


@pytest.fixture(autouse=True)
def _reset():
    cmd_relay.reset_cache()
    yield
    cmd_relay.reset_cache()


def test_venue_metrics_round_trip_recomputes_dte(monkeypatch):
    monkeypatch.setattr(cmd_relay, "_fetch", lambda asset, get=None: _relay_rec(NOW - timedelta(minutes=10)))
    dm, meta, at = cmd_relay.venue_metrics("BTC", now=NOW)
    assert meta["n_contracts"] == 1202 and meta["spot"] == pytest.approx(46248.16)
    assert dm["dte"].iloc[0] == pytest.approx((pd.Timestamp("2026-12-11 08:00", tz="UTC") - pd.Timestamp(NOW)).total_seconds() / 86400)
    assert list(dm["atm"]) == [1.10, 1.02, 0.92, 0.85]


def test_venue_metrics_older_than_6h_is_refused(monkeypatch):
    monkeypatch.setattr(cmd_relay, "_fetch", lambda asset, get=None: _relay_rec(NOW - timedelta(hours=7)))
    assert cmd_relay.venue_metrics("BTC", now=NOW) is None
    assert "newest relay venue_metrics" in cmd_relay.last_error("BTC")


def test_deribit_side_uses_relay_when_live_chain_fails(monkeypatch):
    monkeypatch.setattr(venue_vol, "deribit_chain", lambda a, now=None: (_ for _ in ()).throw(
        RuntimeError("Deribit option chain unavailable")))
    monkeypatch.setattr(deribit, "diagnostics", lambda: "last call: HTTP 403 · Cloudflare challenge")
    monkeypatch.setattr(cmd_relay, "_fetch", lambda asset, get=None: _relay_rec(NOW - timedelta(minutes=10)))
    dm, meta = venue_vol.deribit_side("BTC", now=NOW)
    assert meta["relay_at"] == pd.Timestamp(NOW - timedelta(minutes=10))
    assert "HTTP 403" in meta["live_error"]
    om = _dm().assign(atm=lambda d: d["atm"] + 0.01)
    res = venue_vol.compare_metrics(dm, om)
    row = res["grid"][res["grid"]["tenor"] == 30].iloc[0]
    assert np.isfinite(row["atm_d"]) and row["atm_diff"] == pytest.approx(0.01, abs=2e-3)


def test_deribit_side_error_names_both_failures(monkeypatch):
    monkeypatch.setattr(venue_vol, "deribit_chain", lambda a, now=None: (_ for _ in ()).throw(
        RuntimeError("Deribit option chain unavailable")))
    monkeypatch.setattr(deribit, "diagnostics", lambda: "last call: HTTP 403 · Cloudflare challenge")
    monkeypatch.setattr(cmd_relay, "_fetch", lambda asset, get=None: None)
    with pytest.raises(RuntimeError) as e:
        venue_vol.deribit_side("BTC", now=NOW)
    assert "HTTP 403" in str(e.value) and "snapshot relay" in str(e.value)


def test_relay_build_includes_venue_metrics_extra(monkeypatch):
    monkeypatch.setattr(cmd_relay, "EXTRAS", {"venue_metrics": lambda a, now: {"dm": {"columns": [], "data": []},
                                                                              "meta": {}}})
    rec = cmd_relay.build("BTC", handlers={cn: (lambda a, **k: (None, None, "x"))
                                           for cn in cmd_relay.RELAY_COMMANDS}, now=NOW)
    assert "venue_metrics" in rec["extras"]
    merged = cmd_relay.merge(_relay_rec(NOW - timedelta(minutes=15)), dict(rec, extras={}), now=NOW)
    assert "venue_metrics" in merged["extras"]          # kept from the previous run


def test_fear_greed_page_falls_back_to_committed_perp_history(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from lib import fng
    monkeypatch.setattr(deribit, "get_tradingview_ohlc", lambda *a, **k: None)
    monkeypatch.setattr(deribit, "diagnostics", lambda: "last call: HTTP 403 · Cloudflare challenge")
    days = pd.date_range("2018-08-14", "2026-12-03", freq="D")
    rng = np.random.default_rng(0)
    vals = rng.integers(5, 95, len(days))
    monkeypatch.setattr(fng, "get_fng_history", lambda limit=0: pd.DataFrame(
        {"timestamp": days, "value": vals, "classification": ["Neutral"] * len(days)}))
    at = AppTest.from_file(str(ROOT / "pages" / "11_Fear_Greed_Signal.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    errs = [e.value for e in at.error]
    assert not any("Could not fetch Deribit perpetual OHLC" in e for e in errs), errs
    assert any("committed OHLCV only" in c.value for c in at.caption), [c.value for c in at.caption]


def test_ecoinometrics_refresh_stages_tracked_data_it_rewrote(tmp_path):
    sys.path.insert(0, str(ROOT / "tools"))
    import refresh_ecoinometrics_data as r
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    run = lambda *a: subprocess.run(*a, cwd=repo, check=True, capture_output=True)  # noqa: E731
    run(["git", "init", "-q"])
    run(["git", "config", "user.email", "t@t"])
    run(["git", "config", "user.name", "t"])
    for n in ("fred_DFEDTARU.csv", "fred_DFF.csv"):
        (repo / "data" / n).write_text("date,value\n2026-12-01,4.0\n")
    (repo / "notes.txt").write_text("x\n")
    run(["git", "add", "data", "notes.txt"])
    run(["git", "commit", "-qm", "init"])
    (repo / "data" / "fred_DFEDTARU.csv").write_text("date,value\n2026-12-01,4.0\n2026-12-02,4.0\n")
    (repo / "data" / "new_untracked.csv").write_text("a\n")
    (repo / "notes.txt").write_text("changed\n")
    staged = r.stage_refreshed_data(repo=repo)
    assert staged == ["data/fred_DFEDTARU.csv"]
    cached = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=repo, capture_output=True,
                            text=True).stdout.split()
    assert cached == ["data/fred_DFEDTARU.csv"]       # untracked + non-data files left alone
