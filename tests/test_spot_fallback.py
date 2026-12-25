"""Deribit unreachable from Streamlit Cloud (5 Dec 2026): free spot candles for the
BTC daily top-up, DVOL from the recorder's snapshots, and the real error text in
alerts. No network: every fetcher takes an injected ``get``."""
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lib import dailyshot, data_hub, deribit, ecoinometrics as eco, regime, snapfallback, spot_fallback  # noqa: E402

DAY = pd.Timestamp("2026-12-04 08:00")
NOW_MS = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp() * 1000)


class Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status

    def json(self):
        return self._p


def _hours(start="2026-12-03 06:00", end="2026-12-05 02:00"):
    return pd.date_range(start, end, freq="h")


def _bitstamp_get(url, params=None, headers=None, timeout=None):
    assert "bitstamp.net/api/v2/ohlc/btcusd" in url, url
    t = _hours()
    rows = [{"timestamp": str(int(x.tz_localize("UTC").timestamp())), "open": str(100 + i),
             "high": str(110 + i), "low": str(90 + i), "close": str(105 + i), "volume": "2"}
            for i, x in enumerate(t)]
    return Resp({"data": {"pair": "BTC/USD", "ohlc": rows}})


@pytest.fixture(autouse=True)
def _fresh():
    spot_fallback.reset_cache()
    deribit.reset_breaker()
    deribit.reset_auth()
    yield
    spot_fallback.reset_cache()
    deribit.reset_breaker()
    deribit.reset_auth()


def test_daily_bars_are_cut_at_0800_utc_like_deribit():
    n = len(_hours())
    h = pd.DataFrame({"timestamp": _hours(), "open": range(n), "high": [x + 5 for x in range(n)],
                      "low": [x - 5 for x in range(n)], "close": [x + 1 for x in range(n)], "volume": 1.0})
    bars = spot_fallback.to_bars(h, "1D")
    assert list(bars["timestamp"]) == [pd.Timestamp("2026-12-02 08:00"), pd.Timestamp("2026-12-03 08:00"),
                                       pd.Timestamp("2026-12-04 08:00")]
    b = bars[bars["timestamp"] == pd.Timestamp("2026-12-04 08:00")].iloc[0]
    first = h[h["timestamp"] == pd.Timestamp("2026-12-04 08:00")].iloc[0]
    assert b["open"] == first["open"] and b["close"] == h["close"].iloc[-1]
    assert b["high"] == h[h["timestamp"] >= pd.Timestamp("2026-12-04 08:00")]["high"].max()
    assert b["volume"] == 19.0           # 08:00 .. 02:00 next day = 19 hourly candles


def test_resolutions_deribit_does_not_offer_return_none_not_made_up_bars():
    h = pd.DataFrame({"timestamp": _hours(), "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1.0})
    for res in ("2", "4", "90", "240", "1440", "x"):
        assert spot_fallback.to_bars(h, res) is None
    assert spot_fallback.ohlc("SOL-PERPETUAL", "1D", NOW_MS - 86_400_000, NOW_MS, get=_bitstamp_get) is None


def test_ohlc_from_bitstamp_has_deribit_columns_and_source_label():
    df = spot_fallback.ohlc("BTC-PERPETUAL", "1D", NOW_MS - 3 * 86_400_000, NOW_MS, get=_bitstamp_get)
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert df["timestamp"].iloc[-1] == DAY and "Bitstamp BTC-USD spot" in df.attrs["source"]
    assert "Deribit unreachable" in df.attrs["source"]
    assert spot_fallback.last_used()["source"] == "Bitstamp"


def test_falls_through_bitstamp_to_coinbase_to_kraken_and_records_errors():
    t = _hours()

    def get(url, params=None, headers=None, timeout=None):
        if "bitstamp" in url:
            return Resp({}, status=429)
        if "coinbase" in url:
            raise TimeoutError("coinbase down")
        rows = [[int(x.tz_localize("UTC").timestamp()), "1", "2", "0.5", "1.5", "1.2", "3", 9] for x in t]
        return Resp({"error": [], "result": {"XXBTZUSD": rows, "last": 1}})

    df = spot_fallback.ohlc("BTC-PERPETUAL", "60", NOW_MS - 6 * 3_600_000, NOW_MS, get=get)
    assert df is not None and "Kraken" in df.attrs["source"]
    errs = " | ".join(spot_fallback.last_used()["errors"])
    assert "Bitstamp: RuntimeError: HTTP 429" in errs and "Coinbase: TimeoutError" in errs


def test_all_sources_down_returns_none():
    def dead(*a, **k):
        raise ConnectionError("no route")
    assert spot_fallback.ohlc("ETH-PERPETUAL", "1D", NOW_MS - 86_400_000, NOW_MS, get=dead) is None
    assert len(spot_fallback.last_used()["errors"]) == 3


def test_stale_source_is_not_presented_as_current(monkeypatch):
    # The "is this current?" check only runs when the requested end is near
    # wall-clock now. NOW_MS is 5 Dec 02:40 UTC, so without freezing time the
    # assertion disappears once that date is more than 3 hours in the past.
    monkeypatch.setattr(spot_fallback.time, "time", lambda: NOW_MS / 1000.0)

    def old(url, params=None, headers=None, timeout=None):
        rows = [{"timestamp": str(int(x.tz_localize("UTC").timestamp())), "open": "1", "high": "2", "low": "1",
                 "close": "1", "volume": "1"} for x in pd.date_range("2026-12-03 00:00", "2026-12-03 20:00", freq="h")]
        return Resp({"data": {"ohlc": rows}})
    h, name, errors = spot_fallback.fetch_hourly("BTC", NOW_MS - 3 * 86_400_000, NOW_MS, get=old,
                                                 sources=("bitstamp",))
    assert any("stale" in e for e in errors)


def test_window_over_120_days_is_not_attempted():
    """Intraday windows over 120 days are now fetched in <=120-day chunks (17 Dec
    2026, RV-IV basis asks for 125 hourly days); only windows over
    MAX_DAYS_INTRADAY_CHUNKED, and daily windows over MAX_DAYS_DAILY, are refused."""
    called = []
    out = spot_fallback.ohlc("BTC-PERPETUAL", "60",
                             NOW_MS - (spot_fallback.MAX_DAYS_INTRADAY_CHUNKED + 1) * 86_400_000, NOW_MS,
                             get=lambda *a, **k: called.append(1))
    assert out is None and not called
    out = spot_fallback.ohlc("BTC-PERPETUAL", "1D", NOW_MS - 401 * 86_400_000, NOW_MS,
                             get=lambda *a, **k: called.append(1))
    assert out is None and not called


def test_daily_window_for_rv_plot_is_allowed():
    """RV plot asks for 140 daily bars; that used to exceed the 120-day cap,
    so the tile stayed blank whenever Deribit refused us."""
    assert spot_fallback.MAX_DAYS_DAILY >= 140


# ---------------------------------------------------------------- deribit hook
def test_fallback_is_opt_in(monkeypatch):
    monkeypatch.setattr(deribit, "_request", lambda *a, **k: None)
    monkeypatch.setattr(spot_fallback, "ohlc", lambda *a, **k: pd.DataFrame({"timestamp": [DAY], "close": [1.0]}))
    assert deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1D", 0, NOW_MS) is None
    assert deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1D", 0, NOW_MS, fallback=True) is not None


def test_real_deribit_candles_are_never_replaced(monkeypatch):
    res = {"ticks": [1796371200000], "open": [1.0], "high": [2.0], "low": [0.5], "close": [1.5], "volume": [3.0]}
    monkeypatch.setattr(deribit, "_request", lambda *a, **k: res)
    monkeypatch.setattr(spot_fallback, "ohlc", lambda *a, **k: pytest.fail("fallback used although Deribit answered"))
    df = deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1D", 0, NOW_MS, fallback=True)
    assert df["close"].iloc[0] == 1.5 and not df.attrs.get("source")


def test_fallback_never_raises_into_a_page(monkeypatch):
    monkeypatch.setattr(deribit, "_request", lambda *a, **k: None)

    def boom(*a, **k):
        raise ValueError("bad")
    monkeypatch.setattr(spot_fallback, "ohlc", boom)
    assert deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1D", 0, NOW_MS, fallback=True) is None


def test_diagnostics_names_auth_and_last_call_without_secrets(monkeypatch):
    monkeypatch.setenv("DERIBIT_CLIENT_ID", "id-SECRET-1")
    monkeypatch.setenv("DERIBIT_CLIENT_SECRET", "sec-SECRET-2")
    deribit.reset_auth()
    deribit._auth_last = "HTTP 403 · Cloudflare bot check"
    deribit._set_status(False, "HTTP 403 · Cloudflare access denied")
    text = deribit.diagnostics()
    assert "API key set but no token" in text and "Cloudflare bot check" in text
    assert "Cloudflare access denied" in text and "SECRET" not in text
    monkeypatch.delenv("DERIBIT_CLIENT_ID")
    monkeypatch.delenv("DERIBIT_CLIENT_SECRET")
    deribit.reset_auth()
    assert "no API key set" in deribit.diagnostics()
    deribit._set_status(True, "test reset")


def test_dvol_error_carries_the_real_reason(monkeypatch):
    deribit.reset_auth()
    deribit._set_status(False, "HTTP 403 · Cloudflare bot check")
    monkeypatch.setattr(deribit, "_request", lambda *a, **k: None)
    with pytest.raises(RuntimeError) as ex:
        deribit.get_dvol_page("BTC", "1D", 0, NOW_MS)
    assert "HTTP 403 · Cloudflare bot check" in str(ex.value) and "no API key set" in str(ex.value)
    deribit._set_status(True, "test reset")


# ---------------------------------------------------------------- DVOL snapshots
def _market(days=3, last="2026-12-05 02:30"):
    ts = pd.date_range(end=pd.Timestamp(last, tz="UTC"), periods=days * 96, freq="15min")
    return pd.DataFrame({"timestamp": ts, "BTC_dvol": [50.0 + i * 0.01 for i in range(len(ts))],
                         "ETH_dvol": [60.0] * len(ts)})


def test_snapshot_dvol_daily_is_last_row_per_utc_day_and_includes_today():
    m = _market()
    s = snapfallback.dvol_daily("BTC", now=datetime(2026, 12, 5, 2, 40, tzinfo=timezone.utc), df=m)
    assert list(s.index)[-1] == pd.Timestamp("2026-12-05") and s.name == "BTC"
    day4 = m[(m["timestamp"] >= "2026-12-04") & (m["timestamp"] < "2026-12-05")]
    assert s.loc[pd.Timestamp("2026-12-04")] == day4["BTC_dvol"].iloc[-1]
    assert s.loc[pd.Timestamp("2026-12-05")] == m["BTC_dvol"].iloc[-1]


def test_snapshot_dvol_refuses_an_old_recorder():
    with pytest.raises(RuntimeError, match="from 05 Dec 02:30 UTC"):
        snapfallback.dvol_daily("BTC", now=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc), df=_market())


def test_data_hub_dvol_daily_falls_back_to_snapshots(monkeypatch):
    def refused(*a, **k):
        raise RuntimeError("Deribit DVOL BTC 1D: HTTP 403 (API key set but no token)")
    monkeypatch.setattr(deribit, "dvol_history", refused)
    want = pd.Series([70.0], index=pd.DatetimeIndex([pd.Timestamp("2026-12-05")], name="date"), name="BTC")
    monkeypatch.setattr(snapfallback, "dvol_daily", lambda cur, **k: want)
    assert data_hub.dvol_daily("BTC").iloc[-1] == 70.0


def test_snapshot_days_the_committed_csv_already_has_are_not_repeated(monkeypatch, tmp_path):
    (tmp_path / "vl_dvol.csv").write_text("date,DVOL_BTC,DVOL_BTC_UTC,DVOL_ETH,DVOL_ETH_UTC\n"
                                          "2026-12-03,76.0,74.1,74.5,73.2\n2026-12-04,87.8,132.1,84.2,127.4\n")
    monkeypatch.setattr(data_hub, "DATA_DIR", tmp_path)

    def refused(*a, **k):
        raise RuntimeError("Deribit DVOL BTC 1D: HTTP 403")
    monkeypatch.setattr(deribit, "dvol_history", refused)
    snap = pd.Series([74.4, 137.0, 102.4], name="BTC", index=pd.DatetimeIndex(
        ["2026-12-03", "2026-12-04", "2026-12-05"], name="date"))
    monkeypatch.setattr(snapfallback, "dvol_daily", lambda cur, **k: snap)
    got = data_hub.dvol_daily("BTC")
    assert list(got.index) == [pd.Timestamp("2026-12-05")] and got.iloc[0] == 102.4


def test_data_hub_dvol_daily_error_names_both_failures(monkeypatch):
    def refused(*a, **k):
        raise RuntimeError("Deribit DVOL BTC 1D: HTTP 403 (API key set but no token)")

    def no_snap(*a, **k):
        raise RuntimeError("no recorded BTC DVOL snapshots")
    monkeypatch.setattr(deribit, "dvol_history", refused)
    monkeypatch.setattr(snapfallback, "dvol_daily", no_snap)
    with pytest.raises(RuntimeError) as ex:
        data_hub.dvol_daily("BTC")
    assert "HTTP 403" in str(ex.value) and "no recorded BTC DVOL snapshots" in str(ex.value)


def test_alert_text_has_the_real_error_not_a_bare_class_name(monkeypatch):
    def refused(coin, days=800):
        raise RuntimeError(f"Deribit DVOL {coin} 1D: HTTP 403 · Cloudflare bot check (no API key set)")
    monkeypatch.setattr(data_hub, "dvol_daily", refused)
    ds = dailyshot.load_dvol()
    assert ds.errors and all("HTTP 403 · Cloudflare bot check" in e for e in ds.errors)
    assert ds.errors[0].startswith("Deribit BTC: RuntimeError (")
    assert ds.df.index.max() >= pd.Timestamp("2026-11-28")        # committed CSV still fills in


# ---------------------------------------------------------------- BTC daily top-up
def test_btc_daily_topup_labels_spot_fallback_and_reaches_today(tmp_path):
    csv = tmp_path / "deribit_btc_daily.csv"
    csv.write_text("timestamp,close\n2026-12-01 08:00:00,60137.5\n2026-12-02 08:00:00,56072.5\n"
                   "2026-12-03 08:00:00,50483.5\n")

    def get_ohlc(instrument, res, start_ms, end_ms):
        return spot_fallback.ohlc(instrument, res, start_ms, end_ms, get=_bitstamp_get)

    r = eco.fetch_deribit_btc_daily_topup(get_ohlc, now=datetime(2026, 12, 5, 2, 40, tzinfo=timezone.utc),
                                          data_dir=tmp_path)
    assert r.ok and r.source == "live"
    assert pd.to_datetime(r.df["timestamp"]).max() == DAY
    assert "Bitstamp BTC-USD spot" in r.origin and "Bitstamp" in r.message
    old = r.df[pd.to_datetime(r.df["timestamp"]) == pd.Timestamp("2026-12-01 08:00")]
    assert old["close"].iloc[0] == 60137.5                  # committed history kept as is
    d3 = r.df[pd.to_datetime(r.df["timestamp"]) == pd.Timestamp("2026-12-03 08:00")]
    assert d3["close"].iloc[0] == 50483.5                   # Deribit close not replaced by a spot one
    assert len(r.df) == 4


def test_btc_daily_topup_from_deribit_keeps_the_deribit_label(tmp_path):
    (tmp_path / "deribit_btc_daily.csv").write_text("timestamp,close\n2026-12-03 08:00:00,50483.5\n")

    def get_ohlc(instrument, res, start_ms, end_ms):
        return pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-04 08:00")], "close": [43755.5]})

    r = eco.fetch_deribit_btc_daily_topup(get_ohlc, now=datetime(2026, 12, 5, 2, 40, tzinfo=timezone.utc),
                                          data_dir=tmp_path)
    assert r.origin.startswith("Deribit") and r.message.startswith("Deribit")


def test_regime_top_up_names_the_spot_source(tmp_path):
    csv = tmp_path / "regime_btc_ohlcv.csv"
    csv.write_text("timestamp,open,high,low,close,volume\n2026-12-01 08:00:00,1,2,0.5,1.5,3\n"
                   "2026-12-02 08:00:00,1,2,0.5,1.6,3\n")

    def get_ohlc(instrument, res, start_ms, end_ms):
        return spot_fallback.ohlc(instrument, res, start_ms, end_ms, get=_bitstamp_get)

    df, source = regime.load_perp_ohlcv("BTC", 30, get_ohlc=get_ohlc, data_dir=tmp_path,
                                        now=pd.Timestamp("2026-12-05 02:40", tz="UTC"))
    assert "Bitstamp BTC-USD spot" in source and df.index.max() == pd.Timestamp("2026-12-03 08:00")


# ---------------------------------------------------------------- sub-hour bars (Time Based RV)
def _minute_get(calls=None):
    """Fake Bitstamp like the real one: the NEWEST ``limit`` candles at or before ``end``."""
    def get(url, params=None, headers=None, timeout=None):
        assert "bitstamp.net" in url, url
        if calls is not None:
            calls.append(dict(params))
        step, start, end, limit = params["step"], params["start"], params["end"], params["limit"]
        last = end - end % step
        first = max(start + (-start) % step, last - (limit - 1) * step)
        rows = [{"timestamp": str(t), "open": str(t % 1000), "high": str(t % 1000 + 2),
                 "low": str(t % 1000 - 2), "close": str(t % 1000 + 1), "volume": "1"}
                for t in range(first, last + 1, step)]
        return Resp({"data": {"ohlc": rows}})
    return get


@pytest.mark.parametrize("res,base", [("1", 60), ("3", 60), ("5", 300), ("10", 300), ("15", 900), ("30", 1800)])
def test_sub_hour_resolutions_use_the_largest_native_candle_that_divides_them(res, base):
    assert spot_fallback.base_for("bitstamp", spot_fallback.res_seconds(res)) == base


def test_coinbase_has_no_30_minute_candle_so_it_uses_15():
    assert spot_fallback.base_for("coinbase", 1800) == 900 and spot_fallback.base_for("coinbase", 60) == 60


@pytest.mark.parametrize("res", ["1", "3", "5", "10", "15", "30"])
def test_sub_hour_bars_are_epoch_aligned_and_count_correctly(res):
    start = int(pd.Timestamp("2026-12-05 00:00", tz="UTC").timestamp() * 1000)
    end = start + 6 * 3_600_000
    df = spot_fallback.ohlc("BTC-PERPETUAL", res, start, end, get=_minute_get())
    step = int(res) * 60
    ts = (df["timestamp"].astype("int64") // 10**9).tolist() if str(df["timestamp"].dtype).endswith("[ns]") else \
        [int(t.timestamp()) for t in df["timestamp"]]
    assert all(t % step == 0 for t in ts)
    assert len(df) == 6 * 3600 // step + 1 and df["timestamp"].is_monotonic_increasing
    assert df["timestamp"].is_unique
    assert (df["high"] >= df["low"]).all() and df.attrs.get("source") is not None


def test_ten_minute_bar_is_two_five_minute_candles():
    start = int(pd.Timestamp("2026-12-05 00:00", tz="UTC").timestamp() * 1000)
    h = pd.DataFrame({"timestamp": pd.date_range("2026-12-05 00:00", periods=4, freq="5min"),
                      "open": [1.0, 2, 3, 4], "high": [5.0, 9, 6, 7], "low": [0.5, 1, 2, 3],
                      "close": [1.5, 2.5, 3.5, 4.5], "volume": [1.0, 1, 1, 1]})
    b = spot_fallback.to_bars(h, "10")
    assert len(b) == 2
    assert (b.iloc[0][["open", "high", "low", "close", "volume"]].tolist() == [1.0, 9.0, 0.5, 2.5, 2.0])


def test_one_minute_thirty_day_window_pages_through_bitstamp_1000_at_a_time():
    calls = []
    end = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp() * 1000)
    df = spot_fallback.ohlc("BTC-PERPETUAL", "1", end - 4_500 * 60_000, end, get=_minute_get(calls))
    assert len(calls) == 5 and all(c["step"] == 60 and c["limit"] == 1000 for c in calls)
    assert [c["end"] for c in calls] == sorted((c["end"] for c in calls), reverse=True)   # paged backwards
    assert len(df) == 4501 and df["timestamp"].is_unique and df["timestamp"].is_monotonic_increasing


def test_windows_needing_too_many_native_candles_are_refused():
    called = []
    end = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp() * 1000)
    assert spot_fallback.ohlc("BTC-PERPETUAL", "1", end - 40 * 86_400_000, end,
                              get=lambda *a, **k: called.append(1)) is None and not called


def test_kraken_pages_with_last_when_a_window_is_longer_than_one_call():
    calls = []

    def get(url, params=None, headers=None, timeout=None):
        if "bitstamp" in url or "coinbase" in url:
            return Resp({}, status=500)
        calls.append(params["since"])
        since = params["since"]
        rows = [[since + i * 60, "1", "2", "0.5", "1.5", "1.2", "3", 9] for i in range(700)]
        return Resp({"error": [], "result": {"XXBTZUSD": rows, "last": since + 700 * 60}})

    end = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp())
    start = end - 1400 * 60
    h, name, errs = spot_fallback.fetch_candles("BTC", start * 1000, end * 1000, 60, get=get)
    assert name == "Kraken" and len(calls) >= 2 and len(h) >= 1400


def test_tbrv_chunks_stay_under_deribits_5000_candle_cap_and_far_fewer_than_before():
    import re
    src = open(os.path.join(ROOT, "pages", "06_Time_Based_Realized_Vol.py"), encoding="utf-8").read()
    n = int(re.search(r"^\s*_MAX_BARS_PER_CALL = (\d+)", src, re.M).group(1))
    assert 1000 < n < 5000
    # all nine frequencies over 30 days: bars per interval / chunk size
    bars = {m: 30 * 86400 // s for m, s in (("1m", 60), ("5m", 300), ("10m", 600), ("15m", 900), ("30m", 1800),
                                            ("1h", 3600), ("2h", 7200), ("12h", 43200), ("1d", 86400))}
    chunks = sum(-(-b // n) for b in bars.values())
    assert chunks <= 20            # was 67 at 1,000 bars per call


def test_tbrv_error_and_blast_note_name_the_real_reason_and_spot_source():
    import re
    src = open(os.path.join(ROOT, "pages", "06_Time_Based_Realized_Vol.py"), encoding="utf-8").read()
    assert "deribit.diagnostics()" in src and "Data note: Deribit did not answer" in src
    assert "fallback=True" in src

# ---------------------------------------------------------------- Cloud 403 / fallback v2
def test_ts_seconds_is_correct_for_ns_and_s_resolutions():
    ts = pd.Timestamp("2026-12-05 02:40:00")
    want = int(ts.tz_localize("UTC").timestamp())
    for series in (pd.to_datetime([ts]), pd.to_datetime([ts]).astype("datetime64[s]")):
        got = int(spot_fallback._ts_seconds(pd.Series(series)).iloc[0])
        assert got == want, (got, want, series.dtype)


def test_hub_spec_requires_subhour_names_so_stale_hourly_module_is_reloaded():
    from lib import module_guard
    names = [attrs for mod, attrs in module_guard.hub_spec() if mod.__name__.endswith("spot_fallback")][0]
    for a in ("fetch_candles", "res_seconds", "warmup", "FALLBACK_VERSION"):
        assert a in names and hasattr(spot_fallback, a)


def test_tbrv_page_reloads_stale_spot_fallback_and_shows_fallback_errors():
    src = open(os.path.join(ROOT, "pages", "06_Time_Based_Realized_Vol.py"), encoding="utf-8").read()
    assert "module_guard.ensure(module_guard.hub_spec())" in src
    assert "_spot_error_suffix" in src and "spot fallback:" in src
    assert "fallback v" in src and "cloudflare_blocked()" in src
    assert "spot_fallback.warmup(" in src


def test_cloudflare_blocked_skips_deribit_entirely(monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(a)
        raise AssertionError("Deribit should be skipped")

    monkeypatch.setattr(deribit, "_tradingview_ohlc", boom)
    deribit._set_status(False, "HTTP 403 · Cloudflare bot check · alt headers: HTTP 403 · Cloudflare bot check")
    deribit._breaker_until = __import__("time").time() + 30
    deribit._auth_last = "HTTP 403 · Cloudflare bot check"
    assert deribit.cloudflare_blocked()
    monkeypatch.setattr(spot_fallback, "ohlc",
                        lambda *a, **k: pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-05 04:00")],
                                                      "close": [1.5]}))
    df = deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1", 0, NOW_MS, fallback=True)
    assert calls == [] and df is not None and float(df["close"].iloc[0]) == 1.5
    # without fallback, still skip? no: fallback=False should still try Deribit
    try:
        deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1", 0, NOW_MS, fallback=False)
    except AssertionError:
        pass
    else:
        # boom raises only if called; fallback=False must call it
        assert calls
    deribit._set_status(True, "test reset")
    deribit.reset_breaker()


def test_failed_spot_lookup_is_not_stuck_in_the_cache():
    start = int(pd.Timestamp("2026-12-05 00:00", tz="UTC").timestamp() * 1000)
    end = start + 3_600_000
    assert spot_fallback.ohlc("BTC-PERPETUAL", "1", start, end,
                              get=lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down"))) is None
    assert any("ConnectionError" in e for e in spot_fallback.last_used()["errors"])
    # Immediate retry used to return the cached None for 120s; miss TTL is 5s,
    # but a different cache key isn't needed: we advance the miss timestamp.
    spot_fallback._cache[("BTC", "1", start // 600_000, end // 600_000)] = (
        __import__("time").time() - spot_fallback.MISS_TTL - 1, None)
    df = spot_fallback.ohlc("BTC-PERPETUAL", "1", start, end, get=_minute_get())
    assert df is not None and len(df) > 0


def test_parallel_one_minute_chunks_share_one_bitstamp_pull():
    import concurrent.futures as cf
    calls = []
    get = _minute_get(calls)
    end = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp() * 1000)
    # Three adjacent 1,000-minute windows (the TBRV stampede, shrunk).
    windows = [(end - 3000 * 60_000, end - 2000 * 60_000),
               (end - 2000 * 60_000, end - 1000 * 60_000),
               (end - 1000 * 60_000, end)]
    with cf.ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(spot_fallback.ohlc, "BTC-PERPETUAL", "1", a, b, get) for a, b in windows]
        frames = [f.result() for f in futs]
    assert all(f is not None and not f.empty for f in frames)
    # One union pull is about 3-4 pages of 1,000; a missed race may add a
    # second leader (another ~3 pages). A full overlapping stampede is ~9-12+.
    assert 1 <= len(calls) <= 12, len(calls)


def test_warmup_fills_one_minute_and_hourly():
    end = int(pd.Timestamp("2026-12-05 02:40", tz="UTC").timestamp() * 1000)
    start = end - 6 * 3_600_000
    spot_fallback.warmup("BTC-PERPETUAL", start, end, get=_minute_get())
    assert spot_fallback.last_used()["source"] == "Bitstamp"
    one = spot_fallback.ohlc("BTC-PERPETUAL", "1", start, end, get=lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    assert one is not None and len(one) > 0


def test_get_tradingview_records_a_raised_fallback_error(monkeypatch):
    monkeypatch.setattr(deribit, "_tradingview_ohlc", lambda *a, **k: None)
    deribit.reset_breaker()
    deribit._set_status(False, "HTTP 403 · Cloudflare bot check")
    deribit._breaker_until = 0.0  # expired, but reason is still 403 so still skipped... 
    # cloudflare_blocked is True from the 403 reason; skip Deribit, call ohlc, which raises
    def boom(*a, **k):
        raise ValueError("bitstamp exploded")
    monkeypatch.setattr(spot_fallback, "ohlc", boom)
    assert deribit.get_tradingview_ohlc("BTC-PERPETUAL", "1", 0, NOW_MS, fallback=True) is None
    assert any("bitstamp exploded" in e for e in spot_fallback.last_used()["errors"])
    deribit._set_status(True, "test reset")
