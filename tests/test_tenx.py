"""Offline tests for lib/tenx.py (no network)."""
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from lib import tenx


def _series(vals, start="2025-01-01", freq="D"):
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq=freq), dtype=float)


def test_registry_shape():
    keys = tenx.registry_keys()
    assert len(keys) == len(set(keys)) and keys
    from lib import tenx_charts
    for c in tenx.REGISTRY:
        assert c.key in tenx_charts.BUILDERS
        assert c.post_url.startswith("https://update.10xresearch.com/p/")
        pd.Timestamp(c.post_date)
        assert set(c.series) <= set(tenx.YAHOO_SYMBOLS) | set(tenx.EXTRA_SERIES)
    dates = [pd.Timestamp(c.post_date) for c in tenx.REGISTRY]
    assert dates == sorted(dates, reverse=True), "registry must be newest first"


def test_rsi_bounds_and_extremes():
    up = tenx.rsi(_series(np.arange(1, 60)))
    assert up.iloc[:14].isna().all()
    assert np.isclose(up.dropna(), 100).all()
    down = tenx.rsi(_series(np.arange(60, 1, -1)))
    assert np.isclose(down.dropna(), 0).all()
    rng = np.random.default_rng(1)
    r = tenx.rsi(_series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))))).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_rsi_matches_wilder_reference():
    # Classic Wilder / StockCharts example: the first 14-day RSI is 70.53, then 66.32.
    closes = [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03,
              45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64]
    r = tenx.rsi(_series(closes))
    assert abs(r.iloc[14] - 70.53) < 0.15  # textbook closes are rounded to 2 dp
    assert abs(r.iloc[15] - 66.32) < 0.15


def test_rsi_frame_signal_and_view():
    # Steady fall into oversold, then a bounce: one buy reversal on the turn.
    vals = list(np.linspace(100, 60, 40)) + list(np.linspace(60.5, 66, 8))
    s = _series(vals)
    df, st = tenx.rsi_frame(s, n=14, ma=5)
    sig = df.index[df["signal"]]
    assert len(sig) == 1
    assert sig[0] >= s.index[40]
    assert df.loc[sig[0], "rsi"] <= 30 and df.loc[sig[0], "rsi"] > df.loc[sig[0], "ma"]
    assert st["view"] in {"bullish", "oversold", "neutral", "overbought", "bearish"}
    assert tenx.rsi_view(26.4, 0.8) == "bullish"
    assert tenx.rsi_view(26.4, -0.8) == "oversold"
    assert tenx.rsi_view(75, -1) == "bearish"
    assert tenx.rsi_view(50, 1) == "neutral"


def test_relative_return_simple():
    idx = pd.date_range("2024-01-01", "2025-06-30", freq="D")
    a = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    b = pd.Series(100.0, index=idx)
    rel = tenx.relative_return(a, b, 365)
    assert rel[rel.index < idx[0] + pd.Timedelta(days=365)].isna().all()
    d = pd.Timestamp("2025-06-30")
    exp = (a[d] / a[d - pd.Timedelta(days=365)] - 1) * 100
    assert np.isclose(rel[d], exp)


def test_fit_channel_contains_prices():
    idx = pd.date_range("2025-01-01", periods=300, freq="D")
    rng = np.random.default_rng(3)
    trend = 5000 - 3 * np.arange(300)
    s = pd.Series(trend + rng.normal(0, 40, 300), index=idx)
    s.iloc[0] = 5200  # make the start the high
    ch = tenx.fit_channel(s)
    assert ch is not None and ch.start == idx[0]
    assert -4 < ch.slope_per_day < -2
    for d, v in s.items():
        assert ch.at(d, "lower") - 1e-6 <= v <= ch.at(d, "upper") + 1e-6
    assert 0 <= ch.position(idx[-1], s.iloc[-1]) <= 1


def test_pair_frame_uses_other_dates():
    btc = _series(np.linspace(40000, 60000, 200))
    coin = btc[btc.index.dayofweek < 5] / 300
    df, st = tenx.pair_frame(btc, coin, corr_days=60, chg_days=30)
    assert (df.index.dayofweek < 5).all()
    assert st["corr"] > 0.99 or np.isnan(st["corr"]) is False
    assert np.isclose(st["btc_chg"], st["other_chg"])


def test_parse_yahoo_and_merge_csv():
    ts = [int(pd.Timestamp(d, tz="America/New_York").timestamp()) + 16 * 3600
          for d in ("2026-11-23", "2026-11-24", "2026-11-25")]
    payload = {"chart": {"result": [{"timestamp": ts, "meta": {"exchangeTimezoneName": "America/New_York"},
                                     "indicators": {"quote": [{"close": [10.0, None, 12.0]}]}}]}}
    s = tenx.parse_yahoo_chart(json.loads(json.dumps(payload)), "COIN")
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-11-23", "2026-11-25"]  # None dropped, not filled
    csv = pd.DataFrame({"BTC": [1.0, 2.0], "GOLD": [3.0, np.nan], "COIN": [9.0, 11.0]},
                       index=pd.to_datetime(["2026-11-20", "2026-11-23"]))
    csv.index.name = "date"
    df, src = tenx.merge_live_csv({"COIN": s}, csv)
    assert src == {"BTC": "csv", "GOLD": "csv", "COIN": "live+csv"}
    assert df.loc["2026-11-23", "COIN"] == 10.0   # live wins
    assert df.loc["2026-11-20", "COIN"] == 9.0    # csv fills a date live lacked
    df2, src2 = tenx.merge_live_csv({}, csv.drop(columns=["GOLD"]))
    assert src2["GOLD"] == "none"


def test_load_prices_offline_from_csv():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / tenx.PRICES_CSV
        pd.DataFrame({"date": ["2026-01-02", "2026-01-05"], "BTC": [1, 2], "GOLD": [3, 4], "COIN": [5, 6]}).to_csv(p, index=False)
        pr = tenx.load_prices(data_dir=Path(d), live=False)
        assert {k: pr.source[k] for k in tenx.YAHOO_SYMBOLS} == {"BTC": "csv", "GOLD": "csv", "COIN": "csv"}
        assert pr.source["BTC_OHLC"] == "none" and pr.source["IV1W"] == "none"   # no extra CSVs in the temp dir
        assert len(pr.df) == 2


def test_committed_csv_is_real_and_recent():
    df = tenx.load_prices_csv()
    assert set(tenx.YAHOO_SYMBOLS) <= set(df.columns)
    assert df.index.min() <= pd.Timestamp("2023-12-01")
    for c in tenx.YAHOO_SYMBOLS:
        assert df[c].dropna().gt(0).all()


def test_builders_draw_from_committed_csv():
    from lib import tenx_charts
    pr = tenx.load_prices(live=False)
    for c in tenx.REGISTRY:
        fig, st = tenx_charts.BUILDERS[c.key](pr)
        assert len(fig.data) >= 2 and st


def test_registry_keyed_by_post():
    by = tenx.charts_by_post()
    assert "2026-11-27 | Bitcoin and Gold: The Thanksgiving Charts" in by
    assert tenx.has_post("2026-11-27", "Bitcoin  and Gold: The Thanksgiving Charts")
    assert not tenx.has_post("2026-11-26", "Bitcoin and Gold: The Thanksgiving Charts")
    pairs = [(c.post_id, c.exhibit) for c in tenx.REGISTRY]
    assert len(pairs) == len(set(pairs)), "same exhibit from the same post registered twice"
    for pid, charts in by.items():
        assert len({c.post_url for c in charts}) == 1


def test_anchor_and_charts_grouped_by_post():
    pid = "2026-11-27 | Bitcoin and Gold: The Thanksgiving Charts"
    assert tenx.anchor(pid) == "tenx-2026-11-27-bitcoin-and-gold-the-thanksgiving-charts"
    assert tenx.anchor(pid, "BTC daily RSI").endswith("btc-daily-rsi")
    by = tenx.charts_by_post()
    posts = list(by)
    dates = [pd.Timestamp(by[p][0].post_date) for p in posts]
    assert dates == sorted(dates, reverse=True)
    keys = [c.key for charts in by.values() for c in charts]
    assert set(keys) == set(tenx.registry_keys()) and len(keys) == len(tenx.REGISTRY)


def test_white_theme_and_scroll_page():
    from lib import tenx_charts
    pr = tenx.load_prices(live=False)
    fig, _st = tenx_charts.BUILDERS[tenx.REGISTRY[0].key](pr)
    layout = fig.layout
    assert layout.paper_bgcolor == "#FFFFFF"
    assert layout.plot_bgcolor == "#FFFFFF"
    assert tenx_charts.BG == "#FFFFFF" and tenx_charts.INK == "#1A1A1A"
    assert tenx_charts.GRID == "#E6E6E6"
    src = (Path(__file__).resolve().parent.parent / "page_sections" / "tenx.py").read_text(encoding="utf-8")
    assert "st.tabs(" not in src
    assert 'with st.expander("Refresh data", expanded=False):' in src
    assert "#### Contents" in src
    assert "tenx.charts_by_post()" in src
    assert "tenx.anchor(" in src
    assert "data_hub.topup" in src
    assert "st.header(charts[0].post_title" in src
    assert "day:%d %b %Y" not in src and "post_day:%d %b %Y" not in src
    for c in tenx.REGISTRY:
        assert c.key in tenx_charts.BUILDERS

def test_range_frame_bands():
    idx = pd.date_range("2026-01-01", periods=80)
    c = pd.Series(np.linspace(100, 180, 80), index=idx)
    df, st = tenx.range_frame(c, fast=3, slow=5, band=10)
    d = df.dropna(); assert len(d) and (d["hi"] >= d["close"]).all() and (d["lo"] <= d["close"]).all()
    assert st["close"] == 180 and st["fast_n"] == 3
    assert tenx.has_post("2026-12-01", "Could Bitcoin Fall Into an Air Pocket?")

_DATE_IN_LABEL = re.compile(
    r"as of\b|\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b"
    r"|\(\s*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\s*\)",
    re.I,
)


def _title_and_subtitle(fig):
    title = str(fig.layout.title.text or "")
    subs = []
    for a in fig.layout.annotations or []:
        # subtitle sits above the plot (y=1, yanchor=bottom); skip source notes and the wordmark
        if a.y == 1.0 and (a.yanchor or "") == "bottom":
            subs.append(a.text or "")
    return title, " ".join(subs)


def test_chart_titles_and_subtitles_are_undated():
    """Sean (2 Dec 2026): keep the descriptive title only; do not date the charts."""
    from lib import tenx_charts
    pr = tenx.load_prices(live=False)
    for c in tenx.REGISTRY:
        fig, _st = tenx_charts.BUILDERS[c.key](pr)
        title, sub = _title_and_subtitle(fig)
        assert title, c.key
        assert not _DATE_IN_LABEL.search(title), (c.key, title)
        assert "as of" not in sub.lower()
        assert not _DATE_IN_LABEL.search(sub), (c.key, sub)


def test_builders_run_through_latest_close():
    """Charts are not frozen at the post date; a newer close in the frame is drawn."""
    from lib import tenx_charts
    pr = tenx.load_prices(live=False)
    last = {col: pr.df[col].dropna().index.max() for col in tenx.YAHOO_SYMBOLS}  # Yahoo closes only
    _, st_tri = tenx_charts.build_btc_triangle(pr)
    _, st_rsi = tenx_charts.build_btc_rsi(pr)
    _, st_gold = tenx_charts.build_gold_channel(pr)
    _, st_coin = tenx_charts.build_btc_coin(pr)
    assert st_tri["date"] == last["BTC"] and st_rsi["date"] == last["BTC"]
    assert st_gold["date"] == last["GOLD"]
    # pair_frame is on Coinbase trading days
    both = pr.df[["BTC", "COIN"]].dropna().index.max()      # a day Yahoo has only one of is not a pair day
    assert st_coin["date"] == both

    ext = pr.df.copy()
    # one shared future day: the data Action can leave a day with Gold and COIN but no BTC yet
    nxt_btc = nxt_gold = nxt_coin = max(last.values()) + pd.Timedelta(days=3)
    ext.loc[nxt_btc, "BTC"] = float(pr.df["BTC"].dropna().iloc[-1]) * 1.01
    ext.loc[nxt_gold, "GOLD"] = float(pr.df["GOLD"].dropna().iloc[-1]) * 1.01
    ext.loc[nxt_coin, ["COIN", "BTC"]] = [
        float(pr.df["COIN"].dropna().iloc[-1]) * 1.01,
        float(pr.df["BTC"].dropna().iloc[-1]) * 1.01,
    ]
    pr2 = tenx.Prices(ext, dict(pr.source), list(pr.errors))
    assert tenx_charts.build_btc_triangle(pr2)[1]["date"] == nxt_btc
    assert tenx_charts.build_btc_rsi(pr2)[1]["date"] == nxt_btc
    assert tenx_charts.build_gold_channel(pr2)[1]["date"] == nxt_gold
    assert tenx_charts.build_btc_coin(pr2)[1]["date"] == nxt_coin


# ---------------------------------------------------------- 7 Dec 2026 posts
def test_dec_posts_all_recorded():
    """The four 10x posts of 3-6 Dec 2026: two rebuilt, two recorded as skipped."""
    for d, t in (("2026-12-03", "Bitcoin Just Broke the Level We Warned About"),
                 ("2026-12-05", "The Hidden Structure That Turned a Bitcoin Dip Into a 3-Sigma Crash"),
                 ("2026-12-06", "What we told paying subscribers on December 1"),
                 ("2026-12-06", "Five Signals, One Zone: Where Bitcoin's Capitulation Could End")):
        assert tenx.has_post(d, t), t
    assert not tenx.has_post("2026-12-04", "Bitcoin Just Broke the Level We Warned About")
    for s in tenx.SKIPPED:
        assert s.outcome in tenx.SKIP_OUTCOMES and s.reason
        assert s.post_url.startswith("https://update.10xresearch.com/p/")
        pd.Timestamp(s.post_date)
    dates = [pd.Timestamp(s.post_date) for s in tenx.SKIPPED]
    assert dates == sorted(dates, reverse=True)
    assert set(tenx.skipped_by_post()) == {s.post_id for s in tenx.SKIPPED}


def test_parse_yahoo_ohlc_drops_gaps():
    ts = [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in ("2026-12-04", "2026-12-05", "2026-12-06")]
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{
        "open": [52760.0, 45358.0, None], "high": [53516.0, 45844.0, None],
        "low": [41949.0, 40863.0, None], "close": [45358.0, 43018.0, None]}]}}]}}
    df = tenx.parse_yahoo_ohlc(payload)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2026-12-04", "2026-12-05"]
    assert df.loc["2026-12-05", "low"] == 40863.0


def test_slide_frame_high_then_low():
    idx = pd.date_range("2026-08-25", periods=60)
    close = np.r_[np.linspace(70, 100, 30), np.linspace(100, 50, 30)]
    o = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=idx)
    o.loc[idx[5], "high"] = 500   # a spike before peak_after is ignored
    df, st = tenx.slide_frame(o, fast=3, slow=5, peak_after=idx[10])
    assert st["high_date"] == idx[29] and st["high"] == 101
    assert st["low_date"] == idx[-1] and st["low"] == 49
    assert abs(st["fall"] - (49 / 101 - 1) * 100) < 1e-9
    assert tenx.slide_frame(pd.DataFrame())[1] == {}


def _trade(inst, iv, idx, ts):
    return {"instrument_name": inst, "iv": iv, "index_price": idx, "timestamp": ts}


def test_deribit_expiry_and_iv_sample_interpolation():
    assert tenx.deribit_expiry("5DEC26") == pd.Timestamp("2026-12-05 08:00", tz="UTC")
    now = int(pd.Timestamp("2026-12-01 08:00", tz="UTC").timestamp() * 1000)
    # 4 days at 80%, 11 days at 60%, near the money; far OTM and weird names ignored
    trades = ([_trade("BTC-5DEC26-50000-C", 80, 50000, now)] * 3 + [_trade("BTC-12DEC26-50000-P", 60, 50000, now)] * 3
              + [_trade("BTC-12DEC26-80000-C", 300, 50000, now)] * 5 + [_trade("BTC-PERPETUAL", 50, 50000, now)])
    v = tenx.iv_sample(trades)
    w = 0.8 ** 2 * 4 + (7 - 4) / (11 - 4) * (0.6 ** 2 * 11 - 0.8 ** 2 * 4)
    assert abs(v - 100 * np.sqrt(w / 7)) < 1e-6
    # 7 days not bracketed -> NaN, no extrapolation
    assert np.isnan(tenx.iv_sample([_trade("BTC-5DEC26-50000-C", 80, 50000, now)] * 3))


def test_fetch_iv1w_day_with_fake_deribit():
    now = int(pd.Timestamp("2026-12-01 08:00", tz="UTC").timestamp() * 1000)
    trades = [_trade("BTC-5DEC26-50000-C", 80, 50000, now)] * 3 + [_trade("BTC-12DEC26-50000-P", 60, 50000, now)] * 3
    calls = []

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"result": {"trades": trades, "has_more": True}}

    def get(url, params=None, timeout=None):
        calls.append(params)
        assert url == tenx.DERIBIT_HISTORY_URL and params["kind"] == "option" and params["currency"] == "BTC"
        return R()

    row = tenx.fetch_iv1w_day("2026-12-01", get=get)
    assert len(calls) == 24 // tenx.IV_WINDOW_HOURS and row["samples"] == len(calls)
    assert abs(row["iv"] - row["iv_max"]) < 1e-9 and 60 < row["iv"] < 80


def test_committed_extra_csvs_are_real():
    pr = tenx.load_prices(live=False)
    o = pr.extra["BTC_OHLC"]
    assert len(o) > 300 and (o["high"] >= o[["open", "close"]].max(axis=1) - 1e-6).all()
    assert (o["low"] <= o[["open", "close"]].min(axis=1) + 1e-6).all()
    iv = pr.extra["IV1W"]
    assert len(iv) > 600 and iv.index.min() <= pd.Timestamp("2024-12-15")
    assert iv["iv"].between(5, 400).all() and (iv["iv_max"] >= iv["iv"] - 1e-6).all()
    assert pr.source["BTC_OHLC"] == "csv" and pr.source["IV1W"] == "csv"


def test_extras_stored_in_prices_csv_roundtrip(tmp_path):
    idx = pd.to_datetime(["2026-12-04", "2026-12-05"])
    df = pd.DataFrame({"BTC": [1.0, 2.0], "GOLD": [3.0, np.nan], "COIN": [5.0, np.nan],
                       "OHLC_open": [1, 2], "OHLC_high": [3, 4], "OHLC_low": [0.5, 1], "OHLC_close": [2, 3],
                       "IV1W_iv": [np.nan, 99.0], "IV1W_iv_max": [np.nan, 120.0], "IV1W_samples": [np.nan, 6]},
                      index=idx)
    df.index.name = "date"
    df.to_csv(tmp_path / tenx.PRICES_CSV)
    pr = tenx.load_prices(data_dir=tmp_path, live=False)
    assert list(pr.df.columns) == list(tenx.YAHOO_SYMBOLS)
    assert len(pr.extra["BTC_OHLC"]) == 2 and len(pr.extra["IV1W"]) == 1   # empty IV row dropped
    assert pr.extra["IV1W"].loc["2026-12-05", "iv_max"] == 120.0


def test_skipped_posts_listed_on_page():
    src = (Path(__file__).resolve().parent.parent / "page_sections" / "tenx.py").read_text(encoding="utf-8")
    assert "tenx.skipped_by_post()" in src
    assert "dict(pr.extra)" in src



# ---------------------------------------------------------- 8 Dec 2026 post
def test_dec7_post_recorded_and_crypto_chart_registered():
    t = "Bitcoin's Buyers Are Gone, but the Panic Is Overpriced: The Smart Trade Now"
    assert tenx.has_post("2026-12-07", t)
    from lib import tenx_charts
    assert "crypto_cap_volume" in tenx_charts.BUILDERS and "CRYPTO" in tenx.EXTRA_SERIES
    assert "crypto_cap_volume" in tenx.registry_keys()


def test_parse_cmc_global_drops_gaps():
    payload = {"data": {"quotes": [
        {"timestamp": "2026-12-04T00:00:00.000Z", "quote": [{"name": "USD", "totalMarketCap": 1.889e12, "totalVolume24H": 2.302e11}]},
        {"timestamp": "2026-12-05T00:00:00.000Z", "quote": [{"name": "USD", "totalMarketCap": 1.665e12, "totalVolume24H": None}]},
        {"timestamp": "2026-12-06T00:00:00.000Z", "quote": [{"name": "USD", "totalMarketCap": 1.604e12, "totalVolume24H": 1.727e11}]}]}}
    df = tenx.parse_cmc_global(payload)
    assert list(df.index.strftime("%Y-%m-%d")) == ["2026-12-04", "2026-12-06"]
    assert df.loc["2026-12-06", "vol"] == 1.727e11
    assert tenx.parse_cmc_global({}).empty


def test_crypto_frame_units_peak_and_spikes():
    idx = pd.date_range("2026-01-01", periods=100)
    cap = np.r_[np.linspace(3e12, 4e12, 50), np.linspace(4e12, 2e12, 50)]
    vol = np.full(100, 1e11)
    vol[10], vol[60], vol[61] = 3e11, 4e11, 3.5e11   # 61 is within 25 days of 60, so not a separate spike
    df, st = tenx.crypto_frame(pd.DataFrame({"cap": cap, "vol": vol}, index=idx), start=None)
    assert abs(df["cap"].iloc[0] - 3.0) < 1e-9 and abs(df["vol"].iloc[60] - 400.0) < 1e-9
    assert st["peak_date"] == idx[49] and abs(st["from_peak"] - (2e12 / 4e12 - 1) * 100) < 1e-6
    assert idx[60] in st["spikes"] and idx[61] not in st["spikes"] and idx[10] in st["spikes"]
    assert tenx.crypto_frame(pd.DataFrame())[1] == {}


def test_committed_crypto_columns_are_real():
    pr = tenx.load_prices(live=False)
    cg = pr.extra["CRYPTO"]
    assert len(cg) > 300 and cg.index.min() <= pd.Timestamp("2025-08-05")
    assert (cg["cap"] > 1e11).all() and (cg["vol"] > 0).all() and pr.source["CRYPTO"] == "csv"
    assert "CRYPTO_cap" not in pr.df.columns   # Yahoo frame is unchanged


# ---------------------------------------------------------- 9 Dec 2026 posts
def test_dec8_and_dec9_posts_recorded():
    assert tenx.has_post("2026-12-09", "Gold Knew What Warsh Would Do. What Is It Telling Bitcoin Now?")
    assert tenx.has_post("2026-12-08", "Bitcoin's Long-Term Holders Are Selling, but Not the Ones You Think")
    skips = [s for s in tenx.SKIPPED if s.post_date == "2026-12-08"]
    assert len(skips) == 1 and skips[0].outcome == "not_reproducible" and "Glassnode" in skips[0].reason
    gold = [c for c in tenx.REGISTRY if c.key == "btc_gold"]
    assert len(gold) == 1 and gold[0].post_date == "2026-12-09"


def test_btc_gold_chart_is_new_and_matches_latest_closes():
    from lib import tenx_charts
    pr = tenx.load_prices(live=False)
    fig, st = tenx_charts.BUILDERS["btc_gold"](pr)
    assert len(fig.data) == 2 and fig.data[0].name.startswith("Bitcoin") and fig.data[1].name.startswith("Gold")
    both = pr.df[["BTC", "GOLD"]].dropna()
    last = both.index.max()
    assert st["date"] == last and abs(st["other"] - float(both.loc[last, "GOLD"])) < 1e-6
    assert abs(st["btc"] - float(both.loc[last, "BTC"])) < 1e-6
    assert fig.data[0].x[0] <= pd.Timestamp("2023-01-10")          # 10x's window starts in Jan 2023
    # not a duplicate of the gold-channel chart: different series layout and title
    other, _ = tenx_charts.BUILDERS["gold_channel"](pr)
    assert fig.layout.title.text != other.layout.title.text


# ---------------------------------------------------------- 14 Dec 2026 post
def test_dec14_kickoff_recorded_as_already_had():
    title = "10x Weekly Crypto Kickoff \u2013 Bitcoin's Capitulation Is Over. Has the Recovery Begun?"
    assert tenx.has_post("2026-12-14", title)
    skips = tenx.skipped_by_post()[tenx.post_id("2026-12-14", title)]
    assert len(skips) == 1 and skips[0].outcome == "already_had"
    assert any(x.post_date == "2026-12-14" for x in tenx.SKIPPED)
    assert any(c.key == "crypto_cap_volume" for c in tenx.REGISTRY)   # the chart it duplicates is on the page


# ---------------------------------------------------------- 15 Dec 2026 post
def test_dec15_post_recorded_as_no_free_chart():
    title = "The Force Behind Bitcoin's Collapse, and Why Its Turn Could Spark the Next Rally"
    assert tenx.has_post("2026-12-15", title)
    skips = tenx.skipped_by_post()[tenx.post_id("2026-12-15", title)]
    assert len(skips) == 1 and skips[0].outcome == "no_free_chart"
    assert any(x.post_date == "2026-12-15" for x in tenx.SKIPPED)
    assert not any(c.post_date == "2026-12-15" for c in tenx.REGISTRY)


# ---------------------------------------------------------- 18 Dec 2026 post
def test_dec18_etf_cumulative_flows_chart():
    from lib import tenx_charts
    title = "The Date Bitcoin ETF Selling Could Finally Run Out"
    assert tenx.has_post("2026-12-18", title)
    assert "btc_etf_cum" in tenx_charts.BUILDERS
    flows = pd.DataFrame({"date": pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-16", "2024-01-17"]),
                          "flow": [1000.0, 500.0, -300.0, 200.0]})
    btc = _series([40000, 41000, 42000, 43000, 44000, 45000, 46000, 47000], start="2024-01-10")
    df, st = tenx.etf_cum_frame(flows, btc)
    assert list(np.round(df["cum"], 3)) == [1.0, 1.5, 1.2, 1.4]
    assert st["peak"] == 1.5 and st["peak_date"] == pd.Timestamp("2024-01-12")
    assert np.isclose(st["from_peak"], -0.1)
    assert df["btc"].iloc[0] == 41000.0          # BTC close of the same day, no filling
    fig = tenx_charts.figure_btc_etf_cum(df, st, "test")
    assert len(fig.data) == 2
    assert len(tenx_charts.figure_btc_etf_cum(pd.DataFrame(), {}, "x").data) == 0


def test_channel_frame_ma_and_channel():
    idx = pd.date_range("2025-09-01", periods=200, freq="D")
    s = pd.Series(range(200, 0, -1), index=idx, dtype="float64") + 100
    df, st = tenx.channel_frame(s, fast=3, slow=5, start="2025-10-01", channel_start="2025-09-01")
    assert df.index[0] == pd.Timestamp("2025-10-01")
    assert abs(st["fast"] - s.iloc[-3:].mean()) < 1e-9 and abs(st["slow"] - s.iloc[-5:].mean()) < 1e-9
    assert st["channel"] is not None and st["channel"].slope_per_day < 0
    assert st["chan_lower"] <= st["close"] <= st["chan_upper"]


def test_btc_channel_registered():
    from lib import tenx_charts
    assert tenx.has_post("2026-12-21", "10x Weekly Crypto Kickoff – Something Changed Beneath the Surface. Is It Enough for Bitcoin Bulls?")
    assert "btc_channel" in tenx_charts.BUILDERS


# ---------------------------------------------------------- 23 Dec 2026 post
def test_dec23_post_recorded_as_already_had():
    title = "After the Quantum Panic, One Coin Has Already Turned Bullish"
    assert tenx.has_post("2026-12-23", title)
    skips = tenx.skipped_by_post()[tenx.post_id("2026-12-23", title)]
    assert len(skips) == 1 and skips[0].outcome == "already_had"
    assert skips[0].post_url.endswith("after-the-quantum-panic-one-coin-has-already-turned-bullish")
    assert any(x.post_date == "2026-12-23" for x in tenx.SKIPPED)
    assert any(c.key == "btc_rsi" for c in tenx.REGISTRY)   # the chart it duplicates is on the page
    assert not any(c.post_date == "2026-12-23" for c in tenx.REGISTRY)



# ---------------------------------------------------------- 24 & 27 Dec 2026 posts
def test_dec24_post_recorded_as_not_reproducible():
    title = "The Token That Ignored the 2026 Bear Market"
    assert tenx.has_post("2026-12-24", title)
    skips = tenx.skipped_by_post()[tenx.post_id("2026-12-24", title)]
    assert len(skips) == 1 and skips[0].outcome == "not_reproducible"
    assert skips[0].post_url.endswith("the-token-that-ignored-the-2026-bear-market")
    assert tenx.SKIPPED[0].post_date == "2026-12-24"
    assert not any(c.post_date == "2026-12-24" for c in tenx.REGISTRY)


def test_compute_and_frame_crypto_breadth():
    from lib import tenx_charts
    idx = pd.date_range("2025-01-01", periods=300, freq="D")
    # Two coins: one steady uptrend, one steady downtrend -> 50% above 50D and 200D
    closes = pd.DataFrame({
        "UP-USD": np.linspace(10, 100, len(idx)),
        "DN-USD": np.linspace(100, 10, len(idx)),
    }, index=idx)
    br = tenx.compute_crypto_breadth(closes, fast=50, slow=200)
    assert len(br) == len(idx) - 199
    assert np.allclose(br["pct50"], 50.0)
    assert np.allclose(br["pct200"], 50.0)
    assert (br["n"] == 2).all()

    # Crossovers: below -> above (buy) -> below (sell) -> above (buy)
    wk = pd.date_range("2026-03-01", periods=6, freq="W-SUN")
    syn = pd.DataFrame({
        "pct50": [10.0, 25.0, 40.0, 30.0, 5.0, 15.0],
        "pct200": [15.0, 20.0, 35.0, 35.0, 10.0, 10.0],
        "n": [50] * 6,
    }, index=wk)
    df, st = tenx.breadth_frame(syn, start="2026-03-01", freq="W-SUN")
    assert st["buys"] == [wk[1], wk[5]]
    assert st["sells"] == [wk[3]]
    assert st["last_signal"] == "buy" and st["last_signal_date"] == wk[5]
    fig = tenx_charts.figure_crypto_breadth(df, st, "test")
    assert len(fig.data) == 2
    assert len(tenx_charts.figure_crypto_breadth(pd.DataFrame(), {}, "x").data) == 0


def test_dec27_crypto_breadth_registered_and_committed():
    from lib import tenx_charts
    title = "Time to Buy Bitcoin / Crypto Again? If So, Which Coins?"
    assert tenx.has_post("2026-12-27", title)
    assert tenx.REGISTRY[0].key == "crypto_ma_breadth"
    assert "crypto_ma_breadth" in tenx_charts.BUILDERS and "BREADTH" in tenx.EXTRA_SERIES
    pr = tenx.load_prices(live=False)
    assert "BREADTH" in pr.extra and not pr.extra["BREADTH"].empty
    fig, st = tenx_charts.BUILDERS["crypto_ma_breadth"](pr)
    assert len(fig.data) == 2 and st["n"] >= 40
