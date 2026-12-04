"""The three Ecoinometrics-inspired charts added 2026-12-05 (ETF-flow price range, Nasdaq-100
12-month return vs its 10-year average, Bitcoin through Fed hiking cycles). No network:
real committed CSVs and fake Yahoo answers."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import blast, eco_macro_btc as emb, eco_macro_btc_charts as charts, ecoinometrics as eco

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAGE = ROOT / "page_sections" / "ecoinometrics.py"


def _btc_closes() -> pd.Series:
    return eco.daily_closes(pd.read_csv(DATA / "deribit_btc_daily.csv", parse_dates=["timestamp"]))


def _synthetic_flows(slope=0.003, n=260, seed=3):
    """Flows and closes where ln(P_t / P_{t-30}) = slope * (roll30 / 1000) + noise exactly known."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    flow = rng.normal(0, 800, n)
    roll = pd.Series(flow).rolling(30).sum().to_numpy()
    logp = np.full(n, np.log(60000.0))
    for t in range(30, n):
        logp[t] = logp[t - 30] + slope * roll[t] / 1000 + rng.normal(0, 0.01)
    return pd.DataFrame({"date": dates, "flow": flow}), pd.Series(np.exp(logp), index=dates)


# ------------------------------------------------------------ 1. ETF-flow price range
def test_flow_model_recovers_the_slope_and_places_the_band():
    f, c = _synthetic_flows()
    m = emb.etf_flow_price_model(f, c)
    assert abs(m.slope - 0.003) < 0.0006 and m.r2 > 0.5
    assert m.flow_date == f["date"].iloc[-1] and m.actual == pytest.approx(c.iloc[-1])
    assert m.lo2 < m.lo1 < m.expected < m.hi1 < m.hi2
    assert m.lo1 == pytest.approx(m.expected * np.exp(-m.sigma)) and m.hi2 == pytest.approx(m.expected * np.exp(2 * m.sigma))
    assert m.anchor_date == f["date"].iloc[-31]                      # 30 sessions earlier
    assert m.expected == pytest.approx(m.anchor_price * np.exp(m.intercept + m.slope * m.roll_flow / 1000))
    assert m.z == pytest.approx(np.log(m.actual / m.expected) / m.sigma)


def test_flow_model_drops_the_unpublished_zero_session_and_needs_enough_history():
    f, c = _synthetic_flows()
    base = emb.etf_flow_price_model(f, c)
    extra = pd.DataFrame({"date": [f["date"].iloc[-1] + pd.offsets.BDay(1)], "flow": [0.0]})   # Farside's placeholder
    c2 = pd.concat([c, pd.Series([c.iloc[-1]], index=extra["date"])])
    m = emb.etf_flow_price_model(pd.concat([f, extra], ignore_index=True), c2)
    assert m.flow_date == base.flow_date and m.roll_flow == pytest.approx(base.roll_flow)
    with pytest.raises(ValueError):
        emb.etf_flow_price_model(f.head(60), c)
    with pytest.raises(ValueError):
        emb.etf_flow_price_model(pd.DataFrame(columns=["date", "flow"]), c)


def test_lognormal_density_integrates_to_one():
    m = emb.etf_flow_price_model(*_synthetic_flows())
    d = emb.lognormal_density(m, n=2000)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    area = float(trapz(d["density"], d["price"]))
    assert 0.99 < area < 1.001


def test_etf_flow_price_range_chart_builds_from_real_data():
    flows = pd.read_csv(DATA / "etf_flows.csv", parse_dates=["date"])
    px = pd.read_csv(DATA / "deribit_btc_daily.csv", parse_dates=["timestamp"])
    m = emb.etf_flow_price_model(eco.flows_to_btc(flows, px), eco.daily_closes(px))
    assert m.n_obs > 300 and 0.3 < m.r2 < 1 and m.slope > 0       # more ETF inflow, higher 30-day return
    fig = charts.figure_etf_flow_price_range(m)
    text = " ".join(a.text or "" for a in fig.layout.annotations)
    assert "ETF-Flow" in str(fig.layout.title.text) and "Expected price" in text and "Actual price" in text
    assert len(fig.data) == 4                                       # curve + three shaded regions
    assert charts.figure_etf_flow_price_range(None).layout.annotations                 # empty state still draws


# ------------------------------------------------------- 2. Nasdaq-100 12-month return
def test_rolling_12m_uses_last_close_on_or_before_and_a_ten_year_average():
    idx = pd.bdate_range("2005-01-03", "2026-12-04")
    close = pd.Series(np.linspace(100, 400, len(idx)), index=idx)
    r = emb.rolling_12m_returns(close).set_index("date")
    t = pd.Timestamp("2020-03-31")
    base = close[close.index <= pd.Timestamp("2019-03-31")].iloc[-1]
    assert r.loc[t, "ret"] == pytest.approx((close[t] / base - 1) * 100)
    assert r.index[0] >= pd.Timestamp("2006-01-03")                          # needs a full year of history
    assert r["avg"].first_valid_index() >= r.index[0] + pd.DateOffset(years=10)
    assert r["avg"].dropna().iloc[-1] == pytest.approx(r["ret"][r.index > r.index[-1] - pd.Timedelta(days=3652)].mean(), rel=0.01)


def test_split_by_average_interpolates_the_crossing():
    d = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05"]),
                      "ret": [30.0, 10.0, 30.0], "avg": [20.0, 20.0, 20.0]})
    above, below = emb.split_by_average(d)
    assert (above["y"].dropna() >= 20 - 1e-9).all() and (below["y"].dropna() <= 20 + 1e-9).all()
    assert 20.0 in set(np.round(below["y"].dropna(), 6)) and 20.0 in set(np.round(above["y"].dropna(), 6))
    assert above["date"].isna().sum() == 1                                   # a break between the two red runs


def _yahoo_payload(dates, closes):
    ts = [int(pd.Timestamp(d, tz="America/New_York").replace(hour=16).tz_convert("UTC").timestamp()) for d in dates]
    return {"chart": {"result": [{"timestamp": ts, "meta": {"exchangeTimezoneName": "America/New_York"},
                                  "indicators": {"quote": [{"close": list(closes)}]}}]}}


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def test_ndx_live_fetch_then_csv_fallback_and_open_session_dropped():
    dates = pd.bdate_range("2005-01-03", "2026-12-04")
    closes = np.linspace(1600, 26000, len(dates))
    live = emb.fetch_ndx_long_result(get=lambda *a, **k: _Resp(_yahoo_payload(dates, closes)),
                                     now=pd.Timestamp("2026-12-05 03:00", tz="UTC"))
    assert live.ok and live.source == "live" and len(live.df) == len(dates)
    # Market open on 4 Dec (14:00 ET): that day's row is a live print, not a close
    open_now = emb.fetch_ndx_long_result(get=lambda *a, **k: _Resp(_yahoo_payload(dates, closes)),
                                         now=pd.Timestamp("2026-12-04 19:00", tz="UTC"))
    assert open_now.df["date"].iloc[-1] == pd.Timestamp("2026-12-03")
    # A short answer is a truncated pull: fall back to the committed history, and say why
    short = emb.fetch_ndx_long_result(get=lambda *a, **k: _Resp(_yahoo_payload(dates[-200:], closes[-200:])))
    assert short.ok and short.source == "csv" and "failed" in short.message and len(short.df) > 5000

    def boom(*a, **k):
        raise TimeoutError("blocked")
    assert emb.fetch_ndx_long_result(get=boom).source == "csv"
    assert emb.fetch_ndx_long_result(live=False).source == "csv"


def test_committed_ndx_history_matches_fred_where_they_overlap():
    ndx = emb.parse_ndx_csv().set_index("date")["close"]
    fred = pd.read_csv(DATA / "fred_NASDAQ100.csv", parse_dates=["date"]).set_index("date")["value"]
    j = pd.concat([ndx, fred], axis=1, join="inner").dropna()
    assert len(j) > 2500 and ndx.index[0] <= pd.Timestamp("2005-03-01")
    rel = (j.iloc[:, 0] / j.iloc[:, 1] - 1).abs()
    assert rel.median() < 0.001


def test_ndx_12m_chart_builds_from_real_data():
    hist = emb.parse_ndx_csv()
    rets = emb.rolling_12m_returns(hist.set_index("date")["close"])
    last = rets.dropna().iloc[-1]
    assert 5 < last["avg"] < 40
    fig = charts.figure_ndx_12m(rets)
    names = [t.name for t in fig.data]
    assert "Above its 10-year average" in names and "Below its 10-year average" in names and "10-year average" in names
    assert "Nasdaq-100" in str(fig.layout.title.text)
    assert charts.figure_ndx_12m(None).layout.annotations


# ------------------------------------------------------- 3. Bitcoin through Fed hikes
def _upper():
    return pd.read_csv(DATA / "fred_DFEDTARU.csv", parse_dates=["date"])


def test_hike_decisions_are_the_2022_23_fomc_dates():
    h = emb.hike_decisions(_upper())
    first = h[h["cycle"] == 1]
    assert [d.strftime("%Y-%m-%d") for d in first["decision"]] == [
        "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02",
        "2022-12-14", "2023-02-01", "2023-03-22", "2023-05-03", "2023-07-26"]
    assert first["new_upper"].iloc[-1] == 5.5 and first["step"].sum() == pytest.approx(5.25)
    assert h["cycle"].max() >= 2 and h[h["cycle"] == 2]["decision"].iloc[0] == pd.Timestamp("2026-09-16")


def test_hike_cycles_group_hikes_between_cuts():
    u = pd.DataFrame({"date": pd.to_datetime(["2022-01-03", "2022-03-17", "2022-05-05", "2022-09-01", "2022-12-15"]),
                      "value": [0.25, 0.5, 1.0, 0.75, 1.0]})
    h = emb.hike_decisions(u)
    assert list(h["cycle"]) == [1, 1, 2] and list(h["step"]) == [0.25, 0.5, 0.25]


def test_btc_since_first_hike_indexes_to_the_first_decision():
    closes = _btc_closes()
    res = emb.btc_since_first_hike(closes, emb.hike_decisions(_upper()))
    c1 = res[1]
    assert c1["path"]["ret"].iloc[0] == 0 and c1["n_hikes"] == 11 and len(c1["dots"]) == 11 and not c1["open"]
    assert c1["end"] == pd.Timestamp("2023-07-26") and -35 < c1["last_ret"] < -20
    base = float(closes[closes.index <= pd.Timestamp("2022-03-16")].iloc[-1])
    assert c1["dots"]["ret"].iloc[-1] == pytest.approx((float(closes[pd.Timestamp("2023-07-26")]) / base - 1) * 100)
    c2 = res[max(res)]
    assert c2["open"] and c2["end"] == closes.index[-1] and c2["path"]["day"].iloc[-1] > 0


def test_hike_cycles_chart_builds_from_real_data():
    res = emb.btc_since_first_hike(_btc_closes(), emb.hike_decisions(_upper()))
    fig = charts.figure_hike_cycles(res)
    assert "Hiking Cycles" in str(fig.layout.title.text)
    assert sum(1 for t in fig.data if t.mode == "markers") == len(res)
    assert len([t for t in fig.data if t.mode == "lines"]) == len(res)
    assert charts.figure_hike_cycles({}).layout.annotations


# ------------------------------------------------------------------- wiring
def test_new_charts_are_on_the_page_once_and_in_the_blast_list():
    src = PAGE.read_text(encoding="utf-8")
    keys = ("etf_fair_price", "ndx_12m", "hike_cycles")
    section_block = re.search(r"ECO_SECTIONS = \[(.*?)\n\]", src, re.S).group(1)
    listed = re.search(r"ECO_TAB_KEYS = \((.*?)\)", src, re.S).group(1)
    shorts = {it.short for it in blast.ITEMS if it.page == "eco"}
    for k in keys:
        assert section_block.count(f'"{k}"') == 1, k
        assert f'"{k}"' in listed and k in shorts, k
        assert re.search(rf'"{k}": \(_chart_{k}, ', src), k
    # no near-copy: the page keeps exactly one chart per key
    all_keys = re.findall(r'^    "(\w+)": \(_chart_', src, re.M)
    assert len(all_keys) == len(set(all_keys))
    assert "DFEDTARU" in eco.FRED_SERIES and (DATA / "fred_DFEDTARU.csv").is_file() and (DATA / "ndx_long.csv").is_file()
