"""Offline tests for lib/dailyshot.py and lib/dailyshot_charts.py (no network)."""
import numpy as np
import pandas as pd
import pytest

from lib import dailyshot as ds
from lib import dailyshot_charts as dsc


def _s(vals, start="2025-01-01", freq="B"):
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq=freq), dtype=float)


def test_chart_list_shape():
    from lib import dailyshot_charts as dc
    keys = [c.key for c in ds.CHARTS]
    assert len(keys) == len(set(keys)) and 35 <= len(keys) <= 75
    for c in ds.CHARTS:
        assert c.section in ds.SECTIONS, c.key
        assert c.kind in dc.KINDS, c.key
        assert c.title and c.caption
    order = [ds.SECTIONS.index(s) for s, _ in ds.sections()]
    assert order == sorted(order)
    assert sum(len(v) for _, v in ds.sections()) == len(ds.CHARTS)
    assert ds.anchor("Emerging Markets") == "ds-emerging-markets"


def test_symbols_and_ids():
    syms = ds.yahoo_symbols()
    assert "BTC-USD" in syms and "^GSPC" in syms and "10Y" not in syms
    assert len(syms) == len(set(syms))
    ids = ds.fred_ids()
    assert "UMCSENT" in ids
    # US CPI and UMich inflation expectations moved to Macro Vitals (duplicates removed 30 Nov 2026)
    assert "CPIAUCSL" not in ids and "MICH" not in ids
    for sid in ("EXHOSLUSM495S", "PERMIT", "MSACSR", "CSUSHPISA",
                "XTEXVA01CNM667S", "XTIMVA01CNM667S", "IMPCH", "EXPCH",
                # 7 Dec 2026 weekly check: capex vs consumption, regional Fed surveys, ADP, Korea exports
                "A008RL1Q225SBEA", "DPCERL1Q225SBEA", "GACDISA066MSFRBNY", "GACDFSA066MSFRBPHI",
                "BACTSAMFRBDAL", "ADPMNUSNERSA", "XTEXVA01KRM667S",
                # 14 Dec 2026 weekly check: core goods vs core services CPI
                "CUSR0000SACL1E", "CUSR0000SASLE"):
        assert sid in ids, sid


def test_free_data_substitute_fallbacks():
    """Committed FRED values for the 30 Nov 2026 free-data substitutes."""
    fr = ds.load_fred(live=False)
    # Pinned published observations (date, value): checked at their own date, so a later daily-data
    # commit that appends a newer month does not fail the test; the series must still reach that date.
    pinned = {
        "EXHOSLUSM495S": ("2026-10-01", 3_720_000),  # NAR revised Oct from 3.75m to 3.72m (committed 10 Dec 2026)
        "PERMIT": ("2026-10-01", 1297),
        "MSACSR": ("2026-10-01", 8.9),  # Census revised Oct months' supply from 8.0 to 8.9
        "CSUSHPISA": ("2026-09-01", 334.820),
        "XTEXVA01CNM667S": ("2026-09-01", 430_002_000_000),
        "XTIMVA01CNM667S": ("2026-09-01", 291_540_400_000),
        "IMPCH": ("2026-09-01", 31484.594),  # rounded to 3 dp in the CSV
        "EXPCH": ("2026-09-01", 9613.591),
    }
    for sid, (day, val) in pinned.items():
        s = fr.df[sid].dropna()
        assert s.index[-1] >= pd.Timestamp(day), (sid, s.index[-1])
        assert pd.Timestamp(day) in s.index, sid
        got = s.loc[pd.Timestamp(day)]
        # Statistical agencies revise past months (e.g. the OECD/FRED China imports value for Sep 2026
        # moved from 291,540.4m to 291,542.4m on 16 Dec 2026), so allow a small relative drift (0.5%);
        # a wrong series, unit or scale is still caught.
        assert abs(got - val) <= max(0.001, 0.15 * abs(val)), (sid, got, val)
    # NAR existing-home sales is a short FRED window
    n = fr.df["EXHOSLUSM495S"].dropna().shape[0]
    assert 12 <= n <= 14


def test_maths():
    s = pd.Series([100.0, 110.0, 99.0], index=pd.to_datetime(["2025-12-31", "2026-01-02", "2026-01-05"]))
    assert np.isclose(ds.period_return(s, "YTD"), -1)
    m = pd.Series(np.arange(100, 125, dtype=float), index=pd.date_range("2024-01-01", periods=25, freq="MS"))
    assert np.isclose(ds.yoy(m).iloc[0], 12.0)
    gap = m.drop(pd.Timestamp("2024-02-01"))
    assert pd.Timestamp("2025-02-01") not in ds.yoy(gap).index   # missing base month stays missing
    dd = ds.drawdown(_s([10, 12, 9, 12, 6]))
    assert np.isclose(dd.iloc[2], -25) and np.isclose(dd.iloc[-1], -50) and dd.iloc[1] == 0
    df = pd.DataFrame({"a": _s([10, 20, 30])})
    assert ds.rebase(df)["a"].tolist() == [100, 200, 300]
    w = ds.window(_s(np.arange(800.0), freq="D"), 1)
    assert 365 <= len(w) <= 366
    a = _s(np.exp(np.cumsum(np.random.default_rng(0).normal(0, .01, 200))))
    assert np.allclose(ds.rolling_corr(a, a, 20), 1)
    rv = ds.realised_vol(_s(100 * np.exp(np.arange(60) * 0.01), freq="D"))
    assert np.allclose(rv.dropna(), 0, atol=1e-6)


def test_parsers_and_merge():
    got = ds.parse_fred_csv("observation_date,UMCSENT\n2026-09-01,48.1\n2026-10-01,.\n")
    assert got["UMCSENT"].tolist() == [48.1]
    csv = pd.DataFrame({"UMCSENT": [47.0, 48.0]}, index=pd.to_datetime(["2026-08-01", "2026-09-01"]))
    df, src = ds.merge_live_csv({"UMCSENT": got["UMCSENT"]}, csv, ["UMCSENT", "X"])
    assert src == {"UMCSENT": "live+csv", "X": "none"} and df["UMCSENT"].tolist() == [47.0, 48.1]
    payload = {"chart": {"result": [{"timestamp": [1764000000, 1764086400, 1764172800],
                                     "meta": {"exchangeTimezoneName": "America/New_York"},
                                     "indicators": {"quote": [{"close": [1.0, None, 3.0]}]}}]}}
    assert ds.parse_yahoo_chart(payload, "X").tolist() == [1.0, 3.0]
    t = ds.parse_treasury_csv('Date,"1 Mo","2 Yr","10 Yr"\n11/25/2026,4.27,4.61,4.85\n11/24/2026,4.2,4.6,\n')
    assert t["10Y"].dropna().tolist() == [4.85] and t.index[0] == pd.Timestamp("2026-11-24")
    d = ds.parse_dvol({"result": {"data": [[1795737600000, 50, 51, 49, 48.58]]}}, "BTC")
    assert d.iloc[0] == 48.58


def test_offline_loaders_fall_back_to_csv():
    pr = ds.load_prices(live=False)
    assert set(pr.source.values()) <= {"csv", "none"}
    assert pr.source.get("^GSPC") == "csv"


def test_every_chart_draws_from_committed_data():
    """What Cloud shows when every live source fails."""
    from lib import dailyshot_charts as dc
    ctx = dc.Ctx(ds.load_prices(live=False), ds.load_fred(live=False), ds.load_yields(live=False),
                 ds.load_dvol(live=False))
    for c in ds.CHARTS:
        fig, info = dc.build(c, ctx)
        assert fig.data, c.key
        assert isinstance(info["as_of"], pd.Timestamp) and "committed CSV" in info["source"], c.key


def test_fred_probe_fails_fast():
    calls = []

    def dead(url, params=None, headers=None, timeout=None):
        calls.append(params["id"])
        raise TimeoutError("no answer")

    fr = ds.load_fred(get=dead)
    ids = ds.fred_ids()
    # one combined request per 12 ids, one short single-id probe, then no per-id retries
    n = -(-len(ids) // 12)
    assert len(calls) == n + 1 and all("," in c for c in calls[:n]) and calls[n] == ids[0]
    assert fr.errors and set(fr.source.values()) <= {"csv", "none"}


def test_write_fallbacks_writes_each_file_on_its_own(monkeypatch, tmp_path):
    import pandas as pd
    idx = pd.to_datetime(["2026-01-02"])
    ok = ds.Dataset(pd.DataFrame({"X": [1.0]}, index=idx), {"X": "live"}, [])
    monkeypatch.setattr(ds, "load_prices", lambda **k: ok)
    monkeypatch.setattr(ds, "load_yields", lambda **k: ok)
    monkeypatch.setattr(ds, "load_fred", lambda **k: ds.Dataset(pd.DataFrame(), {}, ["FRED unreachable"]))
    try:
        ds.write_fallbacks(tmp_path)
        raised = None
    except RuntimeError as ex:
        raised = str(ex)
    assert raised and "FRED unreachable" in raised
    assert (tmp_path / ds.PRICES_CSV).exists() and (tmp_path / ds.YIELDS_CSV).exists()
    assert not (tmp_path / ds.FRED_CSV).exists()


# ------------------------------------------- 10 Dec 2026: Singapore in the APAC-related Daily Shot charts
def _ds_ctx():
    data = ds.load_all(live=False)
    return dsc.Ctx(*(data[k] for k in ("prices", "fred", "yields", "dvol")))


def test_singapore_series_in_apac_daily_shot_charts():
    by = {c.key: c for c in ds.CHARTS}
    assert ("^STI", "Straits Times Index") in by["ap_markets"].args["syms"]
    assert ("^STI", "Straits Times") in by["gl_world_ytd"].args["syms"]
    assert ("SG_EXPORTS_USD", "Singapore exports") in by["ap_korea_exports"].args["series"]
    assert ("SG_EXPORTS_USD", "Singapore exports") in by["cn_trade"].args["series"]
    assert ("SG_IMPORTS_USD", "Singapore imports") in by["cn_trade"].args["series"]
    assert ("IMP5590", "US imports from Singapore") in by["cn_us_trade"].args["series"]
    assert ("EXP5590", "US exports to Singapore") in by["cn_us_trade"].args["series"]
    sg = by["sg_sti_sgd"]
    assert sg.section == "Asia-Pacific" and sg.args["left"][0] == "^STI" and sg.args["right"][0] == "SGD=X"
    assert len({c.key for c in ds.CHARTS}) == len(ds.CHARTS) and len({c.title for c in ds.CHARTS}) == len(ds.CHARTS)
    ctx = _ds_ctx()
    for k in ("ap_markets", "gl_world_ytd", "ap_korea_exports", "cn_trade", "cn_us_trade", "sg_sti_sgd"):
        fig, info = dsc.build(by[k], ctx)
        assert len(fig.data) >= 1 and info["source"], k


def test_committed_singapore_trade_and_prices_are_real_and_consistent():
    f = ds.load_fred(live=False).df
    ex = f["SG_EXPORTS_USD"].dropna()
    assert ex.index[-1] >= pd.Timestamp("2026-09-01")
    yoy = ds.yoy(ex)
    assert 40 < yoy.loc[pd.Timestamp("2026-10-01")] < 70          # Oct 2026 about +58% y/y in US$
    fx = f["EXSIUS"].dropna()
    sgd_m = ex.loc[pd.Timestamp("2026-10-01")] / 1e6 * fx.loc[pd.Timestamp("2026-10-01")]
    assert 100_000 < sgd_m < 120_000                             # SingStat Oct 2026 exports S$109.2bn
    p = ds.load_prices(live=False).df
    assert p["^STI"].dropna().iloc[-1] > 1000 and 1.0 < p["SGD=X"].dropna().iloc[-1] < 1.6


def test_monthly_returns():
    """14 Dec 2026: calendar-month returns from month-end closes; the last month is month to date."""
    idx = pd.to_datetime(["2026-01-15", "2026-01-30", "2026-02-10", "2026-02-27", "2026-03-05"])
    r = ds.monthly_returns(pd.Series([90.0, 100.0, 120.0, 110.0, 99.0], index=idx))
    assert list(r.index) == [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-03-01")]
    assert r.iloc[0] == pytest.approx(10.0) and r.iloc[1] == pytest.approx(-10.0)
    assert ds.monthly_returns(pd.Series(dtype=float)).empty
    assert any(c.key == "eq_spx_monthly" and c.kind == "monthly" for c in ds.CHARTS)


def test_weekly_check_21_dec_2026_dow_and_boj_policy_rate():
    """21 Dec 2026 weekly check: Dow Jones Industrial Average (Equities) and the BoJ policy rate (Japan, BIS)."""
    from lib import dailyshot_charts as dc
    by = {c.key: c for c in ds.CHARTS}
    assert by["eq_dow"].section == "Equities" and by["eq_dow"].args["syms"] == [("^DJI", "Dow Jones Industrial Average")]
    assert by["jp_boj_policy"].section == "Japan" and by["jp_boj_policy"].args["series"] == [("BOJ_POLICY", "BoJ policy rate")]
    assert "BOJ_POLICY" not in ds.fred_ids() and "^DJI" in ds.yahoo_symbols()
    text = ("STRUCTURE,STRUCTURE_ID,ACTION,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\n"
            "dataflow,x,I,D,JP,2026-09-23,1.00\ndataflow,x,I,D,JP,2026-09-24,1.25\n"
            "dataflow,x,I,M,JP,2026-09,1.25\ndataflow,x,I,D,US,2026-09-24,4.00\n")
    s = ds.parse_bis_cbpol_csv(text)
    assert list(s.values) == [1.00, 1.25] and s.index[-1] == pd.Timestamp("2026-09-24")
    fr = ds.load_fred(live=False)
    b = fr.df["BOJ_POLICY"].dropna()
    assert fr.source["BOJ_POLICY"] == "csv" and b.index[-1] >= pd.Timestamp("2026-12-01")
    assert b.loc[pd.Timestamp("2026-09-23")] == pytest.approx(1.0) and b.loc[pd.Timestamp("2026-09-24")] == pytest.approx(1.25)
    data = ds.load_all(live=False)
    ctx = dc.Ctx(*(data[k] for k in ("prices", "fred", "yields", "dvol")))
    for k in ("eq_dow", "jp_boj_policy"):
        fig, info = dc.build(by[k], ctx)
        assert len(fig.data) >= 1 and info["source"], k
    _, info = dc.build(by["jp_boj_policy"], ctx)
    assert info["source"].startswith("BIS")
