"""Offline tests for lib/data_hub.py, lib/macro_vitals.py and lib/macro_vitals_charts.py (mocked HTTP)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import data_hub as dh
from lib import macro_vitals as mv
from lib import macro_vitals_charts as mvc


class FakeResp:
    def __init__(self, text="", payload=None, status=200):
        self.text, self._payload, self.status_code = text, payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _monthly(vals, start="2024-01-01"):
    return pd.Series(vals, index=pd.date_range(start, periods=len(vals), freq="MS"), dtype=float)


# --------------------------------------------------------------- data_hub
def test_parse_fred_csv_multi_and_missing():
    text = "observation_date,AAA,BBB\n2026-01-01,1.5,.\n2026-01-02,.,2\n2026-01-03,2.5,3\n"
    df = dh.parse_fred_csv(text)
    assert list(df.columns) == ["AAA", "BBB"] and df.index.name == "date"
    assert np.isnan(df.loc["2026-01-01", "BBB"]) and df["AAA"].dropna().tolist() == [1.5, 2.5]
    with pytest.raises(ValueError):
        dh.parse_fred_csv("observation_date\n2026-01-01\n")


def test_fetch_fred_many_one_combined_request():
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        return FakeResp("observation_date,A,B\n2026-01-01,1,.\n2026-01-02,2,5\n")

    got, errors = dh.fetch_fred_many(["A", "B"], get=get)
    assert calls == ["A,B"] and errors == []
    assert got["A"].tolist() == [1, 2] and got["B"].tolist() == [5]   # B dropna'd to its own dates


def test_fetch_fred_many_per_id_fallback_and_errors():
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        sid = params["id"]
        if "," in sid:
            raise TimeoutError("combined request fails")
        if sid == "BAD":
            return FakeResp(f"observation_date,{sid}\n2026-01-01,.\n")
        return FakeResp(f"observation_date,{sid}\n2026-01-01,7\n")

    got, errors = dh.fetch_fred_many(["A", "BAD", "C"], get=get)
    assert sorted(got) == ["A", "C"] and errors == ["BAD: ValueError"]
    assert calls[0] == "A,BAD,C" and sorted(calls[1:]) == ["A", "BAD", "C"]


def test_fetch_fred_many_unreachable_gives_up_after_one_probe():
    import requests
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        raise requests.Timeout("FRED unreachable")

    got, errors = dh.fetch_fred_many(["A", "B", "C"], get=get)
    assert got == {} and len(errors) == 3 and calls == ["A,B,C", "A"]     # no per-id retry storm


def test_fetch_fred_many_unreachable_then_probe_recovers():
    import requests
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        if "," in params["id"]:
            raise requests.ConnectionError("reset")
        return FakeResp(f"observation_date,{params['id']}\n2026-01-01,3\n")

    got, errors = dh.fetch_fred_many(["A", "B"], get=get)
    assert sorted(got) == ["A", "B"] and errors == []


def test_fetch_fred_many_partial_combined_only_retries_missing():
    calls = []

    def get(url, params=None, **kw):
        calls.append(params["id"])
        if params["id"] == "A,B":
            return FakeResp("observation_date,A\n2026-01-01,1\n")      # B left out
        return FakeResp("observation_date,B\n2026-01-01,9\n")

    got, errors = dh.fetch_fred_many(["A", "B"], get=get)
    assert calls == ["A,B", "B"] and got["B"].iloc[0] == 9 and errors == []


def test_merge_live_csv_live_wins_csv_fills():
    csv = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [5.0, 6.0, np.nan]},
                       index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])).rename_axis("date")
    live = {"A": pd.Series([20.0, 30.0], index=pd.to_datetime(["2026-01-02", "2026-01-03"]))}
    df, src = dh.merge_live_csv(live, csv, ["A", "B", "Z"])
    assert df["A"].dropna().tolist() == [1.0, 20.0, 30.0]            # live wins on a shared date
    assert src == {"A": "live+csv", "B": "csv", "Z": "none"}
    assert df["Z"].dropna().empty                                      # nothing invented


def test_read_csv_missing_file():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        assert dh.read_csv("nope.csv", Path(d)).empty


def test_parse_yahoo_chart_and_fetch():
    payload = {"chart": {"result": [{"timestamp": [1767225600, 1767312000, 1767398400],
                                     "meta": {"exchangeTimezoneName": "America/New_York"},
                                     "indicators": {"quote": [{"close": [10.0, None, 12.5]}]}}]}}
    s = dh.fetch_yahoo_close("XYZ", get=lambda *a, **k: FakeResp(payload=payload))
    assert s.tolist() == [10.0, 12.5] and s.index.is_monotonic_increasing
    with pytest.raises(ValueError):
        dh.parse_yahoo_chart({"chart": {"result": None}}, "XYZ")


def test_kalshi_fetch_requires_events():
    ev = [{"event_ticker": "KXFED-26DEC", "markets": []}]
    assert dh.fetch_kalshi_fed_events(get=lambda *a, **k: FakeResp(payload={"events": ev})) == ev
    with pytest.raises(ValueError):
        dh.fetch_kalshi_fed_events(get=lambda *a, **k: FakeResp(payload={"events": []}))


def test_run_parallel_returns_results_and_exceptions():
    def boom():
        raise KeyError("x")

    out = dh.run_parallel({"a": (lambda x: x + 1, (1,)), "b": (boom, ())})
    assert out["a"] == 2 and isinstance(out["b"], KeyError)


# ------------------------------------------------------------ macro_vitals
def test_chart_list_shape():
    keys = [c.key for c in mv.CHARTS]
    assert len(keys) == len(set(keys)) and 20 <= len(keys) <= 90   # 81 after the 23 Dec 2026 durable goods charts
    for c in mv.CHARTS:
        assert c.section in mv.SECTIONS and c.kind in mvc.KINDS and c.title and c.caption, c.key
        if not c.kind.startswith("kalshi") and c.kind not in ("country_change", "epop_compare", "grocery_scanner", "umich_components",
                                                "household_infl_exp") and c.key != "ebp":   # Census file / Fed CSV / BLS + RESET CSVs, not FRED
            assert c.ids, c.key
    assert sum(len(v) for _, v in mv.sections()) == len(mv.CHARTS)
    assert len(mv.fred_ids()) == len(set(mv.fred_ids()))
    assert {"CPIAUCSL", "T5YIFR", "GDPNOW", "DFII10", "WALCL", "NFCI", "BAMLH0A0HYM2", "DTWEXBGS"} <= set(mv.fred_ids())
    assert mv.anchor("Rates & Fed", "yields") == "mv-rates-fed-yields"


def test_committed_csv_covers_every_series():
    df = dh.read_csv(mv.FRED_CSV)
    assert set(mv.fred_ids()) <= set(df.columns)
    for sid in mv.fred_ids():
        assert df[sid].dropna().size > 20, sid


def test_yoy_and_monthly_change():
    m = _monthly(np.arange(100, 125))
    assert np.isclose(mv.yoy(m).iloc[0], 12.0)
    gap = m.drop(pd.Timestamp("2024-02-01"))
    assert pd.Timestamp("2025-02-01") not in mv.yoy(gap).index        # missing base month stays missing
    d = mv.monthly_change(gap)
    assert pd.Timestamp("2024-03-01") not in d.index and d.loc["2024-04-01"] == 1


def test_window_and_month_average():
    s = pd.Series(np.arange(800, dtype=float), index=pd.date_range("2024-01-01", periods=800, freq="D"))
    assert mv.window(s, 1).index[0] > s.index[-1] - pd.DateOffset(years=1)
    ma = mv.month_average(s)
    assert ma.index[0] == pd.Timestamp("2024-01-01") and np.isclose(ma.iloc[0], 15.0)


def _market(strike, bid, ask, last=None):
    return {"strike_type": "greater", "floor_strike": strike, "yes_bid_dollars": bid, "yes_ask_dollars": ask,
            "last_price_dollars": last if last is not None else bid, "close_time": "2026-12-09T18:55:00Z"}


def test_market_probability_and_label():
    assert np.isclose(mv.market_probability(_market(3.0, "0.40", "0.50")), 0.45)
    assert mv.market_probability(_market(3.0, "0.00", "0.00", "0.07")) == 0.07   # empty book -> last trade
    assert mv.market_probability({"yes_bid_dollars": None}) is None
    assert mv.meeting_label("KXFED-27JAN") == "Jan 2027" and mv.meeting_label("weird") == "weird"


def test_parse_meetings_distribution_and_expected():
    ev = [{"event_ticker": "KXFED-27JAN", "markets": [
              _market(3.75, "0.99", "1.00"), _market(4.0, "0.50", "0.52"), _market(4.25, "0.10", "0.12")]},
          {"event_ticker": "KXFED-26DEC", "markets": [
              _market(3.75, "0.99", "1.00"), _market(4.0, "0.05", "0.07"), _market(4.25, "0.30", "0.32")]}]
    for m in ev[0]["markets"]:
        m["close_time"] = "2027-01-27T18:55:00Z"
    ms = mv.parse_meetings(ev)
    assert [m["label"] for m in ms] == ["Dec 2026", "Jan 2027"]     # sorted by date
    jan = next(m for m in ms if m["label"] == "Jan 2027")
    assert np.isclose(sum(q for _, q in jan["dist"]), 1) and all(q >= 0 for _, q in jan["dist"])
    p = dict(jan["dist"])
    assert np.isclose(p[4.0], 0.995 - 0.51) and np.isclose(p[4.25], 0.51 - 0.11)
    assert 3.75 < jan["expected"] < 4.5
    dec = next(m for m in ms if m["label"] == "Dec 2026")       # 4.25 quote above 4.0: made monotone, no negatives
    assert all(q >= -1e-12 for _, q in dec["dist"])


def test_parse_meetings_center_band_and_empty():
    ev = [{"event_ticker": "KXFED-26DEC", "markets": [_market(0.0, "0.99", "1.0"), _market(4.0, "0.5", "0.5"),
                                                      _market(4.25, "0.2", "0.2"), _market(9.0, "0.0", "0.01")]}]
    (m,) = mv.parse_meetings(ev, center=4.0, band=0.5)
    assert min(b for b, _ in m["dist"]) == 4.0
    assert mv.parse_meetings([{"event_ticker": "x", "markets": [_market(4.0, "0.5", "0.5")]}]) == []


# ------------------------------------------------------ macro_vitals_charts
def _ctx(meetings=None, drop=()):
    idx_m = pd.date_range("2018-01-01", periods=108, freq="MS")
    idx_d = pd.bdate_range("2021-01-01", periods=1500)
    idx_q = pd.date_range("2018-01-01", periods=36, freq="QS")
    idx_w = pd.date_range("2021-01-02", periods=300, freq="7D")
    rng = np.random.default_rng(0)
    cols = {}
    for sid in mv.fred_ids():
        if sid in ("A191RL1Q225SBEA", "GDPNOW", "OPHNFB", "GDP", "GSAVE", "GPDI", "A782RC1Q027SBEA",
                "PB0000031Q225SBEA", "PE0000031Q156NBEA", "A006RL1Q225SBEA", "B006RO1Q156NBEA") \
                or sid.startswith(("PRS850", "IEA")):   # IEA*: BEA international transactions, quarterly
            idx = idx_q
        elif sid in ("ICSA", "CCSA", "WALCL", "NFCI"):
            idx = idx_w
        elif sid in ("PAYEMS", "CPIAUCSL", "CPILFESL", "PCEPI", "PCEPILFE", "INDPRO", "RSAFS", "UNRATE", "JTSJOL",
                     "JTSQUR", "JTSJOR", "BOPGSTB", "BOPTEXP", "BOPTIMP", "JTS1000HIR", "JTS1000TSR", "UNEMPLOY", "LNS12300060", "JTSHIR", "MICH", "EXPINF1YR", "TRMMEANCPIM158SFRBCLE", "MEDCPIM158SFRBCLE", "CUSR0000SAH1", "CUSR0000SETA02", "PPIFIS", "PPIFES", "WPSFD49116", "PPIFDG", "PPIFDS", "RSXFS", "RSNSR", "RSFSDP", "RSMVPD", "RSGASS", "NEWORDER", "ANXAVS", "ADXTNO", "HOUST1F", "HOUST5F", "PERMIT1", "PERMIT5", "COMPUTSA",
                     "DPCXRG3M086SBEA", "PCE", "PCEC96", "DPCCRC1M027SBEA", "DPCCRX1M020SBEA", "LA001176M",
                     "LB001176M", "LA001260M", "LB001260M", "PSAVERT") or sid.startswith("IRLT"):
            idx = idx_m
        else:
            idx = idx_d
        cols[sid] = pd.Series(100 + np.cumsum(rng.normal(0, 0.3, len(idx))) + 20, index=idx)
    df = pd.DataFrame(cols)
    if "SGS10Y" not in drop:      # MAS Singapore 10-year, extra committed column (not a FRED id)
        sg = pd.Series(2 + np.cumsum(rng.normal(0, 0.05, len(idx_m))), index=idx_m)
        df = df.join(sg.rename("SGS10Y"), how="outer")
    if "EBP" not in drop:         # Fed excess bond premium, extra committed column (not a FRED id)
        eb = pd.Series(np.cumsum(rng.normal(0, 0.1, len(idx_m))) * 0.2, index=idx_m)
        df = df.join(eb.rename("EBP"), how="outer")
    for sid in drop:
        df[sid] = np.nan
    ev = [{"event_ticker": f"KXFED-{t}", "markets": [_market(s, p, p) for s, p in
          [(3.75, "0.99"), (4.0, "0.8"), (4.25, "0.3"), (4.5, "0.05")]] } for t in ("26DEC", "27JAN", "27MAR")]
    ms = mv.parse_meetings(ev, center=4.0) if meetings is None else meetings
    idx_r = pd.date_range("2018-01-01", periods=106, freq="MS")
    f = rng.normal(150, 80, len(idx_r)).round()
    rev = pd.DataFrame({"first": f, "second": f + rng.normal(-5, 30, len(idx_r)).round()}, index=idx_r)
    rev["third"] = rev["second"] + rng.normal(-5, 30, len(idx_r)).round()
    rev.loc[idx_r[-1], ["second", "third"]] = np.nan
    rev.loc[idx_r[-2], "third"] = np.nan
    rev["rev2_1"], rev["rev3_2"], rev["rev3_1"] = (rev["second"] - rev["first"], rev["third"] - rev["second"],
                                                   rev["third"] - rev["first"])
    census = dh.read_csv(dh.CENSUS_COUNTRY_CSV)
    return mvc.Ctx(df, {i: "live" for i in df.columns}, ms, "", pd.Timestamp("2026-11-29"),
                   revisions=rev, revisions_source="live",
                   census_country=census, census_country_source="csv")


def test_every_chart_builds_with_info():
    ctx = _ctx()
    ctx.fred["DFEDTARU"] = 4.0
    ctx.fred["DFEDTARL"] = 3.75
    for c in mv.CHARTS:
        fig, info = mvc.build(c, ctx)
        assert len(fig.data) >= 1, c.key
        assert info["latest"] and info["source"] and pd.notna(info["as_of"]), c.key


def test_failing_series_raises_nodata_not_silent():
    ctx = _ctx(drop=("T5YIE",))
    chart = next(c for c in mv.CHARTS if c.key == "breakevens")
    with pytest.raises(mvc.NoData):
        mvc.build(chart, ctx)                      # the page catches this and shows a small note
    ok = next(c for c in mv.CHARTS if c.key == "unrate")
    mvc.build(ok, ctx)                             # others unaffected


def test_kalshi_charts_skip_cleanly_without_markets():
    ctx = _ctx(meetings=[])
    ctx.kalshi_error = "Kalshi: down"
    for key in ("kalshi_path", "kalshi_next"):
        chart = next(c for c in mv.CHARTS if c.key == key)
        with pytest.raises(mvc.NoData, match="Kalshi"):
            mvc.build(chart, ctx)


def test_source_line_names_how_data_arrived():
    ctx = _ctx()
    ctx.source["UNRATE"] = "csv"
    chart = next(c for c in mv.CHARTS if c.key == "unrate")
    _, info = mvc.build(chart, ctx)
    assert "UNRATE" in info["source"] and "committed CSV" in info["source"]


# ------------------------------------------------ JOLTS charts (EconVitals 1 Dec 2026 issue)
def test_jolts_charts_have_csv_columns_and_build():
    import pathlib
    head = (pathlib.Path(__file__).resolve().parent.parent / "data" / mv.FRED_CSV).read_text(
        encoding="utf-8").splitlines()[0].split(",")
    ctx = _ctx()
    for key in ("jolts_flows", "openings_per_unemployed", "beveridge", "tightness"):
        c = next(c for c in mv.CHARTS if c.key == key)
        assert c.section == "Labor" and set(c.ids) <= set(head), key
        fig, info = mvc.build(c, ctx)
        assert len(fig.data) >= 1 and info["latest"], key


def test_ratio_and_sd_from_base():
    a = _monthly([10, 12, 14, 16], "2020-01-01")
    b = _monthly([5, 4, 7, 8], "2020-01-01")
    assert mv.ratio(a, b).tolist() == [2.0, 3.0, 2.0, 2.0]
    s = _monthly([1.0, 2.0, 3.0, 5.0], "2020-01-01")
    z = mv.sd_from_base(s, "2020-02-01", "2020-01-01")
    assert z.loc["2020-02-01"] == 0 and np.isclose(z.loc["2020-04-01"], 3.0 / s.std())
    zi = mv.sd_from_base(s, "2020-02-01", "2020-01-01", sign=-1)     # inverted: a rise reads as looser
    assert np.isclose(zi.loc["2020-04-01"], -z.loc["2020-04-01"])


def test_continuing_claims_chart_builds():
    import pathlib
    head = (pathlib.Path(__file__).resolve().parent.parent / "data" / mv.FRED_CSV).read_text(
        encoding="utf-8").splitlines()[0].split(",")
    c = next(c for c in mv.CHARTS if c.key == "claims_continuing")
    assert c.section == "Labor" and "CCSA" in head
    fig, info = mvc.build(c, _ctx())
    assert len(fig.data) >= 1 and info["latest"]


def test_pct_annualised_maths():
    s = _monthly([100.0, 100.5, 101.0, 102.0], "2020-01-01")
    one = mv.pct_annualised(s, 1)
    assert np.isclose(one.iloc[0], ((100.5 / 100.0) ** 12 - 1) * 100)
    three = mv.pct_annualised(s, 3)
    assert len(three) == 1 and np.isclose(three.iloc[0], ((102.0 / 100.0) ** 4 - 1) * 100)


def test_private_payrolls_and_wages_charts_build():
    import pathlib
    head = (pathlib.Path(__file__).resolve().parent.parent / "data" / mv.FRED_CSV).read_text(
        encoding="utf-8").splitlines()[0].split(",")
    for key, sid in (("private_payrolls", "USPRIV"), ("wages_ann", "CES0500000003")):
        c = next(c for c in mv.CHARTS if c.key == key)
        assert c.section == "Labor" and sid in head
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 2 and info["latest"], key


def test_participation_chart_builds():
    import pathlib
    head = (pathlib.Path(__file__).resolve().parent.parent / "data" / mv.FRED_CSV).read_text(
        encoding="utf-8").splitlines()[0].split(",")
    c = next(c for c in mv.CHARTS if c.key == "participation")
    assert c.section == "Labor" and "CIVPART" in head and "LNS11300060" in head
    fig, info = mvc.build(c, _ctx())
    assert len(fig.data) >= 2 and info["latest"]


def test_core_pce_momentum_and_gdp_trend_line():
    c = next(c for c in mv.CHARTS if c.key == "core_pce_ann")
    assert c.section == "Inflation" and c.ids == ("PCEPILFE",)
    fig, info = mvc.build(c, _ctx())
    assert len(fig.data) >= 2 and info["latest"]
    assert "3-month average" in info["latest"]
    g = next(c for c in mv.CHARTS if c.key == "gdp")
    assert g.args["ma"] == 4
    fig, info = mvc.build(g, _ctx())
    assert len(fig.data) == 2 and "4-quarter average" in info["latest"], info["latest"]


def test_real_csv_core_pce_and_gdp_latest():
    """Committed real FRED values: Nov 2026 core PCE annualised ~3.0% (1m) and ~3.7% (3m) after the 23 Dec 2026
    release (October, before that release: ~3.6%), Q3 2026 GDP 4-quarter avg ~2.3%."""
    df = dh.read_csv(mv.FRED_CSV)
    p = df["PCEPILFE"].dropna()
    assert p.index[-1] >= pd.Timestamp("2026-11-01")
    assert 2.8 < mv.pct_annualised(p, 1).iloc[-1] < 3.2 and 3.5 < mv.pct_annualised(p, 3).iloc[-1] < 3.9
    g = df["A191RL1Q225SBEA"].dropna()
    assert 2.0 < g.tail(4).mean() < 2.6


# ------------------------------------- productivity by business cycle (EconVitals 6 Dec 2026 issue)
def test_cycle_growth_maths_and_ongoing_cycle():
    q = pd.Series(100 * 1.01 ** np.arange(12), index=pd.date_range("2000-01-01", periods=12, freq="QS"))
    cyc = mv.cycle_growth(q, ("2000Q1", "2001Q1"))
    assert cyc["label"].tolist() == ["2000-01", "2001-Q4 2002"]
    assert np.allclose(cyc["growth"], (1.01 ** 4 - 1) * 100) and cyc["ongoing"].tolist() == [False, True]
    assert np.isclose(mv.long_run_growth(q), (1.01 ** 4 - 1) * 100)
    assert mv.cycle_growth(q, ("1990Q1", "1995Q1")).empty            # peaks before the data: nothing filled


def test_productivity_cycles_chart_real_csv_matches_published_figures():
    """Committed real FRED OPHNFB: peak-to-peak growth near the published cycle averages (within 0.2 pp)."""
    c = next(c for c in mv.CHARTS if c.key == "productivity_cycles")
    assert c.section == "Growth" and c.ids == ("OPHNFB",) and c.kind == "cycles"
    df = dh.read_csv(mv.FRED_CSV)
    s = df["OPHNFB"].dropna()
    assert s.index[0] <= pd.Timestamp("1947-01-01")                  # full history kept in the CSV
    cyc = mv.cycle_growth(s).set_index("label")["growth"]
    expect = {"1948-53": 3.5, "1953-57": 2.1, "1957-60": 2.2, "1960-69": 2.7, "1969-73": 3.0, "1973-80": 1.4,
              "1980-90": 1.6, "1990-01": 2.1, "2001-07": 2.8, "2007-19": 1.5}
    for lab, v in expect.items():
        assert abs(cyc[lab] - v) <= 0.2, (lab, cyc[lab], v)
    assert abs(cyc.iloc[-1] - 2.2) <= 0.2 and cyc.index[-1].startswith("2019-")
    assert abs(mv.long_run_growth(s) - 2.2) <= 0.1
    ctx = mvc.Ctx(df[["OPHNFB"]], {"OPHNFB": "csv"})
    fig, info = mvc.build(c, ctx)
    assert len(fig.data) == 2 and len(fig.data[0].x) == 11
    assert "average since 1947" in info["latest"] and "OPHNFB" in info["source"]


# ------------------------------------- payroll revisions by year (EconVitals 7 Dec 2026 issue)
_BLS_HTML = """<html><body>
<table id="2026"><thead><tr><th>Month</th><th>Year</th><th>1st</th><th>2nd</th><th>3rd</th>
<th>2nd - 1st</th><th>3rd - 2nd</th><th>3rd - 1st</th><th>n1</th><th>n2</th></tr></thead><tbody>
<tr><td>Jan.</td><td>2026</td><td>130</td><td>126</td><td>160</td><td>-4</td><td>34</td><td>30</td><td>1</td><td>1</td></tr>
<tr><td>Feb.</td><td>2026</td><td>-92</td><td>-133</td><td></td><td>-41</td><td></td><td></td><td>1</td><td>1</td></tr>
<tr><td>Mar.</td><td>2026</td><td>-(A)</td><td>-105 (B)</td><td>NA***</td><td>-(A)</td><td>31(c)</td><td>-(A)</td><td>1</td><td>1</td></tr>
<tr><td>Mean revision</td><td>2026</td><td></td><td></td><td></td><td>-4</td><td>34</td><td>30</td><td>1</td><td>1</td></tr>
</tbody></table></body></html>"""


def test_parse_ces_revisions_footnotes_are_missing_not_zero():
    df = dh.parse_ces_revisions(_BLS_HTML)
    assert list(df.columns) == list(dh.CES_REV_COLS) and len(df) == 3     # mean rows dropped
    assert df.loc["2026-01-01", "rev3_1"] == 30 and df.loc["2026-02-01", "second"] == -133
    assert np.isnan(df.loc["2026-02-01", "third"]) and np.isnan(df.loc["2026-03-01", "first"])
    assert df.loc["2026-03-01", "second"] == -105 and df.loc["2026-03-01", "rev3_2"] == 31
    got = dh.fetch_ces_revisions(get=lambda url, headers=None, timeout=None: FakeResp(_BLS_HTML))
    assert len(got) == 3


def test_ces_revisions_frame_falls_back_to_committed_csv():
    dh.store_clear()

    def boom(*a, **k):
        raise TimeoutError("bls down")
    df, src, errs = dh.ces_revisions_frame(get=boom)
    assert src == "csv" and errs and "committed CSV" in errs[0] and len(df) > 500
    dh.store_clear()


def test_revisions_by_year_maths_and_streaks():
    idx = pd.date_range("2020-01-01", periods=30, freq="MS")
    rev = pd.DataFrame({"rev3_1": [10.0, -30.0] * 15}, index=idx)
    rev.iloc[5, 0] = np.nan                                            # a missing month is skipped, not zero
    emp = pd.Series(np.r_[[100.0] * 12, [200.0] * 12, [400.0] * 6], index=idx)
    yr = mv.revisions_by_year(rev, emp)
    assert yr.loc[2020, "n"] == 11 and np.isclose(yr.loc[2020, "abs"], (10 * 6 + 30 * 5) / 11)
    assert np.isclose(yr.loc[2021, "net"], -10) and np.isclose(yr.loc[2021, "abs_scaled"], 20 * 400 / 200)
    assert np.isclose(yr.loc[2022, "abs_pct"], 20 / 400 * 100)
    net = pd.Series([1.0, -1, -2, 3, -1, -1, -1])
    assert mv.sign_streak(net) == (3, -1) and mv.longest_streak(net.iloc[:-3], -1) == 2


def test_payroll_revision_size_chart_builds():
    c = next(c for c in mv.CHARTS if c.key == "payroll_revision_size")
    assert c.section == "Labor" and c.kind == "revisions" and c.ids == ("PAYEMS",)
    fig, info = mvc.build(c, _ctx())
    assert len(fig.data) == 2 and len(fig.data[0].x) == 9 and "today's jobs" in info["latest"]
    assert "BLS CES revisions" in info["source"] and "PAYEMS" in info["source"]


def test_payroll_revision_direction_chart_builds():
    c = next(c for c in mv.CHARTS if c.key == "payroll_revision_direction")
    assert c.section == "Labor" and c.kind == "revisions"
    fig, info = mvc.build(c, _ctx())
    assert len(fig.data) >= 1 and "in a row" in info["latest"] and "BLS CES revisions" in info["source"]


def test_revision_charts_skip_cleanly_without_bls_data():
    ctx = _ctx()
    ctx.revisions = None
    for key in ("payroll_revision_size", "payroll_revision_direction"):
        with pytest.raises(mvc.NoData, match="BLS"):
            mvc.build(next(c for c in mv.CHARTS if c.key == key), ctx)


def test_payroll_revisions_real_csv_match_published_figures():
    """Committed real BLS table + FRED PAYEMS: 2026 average absolute first-to-third revision about 40k
    (~0.025% of ~159M jobs, i.e. the same height as ~34k on 2005's ~134M jobs); net revisions negative
    every year 2022-2026, a run not seen since 1979; the Nov 2026 report revised Oct and Sep by -78k."""
    rev = dh.read_csv(dh.CES_REV_CSV)
    assert rev.index[0] == pd.Timestamp("1979-01-01")
    df = dh.read_csv(mv.FRED_CSV)
    emp = df["PAYEMS"].dropna()
    assert emp.index[0] <= pd.Timestamp("1979-01-01")               # full PAYEMS history kept in the CSV
    yr = mv.revisions_by_year(rev, emp)
    assert abs(yr.loc[2026, "abs"] - 40) <= 1.5 and abs(yr.loc[2026, "emp"] / 1000 - 159) <= 1.5
    assert abs(yr.loc[2005, "emp"] / 1000 - 134) <= 1.5
    assert abs(yr.loc[2026, "abs"] * yr.loc[2005, "emp"] / yr.loc[2026, "emp"] - 34) <= 1.5
    assert (yr.loc[2022:2026, "net"] < 0).all() and mv.sign_streak(yr["net"]) == (5, -1)
    assert mv.longest_streak(yr["net"].loc[:2021], -1) < 5
    r = rev.loc["2026-10-01", "rev2_1"] + rev.loc["2026-09-01", "rev3_2"]
    assert r == -78
    ctx = mvc.Ctx(df[["PAYEMS"]], {"PAYEMS": "csv"}, revisions=rev, revisions_source="csv")
    for key in ("payroll_revision_size", "payroll_revision_direction"):
        fig, info = mvc.build(next(c for c in mv.CHARTS if c.key == key), ctx)
        assert len(fig.data[0].x) == 48 and "-78k combined" in info["latest"], key
        assert "committed CSV" in info["source"]


# ------------------------- 9 Dec 2026 catch-up: revised Q3 productivity release and October trade report
def test_productivity_and_trade_charts_registered_once_and_build():
    keys = ("productivity_q", "ulc_q", "comp_q", "hours_q", "trade_balance", "trade_flows")
    by = {c.key: c for c in mv.CHARTS}
    assert [by[k].section for k in keys] == ["Growth"] * 4 + ["Dollar & global"] * 2
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # no other chart reads these series (page-wide de-duplication)
    # (BOPGSTB is also read by trade_deficit_gdp, a different measure: the deficit as a share of GDP)
    for k in keys:
        for sid in by[k].ids:
            assert [c.key for c in mv.CHARTS if sid in c.ids] == ([k, "trade_deficit_gdp"] if sid == "BOPGSTB" else [k])
    for k in keys:
        fig, info = mvc.build(by[k], _ctx())
        assert len(fig.data) >= 2 and info["latest"], k


def test_real_csv_q3_productivity_and_october_trade_match_the_release():
    """Committed real FRED values: Q3 2026 productivity +4.9% (2.4% over four quarters), unit labour costs -2.0%
    (1.8%), hourly compensation +2.8% (4.2%), hours 0.0% (0.2%); October trade deficit $120.3bn."""
    df = dh.read_csv(mv.FRED_CSV)
    last = lambda sid: float(df[sid].dropna().iloc[-1])  # noqa: E731
    assert (last("PRS85006092"), last("PRS85006091")) == (4.9, 2.4)
    assert (last("PRS85006112"), last("PRS85006111")) == (-2.0, 1.8)
    assert (last("PRS85006102"), last("PRS85006101")) == (2.8, 4.2)
    assert (last("PRS85006032"), last("PRS85006031")) == (0.0, 0.2)
    assert df["PRS85006092"].dropna().index[-1] == pd.Timestamp("2026-07-01")
    assert abs(last("BOPGSTB") / 1000 + 120.3) < 0.1 and df["BOPGSTB"].dropna().index[-1] == pd.Timestamp("2026-10-01")
    by = {c.key: c for c in mv.CHARTS}
    import dataclasses
    real = dataclasses.replace(_ctx(), fred=df, source={i: "csv" for i in df.columns})
    _, info = mvc.build(by["productivity_q"], real)
    assert "Q3 2026" in info["latest"] and "4.90%" in info["latest"] and "2.40%" in info["latest"], info["latest"]
    _, info = mvc.build(by["trade_balance"], real)
    assert "-$120.3bn" in info["latest"]
    s = df["BOPTIMP"].dropna()
    assert 30 < (s.iloc[-1] / s.iloc[-13] - 1) * 100 < 36           # imports ~+33% y/y


# ------------------------- 9 Dec 2026 EconVitals Morning Note: US goods imports by trading partner
def _census_country_ctx():
    cc, src, _ = dh.census_country_imports_frame(live=False)
    return cc, mvc.Ctx(pd.DataFrame(), {}, [], "", None, census_country=cc, census_country_source=src)


def test_imports_by_country_chart_registered_once_and_builds():
    by = {c.key: c for c in mv.CHARTS}
    c = by["imports_by_country_2y"]
    assert c.section == "Dollar & global" and c.kind == "country_change"
    assert c.args == {"years_apart": 2, "min_abs_bn": 5.0, "always": ("Singapore",)}
    assert len({x.key for x in mv.CHARTS}) == len(mv.CHARTS) and len({x.title for x in mv.CHARTS}) == len(mv.CHARTS)
    assert sum(x.kind == "country_change" for x in mv.CHARTS) == 1
    cc, ctx = _census_country_ctx()
    fig, info = mvc.build(c, ctx)
    assert len(fig.data) >= 1 and info["latest"] and "Census" in info["source"]


def test_imports_by_country_real_csv_matches_published_two_year_changes():
    """Committed real Census values: 12 months to Oct 2026 vs 12 months to Oct 2024. All countries +$492bn,
    from $3,207bn to $3,699bn; 19 partners moved by $5bn or more: Taiwan +182, Vietnam +145, Mexico +137,
    Thailand +79, South Korea +41, Malaysia +35, India +16, Philippines +15, France +13, Venezuela +8,
    Indonesia +7, Cambodia +6, Chile +6, Italy +5, Brazil -5, Netherlands -8, Canada -12, Ireland -40,
    China -145 ($bn, rounded)."""
    cc, ctx = _census_country_ctx()
    ch = mv.imports_change_by_country(cc, 2)
    assert ch.attrs["end"] == pd.Timestamp("2026-10-01") and ch.attrs["base"] == pd.Timestamp("2024-10-01")
    assert round(ch.attrs["world_then"]) == 3207 and round(ch.attrs["world_now"]) == 3699
    assert round(ch.attrs["world_now"] - ch.attrs["world_then"]) == 492
    sel = ch[ch["change"].abs() >= 5.0]
    got = [(n, int(round(v))) for n, v in zip(sel["country"], sel["change"])]
    assert got == [("Taiwan", 182), ("Vietnam", 145), ("Mexico", 137), ("Thailand", 79), ("South Korea", 41),
                   ("Malaysia", 35), ("India", 16), ("Philippines", 15), ("France", 13), ("Venezuela", 8),
                   ("Indonesia", 7), ("Cambodia", 6), ("Chile", 6), ("Italy", 5), ("Brazil", -5),
                   ("Netherlands", -8), ("Canada", -12), ("Ireland", -40), ("China", -145)]
    assert not sel["code"].str.startswith("00").any()          # no areas / special groups
    c = next(x for x in mv.CHARTS if x.key == "imports_by_country_2y")
    fig, info = mvc.build(c, ctx)
    bar = fig.data[0]
    assert bar.orientation == "h" and len(bar.y) == 20 and bar.y[-1] == "Taiwan" and bar.y[0] == "China"
    assert "Singapore (always shown)" in list(bar.y)
    assert "+$492bn (+15.3%)" in info["latest"] and "Taiwan +$182bn" in info["latest"]
    assert "China −$145bn" in info["latest"]


def test_imports_by_country_chart_skips_cleanly_without_census_data():
    c = next(x for x in mv.CHARTS if x.key == "imports_by_country_2y")
    ctx = mvc.Ctx(pd.DataFrame(), {}, [], "", None)
    with pytest.raises(mvc.NoData):
        mvc.build(c, ctx)


def test_census_country_frame_falls_back_to_committed_csv():
    def boom(*a, **k):
        raise ConnectionError("census down")
    df, src, errs = dh.census_country_imports_frame(get=boom)
    assert src == "csv" and len(df) >= 36 and errs


def _mini_census_xlsx() -> bytes:
    """A tiny country.xlsx: world NSA and South Korea for 2026, months after March not yet published (0)."""
    import io
    import zipfile
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings = ["year", "CTY_CODE", "CTYNAME", "IJAN", "IFEB", "IMAR", "IAPR", "IMAY", "IJUN", "IJUL", "IAUG",
               "ISEP", "IOCT", "INOV", "IDEC", "0015", "World, Not Seasonally Adjusted", "5800", "Korea, South"]
    sst = f'<sst xmlns="{ns}">' + "".join(f"<si><t>{x}</t></si>" for x in strings) + "</sst>"
    cols = "ABCDEFGHIJKLMNO"

    def shared(col, row, text):
        return f'<c r="{col}{row}" t="s"><v>{strings.index(text)}</v></c>'

    def num(col, row, v):
        return f'<c r="{col}{row}"><v>{v}</v></c>'
    head = '<row r="1">' + "".join(shared(cols[i], 1, strings[i]) for i in range(15)) + "</row>"
    rows = [head]
    for n, (code, name, vals) in enumerate([("0015", "World, Not Seasonally Adjusted", [10, 11, 12]),
                                            ("5800", "Korea, South", [1, 2, 3])], start=2):
        cells = num("A", n, 2026) + shared("B", n, code) + shared("C", n, name)
        cells += "".join(num(cols[3 + i], n, v) for i, v in enumerate(list(vals) + [0] * 9))
        rows.append(f'<row r="{n}">{cells}</row>')
    sheet = f'<worksheet xmlns="{ns}"><sheetData>' + "".join(rows) + "</sheetData></worksheet>"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/sharedStrings.xml", sst)
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    return buf.getvalue()


def test_parse_census_country_xlsx_drops_unpublished_months():
    df = dh.parse_census_country_imports(_mini_census_xlsx())
    assert list(df.index) == list(pd.date_range("2026-01-01", periods=3, freq="MS"))
    assert df["0015|World, Not Seasonally Adjusted"].tolist() == [10, 11, 12]
    assert df["5800|Korea, South"].tolist() == [1, 2, 3]
    assert mv.imports_change_by_country(df).empty          # too short for two 12-month windows
    cols, names = mv.census_split_columns(df)
    assert names["5800"] == "South Korea"


# ------------------------------------------- 10 Dec 2026: Singapore in the APAC-related Macro Vitals charts
def test_singapore_always_shown_on_imports_by_country_chart():
    cc, ctx = _census_country_ctx()
    ch = mv.imports_change_by_country(cc, 2)
    sg = ch[ch["country"] == "Singapore"].iloc[0]
    assert abs(sg["change"] - (-4.75)) < 0.01                  # committed Census: under the $5bn threshold
    c = next(x for x in mv.CHARTS if x.key == "imports_by_country_2y")
    fig, info = mvc.build(c, ctx)
    y = list(fig.data[0].y)
    assert "Singapore (always shown)" in y
    assert y.index("Singapore (always shown)") == y.index("Brazil") + 1   # in change order (-4.8 before -5)
    assert "Singapore −$4.8bn (always shown" in info["latest"]
    shapes = list(fig.data[0].marker.pattern.shape)
    assert shapes[y.index("Singapore (always shown)")] == "/" and shapes.count("/") == 1


def test_g10_chart_includes_singapore_10y_from_mas():
    c = next(x for x in mv.CHARTS if x.key == "g10")
    assert ("SGS10Y", "Singapore") in c.args["series"] and "SGS10Y" not in c.ids   # not a FRED id
    assert "SGS10Y" in mv.EXTRA_CSV_COLS
    df = dh.read_csv(mv.FRED_CSV)
    s = df["SGS10Y"].dropna()
    assert s.index[-1] >= pd.Timestamp("2026-10-01") and 0 < s.iloc[-1] < 6
    ids = tuple(mv.fred_ids())
    frame, src, _ = dh.fred_frame(ids, mv.FRED_CSV, live=False, extra_csv_cols=mv.EXTRA_CSV_COLS)
    assert "SGS10Y" in frame.columns and src["SGS10Y"] == "csv"
    fig, info = mvc.build(c, mvc.Ctx(frame, src, [], "", None))
    assert "Singapore" in [t.name for t in fig.data] and "MAS" in info["source"]


def test_cpi_momentum_charts_build():
    for key, sid in (("core_cpi_ann", "CPILFESL"), ("headline_cpi_ann", "CPIAUCSL"),
                     ("shelter_cpi_ann", "CUSR0000SAH1"), ("used_cars_cpi_ann", "CUSR0000SETA02")):
        c = next(c for c in mv.CHARTS if c.key == key)
        assert c.section == "Inflation" and c.ids == (sid,)
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 2 and "3-month average" in info["latest"]
    # each series is read by exactly one chart except the existing y/y CPI chart (different measure)
    for sid in ("CUSR0000SAH1", "CUSR0000SETA02"):
        assert sum(sid in c.ids for c in mv.CHARTS) == 1


def test_real_csv_nov_2026_cpi_latest():
    """Committed real FRED values match the 10 Dec 2026 release: core +0.24% m/m (3.0% ann., 3m 3.6%), headline
    -0.08% m/m (-1.0% ann., 3m 3.7%), shelter 5.0% ann., used cars -17.3% ann."""
    df = dh.read_csv(mv.FRED_CSV)
    def a(sid, m):
        return mv.pct_annualised(df[sid].dropna(), m).iloc[-1]
    assert df["CPILFESL"].dropna().index[-1] >= pd.Timestamp("2026-11-01")
    assert 2.8 < a("CPILFESL", 1) < 3.2 and 3.4 < a("CPILFESL", 3) < 3.8
    assert -1.2 < a("CPIAUCSL", 1) < -0.8 and 3.5 < a("CPIAUCSL", 3) < 3.9
    assert 4.8 < a("CUSR0000SAH1", 1) < 5.2
    assert -17.6 < a("CUSR0000SETA02", 1) < -17.0


def test_corporate_cashflow_and_financing_surplus_charts_build_and_match_z1():
    """Synthetic data: both charts build. Committed real Z.1 values: Q3 2026 cash flow ~$4,738bn, capex ~$4,168bn."""
    real = mvc.Ctx(fred=dh.read_csv(mv.FRED_CSV), source={})
    for key, text in (("corp_cashflow_capex", "Cash flow $4,738bn, capital spending $4,168bn"),
                      ("corp_financing_surplus", "12.5% of capital spending")):
        c = next(c for c in mv.CHARTS if c.key == key)
        assert c.section == "Growth" and all(i in real.fred.columns for i in c.ids)
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 2 and info["latest"]
        fig, info = mvc.build(c, real)
        assert text in info["latest"], info["latest"]
        assert str(info["as_of"].date()) == "2026-07-01"


def test_trade_deficit_and_saving_investment_share_of_gdp_charts_build():
    """Synthetic data: both build. Committed real FRED values: Q3 2026 trade deficit ~3.6% of GDP, saving ~18.3%,
    investment ~22.2%."""
    real = mvc.Ctx(fred=dh.read_csv(mv.FRED_CSV), source={})
    for key, section, texts in (
            ("trade_deficit_gdp", "Dollar & global", ("Trade deficit 3.6% of GDP",)),
            ("saving_investment_gdp", "Growth", ("Gross saving 18.4% of GDP", "Gross domestic investment 22.2% of GDP"))):
        c = next(c for c in mv.CHARTS if c.key == key)
        assert c.section == section and all(i in real.fred.columns for i in c.ids)
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 1 and info["latest"]
        fig, info = mvc.build(c, real)
        for text in texts:
            assert text in info["latest"], info["latest"]
        assert str(info["as_of"].date()) == "2026-07-01"


# ------------------------------------------- 15 Dec 2026: EconVitals Monthly Risk Monitor charts
def test_risk_monitor_charts_build():
    for key, kind in (("ebp", "lines"), ("repo_iorb", "spread_bp"), ("termprem", "lines")):
        c = next(x for x in mv.CHARTS if x.key == key)
        assert c.section == "Liquidity & financial conditions" and c.kind == kind
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 1 and info["latest"] and info["source"]
    assert "EBP" in mv.EXTRA_CSV_COLS and "EBP" not in mv.fred_ids()
    assert {"SOFR", "IORB", "THREEFYTP10"} <= set(mv.fred_ids())


def test_risk_monitor_committed_values_match_briefing():
    df = dh.read_csv(mv.FRED_CSV)
    ebp = df["EBP"].dropna()
    assert abs(ebp.loc["2026-10-01"] - (-0.26)) < 0.006 and abs(ebp.loc["2026-11-01"] - (-0.07)) < 0.006
    d = ((df["SOFR"] - df["IORB"]) * 100).dropna()
    assert d.loc["2026-11-10"] == -1 or abs(d.loc["2026-11-10"] + 1) < 0.51
    assert abs(d.loc["2026-12-11"] + 2) < 0.51
    ids = tuple(mv.fred_ids())
    frame, src, _ = dh.fred_frame(ids, mv.FRED_CSV, live=False, extra_csv_cols=mv.EXTRA_CSV_COLS)
    # The "latest" captions follow the newest committed observation, which moves with every daily-data
    # commit (e.g. SOFR minus IORB went from -2 bp on 11 Dec 2026 to -1 bp on 14 Dec 2026). So check each
    # caption against the committed CSV's own latest value and date, plus a plausible range.
    c = next(x for x in mv.CHARTS if x.key == "ebp")
    fig, info = mvc.build(c, mvc.Ctx(frame, src, [], "", None))
    assert "Federal Reserve Board" in info["source"]
    assert ebp.index[-1] >= pd.Timestamp("2026-11-01") and -3 < ebp.iloc[-1] < 3
    assert info["latest"] == f"Excess bond premium {ebp.iloc[-1]:.2f} pp ({ebp.index[-1]:%b %Y})", info["latest"]
    assert pd.Timestamp(info["as_of"]) == ebp.index[-1]
    c = next(x for x in mv.CHARTS if x.key == "repo_iorb")
    fig, info = mvc.build(c, mvc.Ctx(frame, src, [], "", None))
    assert d.index[-1] >= pd.Timestamp("2026-12-11") and -50 < d.iloc[-1] < 100   # bp
    assert info["latest"] == f"SOFR minus IORB {d.iloc[-1]:+.0f} bp ({d.index[-1]:%d %b %Y})", info["latest"]
    assert pd.Timestamp(info["as_of"]) == d.index[-1]


# ------------------------------------------- 15 Dec 2026: EconVitals PPI release charts
def test_ppi_charts_build():
    for key, kind, ids in (("ppi_fd_ann", "bars", ("PPIFIS",)), ("ppi_core_ann", "bars", ("PPIFES",)),
                           ("ppi_trade_ann", "bars", ("WPSFD49116",)),
                           ("ppi_gs_ann", "bars_pair", ("PPIFDG", "PPIFDS"))):
        c = next(x for x in mv.CHARTS if x.key == key)
        assert c.section == "Inflation" and c.kind == kind and c.ids == ids
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 2 and info["latest"] and info["source"]
    for sid in ("PPIFIS", "PPIFES", "WPSFD49116", "PPIFDG", "PPIFDS"):
        assert sum(sid in c.ids for c in mv.CHARTS) == 1


def test_ppi_committed_csv_has_series():
    df = dh.read_csv(mv.FRED_CSV)
    for sid in ("PPIFIS", "PPIFES", "WPSFD49116", "PPIFDG", "PPIFDS"):
        assert sid in df.columns and df[sid].dropna().index[-1] >= pd.Timestamp("2026-10-01")


# ------------------------------------- 16 Dec 2026: US vs other advanced economies employment ratios
def test_epop_compare_charts_build():
    for key, group, start in (("epop_15plus_intl", "15plus", 1975), ("epop_women_2554_intl", "w2554", 1994)):
        c = next(x for x in mv.CHARTS if x.key == key)
        assert c.section == "Labor" and c.kind == "epop_compare" and c.ids == ()
        assert c.args == {"group": group, "start": start}
        fig, info = mvc.build(c, _ctx())
        assert [t.type for t in fig.data] == ["bar", "scatter", "scatter"]
        assert [t.name for t in fig.data[1:]] == ["United States", "Other advanced economies"]
        assert min(fig.data[1].x) == start and info["latest"] and "OECD" in info["source"]
        assert info["as_of"] == pd.Timestamp("2025-12-31")
    assert len({x.key for x in mv.CHARTS}) == len(mv.CHARTS) and len({x.title for x in mv.CHARTS}) == len(mv.CHARTS)
    # neither comparison is drawn anywhere else on the Macro Vitals part
    assert sum(x.kind == "epop_compare" for x in mv.CHARTS) == 2


def test_epop_compare_committed_values_match_briefing_2025():
    """OECD LFS rebuild (tools/build_oecd_epop_compare.py). 2025 figures in the 16 Dec 2026 EconVitals note:
    ages 15+: US 59.7% (60.1% a year earlier), other advanced economies 60.3% (60.1%);
    women 25-54: US 75.0% (75.2%), other advanced economies 78.5% (78.0%)."""
    d = pd.read_csv(dh.DATA_DIR / mv.EPOP_COMPARE_CSV).set_index("year")
    assert d.index.min() <= 1975 and d.index.max() >= 2025
    r = lambda col, y: round(float(d.loc[y, col]), 1)
    assert (r("us_15plus", 2025), r("us_15plus", 2024)) == (59.7, 60.1)
    assert (r("oae_15plus", 2025), r("oae_15plus", 2024)) == (60.2, 60.1)   # note: 60.3 (rebuild 60.23)
    assert (r("us_w2554", 2025), r("us_w2554", 2024)) == (75.0, 75.2)
    assert (r("oae_w2554", 2025), r("oae_w2554", 2024)) == (78.5, 78.0)
    assert (d.loc[2000:, "n_w2554"] == 24).all() and (d.loc[2000:, "n_15plus"] == 24).all()
    c = next(x for x in mv.CHARTS if x.key == "epop_15plus_intl")
    _, info = mvc.build(c, _ctx())
    assert "US 59.7% (60.1% in 2024)" in info["latest"] and "other advanced economies 60.2%" in info["latest"]
    c = next(x for x in mv.CHARTS if x.key == "epop_women_2554_intl")
    _, info = mvc.build(c, _ctx())
    assert "US 75.0% (75.2% in 2024)" in info["latest"] and "other advanced economies 78.5% (78.0% in 2024)" in info["latest"]


def test_epop_compare_skips_cleanly_without_data():
    c = next(x for x in mv.CHARTS if x.key == "epop_15plus_intl")
    ctx = _ctx()
    ctx.epop_compare = pd.DataFrame()
    with pytest.raises(mvc.NoData):
        mvc.build(c, ctx)


def test_epop_compare_builder_standardises_and_chain_links():
    """Synthetic OECD-style table: two countries, hand-checkable standardisation and chain-link."""
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("b", Path(__file__).resolve().parent.parent / "tools" / "build_oecd_epop_compare.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    rows = []

    def add(c, sex, age, emp, pop, y):
        rows.append({"REF_AREA": c, "SEX": sex, "AGE": age, "LABOUR_FORCE_STATUS": "EMP", "TIME_PERIOD": str(y), "OBS_VALUE": emp})
        rows.append({"REF_AREA": c, "SEX": sex, "AGE": age, "LABOUR_FORCE_STATUS": "POP", "TIME_PERIOD": str(y), "OBS_VALUE": pop})

    # US women: band rates 50% and 100%? use simple: US weights 3:1 across 25-29 and the rest
    for y in (1993, 1994):
        add("USA", "F", "Y25T29", 50, 300, y)
        for a in b.W_BANDS[1:]:
            add("USA", "F", a, 80, 20, y)
        add("USA", "F", "Y25T54", 50 + 400, 300 + 100, y)
        # country A: band rates 40% (25-29) and 90% (others); reports both years
        add("JPN", "F", "Y25T29", 40, 100, y)
        for a in b.W_BANDS[1:]:
            add("JPN", "F", a, 90, 100, y)
        add("JPN", "F", "Y25T54", 40 + 450, 100 + 500, y)
    # country B reports only 1994, at a higher level
    add("DEU", "F", "Y25T29", 44, 100, 1994)
    for a in b.W_BANDS[1:]:
        add("DEU", "F", a, 99, 100, 1994)
    add("DEU", "F", "Y25T54", 44 + 495, 600, 1994)
    L = b.LFS(pd.DataFrame(rows))
    a_rate = b.adj_women(L, "JPN", 1994)
    assert abs(a_rate - (300 * 0.40 + 100 * 0.90) / 400 * 100) < 1e-9
    b_rate = b.adj_women(L, "DEU", 1994)
    years = [1993, 1994]
    S = {c: {y: np.nan for y in years} for c in b.ADV}
    P = {c: {y: np.nan for y in years} for c in b.ADV}
    S["JPN"] = {1993: a_rate, 1994: a_rate}
    S["DEU"] = {1994: b_rate}
    P["JPN"] = {1993: 600.0, 1994: 600.0}
    P["DEU"] = {1994: 600.0}
    out, n = b.aggregate(S, P, years, 1994)
    # 1994 average of A and B; 1993 chain-linked on A alone keeps A's (flat) rate, not a jump from B joining
    assert abs(out[1994] - (a_rate + b_rate) / 2) < 1e-9
    # 1993 is chain-linked on A alone: the 1994 average scaled by A's change (flat here), so B joining causes no jump
    assert abs(out[1993] - out[1994]) < 1e-9
    assert n[1993] == 1 and n[1994] == 2


# ------------------------------------- 16 Dec 2026: EconVitals retail sales release charts
RETAIL_NEW = (("retail_momentum", "bars", ("RSAFS",)), ("retail_ex_food_momentum", "bars", ("RSXFS",)),
              ("retail_categories_yoy", "yoy", ("RSNSR", "RSFSDP", "RSMVPD", "RSGASS")))


def test_retail_sales_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    for key, kind, ids in RETAIL_NEW:
        c = by[key]
        assert c.section == "Growth" and c.kind == kind and c.ids == ids
        fig, info = mvc.build(c, _ctx())
        assert len(fig.data) >= 2 and info["latest"] and info["source"], key
    assert [t.type for t in mvc.build(by["retail_momentum"], _ctx())[0].data] == ["bar", "scatter"]
    assert [t.type for t in mvc.build(by["retail_ex_food_momentum"], _ctx())[0].data] == ["bar", "scatter"]
    assert sum(t.name in {lab for _, lab in by["retail_categories_yoy"].args["series"]}
               for t in mvc.build(by["retail_categories_yoy"], _ctx())[0].data) == 4
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # page-wide de-duplication: the category series are drawn only here; RSAFS is shared only with the
    # existing 12-month-change chart (a different measure: y/y, not annualised monthly momentum)
    for sid in ("RSXFS", "RSNSR", "RSFSDP", "RSMVPD", "RSGASS"):
        assert sum(sid in c.ids for c in mv.CHARTS) == 1, sid
    assert sorted(c.key for c in mv.CHARTS if "RSAFS" in c.ids) == ["retail", "retail_momentum"]


def test_retail_sales_committed_values_match_november_release():
    """Committed real FRED values, November 2026: RSAFS 1-month annualised +0.07% (plain m/m +0.01%), 3-month
    annualised 4.5% (10.7% in October, 2.5% a year earlier), 6.2% y/y; RSXFS 1-month annualised -1.3%, 3-month
    3.8% (2.6% a year earlier); y/y nonstore 11.7%, food services 7.8%, motor vehicles 0.9%, gasoline 19.5%."""
    df = dh.read_csv(mv.FRED_CSV)
    nov = pd.Timestamp("2026-11-01")
    for sid in ("RSAFS", "RSXFS", "RSNSR", "RSFSDP", "RSMVPD", "RSGASS"):
        assert df[sid].dropna().index[-1] == nov, sid
    r = lambda x: round(float(x), 1)  # noqa: E731
    a1 = lambda sid: mv.pct_annualised(df[sid], 1)  # noqa: E731
    a3 = lambda sid: mv.pct_annualised(df[sid], 3)  # noqa: E731
    assert r(a1("RSAFS").loc[nov]) == 0.1 and r((df["RSAFS"].dropna().pct_change() * 100).loc[nov]) == 0.0
    assert (r(a3("RSAFS").loc[nov]), r(a3("RSAFS").loc["2026-10-01"]), r(a3("RSAFS").loc["2025-11-01"])) == (4.5, 10.7, 2.5)
    assert r(mv.yoy(df["RSAFS"]).loc[nov]) == 6.2
    assert (r(a1("RSXFS").loc[nov]), r(a3("RSXFS").loc[nov]), r(a3("RSXFS").loc["2025-11-01"])) == (-1.3, 3.8, 2.6)
    assert tuple(r(mv.yoy(df[s]).loc[nov]) for s in ("RSNSR", "RSFSDP", "RSMVPD", "RSGASS")) == (11.7, 7.8, 0.9, 19.5)
    by = {c.key: c for c in mv.CHARTS}
    real = mvc.Ctx(df, {i: "csv" for i in df.columns})
    _, info = mvc.build(by["retail_momentum"], real)
    assert "0.07%" in info["latest"] and "4.52%" in info["latest"] and "Nov 2026" in info["latest"], info["latest"]
    _, info = mvc.build(by["retail_ex_food_momentum"], real)
    assert "-1.30%" in info["latest"] and "3.77%" in info["latest"], info["latest"]
    _, info = mvc.build(by["retail_categories_yoy"], real)
    for txt in ("Nonstore (online) 11.7%", "Food services and drinking places 7.8%", "Motor vehicles and parts 0.9%",
                "Gasoline stations 19.5%"):
        assert txt in info["latest"], info["latest"]


# ------------------------------------- 17 Dec 2026: EconVitals residential construction release charts
HOUSING_NEW = (("starts_by_type", ("HOUST1F", "HOUST5F")), ("permits_by_type", ("PERMIT1", "PERMIT5")),
               ("completions", ("COMPUTSA",)))


def test_housing_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    for key, ids in HOUSING_NEW:
        c = by[key]
        assert c.section == "Growth" and c.kind == "lines" and c.ids == ids
        fig, info = mvc.build(c, _ctx())
        names = [t.name for t in fig.data]
        assert all(lab in names for _, lab in c.args["series"]), (key, names)
        assert info["latest"] and info["source"], key
    assert "3-period avg" in [t.name for t in mvc.build(by["completions"], _ctx())[0].data]   # 3-month average
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # page-wide de-duplication: each housing series is drawn by exactly one Macro Vitals chart, and the
    # totals HOUST / PERMIT stay on the Daily Shot page (its starts and permits charts), not here
    for sid in ("HOUST1F", "HOUST5F", "PERMIT1", "PERMIT5", "COMPUTSA"):
        assert sum(sid in c.ids for c in mv.CHARTS) == 1, sid
    assert not any(sid in c.ids for c in mv.CHARTS for sid in ("HOUST", "PERMIT"))


def test_housing_committed_values_match_november_release():
    """Committed real FRED housing series reach at least Nov 2026 with sensible SAAR magnitudes
    (allowing for routine Census monthly revisions such as PERMIT1 743 -> 752)."""
    df = dh.read_csv(mv.FRED_CSV)
    nov, ya = pd.Timestamp("2026-11-01"), pd.Timestamp("2025-11-01")
    want = {"HOUST1F": (786, 929), "HOUST5F": (389, 375), "PERMIT1": (752, 908), "PERMIT5": (396, 448),
            "COMPUTSA": (1109, 1443)}
    for sid, (a, b) in want.items():
        x = df[sid].dropna()
        assert x.index[-1] >= nov, sid
        assert abs(float(x.loc[nov]) - a) <= max(15.0, 0.05 * a), (sid, x.loc[nov], a)
        assert abs(float(x.loc[ya]) - b) <= max(15.0, 0.05 * b), (sid, x.loc[ya], b)
    by = {c.key: c for c in mv.CHARTS}
    real = mvc.Ctx(df, {i: "csv" for i in df.columns})
    for key, labels in (("starts_by_type", ("Single-family", "Multifamily (5+ units)")),
                        ("permits_by_type", ("Single-family", "Multifamily (5+ units)")),
                        ("completions", ("Completions",))):
        _, info = mvc.build(by[key], real)
        assert info["as_of"] >= nov, (key, info["as_of"])
        for lbl in labels:
            assert lbl in info["latest"], (key, info["latest"])


# ------------------------------------- 18 Dec 2026: EconVitals scanner grocery price charts
GROCERY_NEW = ("grocery_cpi_vs_scanner", "scanner_adjusted_macro")


def test_grocery_scanner_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    g, m = by["grocery_cpi_vs_scanner"], by["scanner_adjusted_macro"]
    assert g.section == m.section == "Inflation"
    assert g.kind == "grocery_scanner" and m.kind == "scanner_macro"
    assert m.ids == ("CPIAUCNS", "CPILFENS", "GDPC1")
    assert g.kind in mvc.KINDS and m.kind in mvc.KINDS
    df = dh.read_csv(mv.FRED_CSV)
    ctx = mvc.Ctx(df, {i: "csv" for i in df.columns})
    for c in (g, m):
        fig, info = mvc.build(c, ctx)
        assert [t.type for t in fig.data] == ["bar", "bar"], c.key
        assert info["latest"] and info["source"], c.key
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    assert sum(c.key in GROCERY_NEW for c in mv.CHARTS) == 2


def test_grocery_scanner_committed_values_match_november_2026():
    """Two years to November 2026, average yearly change. Groceries (food at home): CPI 2.5%, RESET CPI-Emulating
    scanner index 1.2%. Lettuce 8.7% vs 2.6%, tomatoes 10.6% vs 4.8%, candy 7.5% vs 0.1%; beef cuts 8.7-10.0% in
    the CPI vs 3.9-5.6% in scanner data. With scanner groceries: core CPI unchanged (2.76%), headline CPI 3.20% ->
    3.10%, real GDP (two years to Q3 2026) 2.45% -> 2.55%."""
    reset, bls = mv.reset_grocery_frame(), mv.bls_grocery_frame()
    assert not reset.empty and not bls.empty
    t = mv.grocery_scanner_table(reset, bls, 2).set_index("code")
    assert t.attrs["end"] == pd.Timestamp("2026-11-01") and t.attrs["start"] == pd.Timestamp("2024-11-01")
    r1 = lambda x: round(float(x), 1)  # noqa: E731
    assert (r1(t.at["F11", "cpi"]), r1(t.at["F11", "scanner"])) == (2.5, 1.2)
    assert (r1(t.at["FL021", "cpi"]), r1(t.at["FL021", "scanner"])) == (8.7, 2.6)
    assert (r1(t.at["FL031", "cpi"]), r1(t.at["FL031", "scanner"])) == (10.6, 4.8)
    assert (r1(t.at["FR021", "cpi"]), r1(t.at["FR021", "scanner"])) == (7.5, 0.1)
    for code in ("FC011", "FC021", "FC031", "FC041"):
        assert t.at[code, "cpi"] - t.at[code, "scanner"] > 3.0, code
    df = dh.read_csv(mv.FRED_CSV)
    m = mv.scanner_macro_table(reset, bls, df, 2).set_index("label")
    r2 = lambda x: round(float(x), 2)  # noqa: E731
    assert (r2(m.at["Core CPI", "official"]), r2(m.at["Core CPI", "scanner"])) == (2.76, 2.76)
    assert (r2(m.at["Headline CPI", "official"]), r2(m.at["Headline CPI", "scanner"])) == (3.20, 3.10)
    assert (r2(m.at["Real GDP", "official"]), r2(m.at["Real GDP", "scanner"])) == (2.44, 2.54)
    assert m.attrs["gdp_end"] == pd.Timestamp("2026-07-01")
    by = {c.key: c for c in mv.CHARTS}
    ctx = mvc.Ctx(df, {i: "csv" for i in df.columns})
    _, info = mvc.build(by["grocery_cpi_vs_scanner"], ctx)
    assert "CPI 2.5% a year vs scanner 1.2%" in info["latest"], info["latest"]
    _, info = mvc.build(by["scanner_adjusted_macro"], ctx)
    assert "Headline CPI 3.20% published vs 3.10%" in info["latest"], info["latest"]
    assert "Real GDP 2.44% published vs 2.54%" in info["latest"], info["latest"]


def test_grocery_scanner_charts_skip_cleanly_without_data():
    df = dh.read_csv(mv.FRED_CSV)
    ctx = mvc.Ctx(df, {i: "csv" for i in df.columns})
    ctx.reset_grocery = pd.DataFrame()
    ctx.bls_grocery = pd.DataFrame()
    by = {c.key: c for c in mv.CHARTS}
    for key in GROCERY_NEW:
        with pytest.raises(mvc.NoData):
            mvc.build(by[key], ctx)


def test_grocery_annual_rate_leaves_missing_months_missing():
    s = pd.Series([100.0, 110.0], index=pd.to_datetime(["2024-11-01", "2026-11-01"]))
    assert round(mv.annual_rate(s, pd.Timestamp("2024-11-01"), pd.Timestamp("2026-11-01"), 2), 6) == round(
        (1.1 ** 0.5 - 1) * 100, 6)
    assert pd.isna(mv.annual_rate(s, pd.Timestamp("2024-10-01"), pd.Timestamp("2026-11-01"), 2))


# ------------------------------------- 18 Dec 2026: EconVitals international transactions release (BEA Q3 2026)
EXTBAL_NEW = (("current_account_gdp", "gdp_share"), ("current_account_components", "ca_components"),
              ("financial_account_gdp", "fin_account"), ("iip_gdp", "iip_gdp"), ("primary_income_balance", "lines"))


def test_external_balance_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    ctx = _ctx()
    for key, kind in EXTBAL_NEW:
        c = by[key]
        assert c.section == "Dollar & global" and c.kind == kind and c.kind in mvc.KINDS, key
        assert sum(x.key == key for x in mv.CHARTS) == 1, key
        fig, info = mvc.build(c, ctx)
        assert len(fig.data) >= 1 and info["latest"] and info["source"], key
    comp = mvc.build(by["current_account_components"], ctx)[0]
    assert [t.name for t in comp.data] == ["Goods", "Services", "Primary income", "Secondary income", "Current account"]
    fa = mvc.build(by["financial_account_gdp"], ctx)[0]
    assert [t.type for t in fa.data].count("bar") == 7 and "Total" in [t.name for t in fa.data]
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)


def test_external_balance_committed_values_match_q3_2026_release():
    """BEA Q3 2026 international transactions and investment position (18 Dec 2026), committed real values.
    Current account -$361.4bn (-$260.0bn in Q2), -4.4% of GDP (-3.2% in Q2, -3.4% a year earlier). Components
    % of GDP: goods -4.7, services +1.1, primary income -0.3, secondary income -0.4. Net borrowing from abroad
    $491.9bn; US purchases of foreign assets $139.7bn (1.7% of GDP); foreign purchases of US assets 8.1% of GDP;
    FDI into the US 2.5% of GDP. IIP: assets 143.0% of GDP (132.5%), liabilities 213.1% (203.2%), net -$23.18tn.
    Primary income -$26.4bn (-$18.3bn in Q2, -$17.0bn a year earlier)."""
    import pandas as pd
    df = dh.read_csv(mv.FRED_CSV)
    q3, q2, ya = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-04-01"), pd.Timestamp("2025-07-01")
    assert (df.at[q3, "IEABC"], df.at[q2, "IEABC"]) == (-361410, -259961)
    assert (df.at[q3, "IEABCPI"], df.at[q2, "IEABCPI"], df.at[ya, "IEABCPI"]) == (-26405, -18260, -16956)
    assert (df.at[q3, "IEANLF"], df.at[q3, "IEAA"]) == (-491872, 139735)
    share = lambda sid, d: round(df.at[d, sid] * 4e-3 / df.at[d, "GDP"] * 100, 1)  # noqa: E731
    assert (share("IEABC", q3), share("IEABC", q2), share("IEABC", ya)) == (-4.4, -3.2, -3.4)
    assert [share(s, q3) for s in ("IEABCG", "IEABCS", "IEABCPI", "IEABCSI")] == [-4.7, 1.1, -0.3, -0.4]
    assert (share("IEAA", q3), share("IEAI", q3), share("IEAIDI", q3)) == (1.7, 8.1, 2.5)
    fdi = pd.Series({d: df.at[d, "IEAIDI"] * 4e-3 / df.at[d, "GDP"] for d in df.loc["2024-01-01":].index
                     if pd.notna(df.at[d, "IEAIDI"])})
    assert fdi.idxmax() == q3
    iip = dh.read_csv(dh.BEA_IIP_CSV)
    assert iip.index[-1] == q3 and iip.index[0] == pd.Timestamp("2006-01-01")
    assert round(iip.at[q3, "IIP_NET"] / 1e6, 2) == -23.18 and round(iip.at[q2, "IIP_NET"] / 1e6, 2) == -22.43
    pct = lambda col, d: round(iip.at[d, col] / 1e3 / df.at[d, "GDP"] * 100, 1)  # noqa: E731
    assert (pct("IIP_ASSETS", q3), pct("IIP_ASSETS", ya)) == (143.0, 132.5)
    assert (pct("IIP_LIABILITIES", q3), pct("IIP_LIABILITIES", ya)) == (213.1, 203.2)
    by = {c.key: c for c in mv.CHARTS}
    ctx = mvc.Ctx(df, {i: "csv" for i in df.columns})
    for key, txts in (("current_account_gdp", ("Current account -4.4% of GDP (Q3 2026",)),
                      ("current_account_components", ("Current account -4.4% of GDP", "goods -4.7%")),
                      ("financial_account_gdp", ("-$491.9bn", "foreign assets 1.7% of GDP",
                                                 "foreign direct investment into the US 2.5%, its highest")),
                      ("iip_gdp", ("US assets 143.0% of GDP, liabilities 213.1%, net -70.1% ($-23.18tn)",
                                   "a year earlier 132.5%, 203.2%")),
                      ("primary_income_balance", ("Primary income balance -$26.4bn (Q3 2026)",))):
        _, info = mvc.build(by[key], ctx)
        for t in txts:
            assert t in info["latest"], (key, info["latest"])


def test_iip_chart_skips_cleanly_without_data():
    df = dh.read_csv(mv.FRED_CSV)
    ctx = mvc.Ctx(df, {i: "csv" for i in df.columns})
    ctx.bea_iip = pd.DataFrame()
    ctx.bea_iip_source = "none"
    by = {c.key: c for c in mv.CHARTS}
    with pytest.raises(mvc.NoData):
        mvc.build(by["iip_gdp"], ctx)


def test_bea_iip_parser_reads_quarterly_block_and_falls_back_to_csv():
    csv = ('"Table 1.1"\n"[Millions of dollars]"\n"BEA"\n"Release"\n'
           '" Line"," Type"," 2005","Not seasonally adjusted","Not seasonally adjusted"\n'
           '" Line"," Type"," 2005","2006","2006"\n'
           '" Line"," Type"," 2005","Q1","Q2"\n'
           '"1","U.S. net international investment position",-1,-10,-20\n'
           '"4","  U.S. assets",2,100,110\n'
           '"12","  U.S. liabilities",3,110,130\n'
           '"Legend / Footnotes:"\n')
    out = dh.parse_bea_iip(csv.encode())
    assert list(out.columns) == ["IIP_NET", "IIP_ASSETS", "IIP_LIABILITIES"]
    assert list(out.index) == [pd.Timestamp("2006-01-01"), pd.Timestamp("2006-04-01")]
    assert out["IIP_LIABILITIES"].tolist() == [110.0, 130.0] and out["IIP_NET"].tolist() == [-10.0, -20.0]

    def boom(*a, **k):
        raise OSError("offline")
    dh._STORE.pop(("bea_iip",), None)     # an earlier page test may have cached the live table
    df, src, errs = dh.bea_iip_frame(live=True, get=boom)
    assert src == "csv" and len(df) > 60 and errs



# ------------------------------------- 18 Dec 2026: EconVitals Consumer Sentiment (Final) release
SENTIMENT_NEW = (("umich_components", "umich_components"), ("household_infl_exp", "household_infl_exp"))


def test_consumer_sentiment_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    ctx = _ctx()
    for key, kind in SENTIMENT_NEW:
        c = by[key]
        assert c.section == "Inflation" and c.kind == kind and c.kind in mvc.KINDS, key
        assert c.ids == (), key          # survey tables, not FRED series
        assert sum(x.key == key for x in mv.CHARTS) == 1, key
        fig, info = mvc.build(c, ctx)
        assert len([t for t in fig.data if t.name]) >= 2 and info["latest"] and info["source"], key
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # the headline sentiment index stays the Daily Shot chart; it is not drawn again here
    assert not any("UMICH_ICS" in str(c.args) for c in mv.CHARTS)


def test_consumer_sentiment_committed_values_match_december_2026_release():
    """Real published values. Michigan, December 2026: sentiment 56.4, current conditions 52.9 (50.4 a year
    earlier), expectations 58.7 (54.6), expected inflation next year 3.5% (4.2%) and next 5-10 years 3.2% (3.2%).
    New York Fed SCE, November 2026: median one-year-ahead 3.49% and five-year-ahead 3.0%."""
    d = mv.consumer_surveys_frame()
    dec, dec_ya = pd.Timestamp("2026-12-01"), pd.Timestamp("2025-12-01")
    nov = pd.Timestamp("2026-11-01")
    assert d.index[-1] == dec
    assert d.at[dec, "UMICH_ICS"] == 56.4
    assert (d.at[dec, "UMICH_ICC"], d.at[dec_ya, "UMICH_ICC"]) == (52.9, 50.4)
    assert (d.at[dec, "UMICH_ICE"], d.at[dec_ya, "UMICH_ICE"]) == (58.7, 54.6)
    assert (d.at[dec, "UMICH_PX1"], d.at[dec_ya, "UMICH_PX1"]) == (3.5, 4.2)
    assert (d.at[dec, "UMICH_PX5"], d.at[dec_ya, "UMICH_PX5"]) == (3.2, 3.2)
    assert d["NYFED_SCE_1Y"].dropna().index[-1] == nov
    assert (round(d.at[nov, "NYFED_SCE_1Y"], 1), d.at[nov, "NYFED_SCE_5Y"]) == (3.5, 3.0)
    by = {c.key: c for c in mv.CHARTS}
    ctx = mvc.Ctx(dh.read_csv(mv.FRED_CSV), {})
    fig, info = mvc.build(by["umich_components"], ctx)
    assert [t.name for t in fig.data if t.name] == ["Current conditions", "Expectations"]
    assert info["latest"] == ("Current conditions 52.9 (Dec 2026), 50.4 a year earlier; "
                              "Expectations 58.7 (Dec 2026), 54.6 a year earlier")
    fig, info = mvc.build(by["household_infl_exp"], ctx)
    assert [t.name for t in fig.data if t.name] == [
        "Michigan, next year", "Michigan, next 5-10 years", "New York Fed, 1 year ahead", "New York Fed, 5 years ahead"]
    assert info["latest"] == ("Michigan, next year 3.5% (Dec 2026); Michigan, next 5-10 years 3.2% (Dec 2026); "
                              "New York Fed, 1 year ahead 3.5% (Nov 2026); New York Fed, 5 years ahead 3.0% (Nov 2026)")
    # end labels sit in one column right of the latest month and are spread apart vertically
    xs = {a.x for a in fig.layout.annotations if a.text.endswith("%")}
    assert xs == {dec}
    assert len(fig.layout.annotations) >= 5


def test_consumer_sentiment_charts_skip_cleanly_without_data():
    ctx = _ctx()
    ctx.consumer_surveys = pd.DataFrame()
    by = {c.key: c for c in mv.CHARTS}
    for key, _ in SENTIMENT_NEW:
        with pytest.raises(mvc.NoData):
            mvc.build(by[key], ctx)


def test_consumer_survey_cache_parsers():
    import importlib.util
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "build_consumer_surveys_cache", root / "tools" / "build_consumer_surveys_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    got = mod.parse_umich_table("Month,YYYY,ICC,ICE\nNovember,2026,49.4,52.9\nDecember,2026,52.9,58.7\n",
                                {"ICC": "UMICH_ICC", "ICE": "UMICH_ICE"})
    assert list(got.columns) == ["UMICH_ICC", "UMICH_ICE"]
    assert got.index[-1] == pd.Timestamp("2026-12-01") and got.iloc[-1].tolist() == [52.9, 58.7]
    with pytest.raises(ValueError):
        mod.parse_umich_table("Month,YYYY,ICC\nDecember,2026,52.9\n", {"ICE": "UMICH_ICE"})


# ------------------------------------- 23 Dec 2026: EconVitals durable goods orders release charts
DURABLES_NEW = (("core_capgoods_orders_ann", "bars", ("NEWORDER",)),
                ("core_capgoods_shipments_ann", "bars", ("ANXAVS",)),
                ("core_capgoods_yoy", "yoy", ("NEWORDER", "ANXAVS")),
                ("durables_ex_transport_ann", "bars", ("ADXTNO",)))


def test_durable_goods_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    for key, kind, ids in DURABLES_NEW:
        c = by[key]
        assert c.section == "Growth" and c.kind == kind and c.ids == ids
        fig, info = mvc.build(c, _ctx())
        assert info["latest"] and info["source"], key
    for key in ("core_capgoods_orders_ann", "core_capgoods_shipments_ann", "durables_ex_transport_ann"):
        assert [tr.type for tr in mvc.build(by[key], _ctx())[0].data] == ["bar", "scatter"], key
    assert sum(tr.name in {"New orders", "Shipments"}
               for tr in mvc.build(by["core_capgoods_yoy"], _ctx())[0].data) == 2
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # page-wide de-duplication: each durable goods series is drawn only by these charts
    assert sorted(c.key for c in mv.CHARTS if "NEWORDER" in c.ids) == ["core_capgoods_orders_ann", "core_capgoods_yoy"]
    assert sorted(c.key for c in mv.CHARTS if "ANXAVS" in c.ids) == ["core_capgoods_shipments_ann", "core_capgoods_yoy"]
    assert sum("ADXTNO" in c.ids for c in mv.CHARTS) == 1


def test_durable_goods_committed_values_match_november_release():
    """Committed real FRED values, November 2026: core capital goods orders 1-month annualised -17.0% (plain m/m
    -1.5%), 3-month annualised 1.8% (9.8% a year earlier), 11.9% y/y (5.8% a year earlier); shipments 1-month
    annualised 0.1%, 3-month 7.6% (19.3% in August, 9.3% a year earlier), 11.1% y/y (4.9% a year earlier);
    durable goods ex transportation 1-month annualised -2.9%, 3-month 3.1% (5.3% a year earlier)."""
    df = dh.read_csv(mv.FRED_CSV)
    nov, ago, aug = pd.Timestamp("2026-11-01"), pd.Timestamp("2025-11-01"), pd.Timestamp("2026-08-01")
    for sid in ("NEWORDER", "ANXAVS", "ADXTNO"):
        assert df[sid].dropna().index[-1] == nov, sid
    r = lambda x: round(float(x), 1)  # noqa: E731
    a1 = lambda sid: mv.pct_annualised(df[sid], 1)  # noqa: E731
    a3 = lambda sid: mv.pct_annualised(df[sid], 3)  # noqa: E731
    yy = lambda sid: mv.yoy(df[sid])  # noqa: E731
    assert r(a1("NEWORDER").loc[nov]) == -17.0
    assert r((df["NEWORDER"].dropna().pct_change() * 100).loc[nov]) == -1.5
    assert (r(a3("NEWORDER").loc[nov]), r(a3("NEWORDER").loc[ago])) == (1.8, 9.8)
    assert (r(yy("NEWORDER").loc[nov]), r(yy("NEWORDER").loc[ago])) == (11.9, 5.8)
    assert r(a1("ANXAVS").loc[nov]) == 0.1
    assert (r(a3("ANXAVS").loc[nov]), r(a3("ANXAVS").loc[aug]), r(a3("ANXAVS").loc[ago])) == (7.6, 19.3, 9.3)
    assert (r(yy("ANXAVS").loc[nov]), r(yy("ANXAVS").loc[ago])) == (11.1, 4.9)
    assert (r(a1("ADXTNO").loc[nov]), r(a3("ADXTNO").loc[nov]), r(a3("ADXTNO").loc[ago])) == (-2.9, 3.1, 5.3)
    by = {c.key: c for c in mv.CHARTS}
    real = mvc.Ctx(df, {i: "csv" for i in df.columns})
    _, info = mvc.build(by["core_capgoods_orders_ann"], real)
    assert "-17.03%" in info["latest"] and "Nov 2026" in info["latest"], info["latest"]
    _, info = mvc.build(by["core_capgoods_yoy"], real)
    assert "New orders 11.9%" in info["latest"] and "Shipments 11.1%" in info["latest"], info["latest"]


# ------------------------- 23 Dec 2026: BEA GDP third estimate, Q3 2026 (EconVitals GDP briefing)
GDP_Q3_NEW = ("final_sales_private_q", "gpdi_q")


def test_gdp_q3_private_demand_and_investment_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    assert [by[k].section for k in GDP_Q3_NEW] == ["Growth", "Growth"]
    assert by["final_sales_private_q"].ids == ("PB0000031Q225SBEA", "PE0000031Q156NBEA")
    assert by["gpdi_q"].ids == ("A006RL1Q225SBEA", "B006RO1Q156NBEA")
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # no other Macro Vitals or Daily Shot chart reads these series (page-wide de-duplication)
    from lib import dailyshot as ds
    for k in GDP_Q3_NEW:
        for sid in by[k].ids:
            assert [c.key for c in mv.CHARTS if sid in c.ids] == [k]
            assert not [c.key for c in ds.CHARTS if sid in repr(c.args)]
    keys = [c.key for c in mv.CHARTS]
    assert keys.index("gdpnow") < keys.index("final_sales_private_q") < keys.index("gpdi_q") < keys.index("indpro")
    for k in GDP_Q3_NEW:
        fig, info = mvc.build(by[k], _ctx())
        assert len(fig.data) >= 2 and [t.type for t in fig.data].count("bar") == 1 and info["latest"], k
        assert any(getattr(t, "name", "") == "4-quarter change" for t in fig.data), k


def test_real_csv_gdp_q3_private_demand_and_investment_build_from_committed_data():
    """Committed FRED values (second estimate vintage until FRED posts the 23 Dec 2026 third estimate):
    Q3 2026 final sales to private domestic purchasers and gross private domestic investment, quarterly
    annualised (bars) with the change from a year earlier (line)."""
    df = dh.read_csv(mv.FRED_CSV)
    for sid in ("PB0000031Q225SBEA", "PE0000031Q156NBEA", "A006RL1Q225SBEA", "B006RO1Q156NBEA"):
        assert sid in df.columns and df[sid].dropna().index[-1] >= pd.Timestamp("2026-07-01"), sid
    import dataclasses
    real = dataclasses.replace(_ctx(), fred=df, source={i: "csv" for i in df.columns})
    by = {c.key: c for c in mv.CHARTS}
    for k in GDP_Q3_NEW:
        fig, info = mvc.build(by[k], real)
        bars = [t for t in fig.data if t.type == "bar"][0]
        assert pd.Timestamp(bars.x[0]) >= pd.Timestamp("2023-06-01")          # about three years shown
        assert "Q3 2026" in info["latest"] and "4-quarter change" in info["latest"], info["latest"]
    # latest committed readings are the pre-23-Dec vintage (second estimate): final sales +5.8% (3.5% over
    # four quarters), gross private domestic investment +22.4% (8.5%); loose bounds allow later revisions
    last = lambda sid: float(df[sid].dropna().iloc[-1])  # noqa: E731
    assert abs(last("PB0000031Q225SBEA") - 5.8) < 1.0 and abs(last("PE0000031Q156NBEA") - 3.5) < 0.6
    assert abs(last("A006RL1Q225SBEA") - 22.4) < 3.0 and abs(last("B006RO1Q156NBEA") - 8.5) < 1.5


# ------------------------- November 2026 PCE release (23 Dec 2026 EconVitals briefing)
PCE_DEC23_NEW = (("mkt_core_pce_ann", "Inflation", "bars"), ("core_cpi_vs_core_pce", "Inflation", "yoy"),
                 ("pce_contributions", "Inflation", "pce_contributions"), ("real_pce_ann", "Growth", "bars"),
                 ("saving_rate", "Growth", "lines"))


def test_pce_dec23_charts_registered_once_and_build():
    by = {c.key: c for c in mv.CHARTS}
    ctx = _ctx()
    for key, section, kind in PCE_DEC23_NEW:
        c = by[key]
        assert c.section == section and c.kind == kind and c.kind in mvc.KINDS, key
        assert c.ids and all(i in ctx.fred.columns for i in c.ids), key
        assert sum(x.key == key for x in mv.CHARTS) == 1, key
        fig, info = mvc.build(c, ctx)
        assert len(fig.data) >= 1 and info["latest"], key
    assert len({c.key for c in mv.CHARTS}) == len(mv.CHARTS) and len({c.title for c in mv.CHARTS}) == len(mv.CHARTS)
    # the core PCE momentum chart (bars + 3-month line) was already on the page: not drawn a second time
    assert sum(c.kind == "bars" and c.args.get("series") == "PCEPILFE" for c in mv.CHARTS) == 1


def test_pce_dec23_committed_values_match_november_2026_release():
    """Committed real FRED values, November 2026 PCE release (23 Dec 2026): core PCE 3.0% monthly and 3.7%
    3-month annualised; market-based core 3.4% and 3.6%; core CPI 2.9% y/y, core PCE 3.4% y/y; headline PCE
    0.7% annualised, with food and energy -1.9 pp and core services ex housing +2.2 pp; real PCE 4.1% monthly
    and 1.4% 3-month annualised; saving rate 4.2% (4.9% a year earlier)."""
    df = dh.read_csv(mv.FRED_CSV)
    nov = pd.Timestamp("2026-11-01")

    def a(sid, m):
        s = mv.pct_annualised(df[sid].dropna(), m)
        assert s.index[-1] == nov, sid
        return s.iloc[-1]
    assert round(a("PCEPILFE", 1), 1) == 3.0 and round(a("PCEPILFE", 3), 1) == 3.7
    assert round(a("DPCXRG3M086SBEA", 1), 1) == 3.4 and round(a("DPCXRG3M086SBEA", 3), 1) == 3.6
    assert round(a("PCEC96", 1), 1) == 4.1 and round(a("PCEC96", 3), 1) == 1.4
    cpi, pce = mv.yoy(df["CPILFESL"].dropna()), mv.yoy(df["PCEPILFE"].dropna())
    assert round(cpi.loc[nov], 1) == 2.9 and round(pce.loc[nov], 1) == 3.4
    sv = df["PSAVERT"].dropna()
    assert sv.index[-1] == nov and sv.loc[nov] == 4.2 and sv.loc[nov - pd.DateOffset(years=1)] == 4.9
    t = mv.pce_contributions(df)
    assert t.index[-1] == nov
    last = t.loc[nov]
    assert round(last["headline"], 1) == 0.7 and round(last["F"], 1) == -1.9 and round(last["S"], 1) == 2.2
    assert abs(t[["H", "S", "G", "F"]].sum(axis=1) - t["headline"]).max() < 1e-9
    by = {c.key: c for c in mv.CHARTS}
    ctx = mvc.Ctx(df, {})
    _, info = mvc.build(by["pce_contributions"], ctx)
    assert "food and energy -1.9 pp" in info["latest"] and "core services ex housing +2.2 pp" in info["latest"]
    fig, _ = mvc.build(by["pce_contributions"], ctx)
    assert [tr.name for tr in fig.data][:4] == ["Housing", "Core services ex housing", "Core goods", "Food and energy"]


def test_pce_contributions_skip_cleanly_without_data():
    ctx = _ctx()
    ctx.fred = ctx.fred.drop(columns=["LB001176M"], errors="ignore")
    by = {c.key: c for c in mv.CHARTS}
    with pytest.raises(mvc.NoData):
        mvc.build(by["pce_contributions"], ctx)
    assert mv.pce_contributions(pd.DataFrame()).empty
