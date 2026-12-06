"""Offline tests for lib/data_hub.py, lib/macro_vitals.py and lib/macro_vitals_charts.py (mocked HTTP)."""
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
    assert len(keys) == len(set(keys)) and 20 <= len(keys) <= 40
    for c in mv.CHARTS:
        assert c.section in mv.SECTIONS and c.kind in mvc.KINDS and c.title and c.caption, c.key
        if not c.kind.startswith("kalshi"):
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
        if sid in ("A191RL1Q225SBEA", "GDPNOW", "OPHNFB"):
            idx = idx_q
        elif sid in ("ICSA", "CCSA", "WALCL", "NFCI"):
            idx = idx_w
        elif sid in ("PAYEMS", "CPIAUCSL", "CPILFESL", "PCEPI", "PCEPILFE", "INDPRO", "RSAFS", "UNRATE", "JTSJOL",
                     "JTSQUR", "JTSJOR", "JTS1000HIR", "JTS1000TSR", "UNEMPLOY", "LNS12300060", "JTSHIR", "MICH", "EXPINF1YR", "TRMMEANCPIM158SFRBCLE", "MEDCPIM158SFRBCLE") or sid.startswith("IRLT"):
            idx = idx_m
        else:
            idx = idx_d
        cols[sid] = pd.Series(100 + np.cumsum(rng.normal(0, 0.3, len(idx))) + 20, index=idx)
    df = pd.DataFrame(cols)
    for sid in drop:
        df[sid] = np.nan
    ev = [{"event_ticker": f"KXFED-{t}", "markets": [_market(s, p, p) for s, p in
          [(3.75, "0.99"), (4.0, "0.8"), (4.25, "0.3"), (4.5, "0.05")]] } for t in ("26DEC", "27JAN", "27MAR")]
    ms = mv.parse_meetings(ev, center=4.0) if meetings is None else meetings
    return mvc.Ctx(df, {i: "live" for i in df.columns}, ms, "", pd.Timestamp("2026-11-29"))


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
    """Committed real FRED values: Oct 2026 core PCE annualised ~3.6% (1m and 3m), Q3 2026 GDP 4-quarter avg ~2.3%."""
    df = dh.read_csv(mv.FRED_CSV)
    p = df["PCEPILFE"].dropna()
    assert 3.4 < mv.pct_annualised(p, 1).iloc[-1] < 3.8 and 3.4 < mv.pct_annualised(p, 3).iloc[-1] < 3.8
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
