"""Charts added 2026-12-13 from the 11 Dec 2026 Ecoinometrics issue: ETF days in a row, recovery time vs
drawdown depth, FOMC dot plot (lib/eco_recovery.py, lib/eco_recovery_charts.py, lib/fomc_dots.py). No network."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import blast, eco_recovery as er, eco_recovery_charts as charts, fomc_dots as fd
from lib import ecoinometrics as eco

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAGE = ROOT / "page_sections" / "ecoinometrics.py"


# ----------------------------------------------------------------- days in a row
def _flows(vals, start="2026-01-05"):
    d = pd.bdate_range(start, periods=len(vals))
    return pd.DataFrame({"date": d, "flow": vals})


def test_day_streaks_count_signed_runs_and_skip_zero_days():
    s = er.day_streaks(_flows([5, 7, 1, -2, -3, 0, -4, 9, -1]))
    assert s["run"].tolist() == [1, 2, 3, -1, -2, -3, 1, -1]      # the zero day is dropped and does not break the run
    assert len(s) == 8 and (np.sign(s["run"]) == np.sign(s["flow"])).all()


def test_day_streaks_empty_and_nan():
    assert er.day_streaks(_flows([0, 0])).empty
    assert er.day_streaks(_flows([np.nan, 3.0]))["run"].tolist() == [1]


def test_day_streaks_real_csv_matches_the_11_dec_issue():
    s = er.day_streaks(pd.read_csv(DATA / "etf_flows.csv", parse_dates=["date"]))
    tail = s[(s["date"] >= "2026-12-02") & (s["date"] <= "2026-12-11")]
    assert tail["run"].tolist() == [1, -1, -2, 1, 2, 3, -1, -2]      # three inflow days then outflows
    assert s["date"].iloc[-1] >= pd.Timestamp("2026-12-11")
    assert s["run"].min() == -13                                     # longest outflow streak on record
    # agrees with the existing streak table
    st = eco.flow_streaks(pd.read_csv(DATA / "etf_flows.csv", parse_dates=["date"]))
    assert int(st[st["total"] > 0]["days"].max()) == int(s["run"].max())
    assert int(st[st["total"] < 0]["days"].max()) == 13


def test_day_streaks_figure():
    s = er.day_streaks(pd.read_csv(DATA / "etf_flows.csv", parse_dates=["date"]))
    fig = charts.figure_day_streaks(s)
    bars = [t for t in fig.data if t.type == "bar"]
    assert len(bars) == 2 and min(min(b.y) for b in bars if len(b.y)) < 0 < max(max(b.y) for b in bars if len(b.y))
    d = s[s["date"] >= s["date"].iloc[-1] - pd.DateOffset(months=12)]
    assert sum(len(b.y) for b in bars) == len(d)
    assert "Days in a Row" in fig.layout.title.text
    assert charts.figure_day_streaks(pd.DataFrame(columns=["date", "flow", "run"])).layout.annotations


# ----------------------------------------------------------------- recovery time
def _closes():
    # 100 -> 90 (low) -> 101 (recovers in 3 days from the low); 101 -> 60 -> 70 -> 101 (recovers 4 days from the low); open
    # drawdown 101 -> 50 -> 55
    vals = [100, 95, 90, 95, 98, 101, 80, 60, 70, 90, 101, 70, 50, 55]
    return pd.Series(vals, index=pd.date_range("2020-01-01", periods=len(vals)), dtype=float)


def test_recovery_episodes_measure_from_the_low():
    dd = er.recovery_episodes(_closes(), min_depth=0.05, active_from="2020-01-01")
    assert len(dd) == 3
    first, second, cur = dd.iloc[0], dd.iloc[1], dd.iloc[2]
    assert first["depth"] == pytest.approx(-0.10) and first["recovery_days"] == 3        # low 3 Jan, recovered 6 Jan
    assert second["depth"] == pytest.approx(60 / 101 - 1) and second["recovery_days"] == 3   # low 8 Jan, recovered 11 Jan
    assert bool(cur["ongoing"]) and np.isnan(cur["recovery_days"]) and cur["low_age"] == 1   # low 13 Jan, latest 14 Jan
    assert cur["depth"] == pytest.approx(50 / 101 - 1)


def test_recovery_episodes_min_depth_filters_and_minimum_one_day():
    c = pd.Series([100, 97, 100.0], index=pd.date_range("2020-01-01", periods=3))
    assert er.recovery_episodes(c, 0.05, "2020-01-01").empty
    d = er.recovery_episodes(c, 0.02, "2020-01-01")
    assert len(d) == 1 and d["recovery_days"].iloc[0] == 1


def test_recovery_fit_and_expected_days_roundtrip():
    rng = np.random.default_rng(1)
    days = np.array([2, 3, 5, 8, 12, 20, 40, 90, 200, 500.0])
    depth = (5 - 30 * np.log10(days)) / 100                                  # exact line: -a... b = -30
    dd = pd.DataFrame({"depth": depth, "recovery_days": days, "ongoing": False})
    a, b = er.recovery_fit(dd)
    assert a == pytest.approx(5) and b == pytest.approx(-30)
    assert er.expected_recovery_days(-0.65, (a, b)) == pytest.approx(10 ** ((-65 - 5) / -30))
    assert er.recovery_fit(dd.iloc[:4]) is None and er.expected_recovery_days(-0.5, None) is None
    assert er.expected_recovery_days(-0.5, (5.0, 3.0)) is None             # slope must be negative


def test_recovery_on_real_closes_is_sensible():
    cl = eco.daily_closes(pd.read_csv(DATA / "bitstamp_btc_daily.csv"), pd.read_csv(DATA / "deribit_btc_daily.csv"))
    dd = er.recovery_episodes(cl)
    done, cur = dd[~dd["ongoing"]], dd[dd["ongoing"]]
    assert len(done) >= 20 and len(cur) == 1
    assert (done["recovery_days"] >= 1).all() and (done["depth"] <= -0.05).all()
    fit = er.recovery_fit(dd)
    assert fit is not None and fit[1] < 0                                   # deeper drawdowns take longer
    exp = er.expected_recovery_days(float(cur["depth"].iloc[0]), fit)
    assert 100 < exp < 3000
    fig = charts.figure_recovery_time(dd, fit)
    names = {t.name for t in fig.data}
    assert {"Recovered drawdowns", "Log-linear fit", "Current drawdown (open)"} <= names
    assert fig.layout.xaxis.type == "log"
    assert len([t for t in fig.data if t.name == "Recovered drawdowns"][0].x) == len(done)
    assert charts.figure_recovery_time(pd.DataFrame(), None).layout.annotations


# ----------------------------------------------------------------- FOMC dots
def _page(rows):
    body = "".join(
        f"<tr><th>{r}</th>" + "".join(f"<td>{c if c else '&nbsp;'}</td>" for c in cells) + "</tr>" for r, cells in rows)
    return ("<h4>Figure 1. Something else</h4><table><tr><td>x</td></tr></table>"
            "<h4>Figure 2. FOMC participants' assessments</h4><table><thead><tr><th>Midpoint (Percent)</th><th>2026</th>"
            "<th>2027</th><th>Longer run</th></tr></thead><tbody>" + body + "</tbody></table><h4>Figure 3.A. next</h4>"
            "<table><tr><td>9</td></tr></table>")


ROWS = [("4.625", (None, 3, None)), ("4.125", (4, 1, None)), ("3.875", (None, None, 2)), ("3.625", (None, 2, 2))]


def test_parse_dots_reads_figure_2_only_and_counts():
    d = fd.parse_dots(_page(ROWS))
    assert set(d["horizon"]) == {"2026", "2027", "Longer run"} and (d["count"] > 0).all()
    assert fd.participants(d, "2027") == 6 and fd.participants(d, "2026") == 4
    assert d["horizon"].tolist()[0] == "2026"                               # table column order kept
    with pytest.raises(ValueError):
        fd.parse_dots("<p>nothing</p>")


def test_median_even_and_odd():
    d = fd.parse_dots(_page(ROWS))
    assert fd.median_rate(d, "2026") == 4.125
    # 2027: sorted 3.625, 3.625, 4.125, 4.625 x3 -> six values, middle two are 4.125 and 4.625
    assert fd.median_rate(d, "2027") == pytest.approx(4.375)
    assert fd.median_rate(d, "Longer run") == pytest.approx(3.75)            # 3.625,3.625,3.875,3.875
    assert fd.median_rate(d, "nope") is None


def test_calendar_dates_and_fetch_latest_with_stubs():
    cal = '<a href="/monetarypolicy/fomcprojtabl20260916.htm">a</a><a href="/monetarypolicy/fomcprojtabl20261209.htm">b</a>' \
          '<a href="/monetarypolicy/fomcprojtabl20270317.htm">future</a>'
    assert fd.projection_dates(cal) == ["20260916", "20261209", "20270317"]
    seen = []

    class R:
        def __init__(self, text, code=200):
            self.text, self.code = text, code

        def raise_for_status(self):
            if self.code >= 400:
                raise RuntimeError(f"HTTP {self.code}")

    def get(url, timeout=None, headers=None):
        seen.append(url)
        if url == fd.CALENDAR_URL:
            return R(cal)
        return R(_page(ROWS)) if "20261209" in url else R("", 404)
    from datetime import date
    d, meeting = fd.fetch_latest(get=get, today=date(2026, 12, 13))
    assert meeting == "2026-12-09" and fd.participants(d, "2026") == 4
    assert not any("20270317" in u for u in seen)                            # not yet held


def test_fetch_falls_back_to_previous_meeting_then_load_dots_to_csv(tmp_path):
    cal = '<a href="fomcprojtabl20260916.htm">a</a><a href="fomcprojtabl20261209.htm">b</a>'

    class R:
        def __init__(self, text, code=200):
            self.text, self.code = text, code

        def raise_for_status(self):
            if self.code >= 400:
                raise RuntimeError("HTTP 404")

    def get(url, timeout=None, headers=None):
        if url == fd.CALENDAR_URL:
            return R(cal)
        return R("", 404) if "20261209" in url else R(_page(ROWS))
    from datetime import date
    _d, meeting = fd.fetch_latest(get=get, today=date(2026, 12, 13))
    assert meeting == "2026-09-16"

    def dead(*a, **k):
        raise ConnectionError("blocked")
    p = tmp_path / "f.csv"
    fd.write_csv(fd.parse_dots(_page(ROWS)), "2026-12-09", p)
    dots, meeting, source, err = fd.load_dots(get=dead, path=p)
    assert source == "csv" and meeting == "2026-12-09" and "ConnectionError" in err and fd.participants(dots, "2027") == 6
    assert fd.load_dots(live=False, path=p)[2:] == ("csv", None)


def test_committed_dot_plot_is_the_dec_2026_table():
    d, meeting = fd.read_csv()
    assert meeting == "2026-12-09"
    assert [fd.participants(d, h) for h in ("2026", "2027", "2028", "2029", "Longer run")] == [18, 18, 17, 17, 18]
    assert [fd.median_rate(d, h) for h in ("2026", "2027", "2028")] == [4.125, 4.625, 4.125]
    assert (d["rate"] % 0.125 == 0).all()


def test_target_midpoints():
    up = pd.DataFrame({"date": ["2020-02-27", "2020-02-28", "2020-03-04", "2026-12-12"], "value": [1.75, 1.75, 1.25, 4.25]})
    assert er.target_midpoints(up) == (4.125, 1.625)
    assert er.target_midpoints(pd.DataFrame({"date": [], "value": []})) == (None, None)
    real = pd.read_csv(DATA / "fred_DFEDTARU.csv")
    assert er.target_midpoints(real) == (4.125, 1.625) and real["date"].iloc[-1] >= "2026-12-10"


def test_dot_plot_figure():
    d, meeting = fd.read_csv()
    fig = charts.figure_fomc_dots(d, meeting, 4.125, 1.625)
    pts = [t for t in fig.data if t.name == "Participant"][0]
    assert len(pts.x) == int(d["count"].sum())
    med = [t for t in fig.data if t.name == "Median"][0]
    assert list(med.x)[:3] == [4.125, 4.625, 4.125]
    assert "Fed Officials" in fig.layout.title.text
    assert fig.layout.yaxis.autorange is None or fig.layout.yaxis.range[0] > fig.layout.yaxis.range[1]
    assert charts.figure_fomc_dots(None, "2026-12-09").layout.annotations


# ----------------------------------------------------------------- wiring
def test_charts_are_wired_once_into_page_blast_and_sections():
    src = PAGE.read_text(encoding="utf-8")
    keys = ("etf_day_streaks", "recovery_time", "fomc_dots")
    section_block = re.search(r"ECO_SECTIONS = \[(.*?)\n\]", src, re.S).group(1)
    listed = re.search(r"ECO_TAB_KEYS = \((.*?)\)", src, re.S).group(1)
    shorts = {it.short for it in blast.ITEMS if it.page == "eco"}
    for k in keys:
        assert section_block.count(f'"{k}"') == 1 and f'"{k}"' in listed and k in shorts, k
        assert re.search(rf'"{k}": \(_chart_{k}, ', src), k
    all_keys = re.findall(r'^    "(\w+)": \(_chart_', src, re.M)
    assert len(all_keys) == len(set(all_keys))
    assert "recovery_time" in re.search(r'\("Bitcoin price", \((.*?)\)\)', section_block, re.S).group(1)
    assert "fomc_dots" in re.search(r'\("Bitcoin and macro", \((.*?)\)\)', section_block, re.S).group(1)
