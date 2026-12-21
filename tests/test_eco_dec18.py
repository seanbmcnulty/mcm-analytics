"""Ecoinometrics charts added 20 Dec 2026 from the 18 Dec 2026 issue: the daily ETF flow
distribution (beeswarm) and Bitcoin 12-month returns split by the Nasdaq-100 regime.
No network: committed real CSVs only."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import blast, eco_macro_btc as emb, eco_macro_btc_charts as embc
from lib import eco_more, eco_more_charts, ecoinometrics as eco

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PAGE = ROOT / "page_sections" / "ecoinometrics.py"


def _flows_btc() -> pd.DataFrame:
    flows = pd.read_csv(DATA / "etf_flows.csv", parse_dates=["date"])
    px = pd.read_csv(DATA / "deribit_btc_daily.csv")
    return eco.flows_to_btc(flows, px)


def _cm_btc() -> pd.Series:
    cm = pd.read_csv(DATA / "btc_onchain_coinmetrics.csv", parse_dates=["date"])
    return cm.set_index("date")["PriceUSD"].dropna()


# ------------------------------------------------------------------ swarm
def test_flow_swarm_flags_month_and_sides_on_real_flows():
    fb = _flows_btc()
    d, st = eco_more.flow_swarm(fb)
    assert len(d) == len(fb.dropna())
    assert set(d["side"]) <= {"inflow", "outflow"}
    assert ((d["flow"] > 0) == (d["side"] == "inflow")).all()
    last = pd.to_datetime(fb["date"]).max()
    assert st["month"] == pd.Timestamp(last.year, last.month, 1)
    cur = d[d["in_month"]]
    assert st["sessions"] == len(cur)
    assert st["inflow_days"] + st["outflow_days"] <= st["sessions"]
    assert st["total"] == pytest_approx(cur["flow"].sum())
    assert st["two_largest_outflows"] <= 0
    assert st["largest_outflow_all"]["flow"] == pytest_approx(d["flow"].min())


def pytest_approx(v):
    return pytest.approx(float(v))



def test_flow_swarm_empty_input():
    d, st = eco_more.flow_swarm(pd.DataFrame(columns=["date", "flow"]))
    assert d.empty and st == {}
    fig = eco_more_charts.figure_flow_swarm(d, st)
    assert fig.layout.title.text


def test_swarm_offsets_keep_dots_apart_and_are_deterministic():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0, 300, 300), rng.normal(0, 3000, 200)])
    rx = (x.max() - x.min()) / 110
    y1 = eco_more.swarm_offsets(x, radius_x=rx)
    y2 = eco_more.swarm_offsets(x, radius_x=rx)
    assert np.array_equal(y1, y2)
    # symmetric-ish: both sides used
    assert (y1 > 0).any() and (y1 < 0).any()
    dx = (x[:, None] - x[None, :]) / rx
    dy = (y1[:, None] - y1[None, :]) / 1.0
    dist = dx * dx + dy * dy
    np.fill_diagonal(dist, np.inf)
    assert dist.min() >= 4.0 * 0.98 - 1e-9


def test_flow_swarm_figure_rings_latest_month():
    d, st = eco_more.flow_swarm(_flows_btc())
    fig = eco_more_charts.figure_flow_swarm(d, st)
    names = [t.name for t in fig.data]
    assert any("ringed" in (n or "") for n in names)
    assert sum(len(t.x) for t in fig.data) == len(d)
    assert "Ecoinometrics" not in (fig.layout.title.text or "")


# --------------------------------------------------- BTC by Nasdaq regime
def test_btc_by_nasdaq_regime_month_end_split_on_real_data():
    ndx = emb.parse_ndx_csv().set_index("date")["close"]
    df, st = emb.btc_returns_by_nasdaq_regime(ndx, _cm_btc())
    assert len(df) > 100
    assert df["date"].dt.to_period("M").is_unique
    assert (df["regime"] == np.where(df["ndx_ret"] >= df["ndx_avg"], "above", "below")).all()
    for side in ("above", "below"):
        g = df.loc[df["regime"] == side, "btc_ret"]
        assert st[side]["n"] == len(g)
        assert st[side]["median"] == pytest.approx(float(g.median()))
    assert st["above"]["n"] + st["below"]["n"] == len(df)
    assert df["date"].min() >= pd.Timestamp("2016-01-01")
    assert st["latest"]["date"] == df["date"].iloc[-1]


def test_btc_by_nasdaq_regime_never_uses_a_later_btc_close():
    ndx = emb.parse_ndx_csv().set_index("date")["close"]
    btc = _cm_btc()
    df, _ = emb.btc_returns_by_nasdaq_regime(ndx, btc)
    bret = emb.rolling_12m_returns(btc).set_index("date")["ret"]
    for _, r in df.tail(12).iterrows():
        prior = bret[bret.index <= r["date"]]
        assert r["btc_ret"] == pytest.approx(float(prior.iloc[-1]))


def test_btc_by_nasdaq_regime_empty():
    df, st = emb.btc_returns_by_nasdaq_regime(pd.Series(dtype=float), pd.Series(dtype=float))
    assert df.empty and st == {}
    fig = embc.figure_btc_by_nasdaq_regime(df, st)
    assert fig.layout.title.text


def test_btc_by_nasdaq_regime_figure_has_two_groups_and_medians():
    ndx = emb.parse_ndx_csv().set_index("date")["close"]
    df, st = emb.btc_returns_by_nasdaq_regime(ndx, _cm_btc())
    fig = embc.figure_btc_by_nasdaq_regime(df, st)
    assert sum(len(t.y) for t in fig.data) == len(df)
    texts = " ".join(a.text or "" for a in fig.layout.annotations)
    assert "median" in texts


def test_new_charts_wired_once_on_page_and_blast():
    src = PAGE.read_text(encoding="utf-8")
    sections = re.search(r"ECO_SECTIONS = \[(.*?)\n\]", src, re.S).group(1)
    tabs = re.search(r"ECO_TAB_KEYS = \((.*?)\)", src, re.S).group(1)
    shorts = {it.short for it in blast.ITEMS if it.page == "eco"}
    for k in ("etf_swarm", "btc_nasdaq_regime"):
        assert sections.count(f'"{k}"') == 1, k
        assert f'"{k}"' in tabs and k in shorts, k
        assert re.search(rf'"{k}": \(_chart_{k}, ', src), k
