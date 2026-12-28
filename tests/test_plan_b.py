"""Plan B page (17 Dec 2026): data maths, committed cross-asset CSV, charts and page wiring."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import btc_onchain as oc
from lib import plan_b as pb
from lib import plan_b_charts as pbc

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cm():
    df = oc.read_coinmetrics_csv()
    assert df is not None and len(df) > 5000
    return df


# ------------------------------------------------------------------ maths
def test_rsi_all_up_is_100_and_matches_wilder():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert pb.rsi(up).dropna().eq(100).all()
    s = pd.Series([10, 11, 10.5, 12, 11, 13, 12.5, 14, 13, 15, 14.5, 16, 15, 17, 16.5, 18], dtype=float)
    d = s.diff()
    up_ = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn_ = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    want = 100 - 100 / (1 + up_ / dn_)
    got = pb.rsi(s)
    assert got.isna().sum() == 14
    assert np.allclose(got.dropna(), want.dropna())


def test_months_to_next_halving():
    h4 = pd.Timestamp("2024-04-20")
    m = pb.months_to_next_halving([h4 - pd.Timedelta(days=1), h4 + pd.Timedelta(days=1)])
    assert m[0] < 0.1
    assert 45 < m[1] < 50                       # next is the halving-5 estimate
    assert pb.NEXT_HALVING_EST > pb.HALVING_DATES[-1]


def test_s2f_from_committed_coinmetrics(cm):
    df, fit = pb.s2f_frame(cm)
    last = df.dropna(subset=["sf", "model_fit"]).iloc[-1]
    assert 90 < last["sf"] < 160                # ~120 after the 2024 halving
    assert 2.0 < fit["b"] < 4.0 and fit["r2"] > 0.8 and fit["n"] > 150
    # classic PlanB model: exp(14.6) * SF^3.3 / supply
    assert last["model_classic"] == pytest.approx(np.exp(14.6) * last["sf"] ** 3.3 / last["supply"])
    assert last["multiple"] == pytest.approx(last["price"] / last["model_fit"])


def test_wma_frame_constant_and_geometric_le_arithmetic(cm):
    idx = pd.date_range("2015-01-01", periods=7 * 260, freq="D")
    flat = pb.wma_frame(pd.Series(100.0, index=idx)).dropna()
    assert np.allclose(flat["multiple"], 1) and np.allclose(flat["am_gm_spread"], 0)
    real = pb.wma_frame(pb.btc_daily(cm)["price"]).dropna(subset=["wma", "gma"])
    assert (real["gma"] <= real["wma"] * (1 + 1e-12)).all()
    assert len(pb.weekly_close(pb.btc_daily(cm)["price"]).index.dayofweek.unique()) == 1   # Fridays only


def test_stage_rules():
    assert pb.stage_for(40, 50, 60, 70, 61) == "Below realized price"
    assert pb.stage_for(100, 50, 80, 90, 79) == "Bull"
    assert pb.stage_for(70, 50, 80, 90, 81) == "Bear"
    assert pb.stage_for(85, 50, 80, 90, 79) == "Recovery"
    assert pb.stage_for(85, 50, 80, 90, 81) == "Distribution"
    assert pb.stage_for(85, np.nan, 80, 90, 81) is None


def test_cycle_frame_uses_coinmetrics_realized_price(cm):
    m = pb.cycle_frame(cm)
    d = pb.btc_daily(cm)
    day = d.index[-1]
    want = cm.loc[day, "CapMrktCurUSD"] / cm.loc[day, "CapMVRVCur"] / cm.loc[day, "SplyCur"]
    assert m["realized_price"].iloc[-1] == pytest.approx(want)
    assert m["p2y"].iloc[-1] == pytest.approx(d["price"].iloc[-730:].mean())
    assert m["p5m"].iloc[-1] == pytest.approx(d["price"].iloc[-150:].mean())
    assert set(m["stage"].dropna()) <= set(pb.STAGES)


def test_halving_paths_start_at_one(cm):
    paths = pb.halving_paths(pb.btc_daily(cm)["price"])
    assert len(paths) == 4
    for s in paths.values():
        assert s.loc[0] == pytest.approx(1.0)
        assert s.index.min() >= -365 and s.index.max() <= 1460


# ------------------------------------------------------------------ cross-asset data
def _yahoo_payload(days, closes, adj=None):
    ts = [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in days]
    ind = {"quote": [{"close": closes}]}
    if adj is not None:
        ind["adjclose"] = [{"adjclose": adj}]
    return {"chart": {"result": [{"timestamp": ts, "indicators": ind}]}}


def test_parse_yahoo_weekly_prefers_adjclose_and_uses_fridays():
    days = pd.date_range("2026-11-30", "2026-12-11", freq="B")
    s = pb.parse_yahoo_weekly(_yahoo_payload(days, list(range(1, len(days) + 1)),
                                             [v * 0.5 for v in range(1, len(days) + 1)]), "TLT")
    assert list(s.index) == [pd.Timestamp("2026-12-04"), pd.Timestamp("2026-12-11")]
    assert list(s) == [2.5, 5.0]
    s2 = pb.parse_yahoo_weekly(_yahoo_payload(days, list(range(1, len(days) + 1))), "^GSPC")
    assert list(s2) == [5.0, 10.0]


def test_merge_cross_chains_live_onto_csv():
    idx = pd.to_datetime(["2026-11-20", "2026-11-27", "2026-12-04"])
    csv = pd.DataFrame({"TLT": [10.0, 11.0, 12.0]}, index=idx)
    live = pd.DataFrame({"TLT": [24.0, 26.0]}, index=pd.to_datetime(["2026-12-04", "2026-12-11"]))
    out = pb.merge_cross(csv, live)
    assert out.loc["2026-12-04", "TLT"] == 12.0           # the committed value is kept
    assert out.loc["2026-12-11", "TLT"] == pytest.approx(13.0)   # 26 * 12/24
    assert pb.merge_cross(None, None) is None


def test_drop_open_week():
    df = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.to_datetime(["2026-12-11", "2026-12-18"]))
    assert list(pb.drop_open_week(df, today="2026-12-17").index) == [pd.Timestamp("2026-12-11")]
    assert len(pb.drop_open_week(df, today="2026-12-19")) == 2


def test_risk_return_on_smooth_growth():
    idx = pd.date_range("2010-01-01", periods=52 * 12, freq="W-FRI")
    t = np.arange(len(idx)) / 52.0
    noise = np.where(np.arange(len(idx)) % 2 == 0, 1.01, 0.99)
    panel = pd.DataFrame({"BTC": 100 * 1.10 ** t * noise, "^GSPC": 100 * 1.05 ** t}, index=idx)
    rr = pb.risk_return(panel, 10).set_index("symbol")
    assert rr.loc["^GSPC", "return"] == pytest.approx(0.05, abs=0.002)
    assert rr.loc["^GSPC", "vol"] == pytest.approx(0, abs=1e-6)
    assert rr.loc["BTC", "vol"] > 0.1
    assert rr.loc["BTC", "asset"] == "Bitcoin"


def test_btc_spx_fit_recovers_power(cm):
    cross = pd.DataFrame({"^GSPC": pb.weekly_close(pb.btc_daily(cm)["price"]) ** 0.25})
    df, info = pb.btc_spx_fit(cm, cross)
    assert info["b"] == pytest.approx(4.0, rel=0.05) and info["r2"] > 0.99
    assert pb.btc_spx_fit(cm, None) is None


def test_committed_cross_asset_csv():
    df = pb.read_cross_csv()
    assert df is not None
    assert list(df.columns) == list(pb.CROSS_ASSETS)
    assert df.index[0] <= pd.Timestamp("2009-01-09") and df.index.is_monotonic_increasing
    assert (df.index.dayofweek == 4).all()                       # Friday closes
    assert df.index[-1] < pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    assert df.notna().all(axis=1).mean() > 0.97 and (df.dropna() > 0).all().all()  # Shanghai Composite is shut for some holiday weeks


def test_return_risk_includes_sti_indices_and_commodities(cm):
    added = {"^STI", "^N225", "^STOXX50E", "^FTSE", "^HSI", "SI=F", "CL=F", "HG=F", "^KS11", "000001.SS"}
    assert added <= set(pb.CROSS_ASSETS)
    assert set(pb.ASSET_GROUPS) == set(pb.CROSS_ASSETS) | {"BTC"}
    df = pb.read_cross_csv()
    for sym in pb.CROSS_ASSETS:
        s = df[sym].dropna()
        assert len(s) > 500 and (s > 0).all(), sym          # positive closes, so weekly log returns are defined
        assert s.index[-1] == df.index[-1], sym
    panel = pb.weekly_panel(cm, df)
    for years in pb.RR_WINDOWS.values():
        rr = pb.risk_return(panel, years)
        assert set(rr["symbol"]) == set(pb.CROSS_ASSETS) | {"BTC"}, years
        assert np.isfinite(rr["return"]).all() and (rr["vol"] > 0).all()


def test_return_risk_labels_do_not_overlap(cm):
    """Every window draws one label per asset, and the placed label boxes stay apart at the reference size."""
    panel = pb.weekly_panel(cm, pb.read_cross_csv())
    for years in pb.RR_WINDOWS.values():
        rr = pb.risk_return(panel, years).reset_index(drop=True)
        fig = pbc.figure_risk_return(rr, f"{years} years")
        labels = [a for a in fig.layout.annotations if a.text in set(rr["asset"])]
        assert sorted(a.text for a in labels) == sorted(rr["asset"]), years
        m = fig.layout.margin
        W, H = pbc.RR_WIDTH, pbc.RR_HEIGHT
        pw, ph = W - m.l - m.r, H - m.t - m.b
        (x0, x1), (y0, y1) = fig.layout.xaxis.range, fig.layout.yaxis.range
        boxes = []
        for _, row in rr.iterrows():
            a = [a for a in labels if a.text == row["asset"]][0]
            dx = a.ax if a.showarrow else a.xshift
            dy = a.ay if a.showarrow else -a.yshift
            px = m.l + (row["vol"] - x0) / (x1 - x0) * pw
            py = m.t + ph - (row["return"] - y0) / (y1 - y0) * ph
            w, h = pbc._text_width(row["asset"]) + 4, pbc.LABEL_FONT * 1.25 + 2
            cx, cy = px + dx, py + dy
            boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ix = min(a[2], b[2]) - max(a[0], b[0])
                iy = min(a[3], b[3]) - max(a[1], b[1])
                assert not (ix > 0 and iy > 0), (years, rr["asset"][i], rr["asset"][j])
        notes = [" ".join((a.text or "").replace("<br>", " ").split()) for a in fig.layout.annotations
                 if a.yref == "paper" and "Annualized return =" in (a.text or "")]
        assert notes and all(name in notes[0] for name in ("STI", "Nikkei 225", "Euro Stoxx 50", "FTSE 100",
                                                             "Hang Seng", "KOSPI", "Shanghai Composite", "silver", "WTI crude oil", "copper"))


def test_cross_csv_not_rewritten_when_an_asset_is_missing(tmp_path):
    src = pb.read_cross_csv()
    path = tmp_path / pb.CROSS_CSV
    src.to_csv(path, index_label="date")
    before = path.read_bytes()

    def fake_fetch(**kwargs):
        return src.drop(columns=["^STI"])

    orig = pb.fetch_cross_asset
    pb.fetch_cross_asset = fake_fetch
    try:
        with pytest.raises(RuntimeError, match="STI"):
            pb.write_cross_csv(data_dir=tmp_path)
    finally:
        pb.fetch_cross_asset = orig
    assert path.read_bytes() == before


def test_no_bgeometrics_or_planb_media_in_plan_b_files():
    for rel in ("lib/plan_b.py", "lib/plan_b_charts.py", "page_sections/plan_b.py", "pages/20_Plan_B.py",
                "data/plan_b_cross_asset.csv"):
        text = (ROOT / rel).read_text(encoding="utf-8").lower()
        assert "bgeometrics.com" not in text and "bitcoin-data.com" not in text, rel
        assert "pbs.twimg.com" not in text and "t.co/" not in text, rel
    assert not [p for p in ROOT.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
                and "plan" in p.name.lower() and ".git" not in p.parts]


# ------------------------------------------------------------------ charts and page
def test_figures_build_from_committed_data(cm):
    cross = pb.read_cross_csv()
    price = pb.btc_daily(cm)["price"]
    w = pb.wma_frame(price)
    figs = [pbc.figure_s2f(*pb.s2f_frame(cm)), pbc.figure_wma(w), pbc.figure_am_gm(w),
            pbc.figure_rsi(pb.rsi_frame(price)), pbc.figure_cycle(pb.cycle_frame(cm)),
            pbc.figure_halving_paths(pb.halving_paths(price)),
            pbc.figure_risk_return(pb.risk_return(pb.weekly_panel(cm, cross), 5), "5 years"),
            pbc.figure_btc_spx(*pb.btc_spx_fit(cm, cross))]
    titles = [f.layout.title.text for f in figs]
    assert len(set(titles)) == 8
    for f in figs:
        assert any("MCM Analytics" in (a.text or "") for a in f.layout.annotations)


def test_page_renders_eight_charts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "20_Plan_B.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [e.value for e in at.error], [e.value for e in at.error]
    assert [t.value for t in at.title] == ["🅱️ Plan B"]
    charts = at.get("plotly_chart")
    titles = [json.loads(c.proto.spec)["layout"]["title"]["text"] for c in charts]
    assert len(titles) == 8 and len(set(titles)) == 8, titles
    assert any("stock-to-flow" in t.lower() for t in titles)
    assert any("200-week moving average" in t for t in titles)


def test_page_wiring_docs_and_pipeline():
    sec = (ROOT / "page_sections" / "plan_b.py").read_text(encoding="utf-8")
    assert "oc.read_coinmetrics_csv()" in sec and '"btc_onchain_cm_wide"' in sec and "pb.read_cross_csv()" in sec
    assert "Plan B" in (ROOT / "Home.py").read_text(encoding="utf-8")
    assert "Plan B" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pages/20_Plan_B.py" in (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    pipe = Path("/home/box/mcm_tools/run_home_pipeline.py")
    if pipe.is_file():
        assert '"Plan_B"' in pipe.read_text(encoding="utf-8")
