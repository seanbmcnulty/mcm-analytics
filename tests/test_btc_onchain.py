"""Bitcoin realized profit and loss (lib/btc_onchain.py, lib/btc_onchain_charts.py, page_sections/btc_onchain.py).

Every HTTP call is a stub: these tests never touch BGeometrics (10 requests an hour, 15 a day per IP)
or CoinMetrics.
"""
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import btc_onchain as oc
from lib import btc_onchain_charts as occ

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("test tried a real HTTP request")
    monkeypatch.setattr(oc.requests, "get", boom)
    oc.bg_reset()
    yield
    oc.bg_reset()


class Resp:
    def __init__(self, payload=None, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def cm_rows(dates, prices, mvrv):
    return [{"asset": "btc", "time": f"{d}T00:00:00.000000000Z", "PriceUSD": str(p),
             "CapMVRVCur": str(m), "CapMrktCurUSD": str(p * 19_000_000)}
            for d, p, m in zip(dates, prices, mvrv)]


# ----------------------------------------------------------- CoinMetrics
def test_parse_coinmetrics_derives_realized_cap_and_price():
    df = oc.parse_coinmetrics(cm_rows(["2026-12-11", "2026-12-12"], [40_000, 50_000], [0.8, 1.25]))
    assert list(df.index) == [pd.Timestamp("2026-12-11"), pd.Timestamp("2026-12-12")]
    assert df["realized_price"].tolist() == pytest.approx([50_000, 40_000])             # price / MVRV
    assert df["realized_cap"].tolist() == pytest.approx([40_000 * 19e6 / 0.8, 50_000 * 19e6 / 1.25])
    assert df["realized_cap"].iloc[0] / 19e6 == pytest.approx(df["realized_price"].iloc[0])  # per coin


def test_parse_coinmetrics_bad_mvrv_is_nan_not_inf():
    df = oc.parse_coinmetrics(cm_rows(["2026-12-11"], [40_000], [0]))
    assert np.isnan(df["realized_price"].iloc[0]) and np.isnan(df["realized_cap"].iloc[0])


def test_fetch_coinmetrics_follows_pages_and_raises_on_empty():
    calls = []

    def get(url, params=None, timeout=None, headers=None):
        calls.append((url, params))
        if len(calls) == 1:
            return Resp({"data": cm_rows(["2026-12-10"], [1, ], [1]), "next_page_url": "https://next/page2"})
        return Resp({"data": cm_rows(["2026-12-11"], [2], [1])})
    df = oc.fetch_coinmetrics(get=get)
    assert len(df) == 2 and calls[0][0] == oc.CM_URL and calls[1][0] == "https://next/page2"
    assert calls[0][1]["metrics"] == "PriceUSD,CapMVRVCur,CapMrktCurUSD" and calls[0][1]["assets"] == "btc"
    with pytest.raises(RuntimeError):
        oc.fetch_coinmetrics(get=lambda *a, **k: Resp({"data": []}))


# ----------------------------------------------------------- BGeometrics
def bg_rows(field, dates, vals):
    return [{"d": d, "unixTs": 0, field: v} for d, v in zip(dates, vals)]


def test_parse_bgeometrics_keeps_sign_and_sorts():
    s = oc.parse_bgeometrics(bg_rows("realizedLoss", ["2026-12-12", "2026-12-11"], [-2.5e9, -1e9]), "realizedLoss")
    assert s.index.is_monotonic_increasing and s.iloc[-1] == -2.5e9


def test_parse_bgeometrics_rejects_error_bodies():
    for bad in ({"error": "rate limit"}, [], [{"d": "2026-12-12"}], "oops"):
        with pytest.raises(ValueError):
            oc.parse_bgeometrics(bad, "realizedLoss")


def test_fetch_bgeometrics_url_params_and_429():
    seen = {}

    def get(url, params=None, timeout=None, headers=None):
        seen.update(url=url, params=params)
        return Resp(bg_rows("realizedProfit", ["2026-12-12"], [3.7e8]))
    s = oc.fetch_bgeometrics("profit", get=get, today=date(2026, 12, 13))
    assert seen["url"] == "https://bitcoin-data.com/v1/realized-profit"
    assert seen["params"] == {"startday": "2022-12-13", "endday": "2026-12-13"}      # 1461 days back = the free 4 years
    assert s.iloc[0] == 3.7e8
    with pytest.raises(oc.RateLimited):
        oc.fetch_bgeometrics("loss", get=lambda *a, **k: Resp({}, 429))
    with pytest.raises(RuntimeError):
        oc.fetch_bgeometrics("loss", get=lambda *a, **k: Resp({}, 500))


class FakeBG:
    """Counts calls; first ``ok`` calls succeed, then 429."""
    def __init__(self, ok=2):
        self.n, self.ok = 0, ok

    def __call__(self, url, params=None, timeout=None, headers=None):
        self.n += 1
        if self.n > self.ok:
            return Resp({}, 429)
        if "realized-profit" in url:
            return Resp(bg_rows("realizedProfit", ["2026-12-11", "2026-12-12"], [1e8, 2e8]))
        return Resp(bg_rows("realizedLoss", ["2026-12-11", "2026-12-12"], [-3e8, -1e8]))


def test_load_bgeometrics_uses_two_calls_then_memory():
    get = FakeBG(ok=2)
    a = oc.load_bgeometrics(get=get, now=1000.0)
    assert get.n == 2 and set(a) == {"profit", "loss", "fetched"}
    b = oc.load_bgeometrics(get=get, now=1000.0 + oc.BG_TTL - 1)
    assert b is a and get.n == 2                      # no extra request inside the 6 h window


def test_load_bgeometrics_after_ttl_with_429_returns_stale_and_backs_off():
    get = FakeBG(ok=2)
    a = oc.load_bgeometrics(get=get, now=0.0)
    t = oc.BG_TTL + 10
    b = oc.load_bgeometrics(get=get, now=t)           # refetch hits 429
    assert b is a and get.n == 3                      # one call tried, stale data returned
    c = oc.load_bgeometrics(get=get, now=t + 600)     # still backing off: no call at all
    assert c is a and get.n == 3
    oc.load_bgeometrics(get=get, now=t + oc.BG_BACKOFF + 1)
    assert get.n == 4                                 # retries after the back-off


def test_load_bgeometrics_429_without_store_raises_then_backs_off():
    get = FakeBG(ok=0)
    with pytest.raises(oc.RateLimited):
        oc.load_bgeometrics(get=get, now=0.0)
    assert get.n == 1                                 # the first call failed, the second was never sent
    with pytest.raises(oc.RateLimited):
        oc.load_bgeometrics(get=get, now=60.0)
    assert get.n == 1                                 # backing off


def test_clearing_app_caches_does_not_reset_bgeometrics_store():
    from lib import data_hub
    get = FakeBG(ok=2)
    oc.load_bgeometrics(get=get, now=0.0)
    data_hub.clear_jobs()
    data_hub.store_clear()
    oc.load_bgeometrics(get=get, now=5.0)
    assert get.n == 2


def test_other_errors_return_stale_store():
    get = FakeBG(ok=2)
    a = oc.load_bgeometrics(get=get, now=0.0)

    def broken(*aa, **k):
        raise ConnectionError("down")
    assert oc.load_bgeometrics(get=broken, now=oc.BG_TTL + 1) is a
    oc.bg_reset()
    with pytest.raises(ConnectionError):
        oc.load_bgeometrics(get=broken, now=0.0)


# ----------------------------------------------------------- the frame
def make_cm():
    # 2021 all-time high 60k, then lower; window days after.
    days = pd.date_range("2021-11-01", "2023-01-10")
    price = pd.Series(np.linspace(30_000, 20_000, len(days)), index=days)
    price.loc["2021-11-10"] = 60_000
    price.loc["2023-01-05"] = 61_000                        # a new all-time high inside the window
    mvrv = pd.Series(1.2, index=days)
    rows = cm_rows([d.strftime("%Y-%m-%d") for d in days], price.tolist(), mvrv.tolist())
    return oc.parse_coinmetrics(rows)


def pl_series(cm, window_start, loss_val, profit_val, sign=-1):
    idx = cm.index[cm.index >= window_start]
    return (pd.Series(profit_val, index=idx, dtype=float), pd.Series(sign * loss_val, index=idx, dtype=float))


def test_build_frame_units_abs_loss_and_shading():
    cm = make_cm()
    idx = cm.index[cm.index >= "2023-01-01"]
    profit = pd.Series(1e9, index=idx)
    loss = pd.Series(-2e9, index=idx)                       # BGeometrics sends losses negative
    loss.loc["2023-01-03"] = -5e8                           # profit wins that day
    df = oc.build_frame(cm, profit, loss)
    cap = cm["realized_cap"].loc["2023-01-02"]
    assert df.loc["2023-01-02", "loss_pct"] == pytest.approx(2e9 / cap) and df["loss_pct"].min() >= 0
    assert df.loc["2023-01-02", "profit_pct"] == pytest.approx(1e9 / cap)
    assert bool(df.loc["2023-01-02", "loss_gt_profit"]) and not bool(df.loc["2023-01-03", "loss_gt_profit"])
    assert 0.0 < df["loss_pct"].max() < 0.03                # in the screenshot's 0.000 to 0.030 range
    assert df.index.min() == pd.Timestamp("2023-01-01") and df.index.max() == cm.index.max()


def test_build_frame_positive_loss_input_is_also_fine():
    cm = make_cm()
    p, l = pl_series(cm, "2023-01-01", 1e9, 5e8, sign=+1)
    df = oc.build_frame(cm, p, l)
    assert (df["loss_pct"] > 0).all()


def test_all_time_highs_use_full_history_not_just_the_window():
    cm = make_cm()
    p, l = pl_series(cm, "2023-01-01", 1e9, 5e8)
    df = oc.build_frame(cm, p, l)
    # 2023 prices are below the 2021 high of 60k, so only the 61k day in the window is an ATH
    assert df.index[df["ath"]].tolist() == [pd.Timestamp("2023-01-05")]


def test_zero_zero_days_are_blank_gaps():
    cm = make_cm()
    p, l = pl_series(cm, "2023-01-01", 1e9, 5e8)
    p.loc["2023-01-04"], l.loc["2023-01-04"] = 0.0, 0.0
    df = oc.build_frame(cm, p, l)
    assert np.isnan(df.loc["2023-01-04", "loss_pct"]) and not bool(df.loc["2023-01-04", "loss_gt_profit"])
    st = oc.frame_stats(df)
    assert st["gap_days"] == [pd.Timestamp("2023-01-04")]
    assert np.isfinite(st["loss_pct"]) and st["pl_date"] == df.index[-1]


def test_dates_only_in_one_series_are_dropped():
    cm = make_cm()
    p, l = pl_series(cm, "2023-01-01", 1e9, 5e8)
    p = p.iloc[:-1]                                         # profit is a day behind
    df = oc.build_frame(cm, p, l)
    assert df.index.max() == p.index.max()


def test_frame_without_bgeometrics_is_price_only_four_year_window():
    cm = make_cm()
    df = oc.build_frame(cm, None, None, window_days=100)
    assert "loss_pct" not in df and len(df) == 100
    st = oc.frame_stats(df)
    assert st["has_pl"] is False and st["price"] == pytest.approx(df["price"].iloc[-1])


def test_frame_stats_values():
    cm = make_cm()
    p, l = pl_series(cm, "2023-01-01", 1e9, 5e8)
    l.loc["2023-01-06"] = -9e9
    st = oc.frame_stats(oc.build_frame(cm, p, l))
    assert st["peak_loss_date"] == pd.Timestamp("2023-01-06")
    assert st["above_ref_days"] == int((np.abs(l) / cm["realized_cap"].reindex(l.index) > oc.REF_LEVEL).sum())


# ----------------------------------------------------------- figure
def _frame():
    cm = make_cm()
    idx = cm.index[cm.index >= "2022-01-01"]
    rng = np.random.default_rng(3)
    p = pd.Series(rng.uniform(2e8, 2e9, len(idx)), index=idx)
    l = pd.Series(-rng.uniform(2e8, 2e9, len(idx)), index=idx)
    return oc.build_frame(cm, p, l)


def test_figure_has_every_element_on_the_right_axes():
    df = _frame()
    st = oc.frame_stats(df)
    fig = occ.figure_realized_pl(df, st)
    names = {t.name: t for t in fig.data}
    assert {"Losses > profit", "Realized profit (LHS)", "Realized loss (LHS)", "Realized price (RHS)",
            "Bitcoin price (RHS)", "All-time high (RHS)"} <= set(names)
    assert names["Realized loss (LHS)"].yaxis in (None, "y") and names["Bitcoin price (RHS)"].yaxis == "y2"
    assert names["Realized loss (LHS)"].fill == "tozeroy" and names["Realized profit (LHS)"].line.dash == "dash"
    assert fig.layout.yaxis2.type == "log" and fig.layout.yaxis.type in (None, "linear")
    assert len(names["Losses > profit"].x) == int(df["loss_gt_profit"].sum())
    # plotted loss equals loss / realized cap, positive
    assert np.allclose(names["Realized loss (LHS)"].y, df["loss_pct"].to_numpy())
    assert min(names["Realized loss (LHS)"].y) >= 0
    ref = [s for s in fig.layout.shapes if s.y0 == oc.REF_LEVEL and s.y1 == oc.REF_LEVEL]
    assert len(ref) == 1 and ref[0].line.dash == "dot"
    assert fig.layout.yaxis.range[0] == 0 and fig.layout.yaxis.range[1] >= oc.REF_LEVEL


def test_halving_line_only_for_halvings_inside_the_window():
    cm = make_cm()
    fig = occ.figure_realized_pl(_frame(), oc.frame_stats(_frame()))
    assert not [a for a in fig.layout.annotations if a.text and a.text.startswith("Halving")]   # 2022-23 window
    # a window covering 2024-04-20
    days = pd.date_range("2023-01-01", "2026-12-12")
    rows = cm_rows([d.strftime("%Y-%m-%d") for d in days], np.linspace(20_000, 90_000, len(days)).tolist(), [1.1] * len(days))
    cm2 = oc.parse_coinmetrics(rows)
    df = oc.build_frame(cm2, pd.Series(1e9, index=days), pd.Series(-1e9, index=days))
    fig2 = occ.figure_realized_pl(df, oc.frame_stats(df))
    labels = [a.text for a in fig2.layout.annotations if a.text and a.text.startswith("Halving")]
    assert labels == ["Halving 4"]
    xs = [s.x0 for s in fig2.layout.shapes if s.type == "line" and s.yref == "paper" and s.x0 == pd.Timestamp("2024-04-20")]
    assert len(xs) == 1


def test_figure_without_profit_and_loss_still_draws_and_has_no_math_dollars():
    cm = make_cm()
    df = oc.build_frame(cm, None, None, window_days=200)
    fig = occ.figure_realized_pl(df, oc.frame_stats(df))
    assert {t.name for t in fig.data} >= {"Bitcoin price (RHS)", "Realized price (RHS)"}
    assert "Realized loss (LHS)" not in {t.name for t in fig.data}
    for f in (fig, occ.figure_realized_pl(_frame(), oc.frame_stats(_frame()))):
        for a in f.layout.annotations:
            assert (a.text or "").count("$") < 2          # "$a ... $b" would render as maths
    fig.to_dict()


def test_title_is_our_own_wording():
    assert occ.TITLE == "Bitcoin realized profit and loss (% of realized cap)"
    fig = occ.figure_realized_pl(_frame(), oc.frame_stats(_frame()))
    assert "Capitulation" not in json.dumps(fig.to_dict(), default=str)


# ----------------------------------------------------------- repo hygiene and wiring
def test_no_bgeometrics_data_in_the_repo():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for f in tracked:
        low = f.lower()
        assert not (low.startswith("data/") and any(k in low for k in ("realized", "bgeometrics", "onchain"))), f
    for f in tracked:
        if f.startswith("data/") and f.endswith(".csv"):
            head = (ROOT / f).read_text(encoding="utf-8", errors="ignore")[:300].lower()
            assert "realizedloss" not in head and "realized_loss" not in head and "realizedprofit" not in head, f
    src = (ROOT / "lib" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "to_csv" not in src and "open(" not in src


def test_section_is_wired_into_the_page_and_uses_the_background_job_pattern():
    page = (ROOT / "pages" / "18_Bitcoin_On_Chain.py").read_text(encoding="utf-8")
    assert '"btc_onchain.py"' in page and "Bitcoin On-Chain" in page
    assert "st.set_page_config(" in page
    others = [p for p in (ROOT / "pages").glob("*.py") if p.name != "18_Bitcoin_On_Chain.py"]
    assert not [p for p in others if "btc_onchain.py" in p.read_text(encoding="utf-8")]   # drawn on one page only
    sec = (ROOT / "page_sections" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "st.set_page_config(" not in sec
    assert "data_hub.topup" in sec and "oc.BG_TTL" in sec and "load_bgeometrics" in sec
    assert "read_csv" not in sec
