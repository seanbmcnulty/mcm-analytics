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
        # data/btc_onchain_coinmetrics.csv (17 Dec 2026) is CoinMetrics Community data, which may be committed
        assert not (low.startswith("data/") and any(k in low for k in ("realized", "bgeometrics"))), f
        assert not (low.startswith("data/") and "onchain" in low and f != "data/" + oc.CM_CSV), f
    for f in tracked:
        if f.startswith("data/") and f.endswith(".csv"):
            head = (ROOT / f).read_text(encoding="utf-8", errors="ignore")[:300].lower()
            assert "realizedloss" not in head and "realized_loss" not in head and "realizedprofit" not in head, f
    src = (ROOT / "lib" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "open(" not in src
    # the only file written is the CoinMetrics CSV (write_coinmetrics_csv); nothing BGeometrics touches disk
    assert src.count("to_csv") == 1 and "out.to_csv(path, float_format" in src
    head = (ROOT / "data" / oc.CM_CSV).read_text(encoding="utf-8").splitlines()[0]
    assert head == "date," + ",".join(oc.CM_WIDE_METRICS)


def test_section_is_wired_into_the_page_and_uses_the_background_job_pattern():
    page = (ROOT / "pages" / "18_Bitcoin_On_Chain.py").read_text(encoding="utf-8")
    assert '"btc_onchain.py"' in page and "Bitcoin On-Chain" in page
    assert "st.set_page_config(" in page
    others = [p for p in (ROOT / "pages").glob("*.py") if p.name != "18_Bitcoin_On_Chain.py"]
    assert not [p for p in others if "btc_onchain.py" in p.read_text(encoding="utf-8")]   # drawn on one page only
    sec = (ROOT / "page_sections" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "st.set_page_config(" not in sec
    assert "data_hub.topup" in sec and "load_bgeometrics_all" in sec   # one shared daily BGeometrics job
    assert sec.count('topup("btc_onchain_bg') == 1   # job name + its info lookup: a single BGeometrics job
    assert "read_csv" not in sec


# =========================================================== extended on-chain set (17 Dec 2026)
CSV_PATH = ROOT / "data" / oc.CM_CSV


def wide_rows(dates, **cols):
    rows = []
    for i, d in enumerate(dates):
        row = {"asset": "btc", "time": f"{d}T00:00:00.000000000Z"}
        for k, v in cols.items():
            row[k] = None if v[i] is None else str(v[i])
        rows.append(row)
    return rows


def wide_frame(n=800, start="2020-01-01", partial_tail=True):
    idx = pd.date_range(start, periods=n, freq="D")
    t = np.arange(n, dtype=float)
    price = 10_000 + 50 * t + 2_000 * np.sin(t / 40)
    df = pd.DataFrame({
        "PriceUSD": price,
        "CapMVRVCur": 1.2 + 0.5 * np.sin(t / 60),
        "CapMrktCurUSD": price * 18_500_000,
        "SplyCur": np.full(n, 18_500_000.0),
        "HashRate": 1e8 * (1 + t / n) * (1 + 0.05 * np.sin(t / 25)),
        "IssTotUSD": price * 450 * (1 + 0.1 * np.cos(t / 15)),
        "SplyExNtv": 2_500_000 + 100_000 * np.sin(t / 90),
        "FlowInExNtv": 30_000 + 5_000 * np.sin(t / 7),
        "FlowOutExNtv": 30_000 + 5_000 * np.cos(t / 9),
    }, index=pd.DatetimeIndex(idx, name="date"))
    if partial_tail:   # latest day: price etc. published, MVRV / market cap / supply not yet
        df.loc[df.index[-1], list(oc.CM_CORE[1:])] = np.nan
    return df


def _title(fig):
    return fig.layout.title.text


# ----------------------------------------------------------- committed CoinMetrics CSV and partial days
def test_committed_coinmetrics_csv_loads_with_full_history_and_no_partial_tail():
    df = oc.read_coinmetrics_csv()
    assert df is not None and list(df.columns) == list(oc.CM_WIDE_METRICS)
    assert df.index[0] == pd.Timestamp("2009-01-03") and len(df) > 6000
    assert df[list(oc.CM_CORE)].iloc[-1].notna().all()          # last row is a finished day
    assert df.index[-1] < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    assert df.index.is_monotonic_increasing and not df.index.duplicated().any()


def test_drop_partial_days_removes_trailing_incomplete_and_today_rows_only():
    df = wide_frame(20, partial_tail=True)
    out = oc.drop_partial_days(df, today=df.index[-1] + pd.Timedelta(days=1))
    assert len(out) == 19 and out.index[-1] == df.index[-2]
    # a row dated today (UTC) is dropped even if complete
    full = wide_frame(20, partial_tail=False)
    assert oc.drop_partial_days(full, today=full.index[-1]).index[-1] == full.index[-2]
    # an old gap inside the history is kept
    gap = full.copy()
    gap.iloc[5, gap.columns.get_loc("CapMVRVCur")] = np.nan
    assert len(oc.drop_partial_days(gap, today=full.index[-1] + pd.Timedelta(days=1))) == 20
    # two trailing partial rows both go
    two = full.copy()
    two.iloc[-2:, two.columns.get_loc("SplyCur")] = np.nan
    assert len(oc.drop_partial_days(two, today=full.index[-1] + pd.Timedelta(days=1))) == 18


def test_parse_wide_and_fetch_wide_drop_partial_day():
    rows = wide_rows(["2026-12-14", "2026-12-15", "2026-12-16"], PriceUSD=[1, 2, 3], CapMVRVCur=[1, 1, None],
                     CapMrktCurUSD=[5, 6, None], SplyCur=[7, 7, None], HashRate=[1, 1, 1])
    df = oc.parse_coinmetrics_wide(rows)
    assert list(df.columns) == list(oc.CM_WIDE_METRICS) and np.isnan(df["CapMVRVCur"].iloc[-1])
    assert np.isnan(df["SplyExNtv"]).all()                     # absent metric -> NaN column
    calls = []

    def get(url, params=None, timeout=None, headers=None):
        calls.append(params)
        return Resp({"data": rows})
    live = oc.fetch_coinmetrics_wide(get=get, today="2026-12-17")
    assert list(live.index) == [pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-15")]
    assert calls[0]["metrics"] == ",".join(oc.CM_WIDE_METRICS)
    with pytest.raises(RuntimeError):
        oc.fetch_coinmetrics_wide(get=lambda *a, **k: Resp({"data": []}))


def test_read_csv_missing_returns_none_and_writer_round_trips(tmp_path):
    assert oc.read_coinmetrics_csv(data_dir=tmp_path) is None
    src = wide_frame(50, partial_tail=True)
    rows = [{"asset": "btc", "time": f"{d:%Y-%m-%d}T00:00:00.000000000Z",
             **{c: (None if pd.isna(v) else repr(float(v))) for c, v in r.items()}} for d, r in src.iterrows()]
    info = oc.write_coinmetrics_csv(data_dir=tmp_path, get=lambda *a, **k: Resp({"data": rows}),
                                    today=src.index[-1] + pd.Timedelta(days=1))
    assert info["rows"] == 49
    back = oc.read_coinmetrics_csv(data_dir=tmp_path, today=src.index[-1] + pd.Timedelta(days=1))
    assert len(back) == 49 and back["PriceUSD"].tolist() == pytest.approx(src["PriceUSD"].iloc[:-1].tolist(), rel=1e-6)
    assert sorted(p.name for p in tmp_path.iterdir()) == [oc.CM_CSV]


def test_merge_coinmetrics_live_wins_and_csv_fills():
    csv = wide_frame(10, partial_tail=False)
    live = csv.iloc[5:].copy()
    live["PriceUSD"] += 1
    live.loc[live.index[-1] + pd.Timedelta(days=1)] = live.iloc[-1]
    live.loc[live.index[-1], list(oc.CM_CORE[1:])] = np.nan      # live partial tail
    today = live.index[-1] + pd.Timedelta(days=1)
    m = oc.merge_coinmetrics(csv, live, today=today)
    assert len(m) == 10 and m["PriceUSD"].iloc[0] == csv["PriceUSD"].iloc[0]
    assert m["PriceUSD"].iloc[-1] == csv["PriceUSD"].iloc[-1] + 1
    assert oc.merge_coinmetrics(csv, None, today=today).equals(csv)
    assert oc.merge_coinmetrics(None, None) is None


def test_realized_pl_frame_from_wide_matches_old_parser():
    rows = cm_rows(["2026-12-11", "2026-12-12"], [40_000, 50_000], [0.8, 1.25])
    old = oc.parse_coinmetrics(rows)
    new = oc.coinmetrics_for_realized_pl(oc.parse_coinmetrics_wide(rows))
    pd.testing.assert_frame_equal(old, new, check_freq=False, check_dtype=False)


# ----------------------------------------------------------- derived metrics
def test_mvrv_zscore_and_nupl_definitions():
    cm = wide_frame(400, partial_tail=False)
    m = oc.mvrv_frame(cm)
    rc = cm["CapMrktCurUSD"] / cm["CapMVRVCur"]
    assert m["realized_cap"].tolist() == pytest.approx(rc.tolist())
    sd = cm["CapMrktCurUSD"].expanding(min_periods=30).std(ddof=0)
    exp = ((cm["CapMrktCurUSD"] - rc) / sd).iloc[29:]
    assert m["mvrv_z"].iloc[29:].tolist() == pytest.approx(exp.tolist())
    assert m["mvrv_z"].iloc[:29].isna().all()
    assert m["nupl"].tolist() == pytest.approx((1 - 1 / cm["CapMVRVCur"]).tolist())
    real = oc.mvrv_frame(oc.read_coinmetrics_csv())
    assert real.index[0] == pd.Timestamp("2010-07-18") and real.iloc[-1].notna().all()


def test_puell_is_issuance_over_365d_mean():
    cm = wide_frame(500, partial_tail=False)
    p = oc.puell_frame(cm)
    assert len(p) == 500 - 364 and p.index[0] == cm.index[364]
    iss = cm["IssTotUSD"]
    assert p["puell"].iloc[0] == pytest.approx(iss.iloc[364] / iss.iloc[:365].mean())
    assert p["puell"].iloc[-1] == pytest.approx(iss.iloc[-1] / iss.iloc[-365:].mean())


def test_exchange_share_and_30d_net_flow():
    cm = wide_frame(100, partial_tail=False)
    e = oc.exchange_frame(cm)
    assert e["exchange_share"].tolist() == pytest.approx((cm["SplyExNtv"] / cm["SplyCur"]).tolist())
    net = cm["FlowInExNtv"] - cm["FlowOutExNtv"]
    assert e["net_flow"].tolist() == pytest.approx(net.tolist())
    assert e["net_flow_30d"].iloc[:29].isna().all()
    assert e["net_flow_30d"].iloc[29] == pytest.approx(net.iloc[:30].sum())
    assert e["net_flow_30d"].iloc[-1] == pytest.approx(net.iloc[-30:].sum())


def test_hash_ribbons_units_and_recovery_crosses():
    cm = wide_frame(300, partial_tail=False)
    h = oc.hashrate_frame(cm)
    assert h["hashrate"].tolist() == pytest.approx((cm["HashRate"] / 1e6).tolist())   # TH/s -> EH/s
    assert h["ma30"].iloc[29] == pytest.approx(h["hashrate"].iloc[:30].mean())
    assert h["ma60"].iloc[59] == pytest.approx(h["hashrate"].iloc[:60].mean())
    assert not h["capitulation"].iloc[:59].any()
    both = h.dropna(subset=["ma60"])
    assert (both["capitulation"] == (both["ma30"] < both["ma60"])).all()
    rec = h[h["recovery"]]
    rec = oc.hashrate_frame(oc.read_coinmetrics_csv())
    rec = rec[rec["recovery"]]
    h = oc.hashrate_frame(oc.read_coinmetrics_csv())
    assert len(rec) >= 1
    for ts in rec.index:
        i = h.index.get_loc(ts)
        assert h["capitulation"].iloc[i - 1] and not h["capitulation"].iloc[i]


# ----------------------------------------------------------- mempool.space
def test_mempool_difficulty_parsing():
    rows = [[1797059800, 979776, 134676186573113.9, 0.928232], [1231006505, 0, 1, 0],
            [1795756640, 977760, 145088938867954.3, 1.07614], ["bad"], [1, 2]]
    d = oc.parse_difficulty_adjustments(rows)
    assert list(d["height"]) == [0, 977760, 979776]
    assert d["change"].iloc[-1] == pytest.approx(-0.071768) and d["change"].iloc[1] == pytest.approx(0.07614)
    assert d.index[-1] == pd.Timestamp("2026-12-12")
    for bad in ([], {}, None):
        with pytest.raises(ValueError):
            oc.parse_difficulty_adjustments(bad)
    nxt = oc.parse_next_adjustment({"difficultyChange": 5.37, "progressPercent": 35.8,
                                    "estimatedRetargetDate": 1798209327388, "remainingBlocks": 1294,
                                    "previousRetarget": -7.18})
    assert nxt["change"] == pytest.approx(0.0537) and nxt["progress"] == pytest.approx(0.358)
    assert nxt["eta"] == pd.Timestamp(1798209327388, unit="ms") and nxt["remaining_blocks"] == 1294
    with pytest.raises(ValueError):
        oc.parse_next_adjustment({"error": "x"})


def test_fetch_mempool_survives_missing_estimate():
    def get(url, timeout=None, headers=None):
        if url == oc.MEMPOOL_ADJ_URL:
            return Resp([[1797059800, 979776, 1.3e14, 0.93]])
        return Resp({}, 500)
    out = oc.fetch_mempool_difficulty(get=get)
    assert len(out["adjustments"]) == 1 and out["next"] is None


# ----------------------------------------------------------- chart builders
def test_new_coinmetrics_figures_build_with_titles_and_bands():
    cm = oc.read_coinmetrics_csv()
    f = occ.figure_mvrv(oc.mvrv_frame(cm))
    assert "MVRV and MVRV Z-score" in _title(f)
    names = [t.name for t in f.data]
    assert {"MVRV", "MVRV Z-score", "NUPL (RHS)"} <= set(names)
    assert any("Bitcoin price" in (n or "") for n in names)
    p = occ.figure_puell(oc.puell_frame(cm))
    assert "Puell Multiple" in _title(p) and p.layout.yaxis.range[1] == 6.0
    e = occ.figure_exchange(oc.exchange_frame(cm))
    assert "exchange supply" in _title(e) and e.data[0].x[0] >= pd.Timestamp("2013-01-01")
    h = occ.figure_hashrate(oc.hashrate_frame(cm), None)
    assert "Hash Ribbons" in _title(h) and "unavailable" in " ".join(a.text or "" for a in h.layout.annotations)
    for fig in (f, p, e, h):
        blob = json.dumps(fig.to_dict(), default=str)
        assert "MCM Analytics" in blob and "$4" not in _title(fig)


def test_hashrate_figure_with_difficulty_and_next_estimate():
    cm = wide_frame(600, partial_tail=False)
    diff = {"adjustments": oc.parse_difficulty_adjustments([[1600000000, 650000, 1.8e13, 1.05],
                                                          [1601200000, 652016, 1.9e13, 0.97]]),
            "next": oc.parse_next_adjustment({"difficultyChange": 5.3, "progressPercent": 36,
                                              "estimatedRetargetDate": 1798209327388})}
    h = occ.figure_hashrate(oc.hashrate_frame(cm), diff)
    names = [t.name for t in h.data]
    assert "Difficulty (trillions, LHS)" in names and "Adjustment (%, RHS)" in names
    sub = " ".join(a.text or "" for a in h.layout.annotations).replace("<br>", " ")
    assert "next difficulty adjustment estimate +5.3%" in sub


def test_cohort_figures_build_with_partial_series():
    idx = pd.date_range("2023-01-01", periods=50)
    rp = pd.DataFrame({"sth_rp": np.linspace(20_000, 60_000, 50), "price": np.linspace(25_000, 50_000, 50)}, index=idx)
    assert len(occ.figure_cohort_realized_price(rp).data) == 2            # LTH missing: still draws
    sp = pd.DataFrame({"sopr": np.random.default_rng(1).normal(1, 0.02, 50)}, index=idx)
    assert len(occ.figure_sopr(sp).data) == 1
    pl = pd.DataFrame({"profit_share": np.linspace(0.5, 0.4, 50), "loss_share": np.linspace(0.5, 0.6, 50)}, index=idx)
    assert len(occ.figure_supply_pl(pl).data) == 2


# ----------------------------------------------------------- BGeometrics shared daily job
BG_FIELDS = {slug: field for slug, field in oc.BG_SERIES.values()}


class FakeBGAll:
    def __init__(self, limit_slug=None, fail_slug=None):
        self.calls, self.limit_slug, self.fail_slug = [], limit_slug, fail_slug

    def __call__(self, url, params=None, timeout=None, headers=None):
        slug = url.rsplit("/", 1)[-1]
        self.calls.append(slug)
        if slug == self.limit_slug:
            return Resp({}, 429)
        if slug == self.fail_slug:
            return Resp({}, 500)
        field = BG_FIELDS[slug]
        return Resp(bg_rows(field, ["2026-12-09", "2026-12-10"], [1.0, 2.0]))


def test_shared_job_fetches_nine_series_once_then_serves_memory():
    get = FakeBGAll()
    out = oc.load_bgeometrics_all(get=get, now=1_000_000.0, today=date(2026, 12, 17))
    assert len(get.calls) == 9 and set(out["series"]) == set(oc.BG_SERIES) and not out["errors"]
    again = oc.load_bgeometrics_all(get=get, now=1_000_000.0 + 20 * 3600, today=date(2026, 12, 17))
    assert len(get.calls) == 9 and set(again["series"]) == set(oc.BG_SERIES)     # within 24 h: no request
    oc.load_bgeometrics_all(get=get, now=1_000_000.0 + 25 * 3600, today=date(2026, 12, 17))
    assert len(get.calls) == 18                                                  # next day: one more run
    # the realized profit and loss loader reuses the pair: no extra requests
    legacy = oc.load_bgeometrics(get=get, now=1_000_000.0 + 25 * 3600 + 60)
    assert len(get.calls) == 18 and set(legacy) >= {"profit", "loss"}


def test_shared_job_429_midway_keeps_partial_and_backs_off():
    get = FakeBGAll(limit_slug="sopr")
    out = oc.load_bgeometrics_all(get=get, now=2_000_000.0, today=date(2026, 12, 17))
    assert out["limited"] and "sopr" in out["errors"]
    assert {"profit", "loss", "sth_rp", "lth_rp"} <= set(out["series"]) and "sopr" not in out["series"]
    n = len(get.calls)
    again = oc.load_bgeometrics_all(get=get, now=2_000_000.0 + 600, today=date(2026, 12, 17))
    assert len(get.calls) == n and set(again["series"]) == set(out["series"])    # backing off: nothing called
    ok = FakeBGAll()
    later = oc.load_bgeometrics_all(get=ok, now=2_000_000.0 + oc.BG_BACKOFF + 1, today=date(2026, 12, 17))
    assert set(later["series"]) == set(oc.BG_SERIES) and not later["errors"]


def test_shared_job_single_endpoint_failure_does_not_block_others():
    get = FakeBGAll(fail_slug="lth-sopr")
    out = oc.load_bgeometrics_all(get=get, now=3_000_000.0, today=date(2026, 12, 17))
    assert "lth_sopr" in out["errors"] and len(out["series"]) == 8 and len(get.calls) == 9


def test_shared_job_total_failure_raises_and_reuses_legacy_profit_loss():
    with pytest.raises(RuntimeError):
        oc.load_bgeometrics_all(get=FakeBGAll(limit_slug="realized-profit"), now=4_000_000.0)
    oc.bg_reset()
    oc.load_bgeometrics(get=FakeBG(ok=2), now=5_000_000.0)
    get = FakeBGAll()
    out = oc.load_bgeometrics_all(get=get, now=5_000_000.0 + 60)
    assert "realized-profit" not in get.calls and "realized-loss" not in get.calls   # fetched < 6 h ago
    assert {"profit", "loss"} <= set(out["series"]) and len(get.calls) == 7


def test_cohort_frames_partial_availability():
    cm = wide_frame(300, start="2023-01-01", partial_tail=False)
    idx = cm.index[-40:]
    s = pd.Series(np.linspace(1, 2, 40), index=idx)
    assert oc.cohort_frames({}, cm) == {}
    only_sth = oc.cohort_frames({"sth_rp": s * 20_000}, cm)
    assert list(only_sth) == ["realized_price"] and "lth_rp" not in only_sth["realized_price"]
    prof = oc.cohort_frames({"supply_profit": pd.Series(9_000_000.0, index=idx)}, cm)
    assert prof["supply_pl"]["profit_share"].iloc[0] == pytest.approx(9_000_000 / 18_500_000)
    both = oc.cohort_frames({"supply_profit": pd.Series(6.0, index=idx), "supply_loss": pd.Series(4.0, index=idx),
                             "sopr": s}, cm)
    assert both["supply_pl"]["profit_share"].iloc[0] == pytest.approx(0.6) and "sopr" in both


def test_shared_job_never_writes_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    oc.load_bgeometrics_all(get=FakeBGAll(), now=6_000_000.0)
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------- page and duplicates
def test_page_section_draws_new_charts_from_csv_first():
    sec = (ROOT / "page_sections" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "oc.read_coinmetrics_csv()" in sec and "fetch_coinmetrics_wide" in sec
    for fn in ("figure_mvrv", "figure_puell", "figure_exchange", "figure_hashrate",
               "figure_cohort_realized_price", "figure_sopr", "figure_supply_pl"):
        assert fn in sec, fn
    assert "load_bgeometrics," not in sec                     # the old two-call job is no longer started


def test_no_duplicate_chart_titles_across_the_six_chart_pages():
    """Five macro pages plus Plan B (17 Dec 2026): no chart title and no identical figure data on two pages."""
    from streamlit.testing.v1 import AppTest
    seen = {}
    seen_data = {}
    for page in ("13_Macro_Vitals.py", "16_Daily_Shot.py", "17_Ecoinometrics.py",
                 "18_Bitcoin_On_Chain.py", "19_10x_Research.py", "20_Plan_B.py"):
        at = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        titles = []
        for el in at.get("plotly_chart"):
            spec = json.loads(el.proto.spec)
            t = ((spec.get("layout") or {}).get("title") or {}).get("text") or ""
            titles.append(t.replace("<b>", "").replace("</b>", "").strip().lower())
            data_key = json.dumps(spec.get("data"), sort_keys=True)
            assert data_key not in seen_data or seen_data[data_key] == page, (t, page, seen_data.get(data_key))
            seen_data[data_key] = page
        titles = [t for t in titles if t]
        assert len(titles) == len(set(titles)), (page, sorted(t for t in titles if titles.count(t) > 1))
        for t in titles:
            assert t not in seen, (t, page, seen.get(t))
            seen[t] = page
    assert sum(p == "20_Plan_B.py" for p in seen.values()) == 8
    onchain = [t for t, p in seen.items() if p == "18_Bitcoin_On_Chain.py"]
    assert any("mvrv" in t for t in onchain) and any("puell" in t for t in onchain)


# ----------------------------------------------------------- active addresses and fee share (28 Dec 2026)
def _activity_frame():
    idx = pd.date_range("2010-07-18", periods=400, freq="D", name="date")
    n = len(idx)
    return pd.DataFrame({
        "PriceUSD": np.linspace(1_000, 5_000, n),
        "AdrActCnt": np.arange(1, n + 1, dtype=float) * 100,
        "FeeTotNtv": np.full(n, 10.0),
        "IssTotNtv": np.full(n, 90.0),
    }, index=idx)


def test_wide_metrics_include_activity_and_fees_and_csv_has_them():
    for c in ("AdrActCnt", "FeeTotNtv", "IssTotNtv"):
        assert c in oc.CM_WIDE_METRICS
    cm = oc.read_coinmetrics_csv()
    assert cm["AdrActCnt"].loc["2011":].gt(0).all()
    assert cm["IssTotNtv"].loc["2011":].gt(0).all()
    assert cm["FeeTotNtv"].loc["2011":].notna().all()
    assert cm.index[-1] < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


def test_active_addresses_frame_rolling_mean_and_zero_drop():
    cm = _activity_frame()
    cm.iloc[0, cm.columns.get_loc("AdrActCnt")] = 0.0      # a zero count is not a real day
    df = oc.active_addresses_frame(cm)
    assert df.index[0] == cm.index[1]
    first = df["active_ma"].first_valid_index()
    assert first == df.index[29]                                   # 30 daily values, the zero day excluded
    assert df["active_ma"].loc[first] == pytest.approx(df["active"].loc[:first].mean())
    with pytest.raises(ValueError):
        oc.active_addresses_frame(cm.drop(columns=["AdrActCnt"]))


def test_fee_share_is_fees_over_fees_plus_subsidy():
    cm = _activity_frame()
    df = oc.fee_share_frame(cm, start="2010-07-18")
    assert np.allclose(df["fee_share"], 0.1)
    assert df["fee_share_ma"].dropna().iloc[-1] == pytest.approx(0.1)
    real = oc.fee_share_frame(oc.read_coinmetrics_csv())
    assert real.index[0] >= pd.Timestamp("2011-01-01")
    assert real["fee_share"].between(0, 1).all()
    assert real["fee_share"].idxmax() == pd.Timestamp("2024-04-20")


def test_activity_and_fee_figures_build():
    cm = oc.read_coinmetrics_csv()
    a = occ.figure_active_addresses(oc.active_addresses_frame(cm))
    f = occ.figure_fee_share(oc.fee_share_frame(cm))
    assert "active addresses" in _title(a).lower()
    assert "fees as a share of miner revenue" in _title(f).lower()
    assert f.layout.yaxis.range[1] == 0.5
    for fig in (a, f):
        blob = json.dumps(fig.to_dict(), default=str)
        assert "MCM Analytics" in blob and "CoinMetrics Community" in blob
        assert any("Bitcoin price" in (t.name or "") for t in fig.data)


def test_page_section_draws_activity_and_fee_charts():
    sec = (ROOT / "page_sections" / "btc_onchain.py").read_text(encoding="utf-8")
    assert "figure_active_addresses" in sec and "figure_fee_share" in sec
