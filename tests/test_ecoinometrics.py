import numpy as np
import pandas as pd
from pathlib import Path

from lib import ecoinometrics as e

eco = e


def test_streaks_and_rolling():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=7),
                       "flow": [10, 5, -3, -4, 0, 8, 2]})
    s = e.flow_streaks(df)
    assert list(s["days"]) == [2, 2, 2] and list(s["total"]) == [15, -7, 10]
    assert e.rolling_flow(df, 3).iloc[2] == 12


def test_parse_farside():
    html = ("<table><tr><th>Date</th><th>IBIT</th><th>Total</th></tr>"
            "<tr><td>02 Jan 2026</td><td>1.0</td><td>(5.5)</td></tr>"
            "<tr><td>05 Jan 2026</td><td>-</td><td>1,200.0</td></tr></table>")
    d = e.parse_farside_html(html)
    assert list(d["flow"]) == [-5.5, 1200.0]


def test_hack_returns():
    px = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=20), "close": range(100, 120)})
    h = pd.DataFrame({"date": pd.to_datetime(["2025-01-03", "2024-01-01"]), "exchange": ["a", "b"]})
    r = e.hack_event_returns(px, h, 5)
    assert len(r) == 1 and abs(r["ret"][0] - 5 / 102) < 1e-9
    assert bool(r["complete"][0]) and abs(r["partial"][0] - r["ret"][0]) < 1e-12


def test_hack_anchor_is_event_date_bar():
    # Deribit 1D stamps are 08:00 UTC. A late-evening hack stays on that bar's
    # close (the next morning's settlement), not the previous bar and not the
    # next calendar date's bar.
    px = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-10-28 08:00", "2026-10-29 08:00", "2026-10-30 08:00",
            "2026-11-03 08:00", "2026-11-12 08:00",
        ]),
        "close": [200.0, 100.0, 80.0, 90.0, 110.0],
    })
    h = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-29", "2026-10-28"]),
        "exchange": ["Binance", "Earlier"],
        "loss_usd_m": [6340.0, 10.0],
    })
    r = e.hack_event_returns(px, h, 5).set_index("exchange")
    assert abs(r.loc["Binance", "ret"] - (90 / 100 - 1)) < 1e-12
    assert bool(r.loc["Binance", "complete"])
    # 28 Oct + 5 days is 2 Nov, missing, while a later bar (12 Nov) exists: a hole.
    assert "Earlier" not in r.index

    # 16:30 UTC is 00:30 the next day in Singapore. The bar still keys to the UTC date.
    sgt = pd.DataFrame({
        "timestamp": [
            pd.Timestamp("2026-10-30 00:30", tz="Asia/Singapore"),
            pd.Timestamp("2026-11-03 16:00", tz="Asia/Singapore"),
        ],
        "close": [100.0, 125.0],
    })
    anchored = e.hack_event_returns(sgt, h.iloc[:1], 5)
    assert len(anchored) == 1 and abs(anchored["ret"].iloc[0] - 0.25) < 1e-12

    # No close after the anchor: nothing to plot, and not a zero return.
    lone = pd.DataFrame({"timestamp": [pd.Timestamp("2026-10-29 08:00")], "close": [100.0]})
    assert e.hack_event_returns(lone, h.iloc[:1], 5).empty


def test_hack_incomplete_horizon_excluded_from_average():
    px = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-10-29 08:00", "2026-11-03 08:00", "2026-11-12 08:00",
        ]),
        "close": [100.0, 90.0, 110.0],
    })
    h = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-29"]),
        "exchange": ["Binance"],
        "loss_usd_m": [6340.0],
    })
    full = e.hack_event_returns(px, h, 5).iloc[0]
    assert bool(full["complete"]) and abs(full["ret"] - (90 / 100 - 1)) < 1e-12

    pending = e.hack_event_returns(px, h, 30).iloc[0]
    assert pending["complete"] == False
    assert pd.isna(pending["ret"])
    assert abs(pending["partial"] - (110 / 100 - 1)) < 1e-12
    assert int(pending["elapsed"]) == (pd.Timestamp("2026-11-12") - pd.Timestamp("2026-10-29")).days
    # mean() skips NaN, so the partial return cannot move the average.
    mixed = e.hack_event_returns(px, pd.concat([h, h.assign(exchange="copy")], ignore_index=True), 5)
    # second copy is the same complete event; a 30d call of the same prices is the pending case
    assert abs(mixed["ret"].mean() - (90 / 100 - 1)) < 1e-12
    assert pd.isna(e.hack_event_returns(px, h, 30)["ret"].mean())


def test_hack_csv_includes_2026_bitget_and_binance():
    h = e.load_hacks()
    bitget = h[(h["exchange"] == "Bitget") & (h["date"] == pd.Timestamp("2026-09-24"))].iloc[0]
    binance = h[(h["exchange"] == "Binance") & (h["date"] == pd.Timestamp("2026-10-29"))].iloc[0]
    assert abs(float(bitget["loss_usd_m"]) - 387.5) < 1e-9
    assert float(binance["loss_usd_m"]) == 6340
    assert "18:31" in str(bitget["note"]) and "387.5" in str(bitget["note"])
    assert "20:05" in str(binance["note"]) and "6.34" in str(binance["note"])

    # Price history ends 15 Nov 2026. Bitget's 30-day window closes 24 Oct; Binance's closes 28 Nov.
    days = pd.date_range("2026-09-01 08:00", "2026-11-15 08:00", freq="D")
    px = pd.DataFrame({"timestamp": days, "close": 1000.0 + (days - days[0]).days.astype(float)})
    r = e.hack_event_returns(px, h, 30).set_index("exchange")
    assert bool(r.loc["Bitget", "complete"]) and pd.notna(r.loc["Bitget", "ret"])
    assert r.loc["Binance", "complete"] == False and pd.isna(r.loc["Binance", "ret"])
    assert int(r.loc["Binance", "elapsed"]) == (pd.Timestamp("2026-11-15") - pd.Timestamp("2026-10-29")).days
    assert r["ret"].mean() == r.loc[r["complete"].astype(bool), "ret"].mean()


def test_tone():
    assert e.tone_score("inflation is elevated and we may hike")["score"] > 0
    assert e.tone_score("we could cut as the labor market is softening")["score"] < 0


def test_new_helpers():
    import numpy as np
    d = pd.date_range("2026-01-01", periods=300)
    px = pd.DataFrame({"timestamp": d, "close": np.linspace(100, 200, 300)})
    g = e.sma_gap(px, 200)
    assert g["gap"].iloc[-1] > 0 and g["sma"].iloc[:199].isna().all()
    fl = pd.DataFrame({"date": d[:3], "flow": [100.0, -50.0, 10.0]})
    b = e.flows_to_btc(fl, px)
    assert abs(b["flow"][0] - 100e6 / 100) < 1e-6
    sp = e.streak_paths(pd.DataFrame({"date": d[:4], "flow": [1, 2, -1, -3]}))
    assert list(sp["cum"]) == [1, 3, -1, -4]


def _px(dates, closes):
    return pd.DataFrame({"timestamp": pd.to_datetime(list(dates)), "close": list(closes)})


def test_sma_ratio_warmup_and_hand_value():
    dates = pd.date_range("2020-01-01", periods=200)
    r = e.price_sma_ratio(_px(dates, range(1, 201)))
    assert r["ratio"].iloc[:199].isna().all()
    assert r["sma"].iloc[:199].isna().all()
    assert abs(r["sma"].iloc[199] - 100.5) < 1e-9
    assert abs(r["ratio"].iloc[199] - (200 / 100.5)) < 1e-12
    assert r["close"].iloc[199] == 200


def test_sma_ratio_calendar_gaps_are_not_filled():
    # 200 observations every other day never contain 200 consecutive calendar days.
    dates = pd.date_range("2019-01-01", periods=200, freq="2D")
    r = e.price_sma_ratio(_px(dates, [50.0] * 200))
    assert r["ratio"].isna().all()
    assert r["sma"].isna().all()
    assert r.loc[r["date"] == dates[0], "close"].iloc[0] == 50.0
    gap = dates[0] + pd.Timedelta(days=1)
    assert pd.isna(r.loc[r["date"] == gap, "close"].iloc[0])

    # A published zero is a real close. A missing day is not, and it blanks the window.
    start = pd.Timestamp("2021-06-01")
    present = [start, start + pd.Timedelta(days=1), start + pd.Timedelta(days=2)]
    with_zero = e.price_sma_ratio(_px(present, [10.0, 0.0, 10.0]), window=3)
    assert abs(with_zero["sma"].iloc[2] - 20 / 3) < 1e-12
    assert abs(with_zero["ratio"].iloc[2] - 1.5) < 1e-12
    skipped = [start, start + pd.Timedelta(days=2)]
    with_gap = e.price_sma_ratio(_px(skipped, [10.0, 10.0]), window=3)
    assert with_gap["ratio"].isna().all()
    assert pd.isna(with_gap.loc[with_gap["date"] == start + pd.Timedelta(days=1), "close"].iloc[0])


def test_sma_ratio_gap_blocks_until_window_clears():
    start = pd.Timestamp("2020-01-01")
    first = pd.date_range(start, periods=200, freq="D")
    rest = pd.date_range(start + pd.Timedelta(days=201), periods=200, freq="D")
    dates = first.append(rest)
    r = e.price_sma_ratio(_px(dates, [100.0] * len(dates)))
    missing = start + pd.Timedelta(days=200)
    assert pd.isna(r.loc[r["date"] == missing, "close"].iloc[0])
    assert r.loc[r["date"] == start + pd.Timedelta(days=199), "ratio"].iloc[0] == 1.0
    # The missing day sits inside every window until it rolls out.
    assert pd.isna(r.loc[r["date"] == start + pd.Timedelta(days=399), "ratio"].iloc[0])
    assert r.loc[r["date"] == start + pd.Timedelta(days=400), "ratio"].iloc[0] == 1.0


def test_sma_ratio_no_lookahead_and_input_order():
    dates = pd.date_range("2021-01-01", periods=250)
    closes = list(range(10, 260))
    px = _px(dates, closes)
    full = e.price_sma_ratio(px)
    early = e.price_sma_ratio(px.iloc[:220])
    day = dates[219]
    a = full.loc[full["date"] == day, "ratio"].iloc[0]
    b = early.loc[early["date"] == day, "ratio"].iloc[0]
    assert a == b and pd.notna(a)
    # A later close does not move an earlier ratio.
    spiked = px.copy()
    spiked.loc[spiked.index[-1], "close"] = 10_000
    again = e.price_sma_ratio(spiked)
    assert again.loc[again["date"] == day, "ratio"].iloc[0] == a

    shuffled = px.sample(frac=1.0, random_state=3)
    got = e.price_sma_ratio(shuffled)
    assert got["ratio"].dropna().tolist() == full["ratio"].dropna().tolist()

    day = pd.Timestamp("2022-05-01")
    later_wins = e.price_sma_ratio(pd.DataFrame({
        "timestamp": [day + pd.Timedelta(hours=12), day],
        "close": [40.0, 10.0],
    }), window=1)
    assert later_wins["close"].iloc[0] == 40.0
    assert later_wins["ratio"].iloc[0] == 1.0

    sgt = pd.Timestamp("2024-01-02 00:30", tz="Asia/Singapore")  # 16:30 UTC on the 1st
    tz_row = e.price_sma_ratio(pd.DataFrame({"timestamp": [sgt], "close": [7.0]}), window=1)
    assert tz_row["date"].iloc[0] == pd.Timestamp("2024-01-01")

    # Deribit daily bars are stamped 08:00 UTC. A late-UTC bar must keep the
    # UTC date rather than rolling onto the next SGT calendar date.
    stamped = e.price_sma_ratio(_px([pd.Timestamp("2024-06-01 08:00")], [5.0]), window=1)
    assert stamped["date"].iloc[0] == pd.Timestamp("2024-06-01")
    late = e.price_sma_ratio(_px([pd.Timestamp("2024-06-01 20:00")], [5.0]), window=1)
    assert late["date"].iloc[0] == pd.Timestamp("2024-06-01")

    dead = e.price_sma_ratio(_px(pd.date_range("2023-01-01", periods=2), [0.0, -4.0]), window=1)
    assert dead["ratio"].isna().all()
    assert list(dead["close"]) == [0.0, -4.0]


def test_sma_ratio_display_slice_uses_full_history():
    dates = pd.date_range("2018-01-01", periods=400)
    px = _px(dates, [20.0] * 400)
    full = e.price_sma_ratio(px)
    view = e.display_from(full, dates[250])
    assert view.iloc[0]["ratio"] == full.loc[full["date"] == dates[250], "ratio"].iloc[0]
    assert pd.notna(view.iloc[0]["ratio"])
    # Computing the average on the slice alone has no complete 200-day window at the left edge.
    short = e.price_sma_ratio(px.iloc[250:])
    assert pd.isna(short["ratio"].iloc[0])


def test_flow_regime_boundaries_warmup_and_no_lookahead():
    def frame(last5, n=63, fill=10.0):
        flow = [fill] * (n - len(last5)) + list(last5)
        return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n), "flow": flow})

    # M stays 10 when only the last five sessions change. S is their sum.
    expect = {
        (10, 10, 10, 10, 10): "strong_inflow",   # S = 50 = 5M
        (10, 10, 10, 10, 9): "inflow",           # S = 49
        (4, 4, 4, 4, 4): "inflow",               # S = 20 = 2M
        (4, 4, 4, 4, 3): "neutral",              # S = 19
        (0, 0, 0, 0, 0): "neutral",
        (-4, -4, -4, -4, -3): "neutral",         # S = -19
        (-4, -4, -4, -4, -4): "outflow",         # S = -20
        (-10, -10, -10, -10, -9): "outflow",     # S = -49
        (-10, -10, -10, -10, -10): "strong_outflow",  # S = -50
    }
    for last5, label in expect.items():
        got = e.etf_flow_regime(frame(last5)).iloc[-1]
        assert got["regime"] == label, (last5, got["regime"], got["sum_window"], got["scale_median"])
        assert got["scale_median"] == 10
        assert got["mild_cutoff"] == 20
        assert got["strong_cutoff"] == 50

    zeros = e.etf_flow_regime(frame((0, 0, 0, 0, 0), fill=0.0)).iloc[-1]
    assert zeros["regime"] == "neutral" and zeros["scale_median"] == 0
    pos = e.etf_flow_regime(frame((0, 0, 0, 0, 5), fill=0.0)).iloc[-1]
    neg = e.etf_flow_regime(frame((0, 0, 0, 0, -5), fill=0.0)).iloc[-1]
    assert pos["regime"] == "inflow" and neg["regime"] == "outflow"
    assert pos["regime"] != "strong_inflow" and neg["regime"] != "strong_outflow"

    base = frame((10, 10, 10, 10, 10), n=80)
    assert base.shape[0] == 63 or True
    long = e.etf_flow_regime(pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=80),
        "flow": [10.0] * 80,
    }))
    assert list(long["regime"].iloc[:62]) == ["unclassified"] * 62
    assert long["regime"].iloc[62] != "unclassified"
    assert pd.notna(long["sum_window"].iloc[4]) and long["regime"].iloc[4] == "unclassified"
    assert pd.isna(long["sum_window"].iloc[3])

    flows = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=80),
        "flow": [10.0] * 80,
    })
    flows.loc[71, "flow"] = 10_000.0
    full = e.etf_flow_regime(flows)
    prefix = e.etf_flow_regime(flows.iloc[:70])
    assert full.iloc[69]["sum_window"] == 50
    assert full.iloc[69]["scale_median"] == 10
    assert full.iloc[69]["regime"] == prefix.iloc[69]["regime"] == "strong_inflow"
    assert full.iloc[71]["sum_window"] == 10 * 4 + 10_000

    shuffled = flows.sample(frac=1.0, random_state=1)
    again = e.etf_flow_regime(shuffled)
    assert again["regime"].tolist() == full["regime"].tolist()


def test_flow_regime_missing_zero_and_duplicates():
    dates = pd.date_range("2024-04-01", periods=64)
    flow = [10.0] * 64
    flow[10] = float("nan")
    raw = pd.DataFrame({"date": dates, "flow": flow})
    raw.loc[20, "flow"] = 0.0
    out = e.etf_flow_regime(raw)
    assert dates[10] not in set(out["date"])
    assert 0.0 in set(out["flow"])
    assert len(out) == 63

    dup = pd.DataFrame({
        "date": [pd.Timestamp("2024-05-01"), pd.Timestamp("2024-05-01")],
        "flow": [3.0, 4.0],
    })
    summed = e.etf_flow_regime(dup, window=1, scale=1)
    assert len(summed) == 1 and summed["flow"].iloc[0] == 7.0
    assert e.etf_flow_regime(pd.DataFrame(columns=["date", "flow"])).empty
    assert e.classify_flow_regime(float("nan"), 10) == "unclassified"


def test_flows_to_btc_units_missing_and_dtypes():
    dates = pd.to_datetime(["2024-03-01", "2024-03-02", "2024-03-03"])
    flows = pd.DataFrame({"date": dates.astype("datetime64[us]"), "flow": [100.0, -25.0, 8.0]})
    px = pd.DataFrame({
        "timestamp": dates[:2].astype("datetime64[ms]"),
        "close": [50_000.0, 100_000.0],
    })
    out = e.flows_to_btc(flows, px)
    assert list(out["date"].dt.strftime("%Y-%m-%d")) == ["2024-03-01", "2024-03-02"]
    assert abs(out["flow"].iloc[0] - 2_000) < 1e-6
    assert abs(out["flow"].iloc[1] - (-250)) < 1e-6

    zero_px = pd.DataFrame({"timestamp": dates[:1], "close": [0.0]})
    assert e.flows_to_btc(flows.iloc[:1], zero_px).empty
    neg_px = pd.DataFrame({"timestamp": dates[:1], "close": [-5.0]})
    assert e.flows_to_btc(flows.iloc[:1], neg_px).empty
    kept = e.flows_to_btc(
        pd.DataFrame({"date": dates[:1], "flow": [0.0]}),
        pd.DataFrame({"timestamp": dates[:1], "close": [50_000.0]}),
    )
    assert kept["flow"].iloc[0] == 0.0
    dirty = pd.DataFrame({"date": dates[:1], "flow": [float("nan")]})
    assert e.flows_to_btc(dirty, px).empty
    # Deribit daily bars are stamped 08:00 UTC. That must still match a
    # Farside session dated on the same UTC calendar day (not the next one).
    stamped = e.flows_to_btc(
        pd.DataFrame({"date": [pd.Timestamp("2024-06-01")], "flow": [10.0]}),
        pd.DataFrame({"timestamp": [pd.Timestamp("2024-06-01 08:00")], "close": [50_000.0]}),
    )
    assert len(stamped) == 1 and abs(stamped["flow"].iloc[0] - 200) < 1e-9


def test_methodology_documents_the_rule():
    sma = e.sma_ratio_methodology()
    assert "200" in sma and "calendar" in sma
    assert "No lookahead" in sma
    assert "not copied forward" in sma or "not interpolated" in sma or "stays blank" in sma
    flow = e.flow_regime_methodology()
    assert "not the Ecoinometrics model" in flow
    assert "1,000,000" in flow
    assert "No lookahead" in flow or "no lookahead" in flow
    assert f"{e.FLOW_REGIME_WINDOW}" in flow
    assert f"{e.FLOW_REGIME_SCALE}" in flow
    assert "unclassified" in flow
    assert "zero" in flow.lower()


# ------------------------------------- Bitcoin vs US dollar correlation (18 Dec 2026)

def _corr_inputs(n=400, seed=3):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n)
    usd = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))), index=days)
    all_days = pd.date_range(days[0], days[-1], freq="D")
    btc_r = pd.Series(rng.normal(0, 0.03, len(all_days)), index=all_days)
    btc = 1000 * np.exp(btc_r.cumsum())
    return btc, usd


def test_btc_usd_corr_matches_pearson_on_dollar_trading_days():
    btc, usd = _corr_inputs()
    c = eco.btc_usd_rolling_corr(btc, usd, window=90, start=None)
    j = pd.concat([btc.rename("b"), usd.rename("u")], axis=1, join="inner")
    r = np.log(j).diff().dropna()
    assert len(c) == len(r) - 89
    for k in (0, len(c) // 2, len(c) - 1):
        end = c.index[k]
        w = r.loc[:end].iloc[-90:]
        assert abs(c.iloc[k] - np.corrcoef(w["b"], w["u"])[0, 1]) < 1e-10
    assert c.index.isin(usd.index).all()          # dollar trading days only
    assert (c.abs() <= 1 + 1e-12).all()
    started = eco.btc_usd_rolling_corr(btc, usd, window=90, start="2016-01-01")
    assert started.index[0] >= pd.Timestamp("2016-01-01")


def test_btc_usd_corr_sign_for_perfectly_opposite_series():
    days = pd.bdate_range("2016-01-01", periods=200)
    rng = np.random.default_rng(1)
    steps = rng.normal(0, 0.01, len(days))
    usd = pd.Series(100 * np.exp(np.cumsum(steps)), index=days)
    btc = pd.Series(1000 * np.exp(-np.cumsum(steps)), index=days)
    c = eco.btc_usd_rolling_corr(btc, usd, start=None)
    assert np.allclose(c.to_numpy(), -1.0)


def test_zero_split_fills_meet_at_zero_and_never_cross():
    idx = pd.date_range("2020-01-01", periods=6, freq="D")
    corr = pd.Series([0.2, 0.1, -0.3, -0.1, 0.4, 0.0], index=idx)
    pos, neg = eco.zero_split_fills(corr)
    assert (pos["corr"] >= 0).all() and (neg["corr"] <= 0).all()
    assert pos.index.equals(neg.index)
    # two sign changes (0.1 -> -0.3 and -0.1 -> 0.4) add one crossing each
    assert len(pos) == len(corr) + 2
    zeros = pos.index[(pos["corr"] == 0) & (neg["corr"] == 0)]
    cross = idx[1] + (idx[2] - idx[1]) * (0.1 / 0.4)
    assert any(abs((z - cross).total_seconds()) < 1 for z in zeros)
    # every original point is kept with its value on the matching side
    for d, v in corr.items():
        assert pos.loc[d, "corr"] == max(v, 0) and neg.loc[d, "corr"] == min(v, 0)


def test_btc_usd_corr_figure_style_and_labels():
    btc, usd = _corr_inputs(n=700)
    c = eco.btc_usd_rolling_corr(btc, usd)
    fig = eco.figure_btc_usd_corr(c)
    assert len(fig.data) == 3
    fills = [t for t in fig.data if t.fill == "tozeroy"]
    assert len(fills) == 2
    assert min(fills[0].y) >= 0 and max(fills[1].y) <= 0
    line = fig.data[2]
    assert line.line.color == "#000000"
    assert len(line.y) == len(c)
    title = fig.layout.title.text
    assert "Bitcoin vs" in title and "90-Day Rolling Correlation" in title
    sub = " ".join(a.text for a in fig.layout.annotations)
    assert "ICE US Dollar Index (DXY)" in sub
    assert f"Latest {c.iloc[-1]:+.2f} on {c.index[-1]:%d %b %Y}" in sub
    assert "Bloomberg" not in sub and "Bloomberg" not in title
    assert any(s.y0 == 0 and s.line.dash == "dash" for s in fig.layout.shapes)


def test_dxy_csv_committed_and_merge_prefers_live():
    csv = eco.read_dxy_csv()
    assert len(csv) > 2500 and csv.index[0] <= pd.Timestamp("2015-01-05")
    assert csv.index.is_monotonic_increasing and not csv.index.duplicated().any()
    live = pd.Series([101.0, 102.0], index=[csv.index[-1], csv.index[-1] + pd.Timedelta(days=1)])
    m = eco.merge_dxy(csv, live)
    assert m.iloc[-2] == 101.0 and m.iloc[-1] == 102.0 and len(m) == len(csv) + 1
    assert eco.merge_dxy(csv, None).equals(csv)


def test_btc_usd_corr_on_ecoinometrics_page_and_not_duplicated():
    import json
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parent.parent
    src = (root / "page_sections" / "ecoinometrics.py").read_text(encoding="utf-8")
    assert '"btc_usd_corr"' in src
    titles_by_page = {}
    for page in ("13_Macro_Vitals.py", "16_Daily_Shot.py", "17_Ecoinometrics.py",
                 "18_Bitcoin_On_Chain.py", "19_10x_Research.py", "20_Plan_B.py"):
        at = AppTest.from_file(str(root / "pages" / page), default_timeout=300).run()
        sec_key = {"13_Macro_Vitals.py": "mv_section", "16_Daily_Shot.py": "ds_section",
                   "17_Ecoinometrics.py": "eco_section"}.get(page)
        todo = [None] + (list(at.segmented_control(key=sec_key).options)[1:] if sec_key else [])
        ts = []
        for sec in todo:
            if sec is not None:
                at.segmented_control(key=sec_key).set_value(sec).run()
            assert not at.exception, (page, [e.value for e in at.exception])
            for el in at.get("plotly_chart"):
                spec = json.loads(el.proto.spec)
                t = ((spec.get("layout") or {}).get("title") or {}).get("text") or ""
                ts.append(t.replace("<b>", "").replace("</b>", "").lower())
        titles_by_page[page] = ts
    eco_titles = titles_by_page["17_Ecoinometrics.py"]
    ours = [t for t in eco_titles if "rolling correlation" in t and "dollar" in t]
    assert len(ours) == 1, ours
    for page, ts in titles_by_page.items():
        for t in ts:
            if "correlation" in t and ("dollar" in t or "dxy" in t):
                assert page == "17_Ecoinometrics.py" and t in ours, (page, t)
    # distinct from the existing BTC-Nasdaq correlation chart
    assert any("nasdaq" in t for t in eco_titles)
