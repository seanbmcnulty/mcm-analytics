"""Base effect in implied vol (lib/base_effect.py, pages/15_Base_Effect.py)."""
from pathlib import Path

import numpy as np
import pandas as pd

from lib import base_effect as be

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures" / "dvol_utc_3y_to_20261128.csv"   # real Deribit DVOL closes
SPOT = ROOT / "data" / "deribit_btc_daily.csv"                             # real Deribit BTC closes


def _approx(a, b, tol=1e-6):
    assert abs(float(a) - float(b)) <= tol, (a, b)


def _real_btc():
    iv = pd.read_csv(FIX, parse_dates=["date"]).set_index("date")["DVOL_BTC_UTC"].astype(float)
    sp = pd.read_csv(SPOT, parse_dates=["timestamp"])
    spot = pd.Series(sp["close"].astype(float).values, index=sp["timestamp"].dt.normalize().values)
    return iv, spot[~spot.index.duplicated(keep="last")]


def _synthetic(beta=0.6, n=900, noise=0.0, seed=0):
    """Spot path and an IV series that follows dollar vol = c * spot^beta exactly (plus optional noise)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    spot = pd.Series(30000 * np.exp(np.cumsum(rng.normal(0, 0.03, n))), index=idx)
    dv = 15000 * (spot / 30000) ** beta * np.exp(rng.normal(0, noise, n))
    return 100 * dv / spot, spot


def test_note_grid_is_reproduced():
    # The note's table: anchored at $60k and 52.2 vol.
    for s, steady, const in ((50_000, 55.6, 62.6), (40_000, 60.1, 78.3), (30_000, 66.5, 104.4), (20_000, 76.7, 156.6)):
        # within 0.1 of the note's printed (rounded) figures
        assert abs(float(be.base_effect_vol(52.2, 60_000, s, 0.65)) - steady) <= 0.11
        assert abs(float(be.base_effect_vol(52.2, 60_000, s, 0.0)) - const) <= 0.11
    _approx(be.base_effect_vol(52.2, 60_000, 60_000, 0.65), 52.2)


def test_fit_recovers_beta_and_dollar_vol():
    iv, spot = _synthetic(beta=0.6)
    f = be.build_frame(iv, spot)
    _approx(f["dollar_vol"].iloc[0], f["iv"].iloc[0] / 100 * f["spot"].iloc[0])
    fit = be.fit_elasticity(f["spot"], f["dollar_vol"])
    _approx(fit["beta"], 0.6, 1e-9)
    _approx(fit["r2"], 1.0, 1e-9)
    noisy = be.build_frame(*_synthetic(beta=0.6, noise=0.05, seed=3))
    fit2 = be.fit_elasticity(noisy["spot"], noisy["dollar_vol"])
    assert abs(fit2["beta"] - 0.6) < 3 * fit2["beta_se"] + 0.02 and fit2["beta_se"] > 0


def test_expanding_and_rolling_beta_match_ols():
    f = be.build_frame(*_synthetic(beta=0.7, noise=0.05, seed=1))
    eb = be.expanding_beta(f, min_days=100)
    assert eb.iloc[:99].isna().all()
    _approx(eb.iloc[399], be.fit_elasticity(f["spot"].iloc[:400], f["dollar_vol"].iloc[:400])["beta"], 1e-8)
    rb = be.rolling_beta(f, window=200)
    _approx(rb.iloc[-1], be.fit_elasticity(f["spot"].iloc[-200:], f["dollar_vol"].iloc[-200:])["beta"], 1e-8)


def test_walk_forward_has_no_look_ahead_and_perfect_model_wins():
    f = be.build_frame(*_synthetic(beta=0.5, noise=0.0, seed=2))
    wf = be.walk_forward(f, 30, min_days=200)
    assert (wf["target"] > wf.index).all()
    assert len(wf) == len(f) - 200 - 30 + 1
    # beta at each origin uses data up to that origin only
    t = wf.index[10]
    _approx(wf.loc[t, "beta"], be.fit_elasticity(f.loc[:t, "spot"], f.loc[:t, "dollar_vol"])["beta"], 1e-8)
    np.testing.assert_allclose(wf["fitted"], wf["actual"], rtol=1e-9)
    st = be.oos_stats(wf).set_index("model")
    assert st.loc["fitted", "RMSE (vol pts)"] < 1e-6
    _approx(st.loc["no_effect", "OOS R2 vs no effect (%)"], 0.0)
    assert st.loc["fitted", "OOS R2 vs no effect (%)"] > 99
    assert np.isnan(st.loc["no_effect", "Direction hit rate (%)"])


def test_forecast_grid_and_bands():
    q = {0.1: -0.2, 0.25: -0.1, 0.5: 0.0, 0.75: 0.1, 0.9: 0.2}
    g = be.forecast_grid(60_000, 50.0, 0.7, q)
    assert list(g["move_pct"]) == list(range(-30, 31, 5))
    now = g[g["move_pct"] == 0].iloc[0]
    for c in ("fitted", "paper", "const_dollar", "no_effect", "q50"):
        _approx(now[c], 50.0)
    assert (np.diff(g["fitted"]) < 0).all()           # beta < 1: vol rises as spot falls
    assert (g["q10"] < g["q25"]).all() and (g["q75"] < g["q90"]).all()
    _approx(g["q90"].iloc[0], g["fitted"].iloc[0] * np.exp(0.2))
    _approx(g["dollar_vol"].iloc[0], g["fitted"].iloc[0] / 100 * g["spot"].iloc[0])


def test_closed_candles_drops_open_perp_day():
    idx = pd.date_range("2026-11-27", periods=3, freq="D")
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    # 30 Nov 04:00 UTC: the 29 Nov candle (closes 30 Nov 08:00 UTC) is still open
    assert list(be.closed_candles(s, pd.Timestamp("2026-11-30 04:00")).index) == list(idx[:2])
    assert len(be.closed_candles(s, pd.Timestamp("2026-11-30 08:00"))) == 3


def test_decompose_and_verdict():
    idx = pd.date_range("2026-01-01", periods=31, freq="D")
    f = be.build_frame(pd.Series(40.0, index=idx).where(idx < idx[-1], 60.0),
                       pd.Series(80_000.0, index=idx).where(idx < idx[-1], 60_000.0))
    d = be.decompose_change(f, 0.0, 30)
    _approx(d["mechanical"] + d["residual"], d["total"])
    _approx(d["expected"], 40 * 80 / 60)
    _approx(d["spot_move_pct"], -25.0)
    q = {0.1: -0.2, 0.25: -0.1, 0.5: 0.0, 0.75: 0.1, 0.9: 0.2}
    assert be.verdict(0.0, q).startswith("Base effect")
    assert be.verdict(0.3, q).startswith("New risk")
    assert be.verdict(-0.3, q).startswith("Contraction")
    assert be.verdict(0.15, q).startswith("Mostly")


def test_real_btc_history():
    iv, spot = _real_btc()
    base = be.analyse(iv, spot)
    res = be.view(base, 30)
    assert 0.3 < res["fit"]["beta"] < 1.1
    st = res["stats"].set_index(["Horizon", "model"])
    # constant dollar vol overshoots badly at 90 days; the walk-forward beta does not
    assert st.loc[("90d", "fitted"), "RMSE (vol pts)"] < st.loc[("90d", "const_dollar"), "RMSE (vol pts)"]
    assert len(res["grid"]) == 13 and res["grid"]["fitted"].notna().all()
    recent = be.view(base, 30, "paper", 365)
    assert recent["beta"] == be.PAPER_BETA and recent["wf"]["target"].iloc[0] > res["wf"]["target"].iloc[0]
    assert recent["grid"]["fitted"].equals(recent["grid"]["paper"])
    assert set(res["yearly"]["Year"]) >= {"2024", "2025", "2026"}


def test_decomposition_is_exact():
    f = be.build_frame(*_synthetic(beta=0.4, noise=0.05, seed=4))
    d = be.decompose_window(f, 30)
    _approx(d["total_log"], np.log(d["iv2"] / d["iv1"]), 1e-12)
    _approx(d["base_log"], np.log(d["spot1"] / d["spot2"]), 1e-12)
    _approx(d["base_pts"] + d["dollar_pts"], d["iv2"] - d["iv1"], 1e-9)
    roll = be.rolling_decomposition(f, 30)
    _approx(roll["total"].iloc[-1], 100 * d["total_log"], 1e-9)
    assert list(be.decomposition_table(f)["h"]) == [7, 30, 90, 180]


def test_local_beta_recovers_exact_elasticity():
    f = be.build_frame(*_synthetic(beta=0.3, noise=0.0, seed=5))
    for h in (1, 30):
        _approx(be.local_beta(f, h)["beta"], 0.3, 1e-8)
    _approx(be.local_beta(f, 7, down_only=True)["beta"], 0.3, 1e-8)
    hb = be.horizon_betas(f)
    assert len(hb) == len(be.LOCAL_BETA_HORIZONS) + 1


def test_annual_regimes_and_cev_fit():
    # 6 years, each at a constant-ish price level with dollar vol = 0.02 * spot^0.7 per day
    rng = np.random.default_rng(6)
    parts = []
    for i, lvl in enumerate((1_000, 3_000, 10_000, 20_000, 50_000, 90_000)):
        idx = pd.date_range(f"{2015 + i}-01-01", f"{2015 + i}-12-31", freq="D")
        sd = 2.0 * lvl ** 0.7
        parts.append(pd.Series(lvl + rng.normal(0, sd, len(idx)), index=idx))
    spot = pd.concat(parts)
    t = be.annual_regimes(spot)
    assert list(t["Year"]) == list(range(2015, 2021))
    fit = be.annual_cev_fit(t)
    assert abs(fit["beta"] - 0.7) < 0.05 and fit["n"] == 6
    assert be.annual_cev_fit(t, years=(2017, 2100))["n"] == 4


def test_shocks_and_projections():
    g = be.add_shock_scenarios(be.forecast_grid(60_000, 52.2, 0.65, {0.1: -0.2, 0.9: 0.2}))
    _approx(g["shock_50"].iloc[0], g["fitted"].iloc[0] * 1.5)
    p = be.projections(60_000, 52.2, 0.78, (100_000, 60_000, 40_000, 20_000))
    _approx(p.loc[3, "beta 0"], 156.6, 0.05)
    _approx(p.loc[3, "beta 0.65"], 76.65, 0.06)
    _approx(p.loc[1, "Fitted beta"], 52.2)
    assert (p["beta 1"] == 52.2).all()


def test_long_btc_spot_one_source_per_year():
    s = be.long_btc_spot()
    assert s.index[0] <= pd.Timestamp("2013-01-02") and s.index.is_monotonic_increasing
    t = be.annual_regimes(s)
    assert {2017, 2022, 2025} <= set(t["Year"])


RR_FIX = Path(__file__).parent / "fixtures" / "btc_rr_snapshots_6h_to_20261130.csv"   # real recorded Deribit surface


def _rr_snaps():
    return pd.read_csv(RR_FIX, parse_dates=["timestamp"]).set_index("timestamp")


def test_strike_from_delta_round_trips_bs_delta():
    from lib.surface import bs_delta
    for sig, t in ((0.5, 30 / 365), (0.8, 7 / 365), (0.45, 0.5)):
        kc = float(be.strike_from_delta(60_000, sig, t, True))
        kp = float(be.strike_from_delta(60_000, sig, t, False))
        _approx(bs_delta(60_000, kc, t, sig, True), 0.25, 1e-9)
        _approx(bs_delta(60_000, kp, t, sig, False), -0.25, 1e-9)
        assert kp < 60_000 < kc


def test_backbone_rr_signs():
    t = 30 / 365
    _approx(be.backbone_rr(0.5, t, 1.0), 0.0, 1e-12)          # no base effect: flat smile
    assert be.backbone_rr(0.5, t, 0.65) < 0                     # beta < 1: puts over calls
    assert be.backbone_rr(0.5, t, 0.0) < be.backbone_rr(0.5, t, 0.65)
    assert be.backbone_rr(0.5, t, 1.3) > 0
    hb = pd.DataFrame({"Horizon": ["1d changes", "7d changes", "30d changes", "Multi-year levels (daily)"],
                       "beta": [0.8, 0.7, 0.9, 0.78], "beta (spot down only)": [0.3, -0.3, 0.1, np.nan]})
    _approx(be.beta_for_tenor(hb, 7), 0.7)
    _approx(be.beta_for_tenor(hb, 500), 0.9)                     # clamped
    assert 0.7 < be.beta_for_tenor(hb, 14) < 0.9


def test_rr_tables_on_recorded_snapshots():
    snaps = _rr_snaps()
    betas = {"Note": lambda d: 0.65, "Flat": lambda d: 1.0}
    h = be.rr_history(snaps, betas)
    assert {"mkt_7", "mkt_30", "mkt_90", "res_30|Note", "bb_30|Flat"} <= set(h.columns)
    np.testing.assert_allclose(h["bb_30|Flat"].dropna(), 0.0, atol=1e-9)
    np.testing.assert_allclose(h["res_30|Flat"].dropna(), h["mkt_30"].dropna())
    last = snaps.iloc[-1]
    vols = {k: {d: float(last[f"{k}_{d}"]) for d in (7, 30, 90)} for k in ("atm", "call25", "put25")}
    t = be.live_rr_table(vols, betas)
    assert list(t["DTE"]) == [7, 30, 90]
    _approx(t.loc[1, "Market RR"], (last["call25_30"] - last["put25_30"]) * 100, 1e-9)
    _approx(t.loc[1, "Residual | Note"], t.loc[1, "Market RR"] - t.loc[1, "Backbone RR | Note"], 1e-12)
    hd = be.daily_last(h)
    assert hd.index.tz is None and hd.index.is_unique
    assert be.rr_read(-3) == "Puts rich vs backbone" and be.rr_read(3) == "Puts cheap vs backbone"


def test_page_registered():
    src = (ROOT / "pages" / "15_Base_Effect.py").read_text(encoding="utf-8")
    assert src.count("st.set_page_config(") == 1 and "be.cached_analysis" in src
    assert '"15 Base Effect"' in (ROOT / "Home.py").read_text(encoding="utf-8")


def test_page_renders_on_real_data(monkeypatch):
    from streamlit.testing.v1 import AppTest
    iv, spot = _real_btc()
    monkeypatch.setattr(be, "_load_inputs", lambda asset: (iv, spot, "test fixture (real Deribit closes)"))
    snaps = _rr_snaps()
    last = snaps.iloc[-1]
    vols = {k: {d: float(last[f"{k}_{d}"]) for d in (7, 30, 90)} for k in ("atm", "call25", "put25")}
    monkeypatch.setattr(be, "cached_rr_inputs", lambda asset: {"vols": vols, "chain": {}, "spot": None,
                                                                "snaps": snaps, "error": None})
    at = AppTest.from_file(str(ROOT / "pages" / "15_Base_Effect.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert not [e for e in at.error if "❌" in e.value], [e.value for e in at.error]
    assert len(at.dataframe) >= 4
    assert len(at.get("plotly_chart")) >= 28       # 14 charts x BTC + ETH (no smile without a chain)
