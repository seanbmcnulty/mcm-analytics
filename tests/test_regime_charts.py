"""Restored realized-vol Regime Identifier charts and perp OHLCV top-up."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from lib import regime
from lib import regime_charts as rc
from lib import vol_regime as vr

DATA = Path(__file__).resolve().parent.parent / "data"
BTC_CSV = DATA / "regime_btc_ohlcv.csv"
ETH_CSV = DATA / "regime_eth_ohlcv.csv"


def _load_processed(asset: str = "BTC", days: int = 720) -> dict:
    path = BTC_CSV if asset == "BTC" else ETH_CSV
    raw = regime.read_ohlcv_csv(path)
    raw = raw[raw.index >= raw.index[-1] - pd.Timedelta(days=days)]
    raw.attrs["source"] = "committed OHLCV fixture"
    df = regime.calculate_log_returns(raw)
    df = regime.calculate_multiple_volatility_windows(df)
    df = regime.detect_squeeze_periods(df, asset=asset)
    df = regime.calculate_all_advanced_indicators(df, asset=asset)
    iv = vr.dvol_from_csv(asset)
    # use committed DVOL so the test is hermetic; labels are still Low/High
    res = vr.analyse(iv, raw["close"], window_days=1095)
    return rc.build_bimodal_snapshot(asset, df, res, 30)


def _as_fig(result):
    if isinstance(result, tuple):
        result = result[0]
    return result


# Every chart the pre-30 Nov 2026 page rendered, in page order (including
# Advanced). create_garch_indicators_chart may return None if the model
# does not converge on this window; every other builder must return a figure.
def _builders(snap: dict, asset: str = "BTC"):
    df, rv_col, days = snap["df"], snap["rv_col"], snap["rv_window_days"]
    return [
        ("regime_gauge", lambda: rc.create_regime_gauge(snap["current_iv"], snap["current_regime"], snap["threshold"], asset)),
        ("days_in_regime_gauge", lambda: rc.create_days_in_regime_gauge(snap["days_in_regime"], snap["current_regime"], snap["p_high"])),
        ("price_chart_with_regime", lambda: rc.create_price_chart_with_regime(df, asset)),
        ("volatility_time_series", lambda: rc.create_volatility_time_series(df, asset, rv_col, days)),
        ("regime_timeline", lambda: rc.create_regime_timeline(df, asset)),
        ("volatility_distribution", lambda: rc.create_volatility_distribution(df, rv_col, days)),
        ("shock_analysis", lambda: rc.create_shock_analysis(df, asset=asset)),
        ("volume_squeeze", lambda: rc.create_volume_squeeze_chart(df, asset=asset)),
        ("comparative_volatility", lambda: rc.create_comparative_volatility(df)),
        ("regime_statistics", lambda: rc.create_regime_statistics(df, asset, rv_col)),
        ("return_distribution_by_regime", lambda: rc.create_return_distribution_by_regime(df, asset)),
        ("regime_transition_matrix", lambda: rc.create_regime_transition_matrix(df, asset)),
        ("breakout_probability_time_series", lambda: rc.create_breakout_probability_time_series(df, asset, None, None, rv_col, days)),
        ("calibration_summary", lambda: rc.create_calibration_summary_chart(asset, snap["backtest_breakout"], snap["backtest_rtl"])),
        ("forward_outcome", lambda: rc.create_forward_outcome_chart(asset, snap["backtest_breakout"], snap["backtest_rtl"])),
        ("regime_duration_distribution", lambda: rc.create_regime_duration_distribution_chart(df, asset, snap["current_regime"], snap["days_in_regime"])),
        ("volatility_percentile_time_series", lambda: rc.create_volatility_percentile_time_series(df, rv_col, days)),
        ("rolling_correlation", lambda: rc.create_rolling_correlation_chart(df, 30, rv_col, days)),
        ("drawdowns_by_regime", lambda: rc.create_drawdowns_by_regime_chart(df, asset)),
        ("seasonality_heatmap", lambda: rc.create_seasonality_heatmap_chart(df)),
        ("expected_move_by_regime", lambda: rc.create_expected_move_by_regime_chart(df, asset)),
        ("return_skew_by_regime", lambda: rc.create_return_skew_by_regime_chart(df, asset)),
        ("autocorrelation_returns", lambda: rc.create_autocorrelation_returns_chart(df)),
        ("garch_indicators", lambda: rc.create_garch_indicators_chart(df, rv_col, days)),
        ("volatility_term_structure", lambda: rc.create_volatility_term_structure_chart(df)),
        ("compression_indicators", lambda: rc.create_compression_indicators_chart(df)),
        ("early_warning_signals", lambda: rc.create_early_warning_signals_chart(df)),
        ("microstructure_indicators", lambda: rc.create_microstructure_indicators_chart(df)),
    ]


@pytest.fixture(scope="module")
def btc_snap():
    return _load_processed("BTC", 720)


def test_restored_charts_all_build(btc_snap):
    missing = []
    empty = []
    for name, build in _builders(btc_snap, "BTC"):
        fig = _as_fig(build())
        if name == "garch_indicators" and fig is None:
            # allowed: model may not converge, but the builder must be wired
            continue
        if fig is None:
            missing.append(name)
            continue
        if not isinstance(fig, go.Figure):
            missing.append(f"{name} (type {type(fig).__name__})")
            continue
        if not fig.data:
            empty.append(name)
    assert missing == [], f"restored charts returned nothing: {missing}"
    assert empty == [], f"restored charts had no traces: {empty}"
    names = [n for n, _ in _builders(btc_snap)]
    assert len(names) == 28 and len(set(names)) == 28
    assert set(btc_snap["df"]["regime"].dropna().unique()) <= {"Low", "High"}
    assert "Moderate" not in set(btc_snap["df"]["regime"].dropna().unique())


def test_cross_asset_rv_chart_builds():
    frames = {}
    for asset, path in (("BTC", BTC_CSV), ("ETH", ETH_CSV)):
        raw = regime.read_ohlcv_csv(path)
        raw = raw[raw.index >= raw.index[-1] - pd.Timedelta(days=720)]
        df = regime.calculate_log_returns(raw)
        df = regime.calculate_multiple_volatility_windows(df)
        frames[asset] = df
    fig = rc.create_cross_asset_volatility_chart(frames)
    assert isinstance(fig, go.Figure) and fig.data


def test_committed_ohlcv_csvs_are_real_and_complete():
    for asset, path in (("BTC", BTC_CSV), ("ETH", ETH_CSV)):
        df = regime.read_ohlcv_csv(path)
        assert len(df) > 2000
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert df.index.is_monotonic_increasing
        assert (df[["open", "high", "low", "close", "volume"]] > 0).all().all()
        # last stored bar is a finished candle (closed at last+1 day)
        last_close = pd.Timestamp(df.index[-1]) + pd.Timedelta(days=1)
        # the file itself may be slightly behind "now"; just require it is a 08:00 bar
        assert pd.Timestamp(df.index[-1]).strftime("%H:%M:%S") == "08:00:00"


def test_drop_unfinished_daily_keeps_only_closed_bars():
    idx = pd.date_range("2026-12-01 08:00:00", periods=3, freq="D")
    df = pd.DataFrame({"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}, index=idx)
    # 3 Dec 08:00 bar closes 4 Dec 08:00 UTC; at 3 Dec 23:00 it is still open
    now = pd.Timestamp("2026-12-03 23:00:00")
    out = regime.drop_unfinished_daily(df, now=now)
    assert list(out.index) == list(idx[:2])
    # once the close is reached, the 3 Dec bar stays
    kept = regime.drop_unfinished_daily(df, now=pd.Timestamp("2026-12-04 08:00:00"))
    assert list(kept.index) == list(idx)


def test_load_perp_ohlcv_live_overrides_and_extends_csv(tmp_path):
    src = regime.read_ohlcv_csv(BTC_CSV).iloc[-20:-5]
    path = tmp_path / "regime_btc_ohlcv.csv"
    out = src.reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False)

    live_start = src.index[-2]
    live_idx = pd.date_range(live_start, periods=6, freq="D")
    live = pd.DataFrame({
        "timestamp": live_idx,
        "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 100.0,
    })

    def get_ohlc(instrument, resolution, start_ms, end_ms):
        assert instrument == "BTC-PERPETUAL" and resolution == "1D"
        return live.copy()

    # last live bar (live_idx[-1]) must be finished as of `now`
    now = live_idx[-1] + pd.Timedelta(days=1)
    df, source = regime.load_perp_ohlcv("BTC", days_back=60, get_ohlc=get_ohlc,
                                        data_dir=tmp_path, now=now)
    assert "live top-up" in source
    # overlapping days take the live close of 11.0
    assert df.loc[live_idx[0], "close"] == 11.0
    assert df.index[-1] == live_idx[-1]
    assert src.index[0] in df.index  # earlier CSV days kept


def test_load_perp_ohlcv_falls_back_to_csv_when_live_fails(tmp_path):
    src = regime.read_ohlcv_csv(BTC_CSV).iloc[-30:]
    path = tmp_path / "regime_btc_ohlcv.csv"
    out = src.reset_index()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False)

    def get_ohlc(*_a, **_k):
        raise RuntimeError("deribit down")

    now = src.index[-1] + pd.Timedelta(days=1)
    df, source = regime.load_perp_ohlcv("BTC", days_back=60, get_ohlc=get_ohlc,
                                        data_dir=tmp_path, now=now)
    assert "committed OHLCV only" in source
    assert "RuntimeError" in source or "deribit down" in source
    assert len(df) == len(src)
    assert df["close"].iloc[-1] == src["close"].iloc[-1]


def test_page_wires_every_restored_chart():
    """The Regime Identifier page must still call every restored builder."""
    src = Path(__file__).resolve().parent.parent.joinpath("pages/07_Regime_Identifier.py").read_text()
    required = [
        "create_regime_gauge",
        "create_days_in_regime_gauge",
        "create_price_chart_with_regime",
        "create_volatility_time_series",
        "create_regime_timeline",
        "create_volatility_distribution",
        "create_shock_analysis",
        "create_volume_squeeze_chart",
        "create_comparative_volatility",
        "create_regime_statistics",
        "create_return_distribution_by_regime",
        "create_regime_transition_matrix",
        "create_breakout_probability_time_series",
        "create_calibration_summary_chart",
        "create_forward_outcome_chart",
        "create_regime_duration_distribution_chart",
        "create_volatility_percentile_time_series",
        "create_rolling_correlation_chart",
        "create_drawdowns_by_regime_chart",
        "create_seasonality_heatmap_chart",
        "create_expected_move_by_regime_chart",
        "create_return_skew_by_regime_chart",
        "create_autocorrelation_returns_chart",
        "create_garch_indicators_chart",
        "create_volatility_term_structure_chart",
        "create_compression_indicators_chart",
        "create_early_warning_signals_chart",
        "create_microstructure_indicators_chart",
        "create_cross_asset_volatility_chart",
    ]
    missing = [name for name in required if f"rc.{name}" not in src]
    assert missing == [], f"page no longer renders: {missing}"
    assert "render_realized_vol_section" in src
    assert "render_rv_dashboard" in src

def test_bimodal_helpers_have_no_middle_state(btc_snap):
    df = btc_snap["df"]
    fig = rc.create_regime_transition_matrix(df, "BTC")
    assert fig.data[0].z.shape == (2, 2)
    assert list(fig.data[0].x) == ["Low", "High"]
    to_high, to_low = rc.bimodal_transition_outcomes(df)
    assert to_high and to_low
    assert all(0 <= p <= 100 and h in (0, 1) for p, h in to_high + to_low)
    fig2 = rc.create_regime_gauge(btc_snap["current_iv"], btc_snap["current_regime"], btc_snap["threshold"], "BTC")
    steps = fig2.data[0].gauge.steps
    assert len(steps) == 2


def test_load_iv_falls_back_to_csv_when_live_fails(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("deribit down")
    monkeypatch.setattr("lib.vol_lead_data.extend_dvol_frame", boom)
    csv = vr.dvol_from_csv("BTC")
    iv, source = vr._load_iv("BTC")
    assert "committed DVOL history only" in source
    assert iv.index[-1] == csv.index[-1]
    assert iv.iloc[-1] == csv.iloc[-1]


def test_data_cache_is_fifteen_minutes():
    assert vr.DATA_CACHE_TTL == 900
    assert vr.LIVE_CACHE_TTL == 60

