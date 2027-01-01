"""
Spot Vol Correlation — how spot price relates to options volatility (CVOL),
25-delta skew, 10-delta risk reversal, and 10-delta butterfly, for BTC and
ETH.

Full port of exodus-analytics's Spot_Vol_Correlation.py (analytics_frontend/
streamlit/pages/Spot_Vol_Correlation.py, ~2840 lines) onto this app's
Deribit-only data layer. exodus fetched a 30d constant-maturity vol surface
from Amberdata; this app already has purpose-built Deribit-only history
reconstruction for exactly that (lib/history.py, lib/surface.py — see their
module docstrings), so the whole Amberdata layer is replaced with:

- **CVOL** (30d ATM IV) = ``history.iv_series_at_dte(asset, 30, "delta50")``
- **SVOL** (25Δ skew)   = 25Δ call IV − 25Δ put IV, both at 30 DTE
- **RR**   (10Δ risk reversal) = 10Δ call IV − 10Δ put IV, both at 30 DTE
- **BF**   (10Δ butterfly)     = (10Δ call + 10Δ put)/2 − ATM, all at 30 DTE
- **DVol Snapshot** panel = the real Deribit DVOL index (``lib.deribit.get_dvol``)

Covers **BTC, ETH, SOL and HYPE**. Only BTC/ETH have a Deribit DVOL index
(``ASSET_CONFIG[...]["has_dvol"]``). SOL/HYPE (added 2026-10-10) run on the
same history layer, but ``history.level_driver`` falls back to a 7d Parkinson
RV ratio instead of DVOL (unless >= 8 recorded snapshots exist), so their
CVOL / skew / RR / BF history is *RV-scaled*: shape fixed at today's surface,
level moving with realized vol. Those tabs show a warning saying so, and skip
the panels that need a real DVOL (DVol candles), would be circular on
RV-scaled data (RV-IV basis), or are ETH/BTC-specific (the pair panels).

Dropped as dead code (never called from exodus's own UI or Telegram report —
verified by reading the full source, per the page-06/pages-07 precedent):
``_chart_vol_prediction_winsorized``, ``_chart_vol_prediction_lagged_vol``,
``_chart_vol_prediction_ensemble``, ``_chart_vol_prediction_oos``. Only
``_chart_vol_prediction_vs_rr`` (linear/quadratic/cubic/exponential, 4
windows) is wired into the dashboard and the Telegram report, and it is
fully ported below.
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import html
    import json
    from datetime import datetime, timedelta, timezone

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st
    from scipy.stats import norm

    from lib import deribit, history, surface
    from lib.constants import ASSET_CONFIG, PLOTLY_LAYOUT
    from lib import fx_style
    from lib import cache as cache_lib
    from lib import blast, freshness
    from lib.telegram import send_message, send_photo, is_configured

    freshness.reload_if_changed(blast)

    # ---------------------------------------------------------------------------
    # Page config
    # ---------------------------------------------------------------------------

    st.set_page_config(page_title="Spot Vol Correlation", page_icon="📈", layout="wide")

    SV_ASSETS = [a for a in ("BTC", "ETH", "SOL", "HYPE") if a in ASSET_CONFIG]
    PAIR_ASSETS = ("BTC", "ETH")   # ETH/BTC cross-asset panels only make sense for these two
    AUTO_ASSETS = ("BTC", "ETH")   # legs run by the Home-page auto pipeline (SOL/HYPE: manual / Send All only)


    def _has_dvol(asset: str) -> bool:
        return bool(ASSET_CONFIG.get(asset, {}).get("has_dvol"))


    def _spot_dp(asset: str) -> int:
        return int(ASSET_CONFIG.get(asset, {}).get("price_dp", 0))
    CHART_HEIGHT = 480
    VOL_PREDICTION_LOOKBACKS = (7, 14, 30, 90)  # 1 week, 2 weeks, 1 month, 3 months
    MIN_POINTS_PER_DEGREE = 4
    MIN_CORR_OBS = 20
    MIN_ROLLING_POINTS = 20
    ROLLING_WINDOW = 30
    RESOLUTION_MAP = {"1 hr": "60", "4 hr": "240", "12 hr": "720", "1D": "1D"}
    DATE_RANGE_PRESETS = {"Last 2 weeks": 14, "Last 1 month": 30, "Last 3 months": 90, "Last 6 months": 180, "Last 1 year": 365}
    RV_WINDOW_DAYS = 30           # realized-vol lookback, matched to CVOL's fixed 30 DTE
    ZSCORE_WINDOW = 90            # points, for DVOL/skew spread z-scores and percentile rank
    DVOL_BETA_WINDOW = 30         # bars (native resolution), for rolling ETH-on-BTC DVOL beta
    FUNDING_DIFF_MA_DAYS = 3       # smoothing window for the funding-rate-differential overlay (raw hourly is too noisy to read)
    ALERT_STATE_PATH = Path(__file__).parent.parent / "data" / "dvol_spread_alert_state.json"


    def _show(fig: go.Figure | None, key: str) -> None:
        if fig is None:
            return
        fx_style.add_watermark(fig)
        st.plotly_chart(fx_style.apply_theme(fig), width="stretch", key=key)


    def _insufficient_data_fig(title: str, message: str, height: int = CHART_HEIGHT) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, align="center", font=dict(size=13))
        fig.update_layout(**PLOTLY_LAYOUT, height=height, title=title, xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig


    def _safe_polyfit(x, y, degree, weights=None):
        """Weighted polyfit that returns None instead of an over-fitted or failed model
        (a degree-3 curve through 5 points is unconstrained once extrapolated)."""
        n = len(x)
        if n < degree + MIN_POINTS_PER_DEGREE or len(np.unique(x)) <= degree:
            return None
        try:
            with np.errstate(all="ignore"):
                return np.polyfit(x, y, degree, w=weights)
        except (np.linalg.LinAlgError, ValueError, TypeError):
            return None


    def _prediction_windows_for_lookback(lookback_days: int) -> tuple:
        days = max(1, int(lookback_days))
        if days > VOL_PREDICTION_LOOKBACKS[-1]:
            return (7, 14, 30, days)
        return VOL_PREDICTION_LOOKBACKS


    def _prediction_window_label(days: int) -> str:
        return {7: "1 week", 14: "2 weeks", 30: "1 month", 90: "3 months", 180: "6 months", 365: "1 year"}.get(days, f"{days} days")


    # ============================================================================
    # DATA — Deribit-only, via lib.history / lib.surface / lib.deribit
    # ============================================================================

    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _spot_series(asset: str, days: int) -> pd.Series:
        df = history.perp_ohlc(asset, days=days, resolution="60")
        if df is None or df.empty:
            return pd.Series(dtype=float)
        return _normalize_dt_index(df["close"].dropna())


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _cvol_series(asset: str, days: int):
        """30d ATM IV (%), (estimated, source)."""
        s, est, src = history.iv_series_at_dte(asset, 30, "delta50", days=days)
        s = _normalize_dt_index(s) if s is not None else pd.Series(dtype=float)
        return s, est, src


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _leg_series(asset: str, days: int, delta_key: str):
        s, est, src = history.iv_series_at_dte(asset, 30, delta_key, days=days)
        s = _normalize_dt_index(s) if s is not None else pd.Series(dtype=float)
        return s, est, src


    def _svol_series(asset: str, days: int):
        """25Δ skew (%) = 25Δ call IV - 25Δ put IV, at 30 DTE."""
        call, est_c, src_c = _leg_series(asset, days, "deltaCall25")
        put, est_p, src_p = _leg_series(asset, days, "deltaPut25")
        if call.empty or put.empty:
            return pd.Series(dtype=float), True, "none"
        idx = call.index.union(put.index)
        diff = (call.reindex(idx).interpolate(limit_direction="both") - put.reindex(idx).interpolate(limit_direction="both")).dropna()
        return diff, (est_c or est_p), (src_c if est_c else src_p)


    def _rr_series(asset: str, days: int):
        """10Δ risk reversal (%) = 10Δ call IV - 10Δ put IV, at 30 DTE."""
        call, est_c, src_c = _leg_series(asset, days, "deltaCall10")
        put, est_p, src_p = _leg_series(asset, days, "deltaPut10")
        if call.empty or put.empty:
            return pd.Series(dtype=float), True, "none"
        idx = call.index.union(put.index)
        diff = (call.reindex(idx).interpolate(limit_direction="both") - put.reindex(idx).interpolate(limit_direction="both")).dropna()
        return diff, (est_c or est_p), (src_c if est_c else src_p)


    def _bf_series(asset: str, days: int):
        """10Δ butterfly (%) = (10Δ call + 10Δ put)/2 - ATM, at 30 DTE."""
        call, est_c, _ = _leg_series(asset, days, "deltaCall10")
        put, est_p, _ = _leg_series(asset, days, "deltaPut10")
        atm, est_a, src_a = _cvol_series(asset, days)
        if call.empty or put.empty or atm.empty:
            return pd.Series(dtype=float), True, "none"
        idx = call.index.union(put.index).union(atm.index)
        c = call.reindex(idx).interpolate(limit_direction="both")
        p = put.reindex(idx).interpolate(limit_direction="both")
        a = atm.reindex(idx).interpolate(limit_direction="both")
        bf = ((c + p) / 2 - a).dropna()
        return bf, (est_c or est_p or est_a), src_a


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _dvol_close_series(asset: str, days: int, resolution: str) -> pd.Series:
        """Real Deribit DVOL index close series (not the reconstructed CVOL used
        elsewhere on this page) over the given lookback window."""
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=days)
        df = deribit.get_dvol(ASSET_CONFIG[asset]["deribit_ccy"], resolution=resolution,
                               start_ms=int(start_dt.timestamp() * 1000), end_ms=int(end_dt.timestamp() * 1000))
        if df is None or df.empty:
            return pd.Series(dtype=float)
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        s = df.set_index("timestamp")["close"].sort_index()
        return _normalize_dt_index(s)


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _funding_rate_series(asset: str, days: int) -> pd.Series:
        """Perp funding rate history, annualized (%). Hourly `interest_1h` from
        Deribit's funding-rate-history endpoint, scaled to an annualized rate for
        direct comparison against vol-point spreads on the same chart."""
        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=days)
        df = deribit.get_funding_history(ASSET_CONFIG[asset]["perp"],
                                          start_ms=int(start_dt.timestamp() * 1000), end_ms=int(end_dt.timestamp() * 1000))
        if df is None or df.empty or "interest_1h" not in df.columns:
            return pd.Series(dtype=float)
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize("UTC")
        s = pd.Series(df["interest_1h"].to_numpy(dtype=float), index=ts).sort_index()
        return _normalize_dt_index(s * 24 * 365 * 100)  # hourly rate -> annualized %


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _realized_vol_series(asset: str, days: int, rv_window_days: int = RV_WINDOW_DAYS) -> pd.Series:
        """Rolling close-to-close realized vol (annualized %) on hourly perp
        closes, windowed to `rv_window_days` days — same horizon and units as
        CVOL (30d ATM IV, %), so the two can be differenced directly for an
        RV-IV basis."""
        df = history.perp_ohlc(asset, days=days + rv_window_days + 5, resolution="60")
        if df is None or df.empty:
            return pd.Series(dtype=float)
        # Set when Deribit was unreachable and the candles are free spot candles
        # (lib/spot_fallback.py); carried on the RV series so the RV-IV charts can label it.
        proxy = (df.attrs or {}).get("source")
        close = _normalize_dt_index(df["close"].dropna())
        if len(close) < 10:
            return pd.Series(dtype=float)
        bars_per_day = 24
        window_bars = max(rv_window_days * bars_per_day, 2)
        log_ret = np.log(close / close.shift(1))
        rv = (log_ret.rolling(window_bars).std() * np.sqrt(bars_per_day * 365) * 100).dropna()
        cutoff = pd.Timestamp(datetime.now(timezone.utc) - timedelta(days=days))
        out = rv[rv.index >= cutoff]
        if proxy:
            out = out.copy()
            out.attrs["source"] = proxy
        return out


    def _normalize_dt_index(s: pd.Series) -> pd.Series:
        """Coerce a tz-aware DatetimeIndex to a fixed (microsecond) resolution.

        pandas 2.x/3.x's ``merge_asof``/``Index.union`` require the two sides'
        datetime64 dtype to match *exactly*, not just compare equal — and this
        app's various timestamp constructions don't all land on the same
        resolution: Deribit epoch-ms timestamps (``lib/history.py:perp_ohlc``,
        ``dvol_history``) parse to ``datetime64[ms, UTC]``, while recorded
        snapshot timestamps parsed from ISO8601 strings with microsecond
        precision (``lib/history.py:_parse_snapshot_csv``) parse to
        ``datetime64[us, UTC]``. Mixing the two raises "incompatible merge keys
        ... must be the same type" — reproduced live on this page (CVOL, being
        snapshot-backed, is often `us`; spot, being Deribit-OHLC-backed, is
        always `ms`). Normalizing both sides here, right before every merge,
        fixes it regardless of which side drifts in the future."""
        if s.empty or not isinstance(s.index, pd.DatetimeIndex) or s.index.tz is None:
            return s
        s = s.copy()
        s.index = s.index.as_unit("us")
        return s


    def _align_to_spot(vol_series: pd.Series, spot: pd.Series) -> pd.DataFrame:
        """Nearest-timestamp join of a (possibly sparser) vol series onto the spot
        index, tolerant of the two feeds' different native resolutions (spot is
        always hourly; vol series is hourly for the last 14 days and daily beyond
        — see lib/history.py's snapshot-thinning policy). Adds days_ago for the
        scatter colorscale."""
        if vol_series.empty or spot.empty:
            return pd.DataFrame(columns=["spot", "vol", "days_ago"])
        v = _normalize_dt_index(vol_series.sort_index())
        s = _normalize_dt_index(spot.sort_index())
        merged = pd.merge_asof(
            pd.DataFrame({"vol": v}), pd.DataFrame({"spot": s}),
            left_index=True, right_index=True, direction="nearest", tolerance=pd.Timedelta("12h"),
        ).dropna()
        if merged.empty:
            return merged
        merged["days_ago"] = (merged.index.max() - merged.index).total_seconds() / 86400.0
        return merged


    @st.cache_data(ttl=300, max_entries=16, show_spinner=False)
    def _current_30d_surface(asset: str):
        """Live 30d surface (ATM, 25Δ/10Δ call+put, decimal IV) from the option
        chain — replaces exodus's Amberdata constant-maturity surface fetch."""
        try:
            vols = surface.option_vols_by_dte(asset)
        except Exception:
            return None
        out = {}
        for key, bucket in (("atm", "atm"), ("call25", "call25"), ("put25", "put25"), ("call10", "call10"), ("put10", "put10")):
            by_dte = (vols or {}).get(bucket) or {}
            if not by_dte:
                continue
            try:
                iv = surface.interp_at_dte(by_dte, 30)
            except Exception:
                iv = None
            if iv is not None and np.isfinite(iv) and iv > 0:
                out[key] = float(iv)
        return out if len(out) >= 2 else None


    def _strike_from_delta(spot: float, vol_decimal: float, delta: float, is_call: bool, t_years: float) -> float | None:
        """Black-Scholes strike from delta (r=0)."""
        if t_years <= 0 or vol_decimal <= 0 or spot <= 0:
            return None
        try:
            d1 = norm.ppf(max(1e-6, min(1 - 1e-6, delta))) if is_call else norm.ppf(max(1e-6, min(1 - 1e-6, 1 + delta)))
            log_k = d1 * vol_decimal * (t_years ** 0.5) - 0.5 * (vol_decimal ** 2) * t_years
            return float(spot * np.exp(-log_k))
        except (ValueError, TypeError):
            return None


    def _surface_30d_to_strike_vol_points(surface_30d: dict, current_spot: float) -> list[tuple[float, float, str]]:
        """30d surface (decimal IV) -> [(strike, vol_pct, label), ...] ordered by strike, for the U-shape overlay."""
        T = 30 / 365.0
        points = []
        for key, label, delta in (("put10", "10Δ Put", -0.10), ("put25", "25Δ Put", -0.25), ("atm", "ATM", None), ("call25", "25Δ Call", 0.25), ("call10", "10Δ Call", 0.10)):
            if key not in surface_30d:
                continue
            vol_dec = surface_30d[key]
            if key == "atm":
                strike = current_spot
            else:
                strike = _strike_from_delta(current_spot, vol_dec, delta, delta > 0, T) or current_spot
            points.append((strike, vol_dec * 100.0, label))
        points.sort(key=lambda x: x[0])
        return points


    # ============================================================================
    # CHART BUILDERS
    # ============================================================================

    def _scatter_vs_spot(merged: pd.DataFrame, asset: str, title: str, y_label: str, estimated: bool, source: str) -> go.Figure:
        """Generic (spot, vol-metric) scatter: colored by days-ago recency, gray
        crosshair at the latest point, orange quadratic fit. Used for CVOL, SVOL,
        RR and BF — exodus had four near-identical copies of this
        (_scatter_cvol_spot / _scatter_svol_spot / _scatter_rr_spot /
        _scatter_bf_spot); this port keeps the one shape, parametrized."""
        if merged.empty or len(merged) < 5:
            return _insufficient_data_fig(title, f"Not enough {asset} data in this window.")
        x = merged["spot"].to_numpy(dtype=float)
        y = merged["vol"].to_numpy(dtype=float)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="markers",
            marker=dict(size=7, color=merged["days_ago"], colorscale="Portland", cmin=0, cmax=max(1.0, float(merged["days_ago"].max())), colorbar=dict(title="Days Ago", len=0.85, y=0.45)),
            hovertemplate="Spot: %{x:,." + str(_spot_dp(asset)) + "f}<br>" + y_label + ": %{y:.2f}%<extra></extra>",
            name="(spot, value)",
        ))
        coefs = _safe_polyfit(x, y, 2)
        if coefs is not None:
            x_line = np.linspace(x.min(), x.max(), 100)
            fig.add_trace(go.Scatter(x=x_line, y=np.polyval(coefs, x_line), mode="lines", line=dict(color="orange", width=2, dash="dot"), name="Quadratic fit"))
        latest = merged.iloc[merged.index.argmax()]
        fig.add_shape(type="line", x0=latest["spot"], x1=latest["spot"], y0=0, y1=1, yref="paper", line=dict(color="gray", dash="dot", width=1))
        fig.add_shape(type="line", x0=0, x1=1, xref="paper", y0=latest["vol"], y1=latest["vol"], line=dict(color="gray", dash="dot", width=1))
        note = f" — reconstructed from {source}" if estimated and source != "none" else ""
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{title}{note}", xaxis_title="Spot", yaxis_title=y_label, height=CHART_HEIGHT, hovermode="closest")
        return fig


    def _candlestick_dvol(asset: str, start_ms: int, end_ms: int, resolution: str, skew_series: pd.Series | None) -> go.Figure:
        df = deribit.get_dvol(ASSET_CONFIG[asset]["deribit_ccy"], resolution=resolution, start_ms=start_ms, end_ms=end_ms)
        if df is None or df.empty:
            return _insufficient_data_fig(f"DVol Snapshot — {asset}", "No DVOL candles returned for this window.")
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="DVOL",
                                      increasing_line_color="#4CAF50", decreasing_line_color="#F44336"), secondary_y=False)
        if skew_series is not None and not skew_series.empty:
            skew_series = _normalize_dt_index(skew_series)
            target_index = df.index.as_unit("us") if isinstance(df.index, pd.DatetimeIndex) else df.index
            aligned = skew_series.reindex(target_index, method="nearest", tolerance=pd.Timedelta("6h")).dropna()
            if not aligned.empty:
                fig.add_trace(go.Scatter(x=aligned.index, y=aligned.values, mode="lines", name="25Δ Skew", line=dict(color="#9c27b0", width=1.5, dash="dot")), secondary_y=True)
        fig.update_yaxes(title_text="DVOL", secondary_y=False)
        fig.update_yaxes(title_text="25Δ Skew (%)", secondary_y=True, showgrid=False)
        fig.update_layout(**PLOTLY_LAYOUT, title=f"DVol Snapshot — {asset}", height=CHART_HEIGHT, xaxis_rangeslider_visible=False, hovermode="x unified")
        return fig


    def _chart_rolling_correlation(spot: pd.Series, cvol: pd.Series, asset: str, window: int = ROLLING_WINDOW) -> go.Figure:
        """Rolling correlation of spot vs. CVOL (30d ATM IV) — named for the metric
        actually used (history.iv_series_at_dte), to avoid confusion with the real
        DVOL index used only in the candlestick panel (see module docstring)."""
        merged = pd.merge_asof(pd.DataFrame({"spot": _normalize_dt_index(spot.sort_index())}), pd.DataFrame({"cvol": _normalize_dt_index(cvol.sort_index())}),
                                left_index=True, right_index=True, direction="nearest", tolerance=pd.Timedelta("12h")).dropna()
        if len(merged) < window:
            return _insufficient_data_fig(f"Spot-CVOL Rolling Correlation — {asset}", f"Need a full {window}-point window; have {len(merged)}.")
        corr = merged["spot"].rolling(window).corr(merged["cvol"]).dropna()
        if len(corr) < MIN_ROLLING_POINTS:
            note = f" — thin: only {len(corr)} rolling point(s)"
        else:
            note = ""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=corr.index, y=corr.values, mode="lines", name="Rolling correlation", line=dict(color="#3790C7", width=2)))
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"Spot-CVOL Rolling {window}d Correlation — {asset}{note}", xaxis_title="Date", yaxis_title="Correlation", height=CHART_HEIGHT, yaxis=dict(range=[-1, 1]))
        return fig


    def _chart_rolling_covariance(spot: pd.Series, cvol: pd.Series, asset: str, window: int = ROLLING_WINDOW) -> go.Figure:
        merged = pd.merge_asof(pd.DataFrame({"spot": _normalize_dt_index(spot.sort_index())}), pd.DataFrame({"cvol": _normalize_dt_index(cvol.sort_index())}),
                                left_index=True, right_index=True, direction="nearest", tolerance=pd.Timedelta("12h")).dropna()
        if len(merged) < window:
            return _insufficient_data_fig(f"Spot-CVOL Rolling Covariance — {asset}", f"Need a full {window}-point window; have {len(merged)}.")
        cov = merged["spot"].rolling(window).cov(merged["cvol"]).dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cov.index, y=cov.values, mode="lines", name="Rolling covariance", line=dict(color="#e65100", width=2)))
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"Spot-CVOL Rolling {window}d Covariance — {asset}", xaxis_title="Date", yaxis_title="Covariance", height=CHART_HEIGHT)
        return fig


    def _rolling_zscore(series: pd.Series, window: int = ZSCORE_WINDOW) -> pd.Series:
        """Rolling z-score: (x - rolling mean) / rolling std, over `window` points
        of the series' own native cadence (not necessarily days)."""
        if series.empty:
            return pd.Series(dtype=float)
        min_p = max(5, window // 3)
        mean = series.rolling(window, min_periods=min_p).mean()
        std = series.rolling(window, min_periods=min_p).std()
        z = (series - mean) / std.replace(0, np.nan)
        return z.dropna()


    def _percentile_rank(series: pd.Series, window: int = ZSCORE_WINDOW) -> float | None:
        """Percentile rank (0-100) of the series' latest value within its own
        trailing `window` points."""
        if series.empty or len(series) < max(5, window // 3):
            return None
        tail = series.iloc[-window:] if len(series) >= window else series
        latest = series.iloc[-1]
        return float((tail <= latest).mean() * 100)


    def _zscore_chart(z: pd.Series, title: str, window: int = ZSCORE_WINDOW) -> go.Figure:
        """Generic rolling z-score line chart with +-1/+-2 sigma reference bands.
        Shared by the DVOL spread and 25Δ skew spread z-score panels."""
        if z.empty:
            return _insufficient_data_fig(f"{title} Z-Score", "Insufficient history for a stable z-score.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=z.index, y=z.values, mode="lines", name="Z-score", line=dict(color="#6a1b9a", width=2)))
        for level in (1, 2):
            fig.add_hline(y=level, line_dash="dot", line_color="#9aa4b2")
            fig.add_hline(y=-level, line_dash="dot", line_color="#9aa4b2")
        fig.add_hline(y=0, line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{title} ({window}-point Z-Score)", xaxis_title="Date", yaxis_title="Z-Score", height=CHART_HEIGHT, yaxis=dict(range=[-3.5, 3.5]))
        return fig


    def _dvol_spread_series(days: int, resolution: str) -> pd.Series:
        """Raw ETH DVOL - BTC DVOL spread series (vol points), shared by the
        spread chart, its z-score panel, and the sidebar alert check."""
        eth = _dvol_close_series("ETH", days, resolution)
        btc = _dvol_close_series("BTC", days, resolution)
        if eth.empty or btc.empty:
            return pd.Series(dtype=float)
        idx = eth.index.union(btc.index)
        e = eth.reindex(idx).interpolate(limit_direction="both")
        b = btc.reindex(idx).interpolate(limit_direction="both")
        return (e - b).dropna()


    def _dvol_spread_chart(days: int, resolution: str) -> go.Figure:
        """Absolute spread of the real Deribit DVOL index: ETH DVOL - BTC DVOL,
        in vol points, with the ETH-BTC perp funding-rate differential overlaid
        on a secondary axis (a second, correlated driver of relative vol)."""
        y = _dvol_spread_series(days, resolution)
        if y.empty:
            return _insufficient_data_fig("ETH-BTC DVOL Spread", "Insufficient DVOL history for one or both legs.")
        y_label = "ETH-BTC DVOL Spread (pts)"
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name=y_label, line=dict(color="#3790C7", width=2), fill="tozeroy", fillcolor="rgba(55,144,199,0.12)"), secondary_y=False)
        eth_fund = _funding_rate_series("ETH", days)
        btc_fund = _funding_rate_series("BTC", days)
        if not eth_fund.empty and not btc_fund.empty:
            fidx = eth_fund.index.union(btc_fund.index)
            fund_diff = (eth_fund.reindex(fidx).interpolate(limit_direction="both") - btc_fund.reindex(fidx).interpolate(limit_direction="both")).dropna()
            if not fund_diff.empty:
                # Raw hourly-annualized diff is too noisy to read at this horizon (funding resets
                # every 8h and the annualization multiplies that noise by ~8760x); show it faint
                # in the background and lead with a time-based rolling mean.
                fund_diff_ma = fund_diff.rolling(f"{FUNDING_DIFF_MA_DAYS}D", min_periods=1).mean()
                fig.add_trace(go.Scatter(x=fund_diff.index, y=fund_diff.values, mode="lines", name="ETH-BTC Funding Diff (raw, ann. %)", line=dict(color="#fb8c00", width=1), opacity=0.25, hoverinfo="skip", showlegend=False), secondary_y=True)
                fig.add_trace(go.Scatter(x=fund_diff_ma.index, y=fund_diff_ma.values, mode="lines", name=f"ETH-BTC Funding Diff ({FUNDING_DIFF_MA_DAYS}D avg, ann. %)", line=dict(color="#fb8c00", width=2)), secondary_y=True)
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2", secondary_y=False)
        fig.update_yaxes(title_text=y_label, secondary_y=False)
        fig.update_yaxes(title_text="Funding Diff (ann. %)", secondary_y=True, showgrid=False)
        fig.update_layout(**PLOTLY_LAYOUT, title="ETH-BTC DVOL Spread (with funding-rate differential)", xaxis_title="Date", height=CHART_HEIGHT, hovermode="x unified")
        return fig


    def _dvol_beta_series(days: int, resolution: str, window: int = DVOL_BETA_WINDOW) -> pd.Series:
        """Rolling regression beta of ETH DVOL changes on BTC DVOL changes —
        how many points ETH DVOL moves per 1-point BTC DVOL move, distinct from
        the level spread above."""
        eth = _dvol_close_series("ETH", days, resolution)
        btc = _dvol_close_series("BTC", days, resolution)
        if eth.empty or btc.empty:
            return pd.Series(dtype=float)
        idx = eth.index.union(btc.index)
        de = eth.reindex(idx).interpolate(limit_direction="both").diff()
        db = btc.reindex(idx).interpolate(limit_direction="both").diff()
        cov = de.rolling(window).cov(db)
        var = db.rolling(window).var()
        return (cov / var.replace(0, np.nan)).dropna()


    def _dvol_beta_chart(days: int, resolution: str, window: int = DVOL_BETA_WINDOW) -> go.Figure:
        beta = _dvol_beta_series(days, resolution, window)
        if beta.empty:
            return _insufficient_data_fig("ETH DVOL Beta to BTC DVOL", "Insufficient DVOL history for a stable rolling beta.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=beta.index, y=beta.values, mode="lines", name="Rolling beta", line=dict(color="#00695c", width=2)))
        fig.add_hline(y=1.0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"ETH DVOL Beta to BTC DVOL ({window}-bar rolling)", xaxis_title="Date", yaxis_title="Beta", height=CHART_HEIGHT, hovermode="x unified")
        return fig


    def _skew_spread_series(days: int) -> pd.Series:
        """Raw ETH 25Δ skew - BTC 25Δ skew spread (pts), on the same
        reconstructed-CVOL-derived skew used elsewhere on this page (Deribit has
        no standalone skew index the way it does DVOL)."""
        eth, _, _ = _svol_series("ETH", days)
        btc, _, _ = _svol_series("BTC", days)
        if eth.empty or btc.empty:
            return pd.Series(dtype=float)
        idx = eth.index.union(btc.index)
        e = eth.reindex(idx).interpolate(limit_direction="both")
        b = btc.reindex(idx).interpolate(limit_direction="both")
        return (e - b).dropna()


    def _skew_spread_chart(days: int) -> go.Figure:
        y = _skew_spread_series(days)
        if y.empty:
            return _insufficient_data_fig("ETH-BTC 25Δ Skew Spread", "Insufficient skew history for one or both legs.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name="ETH-BTC Skew Spread", line=dict(color="#c62828", width=2), fill="tozeroy", fillcolor="rgba(198,40,40,0.10)"))
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title="ETH-BTC 25Δ Skew Spread", xaxis_title="Date", yaxis_title="Skew Spread (pts)", height=CHART_HEIGHT, hovermode="x unified")
        return fig


    # Hourly candles: the first rolling 30d RV value needs RV_WINDOW_DAYS of history
    # before the display window starts. Allow a little slack for exchange gaps.
    RV_COVERAGE_SLACK = pd.Timedelta(days=2)


    def _rv_coverage_gap(rv: pd.Series, days: int) -> str | None:
        """Why ``rv`` cannot support the RV-IV basis over the last ``days``, or None.

        Checked on the raw RV series, before the basis aligns it to CVOL with
        ``interpolate(limit_direction="both")`` — that fill would otherwise stretch a
        short RV history backwards and draw a flat, misleading basis."""
        if rv is None or rv.empty:
            return f"no {RV_WINDOW_DAYS}d realized-vol history (hourly candles unavailable)"
        now = pd.Timestamp(datetime.now(timezone.utc))
        start = now - pd.Timedelta(days=days)
        first, last = rv.index.min(), rv.index.max()
        if first > start + RV_COVERAGE_SLACK:
            return (f"realized-vol history only starts {first:%d %b %Y %H:%M} UTC; the {days}d window "
                    f"needs a full {RV_WINDOW_DAYS}d RV warm-up before {start:%d %b %Y}")
        if last < now - RV_COVERAGE_SLACK:
            return f"realized-vol history ends {last:%d %b %Y %H:%M} UTC (stale)"
        return None


    def _rv_iv_basis_result(asset: str, days: int) -> tuple[pd.Series, str | None, str | None]:
        """(basis, skip reason or None, spot-proxy source label or None)."""
        rv = _realized_vol_series(asset, days)
        proxy = (getattr(rv, "attrs", None) or {}).get("source")
        gap = _rv_coverage_gap(rv, days)
        if gap:
            return pd.Series(dtype=float), f"{asset}: {gap}", proxy
        cvol, _, _ = _cvol_series(asset, days)
        if cvol is None or cvol.empty:
            return pd.Series(dtype=float), f"{asset}: no CVOL history", proxy
        idx = rv.index.union(cvol.index)
        r = rv.reindex(idx).interpolate(limit_direction="both")
        c = cvol.reindex(idx).interpolate(limit_direction="both")
        out = (r - c).dropna()
        if out.empty:
            return out, f"{asset}: realized vol and CVOL do not overlap", proxy
        return out, None, proxy


    def _rv_iv_basis_series(asset: str, days: int) -> pd.Series:
        """Per-asset RV-IV basis: rolling realized vol minus CVOL (both 30d,
        annualized, %). Positive = realized running hot vs. what's priced."""
        return _rv_iv_basis_result(asset, days)[0]


    def _proxy_label(*sources: str | None) -> str | None:
        names = []
        for s in sources:
            if s and s not in names:
                names.append(s)
        return " + ".join(names) if names else None


    def _add_proxy_note(fig: go.Figure, proxy: str | None) -> go.Figure:
        """Label charts whose realized vol came from spot-proxy candles, on the chart itself
        (so the Telegram PNG carries the label too)."""
        if proxy:
            title = getattr(fig.layout.title, "text", None) or ""
            fig.update_layout(title=f"{title}<br><sup>Realized vol from proxy spot prices: {proxy}</sup>")
        return fig


    def _skipped_fig(title: str, reason: str) -> go.Figure:
        """On-page placeholder for a skipped RV-IV chart; the Telegram send treats it as a skip."""
        fig = _insufficient_data_fig(title, f"Skipped: {reason}")
        fig.layout.meta = {"skipped": reason}
        return fig


    def _skip_reason(fig) -> str | None:
        meta = getattr(getattr(fig, "layout", None), "meta", None)
        return meta.get("skipped") if isinstance(meta, dict) else None


    def _rv_iv_basis_chart(asset: str, days: int) -> go.Figure:
        basis, skip, proxy = _rv_iv_basis_result(asset, days)
        if skip:
            return _skipped_fig(f"{RV_WINDOW_DAYS}d RV - CVOL Basis - {asset}", skip)
        if basis.empty:
            return _insufficient_data_fig(f"{RV_WINDOW_DAYS}d RV - CVOL Basis - {asset}", "Insufficient realized-vol or CVOL history.")
        return _add_proxy_note(_rv_iv_basis_figure(asset, basis), proxy)


    def _rv_iv_basis_figure(asset: str, basis: pd.Series) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=basis.index, y=basis.values, mode="lines", name=f"{asset} RV-IV Basis", line=dict(color="#ef6c00", width=2), fill="tozeroy", fillcolor="rgba(239,108,0,0.10)"))
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{RV_WINDOW_DAYS}d Realized Vol - CVOL Basis - {asset}", xaxis_title="Date", yaxis_title="Basis (pts)", height=CHART_HEIGHT, hovermode="x unified")
        return fig


    def _rv_iv_basis_spread_chart(days: int) -> go.Figure:
        """Cross-asset: (ETH RV-IV basis) - (BTC RV-IV basis) — which leg's
        implied vol is more mispriced against its own realized vol, relatively."""
        eth, eth_skip, eth_proxy = _rv_iv_basis_result("ETH", days)
        btc, btc_skip, btc_proxy = _rv_iv_basis_result("BTC", days)
        skips = [x for x in (eth_skip, btc_skip) if x]
        if skips:
            return _skipped_fig("ETH-BTC RV-IV Basis Spread", "; ".join(skips))
        if eth.empty or btc.empty:
            return _insufficient_data_fig("ETH-BTC RV-IV Basis Spread", "Insufficient realized-vol or CVOL history for one or both legs.")
        proxy = _proxy_label(eth_proxy, btc_proxy)
        idx = eth.index.union(btc.index)
        e = eth.reindex(idx).interpolate(limit_direction="both")
        b = btc.reindex(idx).interpolate(limit_direction="both")
        y = (e - b).dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name="ETH-BTC RV-IV Basis Spread", line=dict(color="#5e35b1", width=2), fill="tozeroy", fillcolor="rgba(94,53,177,0.10)"))
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
        fig.update_layout(**PLOTLY_LAYOUT, title="ETH-BTC RV-IV Basis Spread (relative basis richness)", xaxis_title="Date", yaxis_title="Basis Spread (pts)", height=CHART_HEIGHT, hovermode="x unified")
        return _add_proxy_note(fig, proxy)


    def _chart_vol_prediction(asset: str, prediction_windows: tuple) -> go.Figure:
        """Vol prediction vs current pricing across four windows, four models
        (linear/quadratic/cubic/exponential, time-weighted by recency) — full
        port of exodus's _chart_vol_prediction_vs_rr, the only one of its five
        vol-prediction functions actually wired into the dashboard/report (see
        module docstring)."""
        min_points = 5
        max_days = max(prediction_windows)
        spot_full = _spot_series(asset, max_days)
        cvol_full, _, _ = _cvol_series(asset, max_days)
        if spot_full.empty or cvol_full.empty:
            return _insufficient_data_fig(f"Vol prediction vs current pricing — {asset}", "Insufficient data.", height=CHART_HEIGHT * 2)

        merged_full = _align_to_spot(cvol_full, spot_full)
        if merged_full.empty:
            return _insufficient_data_fig(f"Vol prediction vs current pricing — {asset}", "Insufficient overlapping (spot, vol) data.", height=CHART_HEIGHT * 2)

        end_t = merged_full.index.max()
        current_spot = float(merged_full["spot"].iloc[-1])
        current_vol = float(merged_full["vol"].iloc[-1])
        surface_30d = _current_30d_surface(asset)

        labels = [_prediction_window_label(int(d)) for d in prediction_windows]
        subplot_titles = list(labels)
        x_ranges: list = [None, None, None, None]
        y_ranges: list = [None, None, None, None]
        fig = make_subplots(rows=2, cols=2, subplot_titles=subplot_titles.copy(), vertical_spacing=0.14, horizontal_spacing=0.08)

        for i, lookback_days in enumerate(prediction_windows):
            row, col = (i // 2) + 1, (i % 2) + 1
            start_t = end_t - timedelta(days=lookback_days)
            window_df = merged_full.loc[merged_full.index >= start_t]
            if len(window_df) < min_points:
                fig.add_annotation(text=f"Not enough {asset} data<br>({len(window_df)} of {min_points} points)",
                                    xref=["x", "x2", "x3", "x4"][i], yref=["y", "y2", "y3", "y4"][i], x=0.5, y=0.5, showarrow=False, font=dict(size=11))
                continue

            spot = window_df["spot"].to_numpy(dtype=float)
            vol = window_df["vol"].to_numpy(dtype=float)
            end_t_window = window_df.index.max()
            days_ago = (end_t_window - window_df.index).total_seconds().to_numpy() / 86400.0
            weights = np.exp(-2.0 * days_ago / max(lookback_days, 1))

            ss_tot = np.sum((vol - np.mean(vol)) ** 2)

            def _r2(pred):
                return float(1 - np.sum((vol - pred) ** 2) / ss_tot) if pred is not None and ss_tot > 0 else np.nan

            coefs_lin = _safe_polyfit(spot, vol, 1, weights)
            coefs_quad = _safe_polyfit(spot, vol, 2, weights)
            coefs_cub = _safe_polyfit(spot, vol, 3, weights)
            vol_clip = np.maximum(vol, 0.5)
            coefs_exp = _safe_polyfit(spot, np.log(vol_clip), 1, weights)

            r2_lin = _r2(np.polyval(coefs_lin, spot) if coefs_lin is not None else None)
            r2_quad = _r2(np.polyval(coefs_quad, spot) if coefs_quad is not None else None)
            r2_cub = _r2(np.polyval(coefs_cub, spot) if coefs_cub is not None else None)
            r2_exp = _r2(np.exp(np.polyval(coefs_exp, spot)) if coefs_exp is not None else None)

            pred_lin = float(np.polyval(coefs_lin, current_spot)) if coefs_lin is not None else np.nan
            pred_quad = float(np.polyval(coefs_quad, current_spot)) if coefs_quad is not None else np.nan
            pred_cub = float(np.polyval(coefs_cub, current_spot)) if coefs_cub is not None else np.nan
            pred_exp = float(np.exp(np.polyval(coefs_exp, current_spot))) if coefs_exp is not None else np.nan

            spot_min, spot_max = float(np.min(spot)), float(np.max(spot))
            pad = (spot_max - spot_min) * 0.05 or 1
            margin = max(0.15 * current_spot, (spot_max - spot_min) * 0.4)
            x_axis_min = min(spot_min - pad, current_spot - margin)
            x_axis_max = max(spot_max + pad, current_spot + margin)
            if surface_30d:
                pts = _surface_30d_to_strike_vol_points(surface_30d, current_spot)
                if pts:
                    x_axis_min = min(x_axis_min, min(p[0] for p in pts) * 0.98)
                    x_axis_max = max(x_axis_max, max(p[0] for p in pts) * 1.02)
            x_ranges[i] = (x_axis_min, x_axis_max)

            r2t = lambda v: f"{v:.2f}" if np.isfinite(v) else "—"
            subplot_titles[i] = f"{labels[i]} (L/Q/C/E R²={r2t(r2_lin)}/{r2t(r2_quad)}/{r2t(r2_cub)}/{r2t(r2_exp)}, n={len(window_df)})"

            x_line = np.linspace(x_axis_min, x_axis_max, 100)
            y_lin = np.polyval(coefs_lin, x_line) if coefs_lin is not None else None
            y_quad = np.polyval(coefs_quad, x_line) if coefs_quad is not None else None
            y_cub = np.polyval(coefs_cub, x_line) if coefs_cub is not None else None
            y_exp = np.exp(np.polyval(coefs_exp, x_line)) if coefs_exp is not None else None

            show_leg = i == 0
            vol_display = np.maximum(0.0, vol)
            y_from_dots = [v for v in list(vol_display) + [current_vol, pred_lin, pred_quad, pred_cub, pred_exp] if np.isfinite(v)]
            y_from_dots = [max(0.0, v) for v in y_from_dots] or [0.0]
            if surface_30d:
                pts = _surface_30d_to_strike_vol_points(surface_30d, current_spot)
                y_from_dots.extend(max(0.0, p[1]) for p in pts if np.isfinite(p[1]))
            y_dot_min, y_dot_max = min(y_from_dots), max(y_from_dots)
            ypad = max(2.0, (y_dot_max - y_dot_min) * 0.08) if y_dot_max > y_dot_min else 2.0
            y_ranges[i] = (max(0.0, y_dot_min - ypad), y_dot_max + ypad)

            days_ago_max = max(float(days_ago.max()) if len(days_ago) else 1.0, 1.0)
            marker_kw = dict(size=8, color=days_ago, colorscale="Portland", cmin=0, cmax=days_ago_max)
            if i == 0:
                marker_kw["colorbar"] = dict(title="Days Ago", len=0.85, y=0.45)
            else:
                marker_kw["showscale"] = False
            fig.add_trace(go.Scatter(x=window_df["spot"], y=vol_display, mode="markers", marker=marker_kw,
                                      hovertemplate="Spot: %{x:,." + str(_spot_dp(asset)) + "f}<br>CVOL: %{y:.2f}%<extra></extra>",
                                      name="(spot, vol)", showlegend=show_leg, legendgroup="scatter"), row=row, col=col)
            for y_curve, colour, dash, cname, lgroup in (
                (y_lin, "#1565c0", "solid", "Linear", "lin"), (y_quad, "#e65100", "dash", "Quadratic", "quad"),
                (y_cub, "#2e7d32", "dot", "Cubic", "cub"), (y_exp, "#7b1fa2", "dashdot", "Exponential", "exp"),
            ):
                if y_curve is None:
                    continue
                fig.add_trace(go.Scatter(x=x_line, y=y_curve, mode="lines", line=dict(color=colour, width=2, dash=dash),
                                          name=cname, showlegend=show_leg, legendgroup=lgroup), row=row, col=col)
            fig.add_trace(go.Scatter(x=[current_spot], y=[max(0.0, current_vol)], mode="markers", marker=dict(size=10, color="#c62828", symbol="diamond"),
                                      name="Current vol", showlegend=show_leg, legendgroup="cur"), row=row, col=col)
            for pred, colour, symbol, pname, lgroup in (
                (pred_lin, "#1565c0", "circle", "Linear pred", "linp"), (pred_quad, "#e65100", "square", "Quadratic pred", "quadp"),
                (pred_cub, "#2e7d32", "triangle-up", "Cubic pred", "cubp"), (pred_exp, "#7b1fa2", "cross", "Exponential pred", "expp"),
            ):
                if not np.isfinite(pred):
                    continue
                fig.add_trace(go.Scatter(x=[current_spot], y=[max(0.0, pred)], mode="markers", marker=dict(size=8, color=colour, symbol=symbol),
                                          name=pname, showlegend=show_leg, legendgroup=lgroup), row=row, col=col)
            if surface_30d:
                pts = _surface_30d_to_strike_vol_points(surface_30d, current_spot)
                if len(pts) >= 2:
                    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[max(0.0, p[1]) for p in pts], mode="lines+markers+text",
                                              text=[p[2] for p in pts], textposition="top center",
                                              line=dict(color="#00695c", width=2, dash="dot"),
                                              marker=dict(size=10, color="#00695c", symbol="circle-open", line=dict(width=2)),
                                              textfont=dict(size=9), name="30d surface", showlegend=show_leg, legendgroup="surface"), row=row, col=col)

        xrefs, yrefs = ["x", "x2", "x3", "x4"], ["y domain", "y2 domain", "y3 domain", "y4 domain"]
        for i in range(4):
            fig.add_shape(type="line", x0=current_spot, x1=current_spot, y0=0, y1=1, xref=xrefs[i], yref=yrefs[i], line=dict(dash="dot", color="gray", width=1))

        fig.update_layout(**PLOTLY_LAYOUT, title=dict(text=f"Vol prediction vs current pricing (linear/quadratic/cubic/exponential by window) — {asset}", font=dict(size=14)),
                           height=CHART_HEIGHT * 2, showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
        for i in range(4):
            r, c = (i // 2) + 1, (i % 2) + 1
            fig.update_xaxes(title_text="Spot", row=r, col=c)
            fig.update_yaxes(title_text="CVOL (%)", row=r, col=c)
            if x_ranges[i] is not None:
                fig.update_xaxes(range=x_ranges[i], row=r, col=c)
            if y_ranges[i] is not None:
                fig.update_yaxes(range=y_ranges[i], row=r, col=c)
            if i < len(fig.layout.annotations):
                fig.layout.annotations[i].text = subplot_titles[i]
        return fig


    # ============================================================================
    # SUMMARY STATS
    # ============================================================================

    @st.cache_data(ttl=300, max_entries=8, show_spinner=False)
    def _latest_dvol_index(asset: str) -> float | None:
        """Latest real Deribit DVOL index value — distinct from the reconstructed
        CVOL (30d ATM IV) used everywhere else on this page; see module docstring.
        None for assets with no DVOL index (SOL, HYPE)."""
        if not _has_dvol(asset):
            return None
        df = deribit.get_dvol(ASSET_CONFIG[asset]["deribit_ccy"], resolution="60")
        if df is None or df.empty:
            return None
        return float(df["close"].iloc[-1])


    def get_summary_stats(days: int) -> tuple[pd.DataFrame, float | None]:
        """Latest spot / CVOL / 25Δ skew / real DVOL index / rolling spot-CVOL
        correlation per asset, plus the ETH/BTC CVOL ratio — a compact,
        at-a-glance version of exodus's summary-stats block."""
        rows = []
        cvol_latest: dict[str, float] = {}
        for asset in SV_ASSETS:
            spot = _spot_series(asset, days)
            cvol, _, _ = _cvol_series(asset, days)
            svol, _, _ = _svol_series(asset, days)
            if not cvol.empty:
                cvol_latest[asset] = float(cvol.iloc[-1])
            corr = np.nan
            merged = _align_to_spot(cvol, spot)
            if len(merged) >= ROLLING_WINDOW:
                corr_series = merged["spot"].rolling(ROLLING_WINDOW).corr(merged["vol"]).dropna()
                if not corr_series.empty:
                    corr = float(corr_series.iloc[-1])
            rows.append({
                "Asset": asset,
                "Spot": float(spot.iloc[-1]) if not spot.empty else np.nan,
                "CVOL 30d (%)": cvol_latest.get(asset, np.nan),
                "25Δ Skew (%)": float(svol.iloc[-1]) if not svol.empty else np.nan,
                "DVOL Index": _latest_dvol_index(asset),
                f"{ROLLING_WINDOW}d Spot-CVOL Corr": corr,
            })
        ratio = None
        if "ETH" in cvol_latest and "BTC" in cvol_latest and cvol_latest["BTC"]:
            ratio = cvol_latest["ETH"] / cvol_latest["BTC"]
        return pd.DataFrame(rows), ratio


    # ============================================================================
    # ASSET TAB
    # ============================================================================

    _NO_DVOL_NOTE = (
        "{asset} has no Deribit DVOL index, so its CVOL / skew / RR / BF history is **RV-scaled** "
        "({src}): today's surface shape, with the level moved by 7d realized vol. Spot-vs-vol "
        "relationships here partly reflect spot-vs-RV rather than true implied-vol dynamics, "
        "and get more real as recorded snapshots accumulate."
    )


    def render_asset_tab(asset: str, days: int, resolution: str, prediction_windows: tuple) -> None:
        spot = _spot_series(asset, days)
        if spot.empty:
            st.warning(f"No {asset} spot data available for this window.")
            return
        cvol, cvol_est, cvol_src = _cvol_series(asset, days)
        svol, svol_est, svol_src = _svol_series(asset, days)
        rr, rr_est, rr_src = _rr_series(asset, days)
        bf, bf_est, bf_src = _bf_series(asset, days)
        has_dvol = _has_dvol(asset)
        pair_ok = asset in PAIR_ASSETS
        basis_ok = has_dvol or not cvol_est   # RV-IV basis is circular when CVOL is itself RV-scaled

        if not has_dvol and cvol_est:
            st.warning(_NO_DVOL_NOTE.format(asset=asset, src=cvol_src))

        c1, c2 = st.columns(2)
        with c1:
            _show(_scatter_vs_spot(_align_to_spot(cvol, spot), asset, f"CVOL vs Spot — {asset}", "CVOL (%)", cvol_est, cvol_src), f"{asset}_cvol_spot")
        with c2:
            _show(_scatter_vs_spot(_align_to_spot(svol, spot), asset, f"25Δ Skew vs Spot — {asset}", "25Δ Skew (%)", svol_est, svol_src), f"{asset}_svol_spot")

        c3, c4 = st.columns(2)
        with c3:
            _show(_scatter_vs_spot(_align_to_spot(rr, spot), asset, f"10Δ Risk Reversal vs Spot — {asset}", "10Δ RR (%)", rr_est, rr_src), f"{asset}_rr_spot")
        with c4:
            _show(_scatter_vs_spot(_align_to_spot(bf, spot), asset, f"10Δ Butterfly vs Spot — {asset}", "10Δ BF (%)", bf_est, bf_src), f"{asset}_bf_spot")

        c5, c6 = st.columns(2)
        with c5:
            if pair_ok:
                _show(_dvol_spread_chart(days, resolution), f"{asset}_ethbtc_dvol_spread")
            else:
                st.info(f"ETH/BTC DVOL spread is a BTC/ETH-only panel ({asset} has no DVOL index).")
        with c6:
            if has_dvol:
                end_dt = datetime.now(timezone.utc)
                start_dt = end_dt - timedelta(days=days)
                start_ms, end_ms = int(start_dt.timestamp() * 1000), int(end_dt.timestamp() * 1000)
                _show(_candlestick_dvol(asset, start_ms, end_ms, resolution, svol), f"{asset}_dvol_candles")
            else:
                st.info(f"No DVOL index exists for {asset} on Deribit — DVol candle panel skipped.")

        c7, c8 = st.columns(2)
        with c7:
            _show(_chart_rolling_correlation(spot, cvol, asset), f"{asset}_roll_corr")
        with c8:
            _show(_chart_rolling_covariance(spot, cvol, asset), f"{asset}_roll_cov")

        if basis_ok:
            c9, c10 = st.columns(2)
            with c9:
                _show(_rv_iv_basis_chart(asset, days), f"{asset}_rv_iv_basis")
            with c10:
                if pair_ok:
                    _show(_rv_iv_basis_spread_chart(days), f"{asset}_rv_iv_basis_spread")
                else:
                    st.info("ETH/BTC RV-IV basis spread is a BTC/ETH-only panel.")
        else:
            st.caption(f"RV-IV basis skipped for {asset}: its CVOL history is itself scaled from RV, so the basis would be circular.")

        if pair_ok:
            c11, c12 = st.columns(2)
            with c11:
                _show(_zscore_chart(_rolling_zscore(_dvol_spread_series(days, resolution)), "ETH-BTC DVOL Spread"), f"{asset}_dvol_spread_z")
            with c12:
                _show(_dvol_beta_chart(days, resolution), f"{asset}_dvol_beta")

            c13, c14 = st.columns(2)
            with c13:
                _show(_skew_spread_chart(days), f"{asset}_skew_spread")
            with c14:
                _show(_zscore_chart(_rolling_zscore(_skew_spread_series(days)), "ETH-BTC 25Δ Skew Spread"), f"{asset}_skew_spread_z")

        _show(_chart_vol_prediction(asset, prediction_windows), f"{asset}_vol_prediction")


    # ============================================================================
    # TELEGRAM
    # ============================================================================

    def _send_chart(fig: go.Figure | None, caption: str) -> bool:
        """fig -> PNG (fx_style.fig_to_png / kaleido) -> telegram.send_photo.
        Mirrors the images-only pattern established in pages/01_MCM_Bot.py and
        pages/06/07 (see CLAUDE.md's 2026-08-20 session-log entries) — a render
        failure is reported, never silently swapped for a text dump.

        Always apply_theme(..., "light") before export: charts are built with
        PLOTLY_LAYOUT's near-white fonts for the dark Streamlit UI; without the
        light theme pass, kaleido renders blank/missing axis ticks and titles.
        """
        if fig is None:
            return False
        themed = fx_style.apply_theme(fig, "light")
        img = fx_style.fig_to_png(themed, width=1200, height=800)
        if img is None:
            return False
        return send_photo(img, caption=caption[:1024])


    def send_asset_report_to_telegram(asset: str, days: int, resolution: str, prediction_windows: tuple,
                                      include_pair_charts: bool = True,
                                      only: set | None = None) -> tuple[int, list[str]]:
        """Every chart for one asset's tab, sent as a Telegram photo album
        preceded by a text summary. Returns (sent_count, failed_chart_names).
        ``only`` = Home blast selection (lib/blast.py "spot_vol.*" keys); None =
        everything. Unselected charts aren't built."""
        def _on(key: str) -> bool:
            return only is None or key in only

        spot = _spot_series(asset, days)
        if spot.empty:
            return 0, [f"{asset} (no spot data)"]
        cvol, cvol_est, cvol_src = _cvol_series(asset, days)
        svol, svol_est, svol_src = _svol_series(asset, days)
        rr, rr_est, rr_src = _rr_series(asset, days)
        bf, bf_est, bf_src = _bf_series(asset, days)
        # ETH-BTC pair charts are identical whichever asset is the "primary" one,
        # so send_all_reports_to_telegram only requests them on the first asset.
        pair_ok = include_pair_charts and asset in PAIR_ASSETS
        has_dvol = _has_dvol(asset)
        basis_ok = has_dvol or not cvol_est   # see render_asset_tab

        latest_cvol = f"{cvol.iloc[-1]:.2f}%" if not cvol.empty else "—"
        latest_skew = f"{svol.iloc[-1]:.2f}%" if not svol.empty else "—"
        rv_note = "\n⚠️ no DVOL — vol history is RV-scaled" if (not has_dvol and cvol_est) else ""
        sent, failed = 0, []
        if _on("summary"):
            if send_message(
                f"📈 <b>Spot Vol Correlation – {asset}</b>\n\n"
                f"Spot: ${spot.iloc[-1]:,.2f}\n"
                f"CVOL 30d: {latest_cvol}\n"
                f"25Δ Skew: {latest_skew}{rv_note}"
            ):
                sent += 1
            else:
                failed.append(f"{asset} - summary message")

        end_dt = datetime.now(timezone.utc)
        start_dt = end_dt - timedelta(days=days)
        start_ms, end_ms = int(start_dt.timestamp() * 1000), int(end_dt.timestamp() * 1000)

        # (selector key, builder, caption) in the order they're sent; a builder
        # returning None (chart doesn't apply to this asset) is skipped silently.
        charts = [
            ("cvol_scatter", lambda: _scatter_vs_spot(_align_to_spot(cvol, spot), asset, f"CVOL vs Spot — {asset}", "CVOL (%)", cvol_est, cvol_src), f"{asset} - CVOL vs Spot"),
            ("skew_scatter", lambda: _scatter_vs_spot(_align_to_spot(svol, spot), asset, f"25Δ Skew vs Spot — {asset}", "25Δ Skew (%)", svol_est, svol_src), f"{asset} - 25Δ Skew vs Spot"),
            ("rr_scatter", lambda: _scatter_vs_spot(_align_to_spot(rr, spot), asset, f"10Δ Risk Reversal vs Spot — {asset}", "10Δ RR (%)", rr_est, rr_src), f"{asset} - 10Δ RR vs Spot"),
            ("bf_scatter", lambda: _scatter_vs_spot(_align_to_spot(bf, spot), asset, f"10Δ Butterfly vs Spot — {asset}", "10Δ BF (%)", bf_est, bf_src), f"{asset} - 10Δ BF vs Spot"),
            ("dvol_spread", lambda: _dvol_spread_chart(days, resolution) if pair_ok else None, "ETH/BTC DVOL Spread"),
            ("dvol_snapshot", lambda: _candlestick_dvol(asset, start_ms, end_ms, resolution, svol) if has_dvol else None, f"{asset} - DVol Snapshot"),
            ("rolling_corr", lambda: _chart_rolling_correlation(spot, cvol, asset), f"{asset} - Rolling Correlation"),
            ("rolling_cov", lambda: _chart_rolling_covariance(spot, cvol, asset), f"{asset} - Rolling Covariance"),
            ("rv_iv_basis", lambda: _rv_iv_basis_chart(asset, days) if basis_ok else None, f"{asset} - RV-IV Basis"),
            ("rv_iv_spread", lambda: _rv_iv_basis_spread_chart(days) if pair_ok else None, "ETH-BTC RV-IV Basis Spread"),
            ("dvol_spread_z", lambda: _zscore_chart(_rolling_zscore(_dvol_spread_series(days, resolution)), "ETH-BTC DVOL Spread") if pair_ok else None, "ETH-BTC DVOL Spread Z-Score"),
            ("dvol_beta", lambda: _dvol_beta_chart(days, resolution) if pair_ok else None, "ETH DVOL Beta to BTC DVOL"),
            ("skew_spread", lambda: _skew_spread_chart(days) if pair_ok else None, "ETH-BTC 25Δ Skew Spread"),
            ("skew_spread_z", lambda: _zscore_chart(_rolling_zscore(_skew_spread_series(days)), "ETH-BTC 25Δ Skew Spread") if pair_ok else None, "ETH-BTC Skew Spread Z-Score"),
            ("vol_prediction", lambda: _chart_vol_prediction(asset, prediction_windows), f"{asset} - Vol Prediction"),
        ]
        for key, build, name in charts:
            if not _on(key):
                continue
            try:
                fig = build()
            except Exception:
                fig = None
                failed.append(f"{name} (build)")
                continue
            skip = _skip_reason(fig) if fig is not None else None
            if skip:
                # Not enough history for a real chart: post an explicit skip notice
                # instead of the near-blank placeholder PNG.
                if send_message(f"⏭️ <b>Skipped {html.escape(name)}</b>: {html.escape(skip)}. "
                                "No chart sent (insufficient history)."):
                    failed.append(f"{name} (skipped: {skip}; notice sent)")
                else:
                    failed.append(f"{name} (skipped: {skip}; notice failed to send)")
            elif fig is not None and _send_chart(fig, name):
                sent += 1
            elif fig is not None:
                failed.append(name)
        return sent, failed


    def send_all_reports_to_telegram(days: int, resolution: str, prediction_windows: tuple,
                                     assets: tuple | list | None = None,
                                     only: set | None = None) -> tuple[int, list[str]]:
        total_sent, total_failed = 0, []
        assets = list(assets or SV_ASSETS)
        # ETH-BTC pair charts go out once, with the first of BTC/ETH sent.
        pair_host = next((a for a in assets if a in PAIR_ASSETS), None)
        for asset in assets:
            sent, failed = send_asset_report_to_telegram(
                asset, days, resolution, prediction_windows, include_pair_charts=(asset == pair_host),
                only=only)
            total_sent += sent
            total_failed.extend(failed)
        return total_sent, total_failed


    # ============================================================================
    # DVOL SPREAD ALERT
    # ============================================================================

    def _load_alert_state() -> dict:
        try:
            return json.loads(ALERT_STATE_PATH.read_text())
        except Exception:
            return {}


    def _save_alert_state(state: dict) -> None:
        try:
            ALERT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            ALERT_STATE_PATH.write_text(json.dumps(state))
        except Exception:
            pass


    def _check_dvol_spread_alert(z: float, sigma_threshold: float, spread_now: float) -> bool:
        """Send (and dedupe) a Telegram alert when the DVOL spread z-score
        crosses +/-sigma_threshold. Dedup state persists to disk (data/
        dvol_spread_alert_state.json) so a breach fires once per regime, not on
        every rerun/page load while it stays breached. Returns True if a new
        alert was sent."""
        if not np.isfinite(z):
            return False
        direction = "high" if z >= sigma_threshold else ("low" if z <= -sigma_threshold else "none")
        state = _load_alert_state()
        if direction == "none":
            if state.get("direction") != "none":
                _save_alert_state({"direction": "none", "z": z, "ts": datetime.now(timezone.utc).isoformat()})
            return False
        if state.get("direction") == direction:
            return False
        msg = (
            f"🔔 <b>ETH-BTC DVOL Spread Alert</b>\n\n"
            f"Spread: {spread_now:+.2f} pts\n"
            f"Z-score ({ZSCORE_WINDOW}-pt): {z:+.2f} (threshold ±{sigma_threshold:.2f})\n"
            f"Regime: {'ETH vol rich vs BTC' if direction == 'high' else 'ETH vol cheap vs BTC'}"
        )
        if send_message(msg):
            _save_alert_state({"direction": direction, "z": z, "ts": datetime.now(timezone.utc).isoformat()})
            return True
        return False


    # ============================================================================
    # MAIN
    # ============================================================================

    ASSET_NAMES = {"BTC": "₿ Bitcoin (BTC)", "ETH": "⟠ Ethereum (ETH)", "SOL": "◎ Solana (SOL)", "HYPE": "Ⓗ Hyperliquid (HYPE)"}


    def main() -> None:
        st.title("📈 Spot Vol Correlation")

        # -----------------------------------------------------------------------
        # Auto pipeline (chained from pages/06_Time_Based_Realized_Vol.py step 3):
        # refresh Spot Vol Correlation for BTC+ETH with UI defaults and send to
        # Telegram, then clear the pipeline flag. Runs on page entry via
        # switch_page — must be near the top of main(), before sidebar buttons.
        # -----------------------------------------------------------------------
        if cache_lib.expire_stale_auto_pipeline():
            st.caption("Auto pipeline timed out after 15 minutes and was cleared.")

        _blast_step = blast.active_step("spot_vol")   # clears the flag if Telegram isn't configured
        if _blast_step is not None:
            _sv_assets = blast.assets_for(_blast_step)
            blast.banner(_blast_step, f"refreshing Spot Vol Correlation for {', '.join(_sv_assets)} "
                                      "and sending to Telegram…")
            cache_lib.clear_all_caches()
            days = 90  # "Last 3 months" UI default (DATE_RANGE_PRESETS index 2)
            resolution = RESOLUTION_MAP["1D"]
            prediction_windows = _prediction_windows_for_lookback(days)
            try:
                with st.spinner(f"Sending Spot Vol Correlation reports for {', '.join(_sv_assets)}…"):
                    sent, failed = send_all_reports_to_telegram(
                        days, resolution, prediction_windows, assets=_sv_assets,
                        only=blast.selected(_blast_step))
            except Exception as exc:  # never leave the flag stuck on a build error
                sent, failed = 0, [f"Spot Vol Correlation failed: {exc}"]
            blast.finish(_blast_step, sent, failed)

        with st.expander("📖 How to Use This Dashboard", expanded=False):
            st.markdown("""
            Explores how **spot price** relates to **options volatility** for BTC, ETH,
            SOL and HYPE. Only BTC/ETH have a Deribit DVOL index; SOL/HYPE vol history is
            **RV-scaled** (today's surface shape, level moved by 7d realized vol until
            recorded snapshots build up), so their DVol candles and RV-IV basis panels
            are skipped and their spot-vol relationships should be read with that in mind.

            - **CVOL** — 30-day ATM implied vol, reconstructed from the live Deribit
              option chain plus recorded/re-levelled history (`lib/history.py`).
            - **25Δ Skew** — 25Δ call IV − 25Δ put IV at 30 DTE. Positive = calls bid
              over puts (bullish skew); negative = puts bid over calls.
            - **10Δ Risk Reversal / Butterfly** — the same idea further out on the
              wings (10Δ) and as a convexity (butterfly) measure.
            - **DVol Snapshot** — the real Deribit DVOL index candles, with 25Δ skew
              overlaid.
            - **Vol Prediction** — for four lookback windows, fits linear/quadratic/
              cubic/exponential (time-weighted) curves of CVOL vs. spot, then reads
              off each curve's prediction at the *current* spot — i.e. "given how
              vol has historically moved with price in this window, what would vol
              be at today's price." The dotted teal U-shape overlays the live 30d
              option-chain smile for context.

            Colors in the scatter charts = recency (yellow-to-red = most recent).
            """)

        st.markdown("---")

        with st.spinner("Loading summary stats…"):
            summary_df, eth_btc_ratio = get_summary_stats(90)
        if not summary_df.empty:
            st.dataframe(
                summary_df.style.format({
                    "Spot": "${:,.2f}", "CVOL 30d (%)": "{:.2f}", "25Δ Skew (%)": "{:.2f}",
                    "DVOL Index": "{:.2f}", f"{ROLLING_WINDOW}d Spot-CVOL Corr": "{:.2f}",
                }, na_rep="—"),
                hide_index=True, width="stretch",
            )
        if eth_btc_ratio is not None:
            st.caption(f"ETH/BTC CVOL ratio: **{eth_btc_ratio:.3f}**")

        st.markdown("---")

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            range_label = st.selectbox("Date range", list(DATE_RANGE_PRESETS.keys()), index=2)
            days = DATE_RANGE_PRESETS[range_label]
        with col2:
            interval_label = st.selectbox("DVol candle interval", list(RESOLUTION_MAP.keys()), index=3)
            resolution = RESOLUTION_MAP[interval_label]
        with col3:
            st.caption(f"📅 Last updated: {fx_style.local_now():%d %b %Y %H:%M:%S} {fx_style.DISPLAY_TZ_LABEL}")
        prediction_windows = _prediction_windows_for_lookback(days)

        st.markdown("---")

        tabs = st.tabs([ASSET_NAMES.get(a, a) for a in SV_ASSETS])
        for tab, asset in zip(tabs, SV_ASSETS):
            with tab:
                render_asset_tab(asset, days, resolution, prediction_windows)

        with st.sidebar:
            cache_lib.render_refresh_button(help="Clear cache and refetch price/vol data from Deribit.")

            st.markdown("---")
            st.subheader("📱 Telegram Reports")
            st.caption("Send Spot Vol Correlation reports to Telegram")
            if not is_configured():
                st.warning("Telegram not configured — set bot_token and chat_id (see lib/telegram.py).")
            else:
                if st.button("📤 Send All Reports to Telegram", width="stretch", type="primary", key="sv_telegram_all"):
                    with st.spinner("Generating and sending all reports to Telegram..."):
                        sent, failed = send_all_reports_to_telegram(days, resolution, prediction_windows)
                    if failed:
                        st.warning(f"Sent {sent} chart(s). Failed: {', '.join(failed)}")
                    else:
                        st.success(f"Sent {sent} chart(s) to Telegram.")
                st.caption("Or send one asset:")
                asset_cols = st.columns(len(SV_ASSETS))
                for col, asset in zip(asset_cols, SV_ASSETS):
                    with col:
                        if st.button(asset, width="stretch", key=f"sv_telegram_{asset}"):
                            with st.spinner(f"Sending {asset} report..."):
                                sent, failed = send_asset_report_to_telegram(asset, days, resolution, prediction_windows)
                            if failed:
                                st.warning(f"Sent {sent} chart(s). Failed: {', '.join(failed)}")
                            else:
                                st.success(f"Sent {sent} chart(s) to Telegram.")

            st.markdown("---")
            st.subheader("🔔 DVOL Spread Alert")
            spread_series = _dvol_spread_series(days, resolution)
            z_series = _rolling_zscore(spread_series)
            if z_series.empty:
                st.caption("Not enough DVOL history yet for a stable z-score.")
            else:
                current_z = float(z_series.iloc[-1])
                current_spread = float(spread_series.iloc[-1])
                pct = _percentile_rank(spread_series)
                pct_txt = f" · {pct:.0f}th %ile" if pct is not None else ""
                st.caption(f"Current: {current_spread:+.2f} pts · z={current_z:+.2f}{pct_txt}")
                sigma_threshold = st.number_input("Alert threshold (|z| ≥)", min_value=0.5, max_value=4.0, value=1.5, step=0.25, key="sv_alert_sigma")
                auto_alert = st.checkbox(
                    "Auto-send Telegram alert on breach", value=False, key="sv_alert_auto",
                    help="Checked on every page load/refresh; fires once per regime change, deduped via data/dvol_spread_alert_state.json.",
                )
                if not is_configured():
                    st.warning("Telegram not configured — set bot_token and chat_id (see lib/telegram.py).")
                else:
                    if auto_alert and _check_dvol_spread_alert(current_z, sigma_threshold, current_spread):
                        st.success("Threshold breached — alert sent to Telegram.")
                    if st.button("Send Alert Now (manual)", key="sv_alert_manual", width="stretch"):
                        msg = (
                            f"🔔 <b>ETH-BTC DVOL Spread Alert (manual)</b>\n\n"
                            f"Spread: {current_spread:+.2f} pts\n"
                            f"Z-score ({ZSCORE_WINDOW}-pt): {current_z:+.2f}"
                        )
                        if send_message(msg):
                            st.success("Alert sent.")
                        else:
                            st.warning("Send failed — check Telegram config.")


    try:
        main()
    except Exception as e:
        st.error(f"❌ **Error loading dashboard:** {str(e)}")
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(_mem_hub)
    _mem_hub.reclaim_memory(globals())
