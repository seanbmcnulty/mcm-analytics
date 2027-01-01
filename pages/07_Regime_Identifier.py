"""
Regime Identifier — implied-vol (Low / High) and realized-vol dashboards.

The top of the page is the 2-state Markov regime-switching model on Deribit
DVOL (lib/vol_regime.py), one threshold per asset, with GMM and Otsu/Jenks
cross-checks. Below that are the older dashboard charts, adapted to the same
bimodal Low / High states and thresholds (lib/regime_charts.py): price and
realized-vol shaded by the implied-vol regime, timeline, shocks, volume
squeeze, two-state statistics and transitions, and the advanced indicators.
There is no middle / Moderate regime. Only BTC and ETH are in scope.
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st

    from lib import regime
    from lib import regime_charts as rc
    from lib import vol_regime as vr
    from lib.constants import PLOTLY_LAYOUT, ASSET_COLORS
    from lib import fx_style
    from lib import cache as cache_lib
    from lib.telegram import send_message, send_photo, is_configured
    from lib import blast, freshness

    freshness.reload_if_changed(blast)
    freshness.reload_if_changed(vr)
    freshness.reload_if_changed(regime)
    freshness.reload_if_changed(rc)

    if __import__("os").environ.get("MCM_SKIP_PAGE_SIDE_EFFECTS") != "1":
        st.set_page_config(
            page_title="Regime Identifier",
            page_icon="🎯",
            layout="wide",
            initial_sidebar_state="expanded",
        )

    REGIME_ASSETS = vr.REGIME_ASSETS  # ["BTC", "ETH"]
    REGIME_COLORS = {"Low": "#4CAF50", "High": "#F44336"}
    ASSET_NAMES = {"BTC": "₿ Bitcoin (BTC)", "ETH": "⟠ Ethereum (ETH)"}
    METHOD_NAMES = {"markov": "Markov regime-switching", "gmm": "Gaussian mixture (fallback)"}


    def _show(fig: go.Figure | None, key: str) -> None:
        if fig is None:
            return
        fx_style.add_watermark(fig)
        st.plotly_chart(fx_style.apply_theme(fig), width="stretch", key=key)


    def _analysis(asset: str, window: str) -> dict:
        return vr.cached_analysis(asset, window)


    # ============================================================================
    # CHART BUILDERS
    # ============================================================================

    def create_regime_gauge(res: dict, asset: str) -> go.Figure:
        """Current DVOL against the fitted High threshold."""
        thr, iv, reg = res["threshold"], res["current_iv"], res["current_regime"]
        axis_max = float(np.ceil(max(thr * 2, iv * 1.25) / 10) * 10)
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=iv,
            number={"suffix": "", "valueformat": ".2f"},
            delta={"reference": thr, "valueformat": ".2f", "position": "top"},
            title={"text": f"{asset} DVOL vs High threshold ({thr:.2f})<br>"
                           f"<span style='font-size:13px'>{reg} vol · P(high) {res['current_p_high'] * 100:.0f}%</span>",
                   "font": {"size": 17}},
            gauge={
                "axis": {"range": [0, axis_max], "tickwidth": 1},
                "bar": {"color": REGIME_COLORS[reg]},
                "borderwidth": 1,
                "steps": [
                    {"range": [0, thr], "color": "rgba(76,175,80,0.30)"},
                    {"range": [thr, axis_max], "color": "rgba(244,67,54,0.30)"},
                ],
                "threshold": {"line": {"color": "#fafafa", "width": 4}, "thickness": 0.8, "value": thr},
            },
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=300)
        fig.update_layout(margin=dict(l=20, r=20, t=80, b=20))
        return fig


    def _shade_regimes(fig: go.Figure, res: dict) -> None:
        idx = res["iv"].index
        for a, b, s in vr.spells(res["states"].values):
            if s == 1:
                x1 = idx[b + 1] if b + 1 < len(idx) else idx[b]
                fig.add_vrect(x0=idx[a], x1=x1, fillcolor="rgba(244,67,54,0.16)", layer="below", line_width=0)


    def create_iv_regime_chart(res: dict, asset: str) -> go.Figure:
        """DVOL shaded by regime (red = High) with the fitted threshold line."""
        iv = res["iv"]
        fig = go.Figure()
        _shade_regimes(fig, res)
        fig.add_trace(go.Scatter(x=iv.index, y=iv.values, mode="lines", name=f"{asset} DVOL",
                                 line=dict(color=ASSET_COLORS.get(asset, "#3790C7"), width=2),
                                 customdata=np.where(res["states"].values == 1, "High", "Low"),
                                 hovertemplate="<b>%{x|%d %b %Y}</b><br>DVOL: %{y:.2f}<br>Regime: %{customdata}<extra></extra>"))
        fig.add_hline(y=res["threshold"], line_dash="dash", line_color="#F44336",
                      annotation_text=f"High threshold {res['threshold']:.2f}", annotation_position="top left")
        for key, label, color in (("gmm_threshold", "GMM", "#FFC107"), ("otsu_threshold", "Otsu", "#9aa4b2")):
            fig.add_hline(y=res[key], line_dash="dot", line_width=1, line_color=color,
                          annotation_text=f"{label} {res[key]:.2f}", annotation_position="bottom right")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{asset} implied vol (DVOL) by regime — red shading = High vol",
                          xaxis_title="Date", yaxis_title="DVOL (vol points)", height=420, hovermode="x unified",
                          showlegend=False)
        return fig


    def create_prob_chart(res: dict, asset: str) -> go.Figure:
        p = res["p_high"] * 100
        fig = go.Figure()
        _shade_regimes(fig, res)
        fig.add_trace(go.Scatter(x=p.index, y=p.values, mode="lines", name="P(high)",
                                 line=dict(color="#F44336", width=1.6),
                                 hovertemplate="<b>%{x|%d %b %Y}</b><br>P(high): %{y:.0f}%<extra></extra>"))
        fig.add_hline(y=vr.ENTER_HIGH * 100, line_dash="dot", line_color="#F44336",
                      annotation_text=f"enter High {vr.ENTER_HIGH:.0%}", annotation_position="top left")
        fig.add_hline(y=vr.EXIT_HIGH * 100, line_dash="dot", line_color="#4CAF50",
                      annotation_text=f"back to Low {vr.EXIT_HIGH:.0%}", annotation_position="bottom left")
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{asset} probability of the High-vol state (smoothed)",
                          xaxis_title="Date", yaxis_title="P(high) %", yaxis_range=[-2, 102], height=300,
                          hovermode="x unified", showlegend=False)
        return fig


    def format_stats(table: pd.DataFrame) -> pd.DataFrame:
        t = table.copy()
        fmt = {"% of days": "{:.1f}", "Avg spell (d)": "{:.0f}", "Avg IV": "{:.2f}"}
        for c in t.columns:
            if c.startswith("Fwd") and "RV" in c:
                fmt[c] = "{:.2f}"
            elif c.startswith("Fwd") or c == "% positive":
                fmt[c] = "{:.1f}"
        for c, f in fmt.items():
            if c in t.columns:
                t[c] = t[c].map(lambda v, f=f: "—" if pd.isna(v) else f.format(v))
        return t


    def create_stats_figure(res: dict, asset: str) -> go.Figure:
        t = format_stats(res["table"])
        fig = go.Figure(go.Table(
            header=dict(values=[f"<b>{c}</b>" for c in t.columns], fill_color="#1f2937", font=dict(color="white", size=12),
                        align="center"),
            cells=dict(values=[t[c] for c in t.columns], align="center", height=28,
                       fill_color=[["rgba(76,175,80,0.25)", "rgba(244,67,54,0.25)"]]),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=230,
                          title=f"{asset} regime statistics ({res['start']:%d %b %Y} – {res['as_of']:%d %b %Y})")
        return fig


    def create_cross_asset_chart(results: dict) -> go.Figure | None:
        """Each asset's DVOL divided by its own High threshold (1.0 = threshold)."""
        if not results:
            return None
        fig = go.Figure()
        for asset, res in results.items():
            r = res["iv"] / res["threshold"]
            r = r[r.index >= r.index[-1] - pd.Timedelta(days=365)]
            fig.add_trace(go.Scatter(x=r.index, y=r.values, mode="lines", name=asset,
                                     line=dict(color=ASSET_COLORS.get(asset, None), width=2),
                                     hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>{asset} DVOL / threshold: %{{y:.2f}}<extra></extra>"))
        fig.add_hline(y=1.0, line_dash="dash", line_color="#F44336", annotation_text="High threshold",
                      annotation_position="top left")
        fig.update_layout(**PLOTLY_LAYOUT, title="BTC vs ETH: DVOL relative to each asset's High threshold (last 12 months)",
                          xaxis_title="Date", yaxis_title="DVOL ÷ threshold", height=360, hovermode="x unified")
        return fig


    def summary_text(asset: str, res: dict) -> str:
        return (f"🧭 <b>Regime Identifier – {asset}</b>\n\n"
                f"Regime: <b>{res['current_regime']} vol</b> since {res['regime_since']:%d %b %Y} "
                f"({res['days_in_regime']}d)\n"
                f"P(high): {res['current_p_high'] * 100:.0f}%\n"
                f"DVOL {res['current_iv']:.2f} vs High threshold {res['threshold']:.2f} "
                f"(as of {res['as_of']:%d %b %Y} close)")


    # ============================================================================
    # TELEGRAM
    # ============================================================================

    def _send_chart(fig: go.Figure | None, caption: str) -> bool:
        if fig is None:
            return False
        img = fx_style.fig_to_png(fig)
        if img is None:
            img = fx_style.fig_to_png(fig)  # one retry — kaleido occasionally misfires cold
        if img is None:
            return False
        return send_photo(img, caption=caption[:1024])


    def send_asset_report_to_telegram(asset: str, res: dict, only: set | None = None) -> tuple[int, list[str]]:
        def _on(key: str) -> bool:
            return only is None or key in only

        sent, failed = 0, []
        if _on("summary"):
            if send_message(summary_text(asset, res)):
                sent += 1
            else:
                failed.append(f"{asset} - summary message")
        charts = [
            ("gauge", lambda: create_regime_gauge(res, asset), f"{asset} - Regime gauge"),
            ("vol_ts", lambda: create_iv_regime_chart(res, asset), f"{asset} - DVOL by regime"),
            ("prob_ts", lambda: create_prob_chart(res, asset), f"{asset} - P(high vol)"),
            ("statistics", lambda: create_stats_figure(res, asset), f"{asset} - Regime statistics"),
        ]
        for key, build, name in charts:
            if not _on(key):
                continue
            try:
                fig = build()
            except Exception:
                failed.append(f"{name} (build)")
                continue
            if fig is not None and _send_chart(fig, name):
                sent += 1
            elif fig is not None:
                failed.append(name)
        return sent, failed


    def send_all_reports_to_telegram(window: str = vr.DEFAULT_WINDOW, assets: list | None = None,
                                     only: set | None = None) -> tuple[int, list[str]]:
        total_sent, total_failed, results = 0, [], {}
        for asset in assets or REGIME_ASSETS:
            try:
                results[asset] = _analysis(asset, window)
            except Exception as exc:
                total_failed.append(f"{asset} (data unavailable: {exc})")
        if only is None or "cross_asset" in only:
            fig = create_cross_asset_chart(results)
            if fig is not None:
                if _send_chart(fig, "BTC vs ETH — DVOL relative to High threshold"):
                    total_sent += 1
                else:
                    total_failed.append("Cross-asset DVOL / threshold")
        if only is None or bool(set(only) - {"cross_asset"}):
            for asset, res in results.items():
                sent, failed = send_asset_report_to_telegram(asset, res, only=only)
                total_sent += sent
                total_failed.extend(failed)
        return total_sent, total_failed


    # ============================================================================
    # REALIZED-VOL DASHBOARD (restored from the pre-30 Nov 2026 page)
    # ============================================================================

    def _format_duration_forecast(fc: dict | None) -> str:
        return rc._format_duration_forecast(fc)


    def send_rv_asset_report_to_telegram(asset: str, snap: dict, rv_window_days: int,
                                         only: set | None = None) -> tuple[int, list[str]]:
        """Every restored realized-vol chart for one asset, as Telegram photos."""
        def _on(key: str) -> bool:
            return only is None or key in only

        df = snap["df"]
        rv_col = snap["rv_col"]
        current_regime = snap["current_regime"]
        days_in_regime = snap["days_in_regime"]
        duration_line = _format_duration_forecast(snap.get("duration_forecast"))
        sent, failed = 0, []
        if _on("rv_summary"):
            if send_message(
                f"📊 <b>Regime Identifier – {asset}</b>\n\n"
                f"Regime: <b>{current_regime} vol</b> ({days_in_regime} days)\n"
                f"DVOL {snap['current_iv']:.2f} vs High threshold {snap['threshold']:.2f}\n"
                f"P(high): {snap['p_high'] * 100:.0f}%\n"
                f"{rv_window_days}d RV: {snap['current_rv']:.2f}%"
                + (f"\n{duration_line}" if duration_line else "")
            ):
                sent += 1
            else:
                failed.append(f"{asset} - RV summary message")
        charts = [
            ("rv_gauge", lambda: rc.create_regime_gauge(snap["current_iv"], current_regime, snap["threshold"], asset), f"{asset} - DVOL Regime Gauge"),
            ("rv_days_in_regime", lambda: rc.create_days_in_regime_gauge(snap["days_in_regime"], current_regime, snap["p_high"]), f"{asset} - Days in Regime"),
            ("rv_price_regime", lambda: rc.create_price_chart_with_regime(df, asset), f"{asset} - Price & Regime"),
            ("rv_vol_ts", lambda: rc.create_volatility_time_series(df, asset, rv_col, rv_window_days), f"{asset} - RV Time Series"),
            ("rv_timeline", lambda: rc.create_regime_timeline(df, asset), f"{asset} - Regime Timeline"),
            ("rv_vol_dist", lambda: rc.create_volatility_distribution(df, rv_col, rv_window_days), f"{asset} - Volatility Distribution"),
            ("rv_shock", lambda: rc.create_shock_analysis(df, asset=asset)[0], f"{asset} - Shock Analysis"),
            ("rv_squeeze", lambda: rc.create_volume_squeeze_chart(df, asset=asset)[0], f"{asset} - Volume Squeeze"),
            ("rv_comparative_vol", lambda: rc.create_comparative_volatility(df), f"{asset} - Comparative Volatility"),
            ("rv_statistics", lambda: rc.create_regime_statistics(df, asset, rv_col), f"{asset} - RV Regime Statistics"),
            ("rv_return_dist", lambda: rc.create_return_distribution_by_regime(df, asset), f"{asset} - Return Distribution"),
            ("rv_transition", lambda: rc.create_regime_transition_matrix(df, asset), f"{asset} - Regime Transition Matrix"),
            ("rv_breakout_prob", lambda: rc.create_breakout_probability_time_series(df, asset, None, None, rv_col, rv_window_days), f"{asset} - Transition Probability"),
            ("rv_garch", lambda: rc.create_garch_indicators_chart(df, rv_col, rv_window_days), f"{asset} - GARCH Indicators"),
            ("rv_vol_term", lambda: rc.create_volatility_term_structure_chart(df), f"{asset} - Volatility Term Structure"),
            ("rv_compression", lambda: rc.create_compression_indicators_chart(df), f"{asset} - Compression Indicators"),
            ("rv_early_warning", lambda: rc.create_early_warning_signals_chart(df), f"{asset} - Early Warning Signals"),
            ("rv_microstructure", lambda: rc.create_microstructure_indicators_chart(df), f"{asset} - Microstructure Indicators"),
            ("rv_calibration", lambda: rc.create_calibration_summary_chart(asset, snap["backtest_breakout"], snap["backtest_rtl"]), f"{asset} - Calibration Summary"),
            ("rv_forward_outcome", lambda: rc.create_forward_outcome_chart(asset, snap["backtest_breakout"], snap["backtest_rtl"]), f"{asset} - Forward Outcome"),
            ("rv_duration_dist", lambda: rc.create_regime_duration_distribution_chart(df, asset, current_regime, days_in_regime), f"{asset} - Regime Duration Distribution"),
            ("rv_vol_percentile", lambda: rc.create_volatility_percentile_time_series(df, rv_col, rv_window_days), f"{asset} - Volatility Percentile"),
            ("rv_rolling_corr", lambda: rc.create_rolling_correlation_chart(df, 30, rv_col, rv_window_days), f"{asset} - Rolling Correlation"),
            ("rv_drawdowns", lambda: rc.create_drawdowns_by_regime_chart(df, asset), f"{asset} - Drawdowns by Regime"),
            ("rv_seasonality", lambda: rc.create_seasonality_heatmap_chart(df), f"{asset} - Seasonality"),
            ("rv_expected_move", lambda: rc.create_expected_move_by_regime_chart(df, asset), f"{asset} - Expected Move by Regime"),
            ("rv_return_skew", lambda: rc.create_return_skew_by_regime_chart(df, asset), f"{asset} - Return Skew by Regime"),
            ("rv_autocorr", lambda: rc.create_autocorrelation_returns_chart(df), f"{asset} - Return Autocorrelation"),
        ]
        for key, build, name in charts:
            if not _on(key):
                continue
            try:
                fig = build()
            except Exception:
                failed.append(f"{name} (build)")
                continue
            if fig is not None and _send_chart(fig, name):
                sent += 1
            elif fig is not None:
                failed.append(name)
        return sent, failed


    def send_rv_reports_to_telegram(days_back: int, rv_window_days: int,
                                    assets: list | None = None,
                                    only: set | None = None) -> tuple[int, list[str]]:
        total_sent, total_failed = 0, []
        if only is None or "rv_cross_asset" in only:
            rv_frames = regime.get_cross_asset_rv_frames(days_back)
            cross_fig = rc.create_cross_asset_volatility_chart(rv_frames)
            if cross_fig is not None:
                if _send_chart(cross_fig, "Cross-Asset 30d Realized Volatility (BTC / ETH)"):
                    total_sent += 1
                else:
                    total_failed.append("Cross-Asset 30d RV")
        per_asset = only is None or bool(set(only) - {"rv_cross_asset"})
        for asset in (assets or REGIME_ASSETS) if per_asset else []:
            df, err = regime.get_processed_df(asset, days_back)
            if err or df is None:
                total_failed.append(f"{asset} RV (data unavailable: {err})")
                continue
            res = vr.cached_analysis(asset, vr.DEFAULT_WINDOW)
            snap = rc.build_bimodal_snapshot(asset, df, res, rv_window_days)
            sent, failed = send_rv_asset_report_to_telegram(asset, snap, rv_window_days, only=only)
            total_sent += sent
            total_failed.extend(failed)
        return total_sent, total_failed


    def render_sidebar_playbook(asset: str, snap: dict) -> None:
        st.sidebar.header(f"🎯 {asset} Strategic Playbook")
        reg = snap["current_regime"]
        p_high = snap["p_high"] * 100
        days = snap["days_in_regime"]
        if reg == "Low":
            recs = [
                {"title": "Low vol regime", "message": f"DVOL is in the Low state for {days}d. P(high) is {p_high:.0f}%.",
                 "priority": "medium"},
            ]
            if p_high >= vr.ENTER_HIGH * 100:
                recs.append({"title": "Close to entering High",
                             "message": "P(high) is at or above the enter-High threshold. Consider reducing short-vol size.",
                             "priority": "high"})
            else:
                recs.append({"title": "Stance",
                             "message": "Carry / short-vol is the usual Low-state stance while P(high) stays modest.",
                             "priority": "low"})
        else:
            recs = [
                {"title": "High vol regime",
                 "message": f"DVOL is in the High state for {days}d. P(high) is {p_high:.0f}%.",
                 "priority": "high"},
                {"title": "Stance",
                 "message": "Do not add short vol. Prefer long-vol or defined-risk until the state exits.",
                 "priority": "high"},
            ]
            if p_high <= vr.EXIT_HIGH * 100:
                recs.append({"title": "Return to Low in view",
                             "message": f"P(high) has fallen to {p_high:.0f}%, at or below the exit-High threshold.",
                             "priority": "medium"})
        for rec in recs:
            color = {"high": "red", "medium": "orange", "low": "blue"}.get(rec["priority"], "gray")
            st.sidebar.markdown(f"**{rec['title']}**")
            st.sidebar.markdown(f"<div style='border-left: 4px solid {color}; padding-left: 10px;'>{rec['message']}</div>", unsafe_allow_html=True)
            st.sidebar.markdown("---")

        st.sidebar.header(f"📈 {asset} Current Metrics")
        df = snap["df"]
        st.sidebar.metric("Current Price", f"${df['close'].iloc[-1]:,.2f}")
        st.sidebar.metric("DVOL (daily close)", f"{snap['current_iv']:.2f}",
                          help=f"Finished UTC daily close as of {snap['as_of']:%d %b %Y}. High threshold {snap['threshold']:.2f}.")
        st.sidebar.metric("P(high)", f"{p_high:.0f}%")
        st.sidebar.metric(f"{snap['rv_window_days']}-Day RV", f"{snap['current_rv']:.2f}%")
        if "rv_7d" in df.columns:
            st.sidebar.metric("7-Day RV", f"{df['rv_7d'].iloc[-1]:.2f}%")
        if "rv_30d" in df.columns:
            st.sidebar.metric("30-Day RV", f"{df['rv_30d'].iloc[-1]:.2f}%")
        if "rv_90d" in df.columns:
            st.sidebar.metric("90-Day RV", f"{df['rv_90d'].iloc[-1]:.2f}%")

        fc = snap.get("duration_forecast") or {}
        if fc.get("n_spells", 0) >= regime.MIN_SPELLS_FOR_DURATION_FORECAST:
            st.sidebar.metric(
                f"Est. {snap['current_regime']} regime remaining",
                f"{fc.get('median_remaining', 0):.0f}d" if fc.get("n_survivors", 0) > 0 else "overdue to shift",
                help=f"Median remaining duration from {fc.get('n_survivors', 0)} of {fc.get('n_spells', 0)} "
                     f"historical {snap['current_regime']}-vol spells that lasted at least {snap['days_in_regime']}d.",
            )

        shock_info = snap["shock_info"]
        if shock_info[0]:
            st.sidebar.header("⚡ Latest Shock")
            st.sidebar.write(f"**Date:** {shock_info[0]:%Y-%m-%d}")
            st.sidebar.write(f"**Magnitude:** {shock_info[1]:.1f}%")
            st.sidebar.write(f"**Persistence:** {shock_info[2]:.0f} days remaining")


    def render_rv_dashboard(asset: str, days_back: int, rv_window_days: int, quick_view: bool, res: dict) -> dict | None:
        with st.spinner(f"Loading {asset} realized-vol data (fetch + indicators)..."):
            df, error_msg = regime.get_processed_df(asset, days_back)
        if error_msg or df is None or df.empty:
            st.error(f"❌ **Error loading realized-vol data:** {error_msg or 'No data received'}")
            return None
        if len(df) < 2:
            st.warning("Insufficient data for analysis. Need at least 2 data points.")
            return None

        data_through = df.index[-1].strftime("%Y-%m-%d")
        source = df.attrs.get("source") or f"Deribit {asset}-PERPETUAL"
        st.success(f"✅ **Data through {data_through}** — {len(df)} points ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}) · source: **{source}**")
        try:
            days_old = (pd.Timestamp.now().normalize() - df.index[-1].normalize()).days
            if days_old > 2:
                st.caption("⚠️ **Data may be delayed** (last close more than 2 days ago).")
        except Exception:
            pass

        snap = rc.build_bimodal_snapshot(asset, df, res, rv_window_days)
        df = snap["df"]
        rv_col = snap["rv_col"]
        current_rv = snap["current_rv"]
        current_regime = snap["current_regime"]
        days_in_regime = snap["days_in_regime"]
        p_high = snap["p_high"]
        shock_info = snap["shock_info"]
        backtest_breakout, backtest_rtl = snap["backtest_breakout"], snap["backtest_rtl"]
        rv_pct = snap["rv_percentile"]
        threshold = snap["threshold"]

        st.markdown("## Summary")
        if current_regime == "Low":
            view = "Likely stay Low" if p_high < 0.5 else f"P(high) {p_high * 100:.0f}%"
            stance_short = "Reduce short-vol size if P(high) is near the enter threshold." if p_high >= vr.ENTER_HIGH else "Carry / short-vol while P(high) stays modest."
        else:
            view = "Elevated implied vol; return to Low when P(high) falls through the exit threshold."
            stance_short = "No new short vol; consider long vol or defined-risk."
        st.info(f"**State of the book:** {asset} in **{current_regime} vol** ({days_in_regime}d, since {snap['regime_since']:%d %b %Y}). "
                f"**View:** {view}. **Stance:** {stance_short}")

        st.markdown("### Current Regime Status")
        st.caption(f"**{asset} High threshold:** {threshold:.2f} DVOL (Markov regime-switching on this asset's own history). "
                   f"States are Low or High only — there is no middle regime. Daily close {snap['current_iv']:.2f} as of {snap['as_of']:%d %b %Y} UTC.")

        with st.expander("ℹ️ Understanding the Metrics", expanded=False):
            st.markdown(f"""
            **Current Regime** ({asset}): the 2-state Markov model on Deribit DVOL. It enters **High** when P(high) reaches {vr.ENTER_HIGH:.0%} and returns to **Low** when P(high) falls to {vr.EXIT_HIGH:.0%}.

            **DVOL**: Deribit's 30-day implied-vol index. The daily charts and the regime fit use finished UTC daily closes, topped up live from Deribit (the committed file is the fallback). The live metric at the top of the page is the latest in-progress print.

            **{rv_window_days}-Day RV**: annualized realized volatility from rolling {rv_window_days}-day log returns on the perp, shaded by the implied-vol regime (not classified from RV bands).

            **Days Since Last Shock**: time since last major move (>{regime.SHOCK_THRESHOLDS_PCT.get(asset, 4):.0f}% daily for {asset}).
            """)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Current Regime", f"{'🔴' if current_regime == 'High' else '🟢'} {current_regime} vol",
                      delta=f"{days_in_regime} days")
        with c2:
            st.metric("DVOL (daily close)", f"{snap['current_iv']:.2f}",
                      delta=f"{snap['current_iv'] - threshold:+.2f} vs threshold", delta_color="inverse")
        with c3:
            st.metric("P(high state)", f"{p_high * 100:.0f}%")
        with c4:
            st.metric(f"{rv_window_days}-Day RV", f"{current_rv:.2f}%")

        duration_forecast = snap["duration_forecast"]
        duration_line = _format_duration_forecast(duration_forecast)
        if duration_line:
            st.caption(duration_line)
        days_since = (df.index[-1] - shock_info[0]).days if shock_info[0] is not None else None
        if days_since is not None:
            st.caption(f"Last shock {days_since}d ago ({shock_info[1]:.1f}% move).")

        bullets = [
            f"**{asset}** in **{current_regime}** vol for **{days_in_regime}** days (since {snap['regime_since']:%d %b %Y}).",
            f"DVOL daily close **{snap['current_iv']:.2f}** vs High threshold **{threshold:.2f}** (as of {snap['as_of']:%d %b %Y} UTC).",
            f"P(high): **{p_high * 100:.0f}%**.",
            f"{rv_window_days}d RV: **{current_rv:.2f}%**.",
        ]
        if not np.isnan(rv_pct):
            bullets.append(f"Current RV at **{rv_pct:.0f}th percentile** of last year.")
        if duration_line:
            bullets.append(duration_line.replace("⏳ ", ""))
        if shock_info[0]:
            bullets.append(f"Last shock **{(df.index[-1] - shock_info[0]).days}** days ago ({shock_info[1]:.1f}% move).")
        with st.expander("📌 State of the market (summary)", expanded=True):
            st.markdown("\n".join("• " + b for b in bullets))

        st.markdown("---")

        st.markdown("## Charts")
        st.markdown("### Key Indicators")
        st.caption("Days in the current Low or High spell. The DVOL-vs-threshold gauge lives in the implied-vol section above, to avoid a duplicate.")
        _show(rc.create_days_in_regime_gauge(days_in_regime, current_regime, p_high), f"rv_{asset}_days_in_regime_gauge")
        st.markdown("### Price & Volatility Analysis")
        st.caption("Price chart with regime overlays and volatility time series. Colored backgrounds indicate volatility regimes.")
        c1, c2 = st.columns(2)
        with c1:
            _show(rc.create_price_chart_with_regime(df, asset), f"rv_{asset}_price_chart")
        with c2:
            _show(rc.create_volatility_time_series(df, asset, rv_col, rv_window_days), f"rv_{asset}_vol_time_series")

        st.markdown("### Regime History & Patterns")
        st.caption("Historical regime durations and volatility distribution (full history).")
        c1, c2 = st.columns(2)
        with c1:
            _show(rc.create_regime_timeline(df, asset), f"rv_{asset}_regime_timeline")
        with c2:
            _show(rc.create_volatility_distribution(df, rv_col, rv_window_days), f"rv_{asset}_vol_distribution")

        st.markdown("### Shock Analysis & Volume")
        shock_fig, shock_pct = rc.create_shock_analysis(df, asset=asset)
        squeeze_fig, squeeze_pct = rc.create_volume_squeeze_chart(df, asset=asset)
        st.caption(f"Major price shocks (>{shock_pct:.0f}% daily) and volume squeeze alerts (<{squeeze_pct}% of 30d avg). Last 3 months.")
        c1, c2 = st.columns(2)
        with c1:
            _show(shock_fig, f"rv_{asset}_shock_analysis")
        with c2:
            _show(squeeze_fig, f"rv_{asset}_volume_squeeze")

        st.markdown("### Statistical Analysis")
        st.caption("Comparative volatility metrics, regime statistics, and return distributions (full history).")
        c1, c2, c3 = st.columns(3)
        with c1:
            _show(rc.create_comparative_volatility(df), f"rv_{asset}_comparative_vol")
        with c2:
            _show(rc.create_regime_statistics(df, asset, rv_col), f"rv_{asset}_regime_stats")
        with c3:
            _show(rc.create_return_distribution_by_regime(df, asset), f"rv_{asset}_return_dist")

        st.markdown("### Regime Transitions")
        _show(rc.create_regime_transition_matrix(df, asset), f"rv_{asset}_transition_matrix")

        st.markdown("### Regime Transition Probability (Reliability)")
        st.caption("When in Low = P(high); when in High = P(return to Low). Red marks Low→High, green marks High→Low. Guides are the 70% enter-High and 30% exit-High thresholds.")
        _show(rc.create_breakout_probability_time_series(df, asset, None, None, rv_col, rv_window_days), f"rv_{asset}_breakout_ts")

        n_breakout, n_rtl = regime.get_calibration_outcome_count(backtest_breakout, backtest_rtl)
        n_total = n_breakout + n_rtl
        if n_total == 0:
            st.info("📊 **Calibration & Forward Outcomes** need more history — use 90+ days.")
        cal_fig = rc.create_calibration_summary_chart(asset, backtest_breakout, backtest_rtl)
        fwd_fig = rc.create_forward_outcome_chart(asset, backtest_breakout, backtest_rtl)
        if cal_fig is not None or fwd_fig is not None:
            st.markdown("### Calibration & Forward Outcomes (3-day horizon)")
            st.caption("**Left – Calibration:** when the model said 'X% chance', did it happen X% of the time within 3 days? **Right – Forward outcomes:** for each probability band shown, what % of the time did the move actually occur? Outcomes are Low→High and High→Low from the bimodal P(high) series.")
            if n_total > 0:
                conf = "Low" if n_total < 50 else ("Medium" if n_total < 150 else "High")
                st.caption(f"📊 Based on **{n_total}** historical outcomes (Low→High: {n_breakout}, High→Low: {n_rtl}). Confidence: **{conf}**.")
            c1, c2 = st.columns(2)
            with c1:
                _show(cal_fig, f"rv_{asset}_calibration_summary")
            with c2:
                _show(fwd_fig, f"rv_{asset}_forward_outcome")

        export_ok = all(c in df.columns for c in ["close", rv_col, "regime"])
        if export_ok:
            last_shock_date = shock_info[0].strftime("%Y-%m-%d") if shock_info[0] else ""
            last_shock_pct = f"{shock_info[1]:.1f}" if shock_info[0] else ""
            summary_row = (
                f"date,symbol,regime,{rv_col},p_high,days_in_regime,last_shock_date,last_shock_pct\n"
                f"{data_through},{asset},{current_regime},{current_rv:.2f},{p_high * 100:.0f},{days_in_regime},{last_shock_date},{last_shock_pct}"
            )
            st.download_button("📥 Download summary (CSV)", data=summary_row, file_name=f"regime_summary_{asset}_{data_through}.csv", mime="text/csv", key=f"rv_{asset}_export_csv")

        with st.expander("📊 Regime & Volatility Analytics (duration, percentile, correlation, drawdowns, seasonality, expected move, skew, autocorr)", expanded=True):
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                _show(rc.create_regime_duration_distribution_chart(df, asset, current_regime, days_in_regime), f"rv_{asset}_regime_duration")
            with r1c2:
                _show(rc.create_volatility_percentile_time_series(df, rv_col, rv_window_days), f"rv_{asset}_vol_percentile")
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                _show(rc.create_rolling_correlation_chart(df, 30, rv_col, rv_window_days), f"rv_{asset}_rolling_corr")
            with r2c2:
                _show(rc.create_drawdowns_by_regime_chart(df, asset), f"rv_{asset}_drawdowns")
            r3c1, r3c2 = st.columns(2)
            with r3c1:
                _show(rc.create_seasonality_heatmap_chart(df), f"rv_{asset}_seasonality")
            with r3c2:
                _show(rc.create_expected_move_by_regime_chart(df, asset), f"rv_{asset}_expected_move")
                exp_move = regime.get_expected_move_by_regime_dict(df, asset=asset, horizon=3)
                if exp_move:
                    parts = [f"**{r}** ≈ {exp_move[r]:.1f}%" for r in ("Low", "High") if r in exp_move]
                    if parts:
                        st.caption("In 3d: " + " · ".join(parts) + " (avg |return| by regime).")
            r4c1, r4c2 = st.columns(2)
            with r4c1:
                _show(rc.create_return_skew_by_regime_chart(df, asset), f"rv_{asset}_return_skew")
            with r4c2:
                _show(rc.create_autocorrelation_returns_chart(df), f"rv_{asset}_autocorr")

        if not quick_view:
            st.markdown("## Advanced")
            if regime.ARCH_AVAILABLE:
                st.markdown("### GARCH Model Indicators")
                st.caption("GARCH conditional volatility forecasts and persistence. High persistence (>0.95) → shocks persist longer, breakout risk up.")
                garch_fig = rc.create_garch_indicators_chart(df, rv_col, rv_window_days)
                if garch_fig is not None:
                    _show(garch_fig, f"rv_{asset}_garch")
                else:
                    st.info("GARCH chart not available (insufficient data or model did not converge).")
            else:
                st.markdown("### GARCH Model Indicators")
                st.info("GARCH indicators disabled. Install with: `pip install arch`")

            st.markdown("### Volatility Term Structure Analysis")
            st.caption("Volatility across 7d/14d/30d/60d/90d. Inverted term structure (negative slope) suggests compression.")
            _show(rc.create_volatility_term_structure_chart(df), f"rv_{asset}_term_structure")

            st.markdown("### Advanced Compression Indicators")
            st.caption("Bollinger Band width, ATR compression, volatility percentile rank, price range compression. Low values = compression.")
            _show(rc.create_compression_indicators_chart(df), f"rv_{asset}_compression")

            st.markdown("### Early Warning Signals")
            st.caption("Volatility acceleration, cross-timeframe divergence, regime transition momentum.")
            _show(rc.create_early_warning_signals_chart(df), f"rv_{asset}_early_warning")

            st.markdown("### Market Microstructure Indicators")
            st.caption("Volume-volatility correlation, volatility of volatility, price range compression.")
            _show(rc.create_microstructure_indicators_chart(df), f"rv_{asset}_microstructure")

        return snap


    def render_realized_vol_section(results: dict) -> dict | None:
        """Restored charts, classified by the same bimodal Low / High DVOL model."""
        st.markdown("---")
        st.title("📊 More regime charts")
        st.caption("The older dashboard charts, now shaded and labelled with the same Low / High implied-vol regimes and thresholds as the section above. Realized vol is still shown as a series, but it is no longer used to classify the state. Perp candles and DVOL are topped up live from Deribit on each load; the committed files are the fallback.")

        with st.expander("📖 How to Use This Dashboard", expanded=False):
            st.markdown(f"""
            ### Understanding the two volatility regimes

            Each asset's Deribit DVOL is split into **Low** and **High** by a 2-state Markov regime-switching model fitted on that asset's own history. There is no middle / Moderate state.

            The model enters High when P(high) reaches **{vr.ENTER_HIGH:.0%}** and returns to Low when P(high) falls to **{vr.EXIT_HIGH:.0%}**, with a five-day minimum spell. The High threshold shown on the gauges is the fitted cut in DVOL points.

            **Transition probability** on these charts is P(high) while in Low, and 1−P(high) (return to Low) while in High. Calibration asks whether a transition actually happened within 3 days.

            **GARCH, term structure, shocks and volume squeeze** are still computed from the perp, and the price / RV charts are shaded by the implied-vol regime.

            **Shocks**: major daily moves (BTC 4%, ETH 5%) that typically keep realized volatility elevated ~13 days.

            **Volume squeeze**: volume dropping below 50% of the 30-day average, often preceding expansion.
            """)

        if not regime.ARCH_AVAILABLE:
            st.warning("⚠️ **arch library not found. GARCH indicators will be disabled.** Install with: `pip install arch`")

        with st.spinner("Loading cross-asset 30d RV…"):
            try:
                rv_summary = regime.get_cross_asset_rv_summary(60)
            except Exception:
                rv_summary = {a: None for a in REGIME_ASSETS}
            cols = st.columns([1, 1, 2])
            with cols[0]:
                btc_rv = rv_summary.get("BTC")
                st.metric("₿ BTC 30d RV", f"{btc_rv:.1f}%" if btc_rv is not None else "—", help="Latest 30-day realized vol")
            with cols[1]:
                eth_rv = rv_summary.get("ETH")
                st.metric("⟠ ETH 30d RV", f"{eth_rv:.1f}%" if eth_rv is not None else "—", help="Latest 30-day realized vol")
            with cols[2]:
                st.caption("Select an asset below to load its full realized-vol dashboard.")
            if all(v is None for v in rv_summary.values()):
                st.error("❌ **Cross-asset RV unavailable.** No Deribit perp data (live or committed) could be loaded for BTC or ETH.")
            stance_rows = regime.get_cross_asset_regime_stance(rv_summary)
            if stance_rows:
                st.caption("**By asset:**")
                df_stance = pd.DataFrame(
                    [(r[0], r[1], f"{r[2]:.1f}" if r[2] is not None else "—", r[3]) for r in stance_rows],
                    columns=["Asset", "Regime", "30d RV (%)", "Stance"],
                )
                st.dataframe(df_stance, hide_index=True, width="stretch")
        st.markdown("---")

        col1, col2, col3, col4 = st.columns([1, 1, 2, 1])
        with col1:
            rv_window_days = st.selectbox("Realized vol window", [7, 14, 21, 30], index=3, format_func=lambda x: f"{x} days",
                                           key="rv_window_days",
                                           help="Lookback for daily realized vol and regime (7d = most reactive, 30d = smoothest).")
        with col2:
            days_back = st.slider("Days of History", 90, 1200, 720, key="rv_days_back",
                                  help="Recommend 90+ days for calibration and forward-outcome charts.")
        with col3:
            selected_asset = st.selectbox("Select Asset", REGIME_ASSETS, format_func=lambda x: ASSET_NAMES.get(x, x), key="rv_asset_selector")
        with col4:
            quick_view = st.checkbox("Quick view", value=False, key="rv_quick_view", help="Hide GARCH, term structure, compression, early warning, microstructure")
        st.caption(f"📅 Realized-vol section loaded {pd.Timestamp.now(tz='Asia/Singapore'):%d %b %Y %H:%M} SGT")
        st.markdown("---")

        res = results.get(selected_asset)
        if res is None:
            st.error(f"❌ No implied-vol regime model is available for {selected_asset}, so these charts cannot be classified.")
            return None
        snap = render_rv_dashboard(selected_asset, days_back, rv_window_days, quick_view, res)

        with st.expander("📊 Cross-asset 30d volatility comparison (full history)", expanded=False):
            with st.spinner("Loading BTC and ETH for comparison..."):
                rv_frames = regime.get_cross_asset_rv_frames(days_back)
            cross_fig = rc.create_cross_asset_volatility_chart(rv_frames)
            if cross_fig is not None:
                _show(cross_fig, "rv_cross_asset_volatility")
            else:
                st.info("Need at least 30 days of overlapping data for both assets.")

        return {"snap": snap, "asset": selected_asset, "days_back": days_back, "rv_window_days": rv_window_days}




    # ============================================================================
    # PAGE
    # ============================================================================

    def render_method_note(results: dict, window: str) -> None:
        with st.expander("📖 Method (how the High threshold is found)", expanded=False):
            st.markdown(f"""
    **What is classified.** Each asset's daily Deribit **DVOL** close (the 30-day implied-vol index, in vol points),
    over the last **{window.lower()}** of history. Each asset is fitted on its own history, so BTC and ETH get their own threshold.

    **Primary model: 2-state Markov regime-switching.** Log DVOL is modelled as coming from one of two states,
    each with its own mean and variance, and the state persists from day to day according to a fitted transition
    matrix. That gives a probability of being in the **High** state each day (smoothed, i.e. using the whole window).
    The persistence is why this was chosen over a plain cut-off: it needs a sustained move to switch, so it flickers far less.
    The **threshold in vol points** is the DVOL level where the two fitted states, weighted by how often each occurs
    in the long run, are equally likely.

    **Anti-flicker rule.** The regime turns High when P(high) reaches **{vr.ENTER_HIGH:.0%}** and only goes back to Low
    when it falls to **{vr.EXIT_HIGH:.0%}** (hysteresis). Completed spells shorter than **{vr.MIN_SPELL_DAYS} days**
    are merged into the surrounding regime. The current spell is never rewritten.

    **Cross-checks.** A 2-component **Gaussian mixture** (threshold where the posterior is 50%) and the
    **Otsu / Jenks natural break** (the split with the most separation between the two groups) are drawn as dotted lines.
    If they agree with the Markov threshold, the split is a real feature of the data rather than a model artefact.

    **Why a trailing window.** Crypto implied vol has drifted down structurally (BTC DVOL averaged ~92 in 2021 but ~43 in 2026).
    On the full history the "High" state is just 2021–22, and nothing since then would count. A 3-year window keeps the
    threshold relevant to the current market. Switch the window above to compare.

    **Forward stats.** For each day, realised vol of the next {vr.FWD_DAYS} daily log returns (annualised, 365d) and the
    {vr.FWD_DAYS}-day % change of the Deribit perpetual, averaged by the regime that day was in.
    Only BTC and ETH have a DVOL index on Deribit, so SOL and HYPE are not supported here.
    """)
            rows = []
            for asset, res in results.items():
                rows.append({"Asset": asset, "Markov threshold": f"{res['threshold']:.2f}" if res["method"] == "markov" else "fit failed",
                             "Gaussian mixture": f"{res['gmm_threshold']:.2f}", "Otsu / Jenks": f"{res['otsu_threshold']:.2f}",
                             "Current DVOL": f"{res['current_iv']:.2f}",
                             "Calls High under": ", ".join(n for n, t in (("Markov", res["threshold"]), ("GMM", res["gmm_threshold"]),
                                                                          ("Otsu", res["otsu_threshold"])) if res["current_iv"] >= t) or "none"})
            if rows:
                st.markdown("**Threshold by method (vol points)**")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            for asset in results:
                try:
                    path = vr.cached_threshold_path(asset, window)
                except Exception:
                    continue
                ok = path["threshold"].dropna()
                if len(ok):
                    st.caption(f"**{asset} stability:** Markov threshold refitted at each of the last month-ends "
                               f"ranged {ok.min():.2f}–{ok.max():.2f} "
                               f"({', '.join(f'{d:%b}: {t:.2f}' for d, t in zip(path['fit_end'], path['threshold']) if pd.notna(t))}).")


    def render_asset(asset: str, res: dict) -> None:
        st.header(ASSET_NAMES.get(asset, asset))
        reg = res["current_regime"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Regime", f"{'🔴' if reg == 'High' else '🟢'} {reg} vol",
                  help=f"Since {res['regime_since']:%d %b %Y}")
        c2.metric("P(high state)", f"{res['current_p_high'] * 100:.0f}%")
        c3.metric("DVOL", f"{res['current_iv']:.2f}", delta=f"{res['current_iv'] - res['threshold']:+.2f} vs threshold",
                  delta_color="inverse")
        c4.metric("High threshold", f"{res['threshold']:.2f}",
                  help=f"{METHOD_NAMES.get(res['method'], res['method'])}, fitted on {res['n_days']} daily closes")
        st.caption(f"In **{reg}** vol for **{res['days_in_regime']} days** (since {res['regime_since']:%d %b %Y}). "
                   f"Data through the **{res['as_of']:%d %b %Y}** UTC daily close · source: {res['source']}.")
        if res["method"] != "markov":
            st.warning(f"Markov fit failed ({res['markov'].get('error', '')}); using the Gaussian mixture instead.")
        left, right = st.columns([1, 2])
        with left:
            _show(create_regime_gauge(res, asset), f"regime_gauge_{asset}")
        with right:
            _show(create_prob_chart(res, asset), f"regime_prob_{asset}")
        _show(create_iv_regime_chart(res, asset), f"regime_iv_{asset}")
        st.markdown(f"**Regime history ({res['start']:%d %b %Y} – {res['as_of']:%d %b %Y})**")
        st.dataframe(format_stats(res["table"]), hide_index=True, width="stretch")
        mk = res.get("markov") or {}
        if "expected_duration" in mk:
            lo_d, hi_d = mk["expected_duration"]
            st.caption(f"Model view: Low state centred on {np.exp(mk['mu'][0]):.2f}, High on {np.exp(mk['mu'][1]):.2f} vol points; "
                       f"expected spell length {lo_d:.0f}d (Low) / {hi_d:.0f}d (High). "
                       + ("" if res.get("has_prices") else "Perp prices unavailable, so forward stats are hidden."))
        st.markdown("---")


    def main() -> None:
        st.title("🎯 Volatility Regime: Low vs High")
        st.caption("Each asset's implied vol (Deribit DVOL) is split into two regimes, with the High threshold fitted "
                   "on that asset's own history by a Markov regime-switching model.")
        c1, c2 = st.columns([1, 3])
        with c1:
            window = st.selectbox("Fit window", list(vr.FIT_WINDOWS), index=list(vr.FIT_WINDOWS).index(vr.DEFAULT_WINDOW),
                                  help="History each model is fitted on. 3 years is the default (see Method).")
        with c2:
            st.caption(f"📅 Page loaded {pd.Timestamp.now(tz='Asia/Singapore'):%d %b %Y %H:%M} SGT. "
                       "Daily DVOL and the regime fit refresh every 15 minutes from Deribit (committed file is the fallback). "
                       "Live DVOL is the latest in-progress print.")

        results, errors = {}, {}
        with st.spinner("Fitting regime models…"):
            for asset in REGIME_ASSETS:
                try:
                    results[asset] = _analysis(asset, window)
                except Exception as exc:
                    errors[asset] = str(exc)
        for asset, err in errors.items():
            st.error(f"❌ {asset}: could not build the regime model ({err}).")

        if results:
            st.dataframe(pd.DataFrame([{
                "Asset": a, "Regime": f"{'🔴' if r['current_regime'] == 'High' else '🟢'} {r['current_regime']}",
                "P(high)": f"{r['current_p_high'] * 100:.0f}%", "DVOL": f"{r['current_iv']:.2f}",
                "High threshold": f"{r['threshold']:.2f}", "Since": f"{r['regime_since']:%d %b %Y}",
                "Days": r["days_in_regime"], "As of": f"{r['as_of']:%d %b %Y}",
            } for a, r in results.items()]), hide_index=True, width="stretch")
            render_method_note(results, window)
            live_cols = st.columns(len(REGIME_ASSETS))
            _bump = st.session_state.get("regime_data_bump", 0)
            for col, asset in zip(live_cols, REGIME_ASSETS):
                if asset not in results:
                    continue
                res = results[asset]
                live = vr.cached_live_dvol(asset, _bump)
                daily, as_of = res["current_iv"], res["as_of"]
                with col:
                    if getattr(live, "ok", False):
                        sgt = live.as_of.tz_convert("Asia/Singapore") if live.as_of is not None else None
                        st.metric(
                            f"{asset} DVOL (live)",
                            f"{live.value:.2f}",
                            f"{live.value - daily:+.2f} vs {as_of:%d %b} UTC close {daily:.2f}",
                            delta_color="off",
                            help=(f"{live.message}. The regime fit and daily charts use the finished "
                                  f"{as_of:%d %b %Y} UTC daily close ({daily:.2f})."),
                        )
                        if sgt is not None:
                            st.caption(f"As of {sgt:%d %b %Y %H:%M} SGT")
                    else:
                        st.metric(f"{asset} DVOL (daily close)", f"{daily:.2f}",
                                  f"UTC close {as_of:%d %b %Y}",
                                  help=f"Live DVOL unavailable ({getattr(live, 'message', 'no print')}).")
            st.markdown("---")
            for asset, res in results.items():
                render_asset(asset, res)
            st.subheader("Cross-asset")
            _show(create_cross_asset_chart(results), "regime_cross_asset")

        rv_state = render_realized_vol_section(results)

        with st.sidebar:
            if rv_state and rv_state.get("snap"):
                render_sidebar_playbook(rv_state["asset"], rv_state["snap"])
            cache_lib.render_refresh_button(help="Clear cache and refetch DVOL, perp candles, and refit the models.")
            if "regime_data_bump" not in st.session_state:
                st.session_state["regime_data_bump"] = 0
            st.markdown("---")
            st.subheader("📱 Telegram Reports")
            if not is_configured():
                st.warning("Telegram not configured — set bot_token and chat_id (see lib/telegram.py).")
            else:
                if st.button("📤 Send implied-vol reports", width="stretch", type="primary", key="regime_telegram_all"):
                    with st.spinner("Sending implied-vol regime reports to Telegram…"):
                        sent, failed = send_all_reports_to_telegram(window)
                    (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent} to Telegram."))
                cols = st.columns(len(REGIME_ASSETS))
                for col, asset in zip(cols, REGIME_ASSETS):
                    with col:
                        if st.button(asset, width="stretch", key=f"regime_telegram_{asset}") and asset in results:
                            sent, failed = send_asset_report_to_telegram(asset, results[asset])
                            (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent}."))
                st.markdown("---")
                st.caption("Realized-vol dashboard")
                if st.button("📤 Send realized-vol reports", width="stretch", key="regime_telegram_rv_all") and rv_state:
                    with st.spinner("Sending realized-vol reports to Telegram…"):
                        sent, failed = send_rv_reports_to_telegram(rv_state["days_back"], rv_state["rv_window_days"])
                    (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent} to Telegram."))
                cols = st.columns(len(REGIME_ASSETS))
                for col, asset in zip(cols, REGIME_ASSETS):
                    with col:
                        if st.button(asset, width="stretch", key=f"regime_telegram_rv_{asset}") and rv_state:
                            with st.spinner(f"Sending {asset} realized-vol report..."):
                                df, err = regime.get_processed_df(asset, rv_state["days_back"])
                                if err or df is None:
                                    st.error(f"Could not load {asset} data: {err}")
                                else:
                                    res = results.get(asset) or vr.cached_analysis(asset, window)
                                    asset_snap = rc.build_bimodal_snapshot(asset, df, res, rv_state["rv_window_days"])
                                    sent, failed = send_rv_asset_report_to_telegram(asset, asset_snap, rv_state["rv_window_days"])
                                    (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent}."))


    # Tests set MCM_SKIP_PAGE_SIDE_EFFECTS=1 so they can import
    # render_rv_dashboard without running set_page_config / main().
    if __import__("os").environ.get("MCM_SKIP_PAGE_SIDE_EFFECTS") != "1":
        # ---------------------------------------------------------------------------
        # Home chart blast (lib/blast.py): implied-vol keys "summary", "gauge",
        # "vol_ts", "prob_ts", "statistics", "cross_asset" (default 3-year window),
        # plus realized-vol keys prefixed with "rv_" (720d history, 30d RV window).
        # ---------------------------------------------------------------------------
        _blast_step = blast.active_step("regime")   # clears the flag if Telegram isn't configured
        if _blast_step is not None:
            _r_assets = blast.assets_for(_blast_step)
            blast.banner(_blast_step, f"refreshing Regime Identifier for {', '.join(_r_assets)} "
                                      "and sending to Telegram…")
            cache_lib.clear_all_caches()
            _sent, _failed = 0, []
            try:
                _only = blast.selected(_blast_step)
                _markov_only = {k for k in _only if not k.startswith("rv_")}
                _rv_only = {k for k in _only if k.startswith("rv_")}
                with st.spinner("Sending Regime Identifier reports…"):
                    if _markov_only:
                        s, f = send_all_reports_to_telegram(vr.DEFAULT_WINDOW, assets=_r_assets, only=_markov_only)
                        _sent += s
                        _failed.extend(f)
                    if _rv_only:
                        s, f = send_rv_reports_to_telegram(720, 30, assets=_r_assets, only=_rv_only)
                        _sent += s
                        _failed.extend(f)
            except Exception as _exc:  # never leave the flag stuck on a build error
                _sent, _failed = 0, [f"Regime Identifier failed: {_exc}"]
            blast.finish(_blast_step, _sent, _failed)

        try:
            main()
        except Exception as e:
            st.error(f"❌ **Error loading dashboard:** {str(e)}")
            st.exception(e)
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(_mem_hub)
    _mem_hub.reclaim_memory(globals())
