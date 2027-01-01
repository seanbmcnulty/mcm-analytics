"""
Base Effect — how much of a DVOL move is just the spot denominator.

Implements the AQC Research note "The Base Effect in Bitcoin Vol" (30 Nov 2026):
dollar vol = DVOL x spot, elasticity beta from log(dollar vol) on log(spot), and
the vol grid DVOL_now x (S / S_now)^(beta - 1). Tracks it empirically on Deribit
DVOL + perp closes (fit, walk-forward out-of-sample test, residuals, current
reading) and forecasts where vol should settle across spot levels.
Model code: lib/base_effect.py. BTC and ETH only (DVOL exists only for those).
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    from lib import base_effect as be
    from lib.constants import PLOTLY_LAYOUT, ASSET_COLORS
    from lib import fx_style
    from lib import cache as cache_lib
    from lib import freshness

    freshness.reload_if_changed(be)

    st.set_page_config(page_title="Base Effect", page_icon="➗", layout="wide", initial_sidebar_state="expanded")

    # Chart heights in px (~1.5x the first version, 30 Nov 2026, at Sean's request).
    H = {"history": 840, "scatter": 650, "beta": 650, "tracking": 650, "residual": 550, "grid": 720,
         "decomp": 600, "annual": 650, "horizon_beta": 560, "corr": 560,
         "rr_term": 620, "rr_resid": 560, "rr_hist": 650, "rr_smile": 650, "rr_scatter": 560}
    RR_COLORS = ["#3790C7", "#FFC107", "#4CAF50", "#AB47BC"]
    RR_DEFAULT_BETA = "Horizon beta (all moves)"
    ASSET_NAMES = {"BTC": "₿ Bitcoin (BTC)", "ETH": "⟠ Ethereum (ETH)"}
    COL = {"fitted": "#3790C7", "paper": "#FFC107", "const_dollar": "#F44336", "no_effect": "#9aa4b2",
           "actual": "#E91E63", "accent": "#AB47BC"}   # mid-tone colours: readable on light and dark themes


    def _show(fig: go.Figure | None, key: str) -> None:
        if fig is None:
            return
        fx_style.add_watermark(fig)
        st.plotly_chart(fx_style.apply_theme(fig), width="stretch", key=key)


    def _money(v: float) -> str:
        return f"${v:,.2f}"


    def _md_money(v: float) -> str:
        return _money(v).replace("$", "\\$")   # a bare $ pair renders as LaTeX in st.markdown


    def _anchor(res: dict) -> str:
        return {"fitted": f"fitted beta {res['beta']:.2f}", "paper": f"note beta {res['beta']:.2f}",
                "const_dollar": "constant dollar vol, beta 0"}[res["model"]]


    def _window(res: dict) -> str:
        d = res.get("eval_days")
        return "full history" if not d else f"targets in the last {d} days"


    # ============================================================================
    # CHARTS
    # ============================================================================

    def fig_history(res: dict, asset: str) -> go.Figure:
        f = res["frame"]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.55, 0.45],
                            specs=[[{"secondary_y": True}], [{}]])
        fig.add_trace(go.Scatter(x=f.index, y=f["iv"], name="DVOL (vol pts)", line=dict(color=COL["accent"], width=1.6),
                                 hovertemplate="DVOL %{y:.2f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=f.index, y=f["spot"], name="Spot (USD)", line=dict(color=ASSET_COLORS.get(asset), width=1.4),
                                 hovertemplate="Spot $%{y:,.2f}<extra></extra>"), row=1, col=1, secondary_y=True)
        fig.add_trace(go.Scatter(x=f.index, y=f["dollar_vol"], name="Dollar vol (USD per root-year)",
                                 line=dict(color="#4CAF50", width=1.6), fill="tozeroy", fillcolor="rgba(76,175,80,0.12)",
                                 hovertemplate="Dollar vol $%{y:,.2f}<extra></extra>"), row=2, col=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H['history'], hovermode="x unified",
                          title=f"{asset}: DVOL, spot and dollar vol (DVOL × spot)",
                          legend=dict(orientation="h", y=-0.08))
        fig.update_yaxes(title_text="DVOL (vol pts)", row=1, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Spot (USD)", row=1, col=1, secondary_y=True, showgrid=False)
        fig.update_yaxes(title_text="Dollar vol (USD)", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)
        return fig


    def fig_scatter(res: dict, asset: str) -> go.Figure:
        f, fit = res["frame"], res["fit"]
        fig = go.Figure()
        for yr, g in f.groupby(f.index.year):
            fig.add_trace(go.Scatter(x=g["spot"], y=g["dollar_vol"], mode="markers", name=str(yr), marker=dict(size=4, opacity=0.6),
                                     text=g.index.strftime("%d %b %Y"),
                                     hovertemplate="%{text}<br>Spot $%{x:,.2f}<br>Dollar vol $%{y:,.2f}<extra></extra>"))
        xs = np.exp(np.linspace(np.log(f["spot"].min()), np.log(f["spot"].max()), 60))
        fig.add_trace(go.Scatter(x=xs, y=np.exp(fit["alpha"]) * xs ** fit["beta"], mode="lines", name=f"Fit: beta {fit['beta']:.2f}",
                                 line=dict(color=COL["accent"], width=2.5, dash="dash"), hoverinfo="skip"))
        last = f.iloc[-1]
        fig.add_trace(go.Scatter(x=[last["spot"]], y=[last["dollar_vol"]], mode="markers", name="Latest",
                                 marker=dict(symbol="star", size=16, color=COL["actual"], line=dict(color="white", width=1)),
                                 hovertemplate=f"Latest {f.index[-1]:%d %b %Y}<br>Spot $%{{x:,.2f}}<br>Dollar vol $%{{y:,.2f}}<extra></extra>"))
        fig.update_layout(**PLOTLY_LAYOUT, height=H['scatter'], title=f"{asset}: dollar vol vs spot, log-log (slope = beta)",
                          xaxis_title="Spot (USD, log scale)", yaxis_title="Dollar vol (USD per root-year, log scale)",
                          xaxis_type="log", yaxis_type="log")
        return fig


    def fig_tracking(res: dict, asset: str) -> go.Figure:
        wf, q, h, m = res["wf"], res["quantiles"], res["horizon"], res["model"]
        x = wf["target"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=wf[m] * np.exp(q[0.90]), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=wf[m] * np.exp(q[0.10]), line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(55,144,199,0.18)", name="10–90% band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=wf[m], name=f"{be.MODELS[m]} forecast ({h}d ahead)", line=dict(color=COL[m], width=1.6),
                                 hovertemplate="Forecast %{y:.2f}<extra></extra>"))
        for k in be.ANCHOR_MODELS:
            if k != m:
                fig.add_trace(go.Scatter(x=x, y=wf[k], name=be.MODELS[k], line=dict(color=COL[k], width=1, dash="dot"),
                                         hovertemplate=f"{be.MODELS[k]} %{{y:.2f}}<extra></extra>", visible="legendonly"))
        fig.add_trace(go.Scatter(x=x, y=wf["actual"], name="Actual DVOL", line=dict(color=COL["actual"], width=1.3),
                                 hovertemplate="Actual %{y:.2f}<extra></extra>"))
        fig.update_layout(**PLOTLY_LAYOUT, height=H['tracking'], hovermode="x unified",
                          title=f"{asset}: actual DVOL vs out-of-sample base-effect forecast made {h} days earlier (given the realized spot move)",
                          xaxis_title="Target date", yaxis_title="DVOL (vol pts)", legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_residual(res: dict, asset: str) -> go.Figure:
        wf, h = res["wf"], res["horizon"]
        err = (wf["actual"] - wf[res["model"]]).set_axis(wf["target"])
        fig = go.Figure()
        fig.add_trace(go.Bar(x=err.index, y=err.values, name="Actual − forecast",
                             marker_color=np.where(err.values >= 0, "rgba(244,67,54,0.6)", "rgba(76,175,80,0.6)"),
                             hovertemplate="%{x|%d %b %Y}<br>Residual %{y:+.2f} vol pts<extra></extra>"))
        roll = err.rolling(90, min_periods=30).mean()
        fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="90-day average", line=dict(color="#FFC107", width=2),
                                 hovertemplate="90d avg %{y:+.2f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H['residual'], hovermode="x unified", bargap=0,
                          title=f"{asset}: residual, actual DVOL minus {h}-day {be.MODELS[res['model']]} forecast (red = more vol than the base effect explains)",
                          xaxis_title="Target date", yaxis_title="Vol pts", legend=dict(orientation="h", y=-0.2))
        return fig


    def fig_beta(res: dict, asset: str) -> go.Figure:
        rb, eb = res["rolling_beta"].dropna(), res["expanding_beta"].dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rb.index, y=rb.values, name=f"Rolling {be.ROLL_DAYS}-day beta", line=dict(color=COL["fitted"], width=2),
                                 hovertemplate="Rolling %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=eb.index, y=eb.values, name="Expanding beta (used out of sample)", line=dict(color=COL["accent"], width=1.5, dash="dash"),
                                 hovertemplate="Expanding %{y:.2f}<extra></extra>"))
        for y, txt, c in ((be.PAPER_BETA, f"Note central beta {be.PAPER_BETA:.2f}", COL["paper"]),
                          (1.0, "beta 1 = constant % vol (no base effect)", COL["no_effect"]),
                          (0.0, "beta 0 = constant dollar vol", COL["const_dollar"])):
            fig.add_hline(y=y, line_dash="dot", line_color=c, annotation_text=txt, annotation_position="top left")
        fig.update_layout(**PLOTLY_LAYOUT, height=H['beta'], hovermode="x unified", title=f"{asset}: base-effect elasticity (beta) over time",
                          xaxis_title="Date", yaxis_title="beta", legend=dict(orientation="h", y=-0.2))
        return fig


    def fig_grid(res: dict, asset: str) -> go.Figure:
        g, h = res["grid"], res["horizon"]
        x = g["spot"]
        fig = go.Figure()
        for lo, hi, a, name in (("q10", "q90", 0.15, "10–90% band"), ("q25", "q75", 0.28, "25–75% band")):
            fig.add_trace(go.Scatter(x=x, y=g[hi], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=x, y=g[lo], mode="lines", line=dict(width=0), fill="tonexty", fillcolor=f"rgba(55,144,199,{a})",
                                     name=name, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=g["fitted"], name=f"Settle: {_anchor(res)}", mode="lines+markers",
                                 line=dict(color=COL["fitted"], width=3), hovertemplate="Spot $%{x:,.2f}<br>Settle %{y:.2f}<extra></extra>"))
        if res["model"] != "fitted":
            fig.add_trace(go.Scatter(x=x, y=be.base_effect_vol(g["no_effect"], g["spot"].iloc[6], x, res["beta_now"]),
                                     name=f"Fitted beta {res['beta_now']:.2f}", mode="lines", line=dict(color="#4CAF50", width=2, dash="dash"),
                                     hovertemplate="Fitted beta %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=g["paper"], name=f"Note beta {be.PAPER_BETA:.2f}", mode="lines", line=dict(color=COL["paper"], width=2, dash="dash"),
                                 hovertemplate="Note beta %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=g["const_dollar"], name="Constant dollar vol (beta 0)", mode="lines", line=dict(color=COL["const_dollar"], width=2, dash="dot"),
                                 hovertemplate="Const $ vol %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=g["no_effect"], name="No base effect (beta 1)", mode="lines", line=dict(color=COL["no_effect"], width=1, dash="dot"),
                                 hovertemplate="No effect %{y:.2f}<extra></extra>"))
        for x_, dash in zip(be.SHOCKS, ("dashdot", "longdashdot")):
            c = f"shock_{int(round(x_ * 100))}"
            if c in g:
                fig.add_trace(go.Scatter(x=x, y=g[c], mode="lines", name=f"Scenario: +{x_:.0%} dollar-vol shock (not a forecast)",
                                         line=dict(color="#8D6E63", width=1.6, dash=dash),
                                         hovertemplate=f"Scenario +{x_:.0%} %{{y:.2f}}<extra></extra>"))
        now = g.loc[g["move_pct"] == 0].iloc[0]
        fig.add_trace(go.Scatter(x=[now["spot"]], y=[now["fitted"]], mode="markers", name="Today",
                                 marker=dict(symbol="star", size=16, color=COL["actual"]), hoverinfo="skip"))
        fig.update_layout(**PLOTLY_LAYOUT, height=H['grid'], hovermode="x unified",
                          title=f"{asset}: where DVOL should settle by spot level ({h}-day bands from out-of-sample errors)",
                          xaxis_title="Spot (USD)", yaxis_title="DVOL (vol pts)", legend=dict(orientation="h", y=-0.18))
        return fig


    def fig_decomp(res: dict, asset: str) -> go.Figure:
        d, h = res["rolling_decomp"], res["horizon"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["base"], name="Base effect: ln(S1/S2)", mode="lines",
                                 line=dict(color="#FF9800", width=1.2), fill="tozeroy", fillcolor="rgba(255,152,0,0.25)",
                                 hovertemplate="Base effect %{y:+.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d.index, y=d["dollar"], name="Dollar-vol change: ln(D2/D1)", mode="lines",
                                 line=dict(color="#4CAF50", width=1.2), fill="tozeroy", fillcolor="rgba(76,175,80,0.25)",
                                 hovertemplate="Dollar-vol change %{y:+.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d.index, y=d["total"], name="Total DVOL change: ln(iv2/iv1)", mode="lines",
                                 line=dict(color=COL["actual"], width=1.8), hovertemplate="Total %{y:+.2f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["decomp"], hovermode="x unified",
                          title=f"{asset}: rolling {h}-day DVOL change split into base effect and genuine dollar-vol change (log points × 100)",
                          xaxis_title="Window end date", yaxis_title="Log change × 100 (≈ %)", legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_corr(res: dict, asset: str) -> go.Figure:
        c = res["rolling_corr"].dropna()
        fig = go.Figure(go.Scatter(x=c.index, y=c.values, mode="lines", name=f"{be.CORR_DAYS}-day correlation",
                                   line=dict(color=COL["accent"], width=1.8), fill="tozeroy", fillcolor="rgba(171,71,188,0.15)",
                                   hovertemplate="%{x|%d %b %Y}<br>Corr %{y:+.2f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["corr"], hovermode="x unified", yaxis_range=[-1, 1],
                          title=f"{asset}: rolling {be.CORR_DAYS}-day spot-vol correlation (daily log spot return vs daily log DVOL change)",
                          xaxis_title="Date", yaxis_title="Correlation")
        return fig


    def fig_horizon_beta(res: dict, asset: str) -> go.Figure:
        t = res["horizon_betas"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t["Horizon"], y=t["beta"], name="All moves", marker_color=COL["fitted"],
                             error_y=dict(type="data", array=1.96 * t["SE"].fillna(0)),
                             hovertemplate="%{x}<br>beta %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Bar(x=t["Horizon"], y=t["beta (spot down only)"], name="Spot down only", marker_color="#FF9800",
                             error_y=dict(type="data", array=1.96 * t["SE (down)"].fillna(0)),
                             hovertemplate="%{x}<br>beta (down) %{y:.2f}<extra></extra>"))
        for y, txt, c in ((be.PAPER_BETA, f"note {be.PAPER_BETA:.2f}", COL["paper"]), (1.0, "beta 1 (no base effect)", COL["no_effect"]),
                          (0.0, "beta 0 (constant dollar vol)", COL["const_dollar"])):
            fig.add_hline(y=y, line_dash="dot", line_color=c, annotation_text=txt, annotation_position="top right")
        fig.update_layout(**PLOTLY_LAYOUT, height=H["horizon_beta"], barmode="group",
                          title=f"{asset}: beta by horizon, from implied dollar vol (DVOL × spot); bars = ±1.96 SE",
                          xaxis_title="", yaxis_title="beta", legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_annual(res: dict, asset: str) -> go.Figure:
        t, fit = res["annual"], res["annual_fit"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t["Mean spot"], y=t["Realized $ vol"], mode="markers+text", text=t["Year"].astype(str),
                                 textposition="top center", name="Realized dollar vol (year)",
                                 marker=dict(size=11, color=COL["fitted"]),
                                 hovertemplate="%{text}<br>Mean spot $%{x:,.2f}<br>Realized $ vol $%{y:,.2f}<extra></extra>"))
        if "Implied $ vol" in t and t["Implied $ vol"].notna().any():
            ti = t.dropna(subset=["Implied $ vol"])
            fig.add_trace(go.Scatter(x=ti["Mean spot"], y=ti["Implied $ vol"], mode="markers", name="Implied dollar vol (avg DVOL × spot)",
                                     marker=dict(size=10, symbol="diamond", color=COL["actual"]),
                                     hovertemplate="Implied $ vol $%{y:,.2f}<extra></extra>"))
        for f_, name, dash, y0 in ((fit, "all years", "dash", 0), (res.get("annual_fit_2017"), "2017 onward", "dot", 2017)):
            sub = t[t["Year"] >= y0]
            xs = np.exp(np.linspace(np.log(sub["Mean spot"].min()), np.log(sub["Mean spot"].max()), 50)) if len(sub) else []
            if f_ and len(xs) and np.isfinite(f_.get("beta", np.nan)) and (name == "all years" or f_["label"] != fit["label"]):
                fig.add_trace(go.Scatter(x=xs, y=np.exp(f_["alpha"]) * xs ** f_["beta"], mode="lines",
                                         name=f"CEV fit {name}: beta {f_['beta']:.2f} ± {f_['se']:.2f}",
                                         line=dict(color=COL["accent"], width=2, dash=dash), hoverinfo="skip"))
        fig.update_layout(**PLOTLY_LAYOUT, height=H["annual"], xaxis_type="log", yaxis_type="log",
                          title=f"{asset}: annual regimes, dollar vol vs mean spot (log-log CEV fit)",
                          xaxis_title="Mean spot in year (USD, log scale)", yaxis_title="Annual dollar vol (USD per root-year, log scale)",
                          legend=dict(orientation="h", y=-0.15))
        return fig


    def _rr_names(t: pd.DataFrame) -> list[str]:
        return [c.split(" | ", 1)[1] for c in t.columns if c.startswith("Backbone RR | ")]


    def fig_rr_term(t: pd.DataFrame, asset: str) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t["DTE"], y=t["Market RR"], mode="lines+markers", name="Market 25d RR (call − put)",
                                 line=dict(color=COL["actual"], width=3), marker=dict(size=8),
                                 hovertemplate="%{x}d<br>Market RR %{y:+.2f}<extra></extra>"))
        for name, c in zip(_rr_names(t), RR_COLORS):
            fig.add_trace(go.Scatter(x=t["DTE"], y=t[f"Backbone RR | {name}"], mode="lines+markers", name=f"Backbone: {name}",
                                     line=dict(color=c, width=2, dash="dash"),
                                     hovertemplate=f"%{{x}}d<br>{name} %{{y:+.2f}}<extra></extra>"))
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["rr_term"], hovermode="x unified",
                          title=f"{asset}: market 25-delta risk reversal vs the RR the base-effect backbone implies, by expiry",
                          xaxis_title="Days to expiry (log scale)", xaxis_type="log", yaxis_title="RR (vol pts)",
                          legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_rr_resid(t: pd.DataFrame, asset: str) -> go.Figure:
        fig = go.Figure()
        x = t["DTE"].map(lambda d: f"{d}d")
        for name, c in zip(_rr_names(t), RR_COLORS):
            fig.add_trace(go.Bar(x=x, y=t[f"Residual | {name}"], name=name, marker_color=c,
                                 hovertemplate=f"%{{x}}<br>{name}: %{{y:+.2f}}<extra></extra>"))
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["rr_resid"], barmode="group",
                          title=f"{asset}: RR residual = market − backbone (negative = puts richer than the base effect explains)",
                          xaxis_title="Expiry (days)", yaxis_title="Residual (vol pts)", legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_rr_hist(h: pd.DataFrame, frame: pd.DataFrame, beta_name: str, asset: str) -> go.Figure:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        for d, c in zip(be.RR_TENORS, ("#26A69A", COL["actual"], "#3790C7")):
            col = f"res_{d}|{beta_name}"
            if col in h:
                sr = h[col].dropna()
                fig.add_trace(go.Scatter(x=sr.index, y=sr.values, mode="lines", name=f"{d}d residual", line=dict(color=c, width=1.4),
                                         hovertemplate=f"{d}d residual %{{y:+.2f}}<extra></extra>"), secondary_y=False)
        if "mkt_30" in h:
            m = h["mkt_30"].dropna()
            fig.add_trace(go.Scatter(x=m.index, y=m.values, mode="lines", name="30d market RR", line=dict(color="#9aa4b2", width=1, dash="dot"),
                                     hovertemplate="30d market RR %{y:+.2f}<extra></extra>"), secondary_y=False)
        if len(h):
            start = pd.Timestamp(h.index.min())
            start = start.tz_convert("UTC").tz_localize(None) if start.tzinfo else start
            sp = frame.loc[frame.index >= start.normalize(), "spot"]
            fig.add_trace(go.Scatter(x=sp.index, y=sp.values, mode="lines", name="Spot (daily close, rhs)",
                                     line=dict(color=ASSET_COLORS.get(asset), width=2),
                                     hovertemplate="Spot $%{y:,.2f}<extra></extra>"), secondary_y=True)
        fig.add_hline(y=0, line_color="#9aa4b2", line_width=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["rr_hist"], hovermode="x unified",
                          title=f"{asset}: RR residual history vs backbone ({beta_name}), recorded 15-minute surface snapshots",
                          legend=dict(orientation="h", y=-0.15))
        fig.update_yaxes(title_text="Residual / RR (vol pts)", secondary_y=False)
        fig.update_yaxes(title_text="Spot (USD)", secondary_y=True, showgrid=False)
        fig.update_xaxes(title_text="Time (UTC)")
        return fig


    def fig_rr_smile(chain: dict, spot: float, dte: int, row: pd.Series, betas: dict, asset: str) -> go.Figure | None:
        opts = chain.get(int(dte)) or []
        otm = sorted([(k, iv) for k, iv, tp, _ in opts if iv and iv > 0 and ((tp == "P" and k < spot) or (tp == "C" and k >= spot))])
        if len(otm) < 4:
            return None
        k = np.array([o[0] for o in otm]); v = np.array([o[1] for o in otm]) * 100
        keep = (k > spot * 0.5) & (k < spot * 1.8)
        k, v = k[keep], v[keep]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=k, y=v, mode="lines+markers", name="Market smile (OTM mark IV)", line=dict(color=COL["actual"], width=2.5),
                                 marker=dict(size=6), hovertemplate="K %{x:,.2f}<br>IV %{y:.2f}<extra></extra>"))
        kk = np.linspace(k.min(), k.max(), 80)
        for (name, fn), c in zip(betas.items(), RR_COLORS):
            fig.add_trace(go.Scatter(x=kk, y=be.backbone_vol(row["ATM"], kk, spot, fn(dte)), mode="lines",
                                     name=f"Backbone: {name} (beta {fn(dte):.2f})", line=dict(color=c, width=2, dash="dash"),
                                     hovertemplate=f"{name} %{{y:.2f}}<extra></extra>"))
        for x_, lab in ((spot, "spot"), (spot * row["Call strike / spot"], "25d call"), (spot * row["Put strike / spot"], "25d put")):
            fig.add_vline(x=x_, line_dash="dot", line_color="#9aa4b2", annotation_text=lab, annotation_position="top")
        fig.update_layout(**PLOTLY_LAYOUT, height=H["rr_smile"], hovermode="x unified",
                          title=f"{asset}: {dte}-day smile vs base-effect backbone sigma(K) = sigma_ATM × (K/S)^(beta − 1)",
                          xaxis_title="Strike (USD)", yaxis_title="Implied vol (vol pts)", legend=dict(orientation="h", y=-0.15))
        return fig


    def fig_rr_scatter(df: pd.DataFrame, asset: str, tenor: int, lookback: int) -> go.Figure | None:
        if len(df) < 10:
            return None
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                            subplot_titles=(f"vs trailing {lookback}d spot return (corr {df['resid'].corr(df['spot_ret']):+.2f})",
                                            f"vs trailing {lookback}d DVOL change (corr {df['resid'].corr(df['dvol_chg']):+.2f})"))
        for i, (col, lab) in enumerate((("spot_ret", "Spot return (%)"), ("dvol_chg", "DVOL change (pts)")), start=1):
            x, y = df[col].to_numpy(), df["resid"].to_numpy()
            fig.add_trace(go.Scatter(x=x, y=y, mode="markers", showlegend=False, text=df.index.strftime("%d %b %Y"),
                                     marker=dict(size=8, color=np.arange(len(x)), colorscale="Viridis", opacity=0.8),
                                     hovertemplate="%{text}<br>x %{x:+.2f}<br>residual %{y:+.2f}<extra></extra>"), row=1, col=i)
            b = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 20)
            fig.add_trace(go.Scatter(x=xs, y=np.polyval(b, xs), mode="lines", showlegend=False, line=dict(color=COL["accent"], width=2),
                                     hoverinfo="skip"), row=1, col=i)
            fig.update_xaxes(title_text=lab, row=1, col=i)
        fig.update_yaxes(title_text=f"{tenor}d RR residual (vol pts)", row=1, col=1)
        fig.update_layout(**PLOTLY_LAYOUT, height=H["rr_scatter"],
                          title=f"{asset}: what moves the {tenor}d RR residual (daily, colour = time, darker = older)")
        fig.update_layout(margin=dict(l=40, r=20, t=100, b=40))
        return fig


    def rr_table(t: pd.DataFrame, beta_name: str) -> "pd.io.formats.style.Styler":
        names = _rr_names(t)
        cols = ["DTE", "ATM", "25d call", "25d put", "Market RR"] + [f"Backbone RR | {n}" for n in names] + [f"Residual | {n}" for n in names]
        out = t[cols].copy()
        out["Read"] = t[f"Residual | {beta_name}"].map(be.rr_read)
        fmt = {c: "{:.2f}" for c in cols if c != "DTE"}
        return out.style.format(fmt)


    def render_rr(asset: str, res: dict, rr: dict | None) -> None:
        st.subheader("Risk reversals vs the base-effect backbone")
        if not rr or not rr.get("vols", {}).get("atm"):
            st.info(f"Live Deribit option chain unavailable for {asset} right now"
                    + (f" ({rr['error']})" if rr and rr.get("error") else "") + ".")
            return
        betas = be.rr_betas(res)
        t = be.live_rr_table(rr["vols"], betas)
        if t.empty:
            st.info("No expiries with ATM and 25-delta vols right now.")
            return
        names = list(betas)
        c1, c2 = st.columns(2)
        with c1:
            beta_name = st.selectbox("Backbone for the read / history", names, index=names.index(RR_DEFAULT_BETA),
                                     key=f"rr_beta_{asset}", help="Horizon beta interpolates the h-day-change betas to each expiry.")
        with c2:
            dtes = list(t["DTE"])
            exp = st.selectbox("Expiry for the smile chart", dtes, index=int(np.argmin([abs(d - 30) for d in dtes])),
                               format_func=lambda d: f"{d} days", key=f"rr_exp_{asset}")
        ref = t.iloc[int(np.argmin([abs(d - 30) for d in t["DTE"]]))]
        mk, bb, rs = ref["Market RR"], ref[f"Backbone RR | {beta_name}"], ref[f"Residual | {beta_name}"]
        share = bb / mk * 100 if mk else float("nan")
        st.markdown(f"**Read ({int(ref['DTE'])}-day expiry, {beta_name}, beta {ref[f'beta | {beta_name}']:.2f}):** market 25d RR "
                    f"**{mk:+.2f}** vs backbone **{bb:+.2f}**, residual **{rs:+.2f}** vol pts → **{be.rr_read(rs)}**. "
                    f"The base effect accounts for {share:.2f}% of the skew; the rest is the extra put premium "
                    "(spot-vol correlation / crash premium in the report's SABR split).")
        _show(fig_rr_term(t, asset), f"be_rr_term_{asset}")
        _show(fig_rr_resid(t, asset), f"be_rr_resid_{asset}")
        st.dataframe(rr_table(t, beta_name), hide_index=True, width="stretch", height=_height(len(t)))
        st.caption("Backbone RR: 25-delta call and put strikes from each wing's own market vol (r = 0, spot delta, as in the "
                   "rest of the app), priced on sigma(K) = sigma_ATM × (K/S)^(beta − 1). Market RR = 25d call IV − 25d put IV. "
                   f"Live Deribit chain (cached up to 2 minutes). Read: residual ≤ −2 puts rich, ≥ +2 puts cheap.")
        fig = fig_rr_smile(rr.get("chain") or {}, rr.get("spot") or float(res["frame"]["spot"].iloc[-1]), int(exp),
                           t[t["DTE"] == exp].iloc[0], betas, asset)
        _show(fig, f"be_rr_smile_{asset}")
        snaps = rr.get("snaps")
        if snaps is None or snaps.empty:
            st.info("No recorded surface snapshots available for the RR history.")
            return
        h = be.rr_history(snaps, betas)
        if h.empty:
            st.info("Recorded snapshots have no ATM / 25-delta columns.")
            return
        _show(fig_rr_hist(h, res["frame"], beta_name, asset), f"be_rr_hist_{asset}")
        hd = be.daily_last(h)
        col = f"res_30|{beta_name}"
        if col in hd:
            df = be.rr_driver_frame(hd, res["frame"], col, 7)
            _show(fig_rr_scatter(df, asset, 30, 7), f"be_rr_scatter_{asset}")
            st.caption(f"History: {len(h):,} recorded snapshots, {h.index.min():%d %b %Y} – {h.index.max():%d %b %Y %H:%M} UTC "
                       f"(constant 7/30/90-day tenors from the GitHub Actions surface recorder). Scatter: last snapshot each UTC "
                       f"day ({len(df)} days) against the Deribit perp and DVOL daily closes.")


    # ============================================================================
    # TABLES
    # ============================================================================

    def stats_table(res: dict) -> pd.DataFrame:
        t = res["stats"].drop(columns=["model"])
        t = t[["Horizon"] + [c for c in t.columns if c != "Horizon"]].copy()
        for c in t.columns:
            if c not in ("Horizon", "Model", "Forecasts"):
                t[c] = t[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
        t["Forecasts"] = t["Forecasts"].map(lambda v: f"{v:,}")
        return t


    def _height(n_rows: int) -> int:
        return 38 + 35 * n_rows


    def grid_table(res: dict) -> "pd.io.formats.style.Styler":
        g = res["grid"]
        t = pd.DataFrame({
            "Spot move": g["move_pct"].map(lambda v: f"{v:+.0f}%"),
            "Spot (USD)": g["spot"],
            f"Settle ({_anchor(res)})": g["fitted"], "10%": g["q10"], "25%": g["q25"], "Median": g["q50"], "75%": g["q75"], "90%": g["q90"],
            f"Note beta {be.PAPER_BETA:.2f}": g["paper"], "Constant $ vol": g["const_dollar"],
            "Dollar vol at fitted (USD)": g["dollar_vol"],
        })
        for x_ in be.SHOCKS:
            c = f"shock_{int(round(x_ * 100))}"
            if c in g:
                t[f"Scenario +{x_:.0%} $-vol shock"] = g[c]
        fmt = {c: "{:.2f}" for c in t.columns if c != "Spot move"}
        fmt["Spot (USD)"] = "{:,.2f}"
        fmt["Dollar vol at fitted (USD)"] = "{:,.2f}"
        return t.style.format(fmt)


    def decomp_table(res: dict) -> pd.DataFrame:
        t = res["decomp_table"]
        return pd.DataFrame({
            "Window": t["h"].map(lambda h: f"{h}d"),
            "Dates": [f"{a:%d %b %Y} → {b:%d %b %Y}" for a, b in zip(t["start"], t["end"])],
            "Spot": [f"{a:,.2f} → {b:,.2f} ({(b / a - 1) * 100:+.2f}%)" for a, b in zip(t["spot1"], t["spot2"])],
            "DVOL": [f"{a:.2f} → {b:.2f} ({b - a:+.2f})" for a, b in zip(t["iv1"], t["iv2"])],
            "Dollar vol": [f"{a:,.2f} → {b:,.2f} ({(b / a - 1) * 100:+.2f}%)" for a, b in zip(t["dv1"], t["dv2"])],
            "Total log chg": t["total_log"].map("{:+.2f}".format),
            "Base effect ln(S1/S2)": t["base_log"].map("{:+.2f}".format),
            "Dollar-vol ln(D2/D1)": t["dollar_log"].map("{:+.2f}".format),
            "Base effect (pts)": t["base_pts"].map("{:+.2f}".format),
            "Dollar-vol (pts)": t["dollar_pts"].map("{:+.2f}".format),
            "Driver": t["driver"],
        })


    def horizon_beta_table(res: dict) -> pd.DataFrame:
        t = res["horizon_betas"].copy()
        for c in ("beta", "SE", "beta (spot down only)", "SE (down)"):
            t[c] = t[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
        t["Obs"] = t["Obs"].map(lambda v: f"{v:,}")
        return t


    def annual_table(res: dict) -> pd.DataFrame:
        t = res["annual"].copy()
        t["Year"] = t["Year"].astype(str)
        for c in t.columns:
            if c not in ("Year", "Days"):
                t[c] = t[c].map(lambda v: "—" if pd.isna(v) else f"{v:,.2f}")
        return t


    def projections_table(res: dict) -> "pd.io.formats.style.Styler":
        t = res["projections"].rename(columns={"beta 0.65": "beta 0.65 (note)",
                                               "Fitted beta": f"Fitted beta {res['beta_now']:.2f}"})
        fmt = {c: "{:.2f}" for c in t.columns if c.startswith(("beta", "Fitted"))}
        fmt["Spot"] = "{:,.2f}"
        fmt["$ vol at fitted"] = "{:,.2f}"
        return t.style.format(fmt)


    def yearly_table(res: dict) -> "pd.io.formats.style.Styler":
        t = res["yearly"]
        fmt = {c: "{:.2f}" for c in t.columns if c not in ("Year", "Days")}
        fmt["Avg spot"] = "{:,.2f}"
        fmt["Avg dollar vol"] = "{:,.2f}"
        return t.style.format(fmt)


    # ============================================================================
    # PAGE
    # ============================================================================

    def render_method(horizon: int) -> None:
        with st.expander("📖 Method (the note's base effect, and how it is tested here)", expanded=False):
            st.markdown(f"""
    **Source.** AQC Research, *The Base Effect in Bitcoin Vol: Why DVOL Jumped 11 Points While Dollar Risk Didn't Move* (30 Nov 2026).

    **Dollar vol.** DVOL × spot ÷ 100, in USD per root-year. If dollar swings stay the same size while spot falls,
    percentage vol rises purely because the denominator is smaller. That mechanical lift is the **base effect**.

    **Elasticity (beta).** log(dollar vol) = a + beta × log(spot), so percentage vol scales as spot^(beta − 1).
    beta = 0 means constant dollar vol (pure base effect); beta = 1 means constant percentage vol (no base effect).
    The note finds beta ≈ 0.62 (SE 0.10) on ten annual realized-vol regimes and uses **{be.PAPER_BETA:.2f}** as its central value.

    **Vol grid.** Anchored at today: vol(S) = DVOL_now × (S ÷ S_now)^(beta − 1). The note's own grid
    (anchored at $60k and 52.2) is reproduced exactly by this formula.

    **What is tested here.** Daily Deribit DVOL closes and Deribit perpetual daily closes since Mar 2021 (real data only).
    beta is fitted on the whole history (OLS on logs, Newey-West standard error) and on a trailing {be.ROLL_DAYS}-day window.
    In the **walk-forward test** each origin day t uses a beta estimated only on data up to t (first {be.MIN_FIT_DAYS} days are
    the warm-up) and forecasts DVOL h days later from where spot actually went:
    DVOL_t × (S_t+h ÷ S_t)^(beta_t − 1). That is compared with the note's beta {be.PAPER_BETA:.2f}, constant dollar vol and no base effect
    (DVOL unchanged). OOS R² is the cut in mean squared log error against no base effect; positive = better.
    The forecast bands are the 10/25/50/75/90th percentiles of the selected model's out-of-sample log errors at the chosen
    horizon ({horizon} days), over the selected evaluation window. Over the full history the fitted beta tests best for BTC;
    over the last 12 months the note's beta {be.PAPER_BETA:.2f} (and at 7–30 days constant dollar vol) has done better, so
    switch the model and window to compare.

    **Further reading.** Gemini Deep Research report, *The Base Effect and Lognormality in Bitcoin Volatility: Normal vs.
    Lognormal Scaling Across Spot Regimes (2017–2026)*. It informed the base-effect / dollar-vol split, the annual-regime CEV
    fit, horizon-dependent beta, rolling spot-vol correlation, the dollar-vol shock scenarios and the fixed-level projections.
    Every number on this page is computed from our own data, not taken from the report.

    **Decomposition.** Because DVOL = dollar vol ÷ spot, ln(DVOL2/DVOL1) = ln(S1/S2) + ln(D2/D1) exactly: the first term is the
    pure base effect (what constant dollar vol gives), the second the genuine change in dollar vol.

    **Risk reversals vs backbone.** If the smile only reflected the base effect, a strike K would trade at
    sigma_ATM × (K/S)^(beta − 1), so a 25-delta RR of call minus put follows from beta alone (the "backbone RR").
    Market RR minus backbone RR is the extra put premium: the spot-vol correlation / crash-premium part of skew in the
    report's SABR split. History uses the recorded 15-minute surface snapshots (since Aug 2026).

    **Reading the bands.** The grid is conditional: *if* spot is at that level in {horizon} days, this is where DVOL has tended to settle.
    It is not a forecast of spot. Overlapping windows mean the forecasts are not independent; treat the stats as indicative.
    """)


    def render_asset(asset: str, res: dict) -> None:
        st.header(ASSET_NAMES.get(asset, asset))
        f, fit, dec, h = res["frame"], res["fit"], res["decomp"], res["horizon"]
        last = f.iloc[-1]
        c = st.columns(5)
        c[0].metric("Spot", _money(last["spot"]), delta=f"{dec['spot_move_pct']:+.2f}% ({h}d)")
        c[1].metric("DVOL", f"{last['iv']:.2f}", delta=f"{dec['total']:+.2f} pts ({h}d)", delta_color="inverse")
        c[2].metric("Dollar vol", _money(last["dollar_vol"]), delta=f"{dec['dv_move_pct']:+.2f}% ({h}d)", delta_color="inverse",
                    help="DVOL × spot ÷ 100, USD per root-year")
        c[3].metric("Fitted beta", f"{fit['beta']:.2f}", delta=f"SE {fit['beta_se']:.2f} · R² {fit['r2']:.2f}", delta_color="off",
                    help=f"OLS of log dollar vol on log spot, {fit['n']:,} daily closes, Newey-West SE")
        c[4].metric(f"Rolling {be.ROLL_DAYS}d beta", f"{res['rolling_beta'].iloc[-1]:.2f}")

        st.markdown(f"**Current reading ({dec['start']:%d %b} → {dec['end']:%d %b %Y}, {h} days):** DVOL moved "
                    f"**{dec['total']:+.2f}** pts as spot moved **{dec['spot_move_pct']:+.2f}%**. "
                    f"The base effect ({_anchor(res)}) explains **{dec['mechanical']:+.2f}** pts "
                    f"(expected {dec['expected']:.2f}); the residual is **{dec['residual']:+.2f}** pts. "
                    f"Under constant dollar vol (beta 0) DVOL would be {dec['const_dollar_expected']:.2f}; dollar vol itself moved "
                    f"**{dec['dv_move_pct']:+.2f}%** ({_md_money(dec['dv0'])} → {_md_money(dec['dv1'])}).")
        (st.error if res["verdict"].startswith("New risk") else st.warning if res["verdict"].startswith(("Contraction", "Mostly"))
         else st.success)(f"**{res['verdict'].split(':')[0]}.** {res['verdict'].split(':', 1)[1].strip()}")
        st.caption(f"Data {res['start']:%d %b %Y} – {res['as_of']:%d %b %Y} (UTC daily closes) · source: {res['source']}.")
        st.markdown("**Base effect vs genuine dollar-vol change, latest windows** "
                    "(exact log split: ln(DVOL2/DVOL1) = ln(S1/S2) + ln(D2/D1))")
        st.dataframe(decomp_table(res), hide_index=True, width="stretch")

        st.subheader("Empirical tracking")
        _show(fig_history(res, asset), f"be_hist_{asset}")
        _show(fig_decomp(res, asset), f"be_decomp_{asset}")
        l, r = st.columns(2)
        with l:
            _show(fig_scatter(res, asset), f"be_scatter_{asset}")
        with r:
            _show(fig_beta(res, asset), f"be_beta_{asset}")
        _show(fig_tracking(res, asset), f"be_track_{asset}")
        _show(fig_residual(res, asset), f"be_resid_{asset}")
        st.markdown(f"**Out-of-sample performance (walk-forward, all horizons, {_window(res)})**")
        st.dataframe(stats_table(res), hide_index=True, width="stretch", height=_height(len(res["stats"])))
        best = res["stats"].loc[res["stats"].groupby("Horizon", sort=False)["RMSE (vol pts)"].idxmin()]
        st.caption("Lowest RMSE: " + " · ".join(f"{r.Horizon} {r.Model} ({r._3:.2f} pts)" for r in best.itertuples())
                   + ". Bands, residuals and the reading use the selected forecast model.")
        st.markdown("**By calendar year** (spot-vol corr = daily log spot return vs daily log DVOL change)")
        st.dataframe(yearly_table(res), hide_index=True, width="stretch")
        _show(fig_corr(res, asset), f"be_corr_{asset}")

        st.subheader("Beta by horizon and across annual regimes")
        _show(fig_horizon_beta(res, asset), f"be_hbeta_{asset}")
        st.dataframe(horizon_beta_table(res), hide_index=True, width="stretch")
        st.caption("Local beta: h-day change in log implied dollar vol regressed on h-day change in log spot (overlapping windows, "
                   "Newey-West SE). 'Spot down only' keeps windows where spot fell. Multi-year: daily levels. "
                   "Annual regimes: one point per calendar year (realized dollar vol vs mean spot).")
        _show(fig_annual(res, asset), f"be_annual_{asset}")
        af, af17, afi = res["annual_fit"], res.get("annual_fit_2017") or {}, res.get("annual_fit_implied") or {}
        parts = [f"all years ({af['label']}): beta **{af['beta']:.2f} ± {af['se']:.2f}**, R² {af['r2']:.2f}, "
                 f"t vs beta 0 = {af['t0']:.2f}, t vs beta 1 = {af['t1']:.2f}"] if np.isfinite(af.get("beta", np.nan)) else []
        if af17.get("label") and af17["label"] != af.get("label") and np.isfinite(af17.get("beta", np.nan)):
            parts.append(f"2017 onward ({af17['label']}): **{af17['beta']:.2f} ± {af17['se']:.2f}**, R² {af17['r2']:.2f}")
        if np.isfinite(afi.get("beta", np.nan)):
            parts.append(f"implied dollar vol ({afi['label']}): {afi['beta']:.2f} ± {afi['se']:.2f}")
        if parts:
            st.markdown("**Annual-regime CEV fit (our data):** " + "; ".join(parts) + ".")
        st.dataframe(annual_table(res), hide_index=True, width="stretch", height=_height(len(res["annual"])))
        st.caption(f"Realized dollar vol = SD(daily $ change) × √365; realized % vol = SD(daily log return) × √365, consecutive "
                   f"days only. Source: {res.get('annual_source', 'Deribit perpetual daily closes')}. The current year is year to date.")

        st.subheader(f"Forecast: where DVOL should settle by spot level ({h} days)")
        _show(fig_grid(res, asset), f"be_grid_{asset}")
        st.dataframe(grid_table(res), hide_index=True, width="stretch", height=_height(len(res["grid"])))
        st.caption(f"Settle = DVOL_now × (S ÷ S_now)^(beta − 1) with beta {res['beta']:.2f} ({be.MODELS[res['model']]}); percentile "
                   f"columns apply that model's out-of-sample {h}-day log-error percentiles ({_window(res)}) to it. "
                   "Note beta and constant-dollar columns follow the note's grid. **Scenario columns/lines are not forecasts:** "
                   "they apply a +25% / +50% liquidation-style dollar-vol shock on top of the settle path (% vol × 1.25 / × 1.50).")
        st.markdown("**Projections at fixed spot levels** (anchored at today's spot and DVOL; closest year = the year in our "
                    "DVOL history whose average spot is nearest that level, for reference)")
        st.dataframe(projections_table(res), hide_index=True, width="stretch")
        render_rr(asset, res, res.get("rr"))
        st.markdown("---")


    def main() -> None:
        st.title("➗ Base Effect: Spot Denominator vs New Vol")
        st.caption("How much of a DVOL move is just the spot denominator (constant dollar risk on a smaller price), "
                   "tracked on Deribit history, with where vol should settle across spot levels.")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            asset_sel = st.radio("Asset", ["Both"] + be.ASSETS, horizontal=True)
        with c2:
            horizon = st.selectbox("Horizon", list(be.HORIZONS), index=list(be.HORIZONS).index(be.DEFAULT_HORIZON),
                                   format_func=lambda d: f"{d} days")
        with c3:
            model = st.selectbox("Forecast model", list(be.ANCHOR_MODELS), format_func=lambda k: be.MODELS[k],
                                 help="beta used for the settle grid, the residuals and the reading. Bands come from "
                                      "this model's own out-of-sample errors.")
        with c4:
            window = st.selectbox("Evaluation window", list(be.EVAL_WINDOWS), index=list(be.EVAL_WINDOWS).index(be.DEFAULT_EVAL),
                                  help="Which out-of-sample forecasts the stats and bands use (by target date). "
                                       "beta itself is always estimated walk-forward on all data up to each day.")
        st.caption(f"📅 Page loaded {fx_style.local_now():%d %b %Y %H:%M} SGT. Data cached for up to 1 hour.")
        render_method(horizon)

        assets = be.ASSETS if asset_sel == "Both" else [asset_sel]
        results = {}
        with st.spinner("Loading DVOL and spot, running the walk-forward test…"):
            for a in assets:
                try:
                    results[a] = be.view(be.cached_analysis(a), int(horizon), model, be.EVAL_WINDOWS[window])
                    try:
                        results[a]["rr"] = be.cached_rr_inputs(a)
                    except Exception as exc:
                        results[a]["rr"] = {"vols": {}, "error": type(exc).__name__}
                except Exception as exc:
                    st.error(f"❌ {a}: could not build the base-effect model ({exc}).")
        if results:
            st.dataframe(pd.DataFrame([{
                "Asset": a, "Spot": _money(r["frame"]["spot"].iloc[-1]), "DVOL": f"{r['frame']['iv'].iloc[-1]:.2f}",
                "Dollar vol": _money(r["frame"]["dollar_vol"].iloc[-1]), "Fitted beta": f"{r['fit']['beta']:.2f}",
                "Model beta": f"{r['beta']:.2f}",
                f"{horizon}d DVOL move": f"{r['decomp']['total']:+.2f}", "Base effect part": f"{r['decomp']['mechanical']:+.2f}",
                "Residual": f"{r['decomp']['residual']:+.2f}", "Reading": r["verdict"].split(":")[0],
                "As of": f"{r['as_of']:%d %b %Y}",
            } for a, r in results.items()]), hide_index=True, width="stretch")
            st.markdown("---")
            for a, r in results.items():
                render_asset(a, r)

        with st.sidebar:
            cache_lib.render_refresh_button(help="Clear cache, refetch DVOL / spot and rerun the walk-forward test.")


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
