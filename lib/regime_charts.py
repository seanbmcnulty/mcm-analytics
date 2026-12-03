"""Chart builders for the restored Regime Identifier dashboard.

These are the pre-30 Nov 2026 charts, adapted to the page's current bimodal
(Low / High) implied-vol regime: a 2-state Markov model on Deribit DVOL
(lib/vol_regime.py). There is no middle / Moderate state. Thresholds and
state labels come from that model, not from the old 30d-RV bands.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import regime
from lib import vol_regime as vr
from lib.constants import PLOTLY_LAYOUT, ASSET_COLORS


# Match pages/07_Regime_Identifier.py (implied-vol section).
REGIME_COLORS = {"Low": "#4CAF50", "High": "#F44336"}
REGIME_FILL = {"Low": "rgba(76,175,80,0.18)", "High": "rgba(244,67,54,0.18)"}
BIMODAL_REGIMES = ("Low", "High")
# How many completed-or-current spells the horizontal history timeline shows.
TIMELINE_LAST_N = 20
CALIBRATION_HORIZON_DAYS = 3


def _date_index(idx) -> pd.DatetimeIndex:
    out = pd.DatetimeIndex(idx)
    if getattr(out, "tz", None) is not None:
        out = out.tz_convert("UTC").tz_localize(None)
    return out.normalize()


def apply_bimodal_regimes(df: pd.DataFrame, res: dict) -> pd.DataFrame:
    """Stamp the Markov Low/High labels, P(high) and DVOL onto a perp frame.

    Dates are aligned on the UTC calendar day so 08:00 Deribit daily bars
    match the normalised DVOL index. Rows before the fit window are dropped.
    """
    out = df.copy()
    states = res["states"]
    labels = pd.Series(np.where(np.asarray(states) == 1, "High", "Low"),
                       index=_date_index(states.index))
    p_high = res["p_high"].copy()
    p_high.index = _date_index(p_high.index)
    iv = res["iv"].copy()
    iv.index = _date_index(iv.index)
    days = _date_index(out.index)
    out["regime"] = labels.reindex(days).values
    out["p_high"] = p_high.reindex(days).values
    out["dvol"] = iv.reindex(days).values
    out = out[out["regime"].isin(BIMODAL_REGIMES)].copy()
    out.attrs["threshold"] = float(res["threshold"])
    out.attrs["source"] = df.attrs.get("source") or res.get("source")
    return out


def shade_regimes(fig: go.Figure, df: pd.DataFrame, regime_col: str = "regime") -> None:
    """Vertical Low (green) / High (red) bands. No middle state."""
    if regime_col not in df.columns or df.empty:
        return
    d = df[df[regime_col].isin(BIMODAL_REGIMES)]
    if d.empty:
        return
    changes = d[d[regime_col] != d[regime_col].shift(1)].index
    prev_idx = d.index[0]
    for change_idx in changes:
        r = d.loc[prev_idx, regime_col]
        fig.add_vrect(x0=prev_idx, x1=change_idx, fillcolor=REGIME_FILL.get(r, "rgba(154,164,178,0.15)"),
                      layer="below", line_width=0)
        prev_idx = change_idx
    final = d[regime_col].iloc[-1]
    fig.add_vrect(x0=prev_idx, x1=d.index[-1], fillcolor=REGIME_FILL.get(final, "rgba(154,164,178,0.15)"),
                  layer="below", line_width=0)


def bimodal_transition_outcomes(df: pd.DataFrame, horizon: int = CALIBRATION_HORIZON_DAYS
                                ) -> tuple[list, list]:
    """(to_high, to_low) records of (probability 0-100, happened 0/1).

    On a Low day, the probability is P(high) and the outcome is whether the
    state became High within ``horizon`` days. On a High day, the probability
    is 1-P(high) (return to Low) and the outcome is whether it became Low.
    """
    if "regime" not in df.columns or "p_high" not in df.columns or len(df) <= horizon:
        return [], []
    d = df.dropna(subset=["regime", "p_high"]).copy()
    to_high, to_low = [], []
    regimes = d["regime"].tolist()
    probs = d["p_high"].astype(float).tolist()
    for i in range(len(d) - horizon):
        future = regimes[i + 1:i + 1 + horizon]
        if not future:
            continue
        if regimes[i] == "Low":
            to_high.append((float(np.clip(probs[i] * 100, 0, 100)), int(any(r == "High" for r in future))))
        elif regimes[i] == "High":
            to_low.append((float(np.clip((1.0 - probs[i]) * 100, 0, 100)), int(any(r == "Low" for r in future))))
    return to_high, to_low


def build_bimodal_snapshot(asset: str, df: pd.DataFrame, res: dict, rv_window_days: int = 30) -> dict:
    """Perp indicators plus Markov Low/High labels, for the restored charts."""
    df = apply_bimodal_regimes(df, res)
    rv_col = f"rv_{rv_window_days}d" if f"rv_{rv_window_days}d" in df.columns else "rv_30d"
    current_rv = 0.0
    if rv_col in df.columns and len(df) and pd.notna(df[rv_col].iloc[-1]):
        current_rv = float(np.clip(np.nan_to_num(df[rv_col].iloc[-1], nan=0.0, posinf=200.0, neginf=0.0), 0.0, 200.0))
    shock_raw = regime.get_latest_shock_info(df, asset=asset)
    if isinstance(shock_raw, (tuple, list)) and len(shock_raw) >= 3 and shock_raw[0] is not None:
        shock_info = (shock_raw[0], shock_raw[1] if shock_raw[1] is not None else 0.0,
                      shock_raw[2] if shock_raw[2] is not None else 0)
    else:
        shock_info = (None, 0.0, 0)
    term_structure_slope = (
        df["term_structure_slope"].iloc[-1]
        if "term_structure_slope" in df.columns and len(df) and not pd.isna(df["term_structure_slope"].iloc[-1])
        else None
    )
    to_high, to_low = bimodal_transition_outcomes(df)
    duration_forecast = regime.forecast_regime_duration(df, res["current_regime"], res["days_in_regime"])
    rv_pct = np.nan
    if len(df) >= 60 and rv_col in df.columns:
        try:
            rv_pct = df[rv_col].rolling(min(252, len(df)), min_periods=60).apply(
                lambda x: (x.iloc[-1] >= x).mean() * 100 if len(x) else np.nan, raw=False
            ).iloc[-1]
        except Exception:
            rv_pct = np.nan
    return {
        "df": df,
        "rv_col": rv_col,
        "rv_window_days": rv_window_days,
        "current_rv": current_rv,
        "current_iv": float(res["current_iv"]),
        "threshold": float(res["threshold"]),
        "current_regime": res["current_regime"],
        "days_in_regime": int(res["days_in_regime"]),
        "p_high": float(res["current_p_high"]),
        "regime_since": res["regime_since"],
        "as_of": res["as_of"],
        "shock_info": shock_info,
        "term_structure_slope": term_structure_slope,
        "backtest_breakout": to_high,
        "backtest_rtl": to_low,
        "rv_percentile": rv_pct,
        "duration_forecast": duration_forecast,
        "source": df.attrs.get("source") or res.get("source"),
    }


def _format_duration_forecast(fc: dict | None) -> str:
    """One-line text rendering of regime.forecast_regime_duration()'s output,
    shared by the on-page caption and the Telegram summary so the wording
    stays consistent between the two."""
    if not fc:
        return ""
    if fc.get("n_spells", 0) < regime.MIN_SPELLS_FOR_DURATION_FORECAST:
        return f"⏳ Regime duration forecast: not enough completed {fc.get('n_spells', 0)}-spell history yet for this regime type."
    if fc.get("n_survivors", 0) == 0:
        return (f"⏳ Regime duration forecast: already longer than every one of the {fc['n_spells']} historical "
                f"spells of this type — treat as overdue to shift (median historical duration was "
                f"{fc['median_total_duration']:.0f}d).")
    return (f"⏳ Regime duration forecast: median {fc['median_remaining']:.0f} more day(s) "
            f"(range {fc['p25_remaining']:.0f}-{fc['p75_remaining']:.0f}d), "
            f"{fc['prob_ends_within_7d'] * 100:.0f}% chance it ends within 7 days "
            f"— based on {fc['n_survivors']} of {fc['n_spells']} historical spells that ran at least this long.")

def create_regime_gauge(value: float, current_regime: str, threshold: float, asset: str = "BTC") -> go.Figure:
    """Current DVOL against the fitted High threshold. Two bands only."""
    axis_max = float(np.ceil(max(threshold * 2, value * 1.25, 10) / 10) * 10)
    color = REGIME_COLORS.get(current_regime, "#9aa4b2")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        number={"valueformat": ".2f"},
        title={"text": f"{asset} DVOL vs High threshold ({threshold:.2f})<br>"
                       f"<span style='font-size:13px'>{current_regime} vol</span>",
               "font": {"size": 17}},
        delta={"reference": threshold, "valueformat": ".2f", "position": "top"},
        gauge={
            "axis": {"range": [0, axis_max], "tickwidth": 1},
            "bar": {"color": color},
            "borderwidth": 1,
            "steps": [
                {"range": [0, threshold], "color": "rgba(76,175,80,0.30)"},
                {"range": [threshold, axis_max], "color": "rgba(244,67,54,0.30)"},
            ],
            "threshold": {"line": {"color": "#fafafa", "width": 4}, "thickness": 0.8, "value": threshold},
        },
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=280)
    fig.update_layout(margin=dict(l=20, r=20, t=80, b=20))
    return fig


def create_days_in_regime_gauge(days_in_regime: int, current_regime: str, p_high: float | None = None) -> go.Figure:
    """Days in the current Low or High spell. Bar colour is the state; no middle band."""
    color = REGIME_COLORS.get(current_regime, "#9aa4b2")
    fig = go.Figure(go.Indicator(
        mode="number+gauge",
        value=days_in_regime,
        title={"text": f"Days in {current_regime} vol", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 90]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 45], "color": "rgba(76,175,80,0.20)"},
                {"range": [45, 90], "color": "rgba(244,67,54,0.20)"},
            ],
        },
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=250)
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20))
    return fig


def create_price_chart_with_regime(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    fig = go.Figure()
    shade_regimes(fig, df)
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], mode="lines", name=f"{asset} Price",
                              line=dict(color=ASSET_COLORS.get(asset, "#fafafa"), width=2),
                              hovertemplate="<b>%{x}</b><br>Price: $%{y:,.2f}<extra></extra>"))
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{asset} Price with Low / High vol regime overlay",
                       xaxis_title="Date", yaxis_title="Price (USD)", height=400, hovermode="x unified")
    return fig


def create_volatility_time_series(df: pd.DataFrame, asset: str = "BTC", rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure:
    if rv_col not in df.columns:
        rv_col, rv_window_days = "rv_30d", 30
    fig = go.Figure()
    shade_regimes(fig, df)
    fig.add_trace(go.Scatter(x=df.index, y=df[rv_col], mode="lines", name=f"{rv_window_days}-Day RV",
                              line=dict(color="#3790C7", width=2), fill="tozeroy", fillcolor="rgba(55,144,199,0.12)",
                              hovertemplate="<b>%{x}</b><br>Volatility: %{y:.2f}%<extra></extra>"))
    fig.update_layout(**PLOTLY_LAYOUT,
                       title=f"{rv_window_days}-Day realized vol ({asset}), shaded by implied-vol regime",
                       xaxis_title="Date", yaxis_title="Volatility (%)", height=400, hovermode="x unified")
    return fig


def create_regime_timeline(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    d = df
    periods, current_regime, start_date = [], None, None
    for date, row in d.iterrows():
        r = row["regime"]
        if r != current_regime:
            if current_regime is not None and start_date is not None:
                periods.append({"regime": current_regime, "start": start_date, "end": date, "duration": int((date - start_date).total_seconds() / 86400)})
            current_regime, start_date = r, date
    if current_regime is not None and start_date is not None:
        periods.append({"regime": current_regime, "start": start_date, "end": d.index[-1], "duration": int((d.index[-1] - start_date).total_seconds() / 86400)})
    if not periods:
        fig = go.Figure()
        fig.add_annotation(text="No regime data available", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fig.update_layout(**PLOTLY_LAYOUT, height=400)
        return fig
    fig = go.Figure()
    shown = periods[-TIMELINE_LAST_N:]
    for period in shown:
        color = REGIME_COLORS.get(period["regime"], "#9aa4b2")
        # Short spells are too thin for inside labels (a 1d bar is ~1/60 of the
        # axis when a 2-month spell is on the chart). Put those labels outside.
        textpos = "outside" if period["duration"] < 4 else "inside"
        fig.add_trace(go.Bar(x=[period["duration"]], y=[f"{period['start']:%Y-%m-%d} to {period['end']:%Y-%m-%d}"],
                              orientation="h", marker_color=color, name=period["regime"],
                              text=f"{period['duration']}d ({period['regime']})", textposition=textpos,
                              constraintext="none", cliponaxis=False, showlegend=False))
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Regime History Timeline (Last {TIMELINE_LAST_N} Periods)",
                       xaxis_title="Duration (Days)",
                       height=max(400, len(shown) * 40),
                       yaxis=dict(automargin=True, dtick=1))
    return fig

def create_volatility_distribution(df: pd.DataFrame, rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure:
    if rv_col not in df.columns:
        rv_col, rv_window_days = "rv_30d", 30
    fig = go.Figure()
    if "regime" in df.columns:
        for r in BIMODAL_REGIMES:
            vals = df.loc[df["regime"] == r, rv_col].dropna()
            if len(vals):
                fig.add_trace(go.Histogram(x=vals, nbinsx=40, name=f"{r} vol",
                                            marker_color=REGIME_COLORS[r], opacity=0.65))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(x=df[rv_col].dropna(), nbinsx=50, name="Volatility Distribution",
                                    marker_color="#3790C7", opacity=0.7))
    current_rv = df[rv_col].iloc[-1]
    fig.add_vline(x=current_rv, line_dash="dash", line_color="red", line_width=2,
                  annotation_text=f"Current: {current_rv:.1f}%", annotation_position="top")
    fig.add_vline(x=df[rv_col].dropna().quantile(0.5), line_dash="dot", line_color="#9aa4b2", annotation_text="Median")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Realized-vol distribution by implied-vol regime ({rv_window_days}-Day RV)",
                       xaxis_title="Volatility (%)", yaxis_title="Frequency", height=400)
    return fig


def create_shock_analysis(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    n_days = regime.SHOCK_VOLUME_SECTION_DAYS
    df_plot = df.iloc[-n_days:] if len(df) > n_days else df
    fig = go.Figure()
    shade_regimes(fig, df_plot)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["rv_30d"], mode="lines", name="30-Day Volatility", line=dict(color="#3790C7", width=2)))
    shocks = regime.detect_major_shocks(df_plot, asset=asset)
    for shock_date, shock_row in shocks.iterrows():
        fig.add_shape(type="line", x0=shock_date, x1=shock_date, y0=0, y1=1, yref="paper", line=dict(color="red", width=2, dash="dash"))
        vol_at_shock = df_plot.loc[shock_date, "rv_30d"] if shock_date in df_plot.index else df_plot["rv_30d"].max()
        fig.add_annotation(x=shock_date, y=vol_at_shock, text=f"Shock: {shock_row['shock_magnitude']:.1f}%", showarrow=True,
                            arrowhead=2, bgcolor="red", font=dict(color="white", size=10), yshift=20)
    shock_pct = regime.SHOCK_THRESHOLDS_PCT.get(asset, 4.0)
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Volatility Shocks & Persistence ({asset}) — Last 3 Months",
                       xaxis_title="Date", yaxis_title="Volatility (%)", height=400, hovermode="x unified")
    return fig, shock_pct

def create_volume_squeeze_chart(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    d = regime.detect_squeeze_periods(df, asset=asset) if "is_squeeze" not in df.columns else df
    n_days = regime.SHOCK_VOLUME_SECTION_DAYS
    df_plot = d.iloc[-n_days:] if len(d) > n_days else d
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df_plot.index, y=df_plot["volume"], name="Daily Volume", marker_color="rgba(55,144,199,0.5)"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["volume_30d_avg"], mode="lines", name="30-Day Avg Volume", line=dict(color="#3790C7", width=2)), secondary_y=False)
    squeeze_periods = df_plot[df_plot["is_squeeze"]]
    if len(squeeze_periods) > 0:
        fig.add_trace(go.Scatter(x=squeeze_periods.index, y=squeeze_periods["volume"], mode="markers", name="Squeeze Alert",
                                  marker=dict(color="red", size=9, symbol="triangle-down")), secondary_y=False)
    fig.add_trace(go.Scatter(x=df_plot.index, y=df_plot["close"], mode="lines", name=f"{asset} Price", line=dict(color="#9aa4b2", width=1, dash="dot")), secondary_y=True)
    fig.update_yaxes(title_text="Volume", secondary_y=False)
    fig.update_yaxes(title_text="Price (USD)", secondary_y=True)
    squeeze_pct = int(regime.SQUEEZE_THRESHOLDS.get(asset, 0.5) * 100)
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Volume & Squeeze ({asset}) — Last 3 Months", height=400, hovermode="x unified")
    return fig, squeeze_pct

def create_comparative_volatility(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    shade_regimes(fig, df)
    fig.add_trace(go.Scatter(x=df.index, y=df["rv_7d"], mode="lines", name="7-Day RV", line=dict(color="#9ecae1", width=1)))
    fig.add_trace(go.Scatter(x=df.index, y=df["rv_30d"], mode="lines", name="30-Day RV", line=dict(color="#3790C7", width=2)))
    fig.add_trace(go.Scatter(x=df.index, y=df["rv_90d"], mode="lines", name="90-Day RV", line=dict(color="#08306b", width=1)))
    fig.update_layout(**PLOTLY_LAYOUT, title="Comparative Volatility Metrics", xaxis_title="Date", yaxis_title="Volatility (%)", height=400, hovermode="x unified")
    return fig

def create_regime_statistics(df: pd.DataFrame, asset: str = "BTC", rv_col: str = "rv_30d") -> go.Figure:
    if rv_col not in df.columns:
        rv_col = "rv_30d"
    d = df
    fig = go.Figure()
    for r in BIMODAL_REGIMES:
        data = d[d["regime"] == r][rv_col].dropna()
        if len(data) > 0:
            fig.add_trace(go.Box(y=data, name=r, boxmean="sd", marker_color=REGIME_COLORS.get(r, "#9aa4b2")))
    fig.update_layout(**PLOTLY_LAYOUT, title="Volatility Statistics by Regime", yaxis_title="Volatility (%)", height=400)
    return fig

def create_return_distribution_by_regime(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    d = df
    fig = go.Figure()
    for r in BIMODAL_REGIMES:
        returns = d[d["regime"] == r]["log_returns"].dropna()
        if len(returns) > 0:
            fig.add_trace(go.Histogram(x=returns * 100, name=r, opacity=0.65, nbinsx=50, marker_color=REGIME_COLORS.get(r, "#9aa4b2")))
    fig.update_layout(**PLOTLY_LAYOUT, title="Return Distribution by Regime", xaxis_title="Daily Return (%)", yaxis_title="Frequency", height=400, barmode="overlay")
    return fig

def create_regime_transition_matrix(df: pd.DataFrame, asset: str = "BTC") -> go.Figure:
    d = df
    transitions = [(d["regime"].iloc[i], d["regime"].iloc[i + 1]) for i in range(len(d) - 1) if d["regime"].iloc[i] != d["regime"].iloc[i + 1]]
    regimes = list(BIMODAL_REGIMES)
    matrix = np.zeros((2, 2))
    for from_r, to_r in transitions:
        if from_r in regimes and to_r in regimes:
            matrix[regimes.index(from_r)][regimes.index(to_r)] += 1
    fig = go.Figure(data=go.Heatmap(z=matrix, x=regimes, y=regimes, colorscale="Blues", text=matrix.astype(int),
                                     texttemplate="%{text}", textfont={"size": 14}, colorbar=dict(title="Count")))
    fig.update_layout(**PLOTLY_LAYOUT, title="Regime Transition Matrix", xaxis_title="To Regime", yaxis_title="From Regime", height=400)
    return fig

def create_garch_indicators_chart(df: pd.DataFrame, rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure | None:
    if "garch_conditional_vol" not in df.columns:
        return None
    if rv_col not in df.columns:
        rv_col, rv_window_days = "rv_30d", 30
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["garch_conditional_vol"], mode="lines", name="GARCH Conditional Vol", line=dict(color="#9c27b0", width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df[rv_col], mode="lines", name=f"{rv_window_days}-Day Realized Vol", line=dict(color="#3790C7", width=1, dash="dot"), opacity=0.7), secondary_y=False)
    if "garch_persistence" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["garch_persistence"], mode="lines", name="GARCH Persistence", line=dict(color="red", width=2)), secondary_y=True)
        fig.add_hline(y=0.95, line_dash="dash", line_color="red", annotation_text="High Persistence (0.95)", secondary_y=True)
    fig.update_yaxes(title_text="Volatility (%)", secondary_y=False)
    fig.update_yaxes(title_text="Persistence", secondary_y=True, range=[0, 1])
    fig.update_layout(**PLOTLY_LAYOUT, title="GARCH Model Indicators", height=400, hovermode="x unified")
    return fig

def create_volatility_term_structure_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    windows = [7, 14, 30, 60, 90]
    colors = ["#9ecae1", "#4292c6", "#2171b5", "#6a51a3", "#3f007d"]
    for window, color in zip(windows, colors):
        col = f"rv_{window}d"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines", name=f"{window}-Day RV",
                                      line=dict(color=color, width=2 if window == 30 else 1)), secondary_y=False)
    if "term_structure_slope" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["term_structure_slope"], mode="lines", name="Term Structure Slope", line=dict(color="red", width=2)), secondary_y=True)
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2", secondary_y=True)
    fig.update_yaxes(title_text="Volatility (%)", secondary_y=False)
    fig.update_yaxes(title_text="Slope (7d - 90d)", secondary_y=True)
    fig.update_layout(**PLOTLY_LAYOUT, title="Volatility Term Structure Analysis", height=400, hovermode="x unified")
    return fig

def create_compression_indicators_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, subplot_titles=("Compression Indicators", "Percentile Ranks"), vertical_spacing=0.15)
    if "bb_width" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_width"], mode="lines", name="Bollinger Band Width", line=dict(color="#3790C7", width=2)), row=1, col=1)
    if "atr_compression" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["atr_compression"] * 100, mode="lines", name="ATR Compression Ratio", line=dict(color="orange", width=2)), row=1, col=1)
    if "vol_percentile_rank" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["vol_percentile_rank"], mode="lines", name="Vol Percentile Rank", line=dict(color="#4CAF50", width=2), fill="tozeroy", fillcolor="rgba(76,175,80,0.12)"), row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#4CAF50", row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    if "range_compression" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["range_compression"], mode="lines", name="Price Range Compression", line=dict(color="#9c27b0", width=2)), row=2, col=1)
    fig.update_yaxes(title_text="Percentile Rank (%)", row=2, col=1, range=[0, 100])
    fig.update_layout(**PLOTLY_LAYOUT, title="Advanced Compression Indicators", height=600, hovermode="x unified")
    return fig

def create_early_warning_signals_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, subplot_titles=("Volatility Acceleration & Divergence", "Regime Transition Momentum"), vertical_spacing=0.15)
    if "vol_acceleration" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["vol_acceleration"], mode="lines", name="Volatility Acceleration", line=dict(color="red", width=2), fill="tozeroy", fillcolor="rgba(244,67,54,0.12)"), row=1, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2", row=1, col=1)
    if "cross_timeframe_divergence" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["cross_timeframe_divergence"], mode="lines", name="Cross-Timeframe Divergence", line=dict(color="#9c27b0", width=2)), row=1, col=1)
    if "regime_transition_momentum" in df.columns:
        fig.add_trace(go.Bar(x=df.index, y=df["regime_transition_momentum"], name="Regime Transitions (30d)", marker_color="orange", opacity=0.7), row=2, col=1)
    fig.update_layout(**PLOTLY_LAYOUT, title="Early Warning Signals for Regime Shifts", height=600, hovermode="x unified")
    return fig

def create_microstructure_indicators_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "volume_vol_correlation" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["volume_vol_correlation"], mode="lines", name="Volume-Vol Correlation", line=dict(color="#3790C7", width=2)), secondary_y=False)
        fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
    if "vol_of_vol" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["vol_of_vol"], mode="lines", name="Volatility of Volatility", line=dict(color="red", width=2)), secondary_y=True)
    if "range_compression" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["range_compression"], mode="lines", name="Range Compression %", line=dict(color="#4CAF50", width=1, dash="dot"), opacity=0.7), secondary_y=False)
    fig.update_yaxes(title_text="Correlation / Percentile", secondary_y=False, range=[-1, 1])
    fig.update_yaxes(title_text="Volatility of Volatility (%)", secondary_y=True)
    fig.update_layout(**PLOTLY_LAYOUT, title="Market Microstructure Indicators", height=400, hovermode="x unified")
    return fig

def create_cross_asset_volatility_chart(rv_frames: dict) -> go.Figure | None:
    frames = {k: v for k, v in rv_frames.items() if v is not None and not v.empty}
    if len(frames) < 2:
        return None
    common_idx = None
    for v in frames.values():
        common_idx = v.index if common_idx is None else common_idx.intersection(v.index)
    if common_idx is None or len(common_idx) < 30:
        return None
    fig = go.Figure()
    for sym, d in frames.items():
        s = d["rv_30d"].reindex(common_idx).ffill().dropna()
        if len(s) > 0:
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=f"{sym} 30d RV", line=dict(color=ASSET_COLORS.get(sym, "#9aa4b2"), width=2)))
    fig.update_layout(**PLOTLY_LAYOUT, title="Cross-Asset 30-Day Realized Volatility", xaxis_title="Date", yaxis_title="Volatility (%)", height=400, hovermode="x unified")
    return fig

def create_calibration_summary_chart(asset: str, breakout_recs, return_to_low_recs) -> go.Figure | None:
    """Reliability: when the model said 'X% chance', did it happen X% of the time?"""
    has_breakout = bool(breakout_recs) and len(breakout_recs) >= 10
    has_rtl = bool(return_to_low_recs) and len(return_to_low_recs) >= 10
    if not has_breakout and not has_rtl:
        return None
    bin_labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]
    subplot_titles = []
    if has_breakout:
        subplot_titles.append("When in Low vol: did it enter High?")
    if has_rtl:
        subplot_titles.append("When in High vol: did it return to Low?")
    n_cols = int(has_breakout) + int(has_rtl)
    fig = make_subplots(rows=1, cols=max(1, n_cols), subplot_titles=subplot_titles)
    col = 1
    for records in (breakout_recs, return_to_low_recs):
        if not records or len(records) < 10:
            continue
        raw = np.array([r[0] for r in records])
        y = np.array([r[1] for r in records])
        bins = [0, 20, 40, 60, 80, 100]
        actual_rates = [float(y[(raw >= bins[i]) & (raw < bins[i + 1])].mean() * 100) if ((raw >= bins[i]) & (raw < bins[i + 1])).sum() > 0 else np.nan for i in range(5)]
        fig.add_trace(go.Bar(x=bin_labels, y=actual_rates, marker_color="#3790C7"), row=1, col=col)
        fig.add_trace(go.Scatter(x=bin_labels, y=[10, 30, 50, 70, 90], mode="lines", line=dict(dash="dash", color="#9aa4b2"), name="Perfect calibration"), row=1, col=col)
        col += 1
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Is the probability reliable? ({asset})", height=350, showlegend=False)
    for c in range(1, n_cols + 1):
        fig.update_xaxes(title_text="Probability bucket (model said)", row=1, col=c)
        fig.update_yaxes(title_text="Actual % happened (3d)", row=1, col=c)
    return fig

def create_forward_outcome_chart(asset: str, breakout_recs, rtl_recs) -> go.Figure | None:
    """What actually happened after we showed each probability, next 3 days."""
    if not breakout_recs and not rtl_recs:
        return None
    bucket_labels = ["Low (0-25%)", "Medium (25-50%)", "High (50-75%)", "Very high (75-100%)"]
    rows = []
    if breakout_recs:
        rows.append(("From Low vol: % of times it entered High", breakout_recs))
    if rtl_recs:
        rows.append(("From High vol: % of times it returned to Low", rtl_recs))
    if not rows:
        return None
    fig = make_subplots(rows=len(rows), cols=1, subplot_titles=[r[0] for r in rows], vertical_spacing=0.2)
    for row_i, (_, records) in enumerate(rows):
        raw = np.array([r[0] for r in records])
        y = np.array([r[1] for r in records])
        bins = [0, 25, 50, 75, 100]
        rates = [float(y[(raw >= bins[i]) & (raw < bins[i + 1])].mean() * 100) if ((raw >= bins[i]) & (raw < bins[i + 1])).sum() > 0 else np.nan for i in range(4)]
        fig.add_trace(go.Bar(x=bucket_labels, y=rates, marker_color="coral"), row=row_i + 1, col=1)
    fig.update_layout(**PLOTLY_LAYOUT, title=f"What actually happened after we showed each probability? ({asset}) — next 3 days",
                       height=350 if len(rows) == 1 else 450, showlegend=False)
    for r in range(1, len(rows) + 1):
        fig.update_yaxes(title_text="Actual % that made the move", row=r, col=1)
    return fig

def create_regime_duration_distribution_chart(df: pd.DataFrame, asset: str = "BTC",
                                               current_regime: str | None = None, days_in_regime: int | None = None) -> go.Figure | None:
    d = df
    periods, start, prev_reg = [], None, None
    for date, row in d.iterrows():
        r = row.get("regime", "Unknown")
        if r != prev_reg:
            if prev_reg is not None and start is not None:
                periods.append({"regime": prev_reg, "duration": (date - start).days})
            prev_reg, start = r, date
    if start is not None:
        periods.append({"regime": prev_reg, "duration": (d.index[-1] - start).days})
    if not periods:
        return None
    pdf = pd.DataFrame(periods)
    fig = go.Figure()
    for r in BIMODAL_REGIMES:
        vals = pdf[pdf["regime"] == r]["duration"]
        if len(vals) > 0:
            fig.add_trace(go.Histogram(x=vals, name=r, marker_color=REGIME_COLORS.get(r), opacity=0.7, nbinsx=min(25, max(5, len(vals)))))
    if current_regime is not None and days_in_regime is not None:
        fig.add_vline(x=days_in_regime, line_dash="dash", line_color=REGIME_COLORS.get(current_regime, "white"), line_width=2,
                      annotation_text=f"Now: {days_in_regime}d", annotation_position="top")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Regime Duration Distribution ({asset})", xaxis_title="Duration (days)", yaxis_title="Count", barmode="overlay", height=350)
    return fig

def create_volatility_percentile_time_series(df: pd.DataFrame, rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure | None:
    if rv_col not in df.columns or len(df) < 60:
        return None
    rv = df[rv_col].dropna()
    win = min(252, len(rv))
    pct = rv.rolling(window=win, min_periods=min(60, win)).apply(lambda x: (x.iloc[-1] >= x).mean() * 100 if len(x) > 0 else np.nan, raw=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pct.index, y=pct.values, mode="lines", name="RV percentile", line=dict(color="#9c27b0", width=2)))
    fig.add_hline(y=50, line_dash="dash", line_color="#9aa4b2")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{rv_window_days}-Day Volatility Percentile (rolling rank)", xaxis_title="Date", yaxis_title="Percentile (%)", height=350, yaxis=dict(range=[0, 100]))
    return fig

def create_rolling_correlation_chart(df: pd.DataFrame, window: int = 30, rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure | None:
    if "volume" not in df.columns or rv_col not in df.columns or len(df) < window:
        return None
    corr = df["volume"].astype(float).rolling(window=window).corr(df[rv_col])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=corr.index, y=corr.values, mode="lines", name="Volume-RV correlation", line=dict(color="teal", width=2)))
    fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Rolling {window}-Day Correlation: Volume vs {rv_window_days}d RV", xaxis_title="Date", yaxis_title="Correlation", height=350, yaxis=dict(range=[-1, 1]))
    return fig

def create_drawdowns_by_regime_chart(df: pd.DataFrame, asset: str = "BTC") -> go.Figure | None:
    d = df
    cum = (1 + d["daily_return"]).cumprod()
    dd_by_regime = {"Low": [], "High": []}
    start_idx = 0
    for i in range(1, len(d)):
        if d["regime"].iloc[i] != d["regime"].iloc[i - 1]:
            run = cum.iloc[start_idx:i]
            if len(run) > 1:
                dd = (run - run.cummax()) / run.cummax() * 100
                dd_by_regime.get(d["regime"].iloc[start_idx], []).append(dd.min())
            start_idx = i
    run = cum.iloc[start_idx:]
    if len(run) > 1:
        dd = (run - run.cummax()) / run.cummax() * 100
        dd_by_regime.get(d["regime"].iloc[start_idx], []).append(dd.min())
    fig = go.Figure()
    for r in BIMODAL_REGIMES:
        vals = [x for x in dd_by_regime.get(r, []) if not (pd.isna(x) or np.isinf(x))]
        if vals:
            fig.add_trace(go.Box(y=vals, name=r, marker_color=REGIME_COLORS.get(r)))
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Max Drawdown During Regime Spell ({asset})", yaxis_title="Drawdown (%)", height=350)
    return fig

def create_seasonality_heatmap_chart(df: pd.DataFrame) -> go.Figure | None:
    if "rv_30d" not in df.columns or len(df) < 90:
        return None
    d = df.copy()
    d["month"], d["year"] = d.index.month, d.index.year
    this_year = d.index.year.max()
    months = list(range(1, 13))
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = go.Figure()
    past = d.loc[d["year"] < this_year]
    if not past.empty:
        by_month = past.groupby("month")["rv_30d"].mean().reindex(months)
        fig.add_trace(go.Scatter(x=months, y=by_month.values, mode="lines+markers", name="Past years avg", line=dict(color="#3790C7", width=2), marker=dict(size=8)))
    this_yr = d.loc[d["year"] == this_year]
    if not this_yr.empty:
        by_month = this_yr.groupby("month")["rv_30d"].mean().reindex(months)
        fig.add_trace(go.Scatter(x=months, y=by_month.values, mode="lines+markers", name=f"{this_year} (YTD)", line=dict(color="coral", width=2), marker=dict(size=8)))
    fig.update_layout(**PLOTLY_LAYOUT, title="30d RV by Month: This Year vs Past Years", xaxis_title="Month", yaxis_title="Avg 30d RV (%)",
                       height=350, xaxis=dict(tickvals=months, ticktext=month_names), hovermode="x unified")
    return fig

def create_expected_move_by_regime_chart(df: pd.DataFrame, asset: str = "BTC", horizon: int = 3) -> go.Figure | None:
    exp_dict = regime.get_expected_move_by_regime_dict(df, asset=asset, horizon=horizon)
    if not exp_dict:
        return None
    order = [r for r in BIMODAL_REGIMES if r in exp_dict]
    fig = go.Figure(go.Bar(x=order, y=[exp_dict[r] for r in order], marker_color=[REGIME_COLORS.get(r, "#9aa4b2") for r in order]))
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Avg |Return| Next {horizon}d by Regime ({asset})", xaxis_title="Regime", yaxis_title="Avg |Return| (%)", height=350)
    return fig

def create_return_skew_by_regime_chart(df: pd.DataFrame, asset: str = "BTC") -> go.Figure | None:
    d = df
    skews = d.groupby(d["regime"])["daily_return"].apply(lambda x: x.skew() if len(x) > 30 else np.nan).dropna()
    if skews.empty:
        return None
    fig = go.Figure(go.Bar(x=skews.index, y=skews.values, marker_color=[REGIME_COLORS.get(r, "#9aa4b2") for r in skews.index]))
    fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Return Skewness by Regime ({asset})", xaxis_title="Regime", yaxis_title="Skewness", height=350)
    return fig

def create_autocorrelation_returns_chart(df: pd.DataFrame, lag: int = 1, window: int = 60) -> go.Figure | None:
    ret = df["daily_return"].dropna()
    ac = ret.rolling(window=min(window, len(ret)), min_periods=window // 2).apply(lambda x: x.autocorr(lag=lag) if len(x) > lag else np.nan, raw=False).dropna()
    if ac.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ac.index, y=ac.values, mode="lines", name=f"Rolling {lag}-day return autocorr", line=dict(color="#08306b", width=2)))
    fig.add_hline(y=0, line_dash="dash", line_color="#9aa4b2")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"Rolling {window}d Autocorrelation of Returns (lag={lag})", xaxis_title="Date", yaxis_title="Autocorrelation", height=350, yaxis=dict(range=[-1, 1]))
    return fig

def create_breakout_probability_time_series(df: pd.DataFrame, asset: str, learned_weights=None, cal: dict | None = None,
                                            rv_col: str = "rv_30d", rv_window_days: int = 30) -> go.Figure:
    """Transition probability from the bimodal model: P(high) while Low,
    1-P(high) (return to Low) while High. Marks Low↔High changes only.

    ``learned_weights`` and ``cal`` are ignored (kept so existing call sites
    do not break); the series is ``df['p_high']``.
    """
    d = df.dropna(subset=["regime", "p_high"]) if {"regime", "p_high"} <= set(df.columns) else df
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if "p_high" in d.columns and "regime" in d.columns:
        trans = np.where(d["regime"] == "High", (1.0 - d["p_high"]) * 100, d["p_high"] * 100)
        trans = pd.Series(trans, index=d.index)
        fig.add_trace(go.Scatter(x=d.index, y=trans, mode="lines", name="Transition probability",
                                  line=dict(color="#fafafa", width=2),
                                  hovertemplate="<b>%{x}</b><br>Prob: %{y:.0f}%<extra></extra>"),
                      secondary_y=False)
        shade_regimes(fig, d)
        # hysteresis guides used by the classifier (enter High 0.70, exit 0.30)
        fig.add_hline(y=vr.ENTER_HIGH * 100, line_dash="dash", line_color="#F44336",
                      annotation_text=f"Enter High ({vr.ENTER_HIGH * 100:.0f}%)", secondary_y=False)
        fig.add_hline(y=vr.EXIT_HIGH * 100, line_dash="dot", line_color="#4CAF50",
                      annotation_text=f"Exit High ({vr.EXIT_HIGH * 100:.0f}%)", secondary_y=False)
        changes = d[d["regime"] != d["regime"].shift(1)].index
        for change_date in changes:
            prev_pos = d.index.get_loc(change_date)
            if isinstance(prev_pos, slice):
                continue
            from_regime = d.loc[d.index[prev_pos - 1], "regime"] if prev_pos > 0 else "Unknown"
            to_regime = d.loc[change_date, "regime"]
            prob_at = float(trans.loc[change_date]) if change_date in trans.index and pd.notna(trans.loc[change_date]) else 50
            if from_regime == "Low" and to_regime == "High":
                fig.add_shape(type="line", x0=change_date, x1=change_date, y0=0, y1=100,
                              line=dict(color="#F44336", width=2, dash="dash"))
                fig.add_annotation(x=change_date, y=prob_at, text="Low→High", showarrow=True,
                                   arrowhead=2, bgcolor="#F44336", font=dict(color="white", size=9), yshift=10)
            elif from_regime == "High" and to_regime == "Low":
                fig.add_shape(type="line", x0=change_date, x1=change_date, y0=0, y1=100,
                              line=dict(color="#4CAF50", width=2, dash="dot"))
                fig.add_annotation(x=change_date, y=prob_at, text="High→Low", showarrow=True,
                                   arrowhead=2, bgcolor="#4CAF50", font=dict(color="white", size=9), yshift=10)
    if rv_col in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[rv_col], mode="lines",
                                  name=f"{rv_window_days}-Day RV",
                                  line=dict(color="#3790C7", width=1, dash="dot"), opacity=0.5),
                      secondary_y=True)
    fig.update_yaxes(title_text="Transition Probability (%)", secondary_y=False, range=[0, 100])
    fig.update_yaxes(title_text="Realized vol (%)", secondary_y=True)
    fig.update_layout(**PLOTLY_LAYOUT,
                       title=f"Regime transition probability ({asset}) — P(high) in Low, P(return to Low) in High",
                       height=500, hovermode="x unified",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig
