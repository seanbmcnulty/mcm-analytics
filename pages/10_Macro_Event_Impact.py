"""
Macro Event Impact — how BTC/ETH price and implied vol react to scheduled
US macro releases (CPI, PCE, FOMC, NFP), and whether the reaction was
"priced in" by options ahead of time.

Full port of exodus-analytics's EMCI_vFALC.py (analytics_frontend/streamlit/
pages/EMCI_vFALC.py, 2545 lines) onto this app's Deribit-only data layer —
see lib/macro.py's module docstring for the complete list of adaptation
decisions (DVOL substituted for Amberdata's ATM IV surface, dropped
consensus-basis provenance tracking, dropped Amberdata 1W/1M term structure).
Read in full before porting, per the "verify, don't assume" precedent from
pages 06/07/08 — see CLAUDE.md.

Scoped to **BTC and ETH only** (``lib.macro.MACRO_ASSETS``) — same DVOL
dependency, same reason, as pages 07/08.

2026-09-06: added back the three chart builders originally scope-cut on
first pass — ``chart_event_spider`` (path comparison overlay across
selected events), ``chart_bloomberg_reaction`` (mean response ± 1 stdev
band), ``chart_event_timeline_candles`` (daily candlestick timeline with
event windows highlighted) — plus a per-event multiselect so specific past
releases can be included/excluded rather than only "last N". The one piece
of exodus's versions NOT reproduced is the Wikipedia-sourced hover-context
snippet on each event (no substitute source in this app); everything that
depends only on price/vol data is a direct, unabridged port.

Kept, and mapped onto this app's data:
- Surprise Z-Score vs Actual Move scatter, Actual vs Implied Move bar,
  asymmetry (max up/down) bars, move-size distribution histogram, Move Ratio
  over time, Decision-vs-Expectations scatter, Path-Dependency-diagnostics
  scatter, event spider, Bloomberg-style reaction band, price timeline with
  event windows — all direct ports of exodus's chart functions, unchanged
  math (customdata trimmed of the dropped `consensus_basis`/web-context
  fields, everything else identical).
- exodus's "ATM 1W/1M vol change pre->post" chart is replaced by
  ``lib.macro``'s DVOL-crush-by-horizon bar chart (1h/4h/24h/48h/72h) — the
  same *idea* (how much vol was crushed after the release), simpler because
  DVOL is one index, not a 1W/1M term structure.
- The calendar is the bundled first-print CSV, topped up live on page load
  from FRED (PAYEMS / CPIAUCNS) and a public survey-consensus feed, so new
  prints (and the next scheduled release) appear without a hand edit. The
  date column is the *release* date; ``reference_month`` is the month the
  print is for (October NFP was released 6 Nov 2026).
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from datetime import datetime, timezone

    import math
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import streamlit as st

    from lib import macro
    from lib import macro_calendar as macro_cal
    from lib.constants import PLOTLY_LAYOUT
    from lib import fx_style
    from lib import cache as cache_lib
    from lib.telegram import send_message, send_photo, is_configured
    from lib import blast, freshness

    freshness.reload_if_changed(blast)

    # ---------------------------------------------------------------------------
    # Page config
    # ---------------------------------------------------------------------------

    st.set_page_config(page_title="Macro Event Impact", page_icon="📅", layout="wide")

    CSV_PATH = Path(__file__).parent.parent / "data" / "macro_events_calendar.csv"
    CHART_HEIGHT = 420
    DEFAULT_RECENT_EVENTS = 5  # default value of the "Number of recent events" input

    SPIDER_HOURS_BEFORE_OPTIONS = [6, 12, 24, 48]
    SPIDER_HOURS_AFTER_OPTIONS = [24, 48, 72, 168]
    BLOOMBERG_SPAN_MINUTES = {"30m": 30, "1h": 60, "4h": 240, "12h": 720, "24h": 1440, "72h": 4320}
    UTC = timezone.utc


    def _show(fig: go.Figure | None, key: str) -> None:
        if fig is None:
            return
        fx_style.add_watermark(fig)
        st.plotly_chart(fx_style.apply_theme(fig), width="stretch", key=key)


    def _empty_fig(title: str, message: str, height: int = CHART_HEIGHT) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(text=message, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False, align="center", font=dict(size=13))
        fig.update_layout(**PLOTLY_LAYOUT, height=height, title=title, xaxis=dict(visible=False), yaxis=dict(visible=False))
        return fig


    # ============================================================================
    # CHART BUILDERS — direct ports of exodus's chart functions, ported onto
    # lib.macro's column names (see build_impact_table)
    # ============================================================================

    def chart_scatter_z_vs_actual(df: pd.DataFrame, timeframe: str) -> go.Figure:
        valid = df.dropna(subset=["z_score", "actual_move_pct"])
        if valid.empty:
            return _empty_fig(f"Surprise Z-Score vs Actual Move ({timeframe})", "No z-scored events with a valid price reaction")
        colors = ["#2ecc71" if z > 0 else "#e74c3c" for z in valid["z_score"]]
        custom = np.column_stack([
            valid["date"].astype(str).values, valid["event"].astype(str).values,
            valid["surprise"].values, valid["expectation_bucket"].astype(str).values,
            valid["implied_move_pct"].values, valid["move_ratio"].values,
            valid["max_excursion_pct"].values, valid["first_extreme"].astype(str).values,
        ])
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=valid["z_score"], y=valid["actual_move_pct"], mode="markers",
            marker=dict(size=10, color=colors), name="Events", customdata=custom,
            hovertemplate=("Date %{customdata[0]}<br>Event %{customdata[1]}<br>"
                           "Z-score %{x:.2f}<br>Actual move %{y:.2f}%<br>Surprise %{customdata[2]:.3f}<br>"
                           "Expectation %{customdata[3]}<br>Implied move %{customdata[4]:.2f}%<br>"
                           "Move ratio %{customdata[5]:.2f}<br>Max excursion %{customdata[6]:.2f}%<br>"
                           "First extreme %{customdata[7]}<extra></extra>"),
        ))
        x, y = valid["z_score"].to_numpy(dtype=float), valid["actual_move_pct"].to_numpy(dtype=float)
        if len(x) > 1:
            try:
                ok = np.isfinite(x) & np.isfinite(y)
                if np.sum(ok) > 1 and np.ptp(x[ok]) > 1e-10:
                    coef = np.polyfit(x[ok], y[ok], 1)
                    x_line = np.linspace(x.min(), x.max(), 50)
                    fig.add_trace(go.Scatter(x=x_line, y=np.polyval(coef, x_line), mode="lines", name="OLS",
                                              line=dict(dash="dash", color="gray"),
                                              hovertemplate="OLS fit<br>Z %{x:.2f}<br>Pred move %{y:.2f}%<extra></extra>"))
            except (np.linalg.LinAlgError, ValueError):
                pass
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title=f"Surprise Z-Score vs Actual % Move ({timeframe})",
                           xaxis_title="Surprise Z-Score", yaxis_title="Actual % Price Change", showlegend=True)
        return fig


    def chart_bar_actual_vs_implied(df: pd.DataFrame) -> go.Figure:
        """Actual vs. DVOL-implied move from release to the next Deribit daily
        options expiry (08:00 UTC) -- independent of the page's selected
        reaction ``timeframe``, since a same-day/next-day expiry is the
        horizon that's actually tradeable around these events."""
        if df.empty:
            return _empty_fig("Actual vs Implied Move (to next-day expiry)", "No events in the selected range")
        d = df.sort_values("date")
        actual_abs = d["actual_move_pct_expiry"].abs()
        implied_abs = d["implied_move_pct_expiry"].abs()
        comparable = actual_abs.notna() & implied_abs.notna()
        outperform = comparable & (actual_abs > implied_abs)
        actual_colors = np.where(outperform, "#2ecc71", np.where(comparable, "#e74c3c", "#7f8c8d"))
        window_h = d["expiry_window_hours"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d["date"], y=d["implied_move_pct_expiry"], name="Implied Move %", marker_color="lightgray",
                              customdata=window_h,
                              hovertemplate="Date %{x}<br>Implied move %{y:.2f}%<br>Window %{customdata:.1f}h to next expiry<extra></extra>"))
        fig.add_trace(go.Bar(x=d["date"], y=d["actual_move_pct_expiry"], name="Actual Move %", marker_color=actual_colors,
                              customdata=window_h,
                              hovertemplate="Date %{x}<br>Actual move %{y:.2f}%<br>Window %{customdata:.1f}h to next expiry<extra></extra>"))
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title="Actual vs Implied Move (to next-day expiry)",
                           barmode="group", xaxis_title="Date", yaxis_title="% Move")
        return fig


    def chart_dvol_crush(df: pd.DataFrame) -> go.Figure:
        """Mean DVOL crush % at each horizon — replaces exodus's ATM 1W/1M term
        structure chart (see module docstring). Bars are plotted as the
        negative of the crush % so a typical crush (vol falling) reads as a
        downward bar; the underlying signed value (positive = vol fell) is
        unchanged and shown in the hover."""
        cols = {"1h": "dvol_crush_1h", "4h": "dvol_crush_4h", "24h": "dvol_crush_24h",
                "48h": "dvol_crush_48h", "72h": "dvol_crush_72h"}
        means, counts = [], []
        for c in cols.values():
            v = df[c].dropna() if c in df.columns else pd.Series(dtype=float)
            means.append(float(v.mean()) if len(v) else np.nan)
            counts.append(int(len(v)))
        if all(pd.isna(m) for m in means):
            return _empty_fig("Mean DVOL Crush % by Horizon (vs T−1h)", "No DVOL data for these events (SOL/HYPE have no DVOL index)")
        plot_vals = [-m if pd.notna(m) else m for m in means]
        fig = go.Figure(go.Bar(x=list(cols.keys()), y=plot_vals, marker_color="coral",
                                customdata=np.column_stack([means, counts]),
                                hovertemplate="Horizon %{x}<br>Mean DVOL crush %{customdata[0]:.2f}%<br>Events %{customdata[1]}<extra></extra>"))
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title="Mean DVOL Crush % by Horizon (vs T−1h baseline)",
                           xaxis_title="Hours after release", yaxis_title="DVOL Crush % (down = vol fell)")
        return fig


    def chart_asymmetry(df: pd.DataFrame) -> go.Figure:
        valid = df.dropna(subset=["max_up_pct", "max_down_pct"])
        if valid.empty:
            return _empty_fig("Asymmetry: Max Up % vs Max Down %", "No path data available")
        sample = valid.tail(30)
        labels = [f"{d} {str(e)[:12]}" for d, e in zip(sample["date"], sample["event"])]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=labels, y=sample["max_up_pct"], name="Max Up %", marker_color="#2ecc71",
                              hovertemplate="%{x}<br>Max up %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Bar(x=labels, y=-sample["max_down_pct"], name="Max Down %", marker_color="#e74c3c",
                              hovertemplate="%{x}<br>Max down %{customdata:.2f}%<extra></extra>", customdata=sample["max_down_pct"]))
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title="Asymmetry: Max Up % vs Max Down % (last 30 events)",
                           barmode="group", xaxis_tickangle=-45)
        return fig


    def chart_distribution(df: pd.DataFrame, col: str = "actual_move_pct") -> go.Figure:
        v = df[col].dropna() if col in df.columns else pd.Series(dtype=float)
        if v.empty:
            return _empty_fig(f"Distribution of {col.replace('_', ' ').title()}", "No data available")
        fig = go.Figure(go.Histogram(x=v, nbinsx=25, marker_color="steelblue",
                                      hovertemplate="Bin center %{x:.2f}%<br>Count %{y}<extra></extra>"))
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title=f"Distribution of {col.replace('_', ' ').title()}",
                           xaxis_title="%", yaxis_title="Count")
        return fig


    def move_distribution_stats(df: pd.DataFrame, col: str = "actual_move_pct") -> dict:
        """Mean / stdev / probabilities for the loaded events' moves, under a
        normal fit and empirically. Empty dict if fewer than 3 observations."""
        v = df[col].dropna().astype(float) if col in df.columns else pd.Series(dtype=float)
        if len(v) < 3:
            return {}
        mu, sd = float(v.mean()), float(v.std(ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            return {}
        cdf = lambda x: 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))
        return {
            "n": int(len(v)), "mu": mu, "sd": sd,
            "p_up_norm": 1.0 - cdf(0.0), "p_up_emp": float((v > 0).mean()),
            "p_gt1sd_norm": cdf(mu - sd) + 1.0 - cdf(mu + sd),  # = 31.7% for any normal
            "p_gt1sd_emp": float(((v - mu).abs() > sd).mean()),
            "skew": float(v.skew()) if len(v) >= 3 else float("nan"),
            "kurt": float(v.kurt()) if len(v) >= 4 else float("nan"),
        }


    def chart_bell_curve(df: pd.DataFrame, timeframe: str, col: str = "actual_move_pct") -> go.Figure:
        """Histogram of historical event moves (probability density) with a fitted
        normal curve and shaded +/-1 and 2 stdev bands."""
        st_ = move_distribution_stats(df, col)
        title = f"Move Probability Distribution ({timeframe} reaction)"
        if not st_:
            return _empty_fig(title, "Need at least 3 events with a computed move")
        v = df[col].dropna().astype(float)
        mu, sd = st_["mu"], st_["sd"]
        xs = np.linspace(min(mu - 4 * sd, v.min() - 0.5 * sd), max(mu + 4 * sd, v.max() + 0.5 * sd), 400)
        pdf = np.exp(-0.5 * ((xs - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        fig = go.Figure()
        fig.add_vrect(x0=mu - 2 * sd, x1=mu + 2 * sd, fillcolor="rgba(70,130,180,0.10)", line_width=0)
        fig.add_vrect(x0=mu - sd, x1=mu + sd, fillcolor="rgba(70,130,180,0.20)", line_width=0)
        fig.add_trace(go.Histogram(x=v, histnorm="probability density", nbinsx=max(6, min(20, len(v) // 2)),
                                   marker_color="rgba(70,130,180,0.55)", name="Observed events",
                                   hovertemplate="Move %{x:.2f}%<br>Density %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs, y=pdf, mode="lines", name=f"Normal fit (mu={mu:+.2f}%, sd={sd:.2f}%)",
                                 line=dict(color="#f1c40f", width=3),
                                 hovertemplate="Move %{x:.2f}%<br>Density %{y:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=v, y=np.full(len(v), -0.02 * pdf.max()), mode="markers", name="Events",
                                 marker=dict(symbol="line-ns-open", size=12, color="white"),
                                 hovertemplate="Move %{x:.2f}%<extra></extra>"))
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.add_vline(x=mu, line_dash="dot", line_color="#f1c40f")
        for k in (-2, -1, 1, 2):
            fig.add_vline(x=mu + k * sd, line_dash="dot", line_color="rgba(255,255,255,0.35)",
                          annotation_text=f"{k:+d}sd", annotation_position="top", annotation_font_size=10)
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title=f"{title} - n={st_['n']}",
                          xaxis_title="Move %", yaxis_title="Probability density", bargap=0.05)
        return fig


    def chart_move_ratio_over_time(df: pd.DataFrame) -> go.Figure:
        valid = df.dropna(subset=["date", "move_ratio"]).sort_values("date")
        if valid.empty:
            return _empty_fig("Move Ratio (Actual/Implied) over Time", "No move-ratio data available")
        fig = go.Figure(go.Scatter(x=valid["date"], y=valid["move_ratio"], mode="markers+lines", name="Move Ratio",
                                    text=valid["event"], hovertemplate="Date %{x}<br>Event %{text}<br>Move ratio %{y:.2f}<extra></extra>"))
        fig.add_hline(y=1, line_dash="dash", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title="Move Ratio (Actual/Implied) over Time",
                           xaxis_title="Date", yaxis_title="Move Ratio")
        return fig


    def chart_decision_vs_expectations(df: pd.DataFrame, timeframe: str) -> go.Figure:
        valid = df.dropna(subset=["surprise", "actual_move_pct"])
        if valid.empty:
            return _empty_fig(f"Decision vs Expectations ({timeframe})", "No actual/consensus data available")
        color_map = {"Aligned": "#2ecc71", "Diverged": "#e74c3c", "N/A": "#95a5a6"}
        colors = [color_map.get(v, "#95a5a6") for v in valid["response_alignment"]]
        fig = go.Figure(go.Scatter(
            x=valid["surprise"], y=valid["actual_move_pct"], mode="markers+text", text=valid["date"],
            textposition="top center", marker=dict(size=9, color=colors),
            customdata=np.column_stack([valid["event"].astype(str).values, valid["response_alignment"].astype(str).values]),
            hovertemplate="Date %{text}<br>Event %{customdata[0]}<br>Surprise %{x:.3f}<br>Actual %{y:.2f}%<br>Response %{customdata[1]}<extra></extra>",
            name="Events",
        ))
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=0, line_dash="dot", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title=f"Decision vs Expectations ({timeframe} response)",
                           xaxis_title="Surprise (Actual − Consensus)", yaxis_title="Actual Move (%)")
        return fig


    def chart_path_dependency(df: pd.DataFrame, timeframe: str) -> go.Figure:
        valid = df.dropna(subset=["actual_move_pct", "max_excursion_pct"])
        if valid.empty:
            return _empty_fig(f"Path Dependency: Excursion vs Close Move ({timeframe})", "No path diagnostics available")
        color_map = {"Up first": "#2ecc71", "Down first": "#e74c3c", "Same bar": "#f1c40f"}
        colors = [color_map.get(v, "#95a5a6") for v in valid["first_extreme"]]
        fig = go.Figure(go.Scatter(
            x=valid["actual_move_pct"], y=valid["max_excursion_pct"], mode="markers", marker=dict(size=10, color=colors),
            text=valid["date"], customdata=valid["first_extreme"].astype(str).values,
            hovertemplate="Date %{text}<br>Close move %{x:.2f}%<br>Max excursion %{y:.2f}%<br>First extreme %{customdata}<extra></extra>",
            name="Events",
        ))
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=0, line_dash="dot", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=CHART_HEIGHT, title=f"Path Dependency: Excursion vs Close Move ({timeframe})",
                           xaxis_title="Close Move (%)", yaxis_title="Max Excursion (%)")
        return fig


    def chart_event_spider(events: pd.DataFrame, ohlc_by_event: dict, pre_hours: int, post_hours: int, bin_minutes: int = 5) -> go.Figure:
        """One price path per selected event, all aligned to T=0 at release —
        direct port of exodus's ``_event_spider_chart`` (drops the Wikipedia
        web-context hover field; everything else identical)."""
        if events.empty:
            return _empty_fig("Event Spider: Price Path Around T=0", "No events selected", height=560)
        fig = go.Figure()
        added = 0
        for _, row in events.sort_values("date").iterrows():
            t0 = pd.Timestamp(row["release_time_utc"])
            ohlc = ohlc_by_event.get(t0)
            if ohlc is None or ohlc.empty:
                continue
            idx = ohlc.index
            t0_cmp = macro._align_ts(idx, t0)
            pre_arr = np.asarray(idx <= t0_cmp)
            if not pre_arr.any():
                continue
            price_t0 = float(ohlc.iloc[pre_arr].iloc[-1]["close"])
            if price_t0 <= 0:
                continue
            rel_min = ((idx - t0_cmp) / np.timedelta64(1, "m")).astype(float)
            window_mask = np.asarray((rel_min >= -pre_hours * 60) & (rel_min <= post_hours * 60))
            if not window_mask.any():
                continue
            seg_rel = rel_min[window_mask]
            seg_pct = (ohlc.iloc[window_mask]["close"].astype(float) / price_t0 - 1.0) * 100.0
            tmp = pd.DataFrame({"rel_min": seg_rel, "pct": seg_pct.values})
            tmp["bin"] = (tmp["rel_min"] / bin_minutes).round().astype(int) * bin_minutes
            tmp = tmp.groupby("bin", as_index=False)["pct"].last()
            x_hours = tmp["bin"] / 60.0
            surprise = row.get("surprise")
            fig.add_trace(go.Scatter(
                x=x_hours, y=tmp["pct"], mode="lines", name=str(row["date"]),
                customdata=np.column_stack([
                    np.repeat(str(row.get("event", "")), len(tmp)),
                    np.repeat(surprise if pd.notna(surprise) else np.nan, len(tmp)),
                    np.repeat(row.get("actual_num", np.nan), len(tmp)),
                    np.repeat(row.get("consensus_num", np.nan), len(tmp)),
                ]),
                hovertemplate=("Date %{fullData.name}<br>Event %{customdata[0]}<br>"
                               "T%{x:.2f}h | Move %{y:.2f}%<br>"
                               "Actual %{customdata[2]:.3f} | Consensus %{customdata[3]:.3f}<br>"
                               "Surprise %{customdata[1]:.3f}<extra></extra>"),
            ))
            added += 1
        if added == 0:
            return _empty_fig("Event Spider: Price Path Around T=0", "No path data for selected events", height=560)
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=560, title="Event Spider: Price Path Around T=0",
                           xaxis_title="Hours from event (T=0)", yaxis_title="Price Change vs T0 (%)",
                           legend_title="Event date")
        return fig


    def chart_bloomberg_reaction(events: pd.DataFrame, ohlc_by_event: dict, span_minutes: int, span_label: str,
                                  event_label: str, asset_label: str) -> go.Figure:
        """Individual event paths from T0 to T+span plus the mean response and
        ±1 stdev bands — direct port of exodus's ``_bloomberg_reaction_chart``."""
        if events.empty:
            return _empty_fig(f"{event_label} Reaction Graph (Span {span_label})", "No events selected", height=560)
        fig = go.Figure()
        step_min = 1 if span_minutes <= 120 else 5
        grid = np.arange(0, span_minutes + step_min, step_min)
        path_matrix = []
        palette = ["#00bcd4", "#4caf50", "#ff9800", "#e91e63", "#3f51b5", "#9c27b0",
                   "#f44336", "#8bc34a", "#607d8b", "#795548", "#2196f3", "#cddc39"]
        for i, (_, row) in enumerate(events.sort_values("date").iterrows()):
            t0 = pd.Timestamp(row["release_time_utc"])
            ohlc = ohlc_by_event.get(t0)
            if ohlc is None or ohlc.empty:
                continue
            idx = ohlc.index
            t0_cmp = macro._align_ts(idx, t0)
            pre_arr = np.asarray(idx <= t0_cmp)
            if not pre_arr.any():
                continue
            price_t0 = float(ohlc.iloc[pre_arr].iloc[-1]["close"])
            if price_t0 <= 0:
                continue
            rel_min = ((idx - t0_cmp) / np.timedelta64(1, "m")).astype(float)
            mask = np.asarray((rel_min >= 0) & (rel_min <= span_minutes))
            if not mask.any():
                continue
            seg_rel = rel_min[mask]
            seg_pct = (ohlc.iloc[mask]["close"].astype(float) / price_t0 - 1.0) * 100.0
            xp, fp = np.asarray(seg_rel, dtype=float), np.asarray(seg_pct.values, dtype=float)
            order = np.argsort(xp)
            xp, fp = xp[order], fp[order]
            if len(xp) < 2:
                continue
            if xp[0] > 0:
                xp, fp = np.insert(xp, 0, 0.0), np.insert(fp, 0, 0.0)
            interp = np.interp(grid, xp, fp)
            path_matrix.append(interp)
            fig.add_trace(go.Scatter(x=grid, y=interp, mode="lines", name=str(row["date"]),
                                      line=dict(width=2, color=palette[i % len(palette)]),
                                      hovertemplate="Date %{fullData.name}<br>Minutes %{x:.0f}<br>Move %{y:.2f}%<extra></extra>"))
        if not path_matrix:
            return _empty_fig(f"{event_label} Reaction Graph (Span {span_label})", "No path data for selected events", height=560)
        paths = np.vstack(path_matrix)
        mean_path, std_path = np.nanmean(paths, axis=0), np.nanstd(paths, axis=0)
        fig.add_trace(go.Scatter(x=grid, y=mean_path, mode="lines", name="Average Response",
                                  line=dict(color="#ffffff", width=3, dash="dash"),
                                  hovertemplate="Average<br>Minutes %{x:.0f}<br>Move %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=grid, y=mean_path + std_path, mode="lines", name="Upper Bound (+1σ)",
                                  line=dict(color="#2ecc71", width=2, dash="dot"),
                                  hovertemplate="Upper Bound<br>Minutes %{x:.0f}<br>Move %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=grid, y=mean_path - std_path, mode="lines", name="Lower Bound (−1σ)",
                                  line=dict(color="#e74c3c", width=2, dash="dot"),
                                  hovertemplate="Lower Bound<br>Minutes %{x:.0f}<br>Move %{y:.2f}%<extra></extra>"))
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.update_layout(**PLOTLY_LAYOUT, height=560, title=f"{event_label} Reaction Graph (Span {span_label})",
                           xaxis_title="Minutes from Release", yaxis_title=f"{asset_label} % Change", legend_title="Series")
        return fig


    def chart_event_timeline_candles(daily_ohlc: pd.DataFrame | None, events: pd.DataFrame, asset_label: str, event_label: str,
                                      box_pre_hours: int = 12, box_post_hours: int = 36) -> go.Figure:
        """Daily candlesticks with each event's reaction window shaded (green =
        price up over the window, red = down) — direct port of exodus's
        ``_event_timeline_candles``, minus the upcoming-event marker (no forward
        calendar here — see module docstring) and the Wikipedia context line in
        each label (kept: move %, actual, consensus, beat/miss — all real data)."""
        if daily_ohlc is None or daily_ohlc.empty:
            return _empty_fig(f"{asset_label} Price Timeline — {event_label} Events Highlighted",
                               "No price data available for timeline", height=560)
        fig = go.Figure()
        idx = daily_ohlc.index
        fig.add_trace(go.Candlestick(
            x=idx, open=daily_ohlc["open"], high=daily_ohlc["high"], low=daily_ohlc["low"], close=daily_ohlc["close"],
            name=f"{asset_label} (1D)", increasing_line_color="#26a69a", decreasing_line_color="#9b9b9b", showlegend=False,
        ))
        chart_start, chart_end = idx.min(), idx.max()
        for _, row in events.sort_values("release_time_utc").iterrows():
            t0 = pd.Timestamp(row["release_time_utc"])
            if t0 < chart_start or t0 > chart_end:
                continue
            x0, x1 = t0 - pd.Timedelta(hours=box_pre_hours), t0 + pd.Timedelta(hours=box_post_hours)
            win = daily_ohlc.loc[(idx >= x0) & (idx <= x1)]
            if win.empty:
                pos = idx.searchsorted(t0, side="left")
                pos = min(max(pos, 0), len(daily_ohlc) - 1)
                win = daily_ohlc.iloc[pos:pos + 1]
            if win.empty:
                continue
            y_low, y_high = float(win["low"].min()), float(win["high"].max())
            up = float(win["close"].iloc[-1]) >= float(win["open"].iloc[0])
            fill = "rgba(38,166,154,0.35)" if up else "rgba(214,120,130,0.45)"
            line_color = "rgba(38,166,154,0.95)" if up else "rgba(214,120,130,0.95)"
            label_color = "#1b7a6e" if up else "#b23a48"
            move_pct = (float(win["close"].iloc[-1]) / float(win["open"].iloc[0]) - 1.0) * 100.0
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=y_low, y1=y_high,
                          fillcolor=fill, line=dict(color=line_color, width=1.5), layer="below")
            bullets = [f"• Move {move_pct:+.1f}%"]
            actual_v, consensus_v = row.get("actual_num"), row.get("consensus_num")
            if pd.notna(actual_v):
                bullets.append(f"• Actual {actual_v:g}")
            if pd.notna(consensus_v):
                bullets.append(f"• Cons. {consensus_v:g}")
            if pd.notna(actual_v) and pd.notna(consensus_v):
                surprise_v = actual_v - consensus_v
                bullets.append(f"• Beat (+{surprise_v:g})" if surprise_v > 0 else f"• Miss ({surprise_v:g})" if surprise_v < 0 else "• In line")
            label_text = f"<b>{row.get('date', '')}</b><br>" + "<br>".join(bullets)
            fig.add_annotation(x=t0, y=y_high, text=label_text, showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5,
                                arrowcolor=label_color, ax=0, ay=-55, font=dict(size=9, color="#ffffff"), align="left",
                                bgcolor=label_color, bordercolor=label_color, borderwidth=1, borderpad=4, opacity=0.95)
            fig.add_trace(go.Scatter(x=[t0], y=[y_high], mode="markers", marker=dict(size=1, color="rgba(0,0,0,0)"),
                                      showlegend=False,
                                      hovertemplate=(f"{event_label}<br>Date {row.get('date', '')}<br>"
                                                     f"Window move {move_pct:+.2f}%<br>High {y_high:,.0f} | Low {y_low:,.0f}<extra></extra>")))
        fig.update_layout(**PLOTLY_LAYOUT, height=560, title=f"{asset_label} Price Timeline — {event_label} Events Highlighted",
                           xaxis_title="Date", yaxis_title=f"{asset_label} Price", xaxis_rangeslider_visible=False, showlegend=False)
        return fig


    # ============================================================================
    # DATA ORCHESTRATION
    # ============================================================================

    @st.cache_data(ttl=900, show_spinner="Topping up macro event calendar…", max_entries=4)
    def _load_calendar_bundle():
        """Bundled CSV plus a 15-minute live top-up of actuals and consensus.

        Falls back to the committed CSV alone if the live fetch fails.
        """
        try:
            df, meta = macro_cal.refresh_calendar(CSV_PATH)
            df = macro.attach_calendar_fields(df)
            return df, meta
        except Exception as exc:  # noqa: BLE001 - page must still render from CSV
            cal = macro.load_macro_calendar(CSV_PATH)
            return cal, {"errors": [f"live top-up failed: {type(exc).__name__}"],
                         "actuals_source": "csv fallback", "consensus_source": None,
                         "as_of": None, "stale": [], "unpublished": []}


    def _load_calendar() -> pd.DataFrame | None:
        df, _meta = _load_calendar_bundle()
        return df


    def _calendar_meta() -> dict:
        _df, meta = _load_calendar_bundle()
        return meta or {}


    def _event_key(date_str: str, event: str) -> str:
        return f"{date_str}|{event}"




    @st.cache_data(ttl=3600, show_spinner=False, max_entries=8)
    def _scored_calendar() -> pd.DataFrame:
        """Full calendar + surprise z-scores, computed once and reused by every
        selection/caching layer below (so a change in which events are *picked*
        never changes the z-score reference sample)."""
        cal = _load_calendar()
        if cal is None or cal.empty:
            return pd.DataFrame()
        scored = macro.compute_surprise_zscores(cal)
        scored["_date_str"] = scored["date"].apply(lambda d: d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d))
        scored["_key"] = scored.apply(lambda r: _event_key(r["_date_str"], r["event"]), axis=1)
        return scored


    def _candidate_events(event_types: list[str]) -> pd.DataFrame:
        """All past events matching the chosen types, most recent first — the
        pool the per-event multiselect is built from."""
        scored = _scored_calendar()
        if scored.empty:
            return scored
        now_utc = pd.Timestamp.now(tz=UTC)
        past = scored[(scored["event"].isin(event_types)) & (scored["release_time_utc"] <= now_utc)]
        if "actual_num" in past.columns:
            past = past[past["actual_num"].notna()]
        return past.sort_values("date", ascending=False)


    def _events_by_keys(event_keys: tuple[str, ...]) -> pd.DataFrame:
        scored = _scored_calendar()
        if scored.empty:
            return scored
        return scored[scored["_key"].isin(event_keys)].sort_values("date")


    @st.cache_data(ttl=300, show_spinner=False, max_entries=16)
    def build_impact_table_cached(asset: str, event_keys: tuple[str, ...], timeframe: str,
                                   window_minutes: int, window_before_h: int, window_after_h: int) -> pd.DataFrame:
        events = _events_by_keys(event_keys)
        if events.empty:
            return pd.DataFrame()
        return macro.build_impact_table(events, asset, timeframe, window_minutes, window_before_h, window_after_h)


    @st.cache_data(ttl=1800, show_spinner=False, max_entries=16)
    def scenario_impact_cached(asset: str, event_type: str, timeframe: str,
                                window_minutes: int, window_before_h: int, window_after_h: int) -> pd.DataFrame:
        """Impact table for EVERY past event of a single type -- deliberately
        independent of the recent-events picker above (which may show as few as
        1) so the scenario forecast's surprise-std/regression fit has as many
        historical samples as the calendar actually holds."""
        events = _candidate_events([event_type])
        if events.empty:
            return pd.DataFrame()
        return macro.build_impact_table(events, asset, timeframe, window_minutes, window_before_h, window_after_h)


    @st.cache_data(ttl=300, show_spinner=False, max_entries=16)
    def fetch_ohlc_by_event_cached(asset: str, event_keys: tuple[str, ...], window_before_h: int, window_after_h: int) -> dict:
        """Per-event OHLC for the spider/Bloomberg-reaction charts, keyed by
        release_time_utc. Reuses macro.fetch_event_ohlc's own cache — calling
        this with the same (window_before_h, window_after_h) already used by
        build_impact_table_cached means no duplicate fetches."""
        events = _events_by_keys(event_keys)
        out = {}
        for _, row in events.iterrows():
            t0 = pd.Timestamp(row["release_time_utc"])
            t0_ms = int(t0.timestamp() * 1000)
            ohlc = macro.fetch_event_ohlc(asset, t0_ms, window_before_h, window_after_h)
            if ohlc is not None and not ohlc.empty:
                out[t0] = ohlc
        return out


    # ============================================================================
    # RENDER
    # ============================================================================

    _SCENARIO_COLORS = {
        "Base case (in line)": "#8f9aa8",
        "Small beat": "#8bc98b",
        "Small miss": "#e0a75e",
        "Large beat": "#2ecc71",
        "Large miss": "#e74c3c",
    }


    def _fmt_scenario_value(event_type: str, value: float) -> str:
        if event_type == "NFP":
            return f"{value:+,.0f}K"
        return f"{value:.2f}%"


    def render_scenario_forecast(asset: str, event_type: str, upcoming_row: pd.Series, timeframe: str,
                                  window_minutes: int, window_before_h: int, window_after_h: int) -> None:
        """5-scenario forward table for the next scheduled ``event_type`` release
        -- see lib/macro.py:build_scenario_forecast. The base-case (anchor) number
        is the live survey consensus when one is on the upcoming row; otherwise
        the last official print, labelled honestly as "last print"."""
        hist_events = _candidate_events([event_type])
        if hist_events.empty:
            return
        if "consensus_num" not in upcoming_row.index:
            upcoming_row = upcoming_row.copy()
            upcoming_row["consensus_num"] = pd.to_numeric(upcoming_row.get("consensus"), errors="coerce")
        meta = _calendar_meta()
        if "consensus_source" not in upcoming_row.index or pd.isna(upcoming_row.get("consensus_source", None)):
            upcoming_row = upcoming_row.copy()
            upcoming_row["consensus_source"] = meta.get("consensus_source")
            upcoming_row["consensus_as_of"] = meta.get("consensus_as_of")
        anchor = macro_cal.scenario_anchor(upcoming_row, hist_events)
        anchor_value = anchor.get("value")
        if anchor_value is None or not pd.notna(anchor_value):
            return

        with st.spinner(f"Building {event_type} scenario forecast for {asset}…"):
            hist_impact = scenario_impact_cached(asset, event_type, timeframe, window_minutes, window_before_h, window_after_h)
            spot = macro.current_spot(asset)
            forecast = macro.build_scenario_forecast(hist_impact, float(anchor_value))

        release_date = upcoming_row["date"]
        release_date = release_date.strftime("%Y-%m-%d") if hasattr(release_date, "strftime") else str(release_date)

        if forecast is None or spot is None:
            reason = "not enough historical surprise variance for this event type yet" if spot is not None else "couldn't fetch a live spot price"
            st.caption(f"**{event_type}** (next release {release_date}): scenario forecast unavailable — {reason}.")
            return

        ref = upcoming_row.get("reference_month")
        ref_bit = f" (reference {ref})" if isinstance(ref, str) and ref else ""
        if anchor["basis"] == "consensus":
            src = anchor.get("source") or "survey consensus"
            asof = anchor.get("as_of")
            asof_bit = f", as of {asof}" if asof else ""
            basis_bit = f"consensus from {src}{asof_bit}"
        else:
            basis_bit = "last print — no survey consensus available yet"
        st.markdown(f"**{event_type}** — next release **{release_date}**{ref_bit} · "
                    f"base case {_fmt_scenario_value(event_type, anchor_value)} ({basis_bit})")
        cols = st.columns(5)
        for col, (_, r) in zip(cols, forecast.iterrows()):
            move_usd = r["expected_move_pct"] / 100.0 * spot
            color = _SCENARIO_COLORS.get(r["scenario"], "#8f9aa8")
            arrow = "▲" if r["expected_move_pct"] > 0.01 else ("▼" if r["expected_move_pct"] < -0.01 else "▬")
            with col:
                st.markdown(f"""
    <div style="border-top:4px solid {color}; padding:10px 10px 12px; border-radius:6px;
                background:rgba(127,127,127,0.07); text-align:center;">
      <div style="font-size:0.74em; opacity:0.75; margin-bottom:6px; white-space:nowrap;">{r['scenario']}</div>
      <div style="font-size:1.2em; font-weight:700;">{_fmt_scenario_value(event_type, r['forecast_value'])}</div>
      <div style="font-size:0.95em; margin-top:8px; color:{color}; font-weight:600;">{arrow} ${abs(move_usd):,.0f}</div>
      <div style="font-size:0.72em; opacity:0.6; margin-top:2px;">{r['expected_move_pct']:+.2f}% {asset}</div>
    </div>
    """, unsafe_allow_html=True)
        n = int(forecast.attrs.get("n_samples", 0))
        st.caption(f"Scenario sizing = ±0.75σ / ±2σ of {event_type}'s own historical surprise (n={n} past releases); "
                   f"$ move = historical linear fit of {asset} {timeframe} reaction vs. surprise size, "
                   f"applied to the current spot (${spot:,.0f}). A historically-grounded range, not a prediction.")


    def render_asset_tab(asset: str, event_keys: tuple[str, ...], event_label: str, timeframe: str,
                          spider_pre_h: int, spider_post_h: int, bloomberg_span: str,
                          next_by_type: dict[str, pd.Series] | None = None) -> pd.DataFrame:
        window_minutes = macro.TIMEFRAME_MINUTES[timeframe]
        bloomberg_minutes = BLOOMBERG_SPAN_MINUTES[bloomberg_span]
        window_before_h = max(4, spider_pre_h)
        window_after_h = max(24, window_minutes // 60 + 4, spider_post_h, bloomberg_minutes // 60 + 1)

        with st.spinner(f"Fetching {asset} event reactions from Deribit…"):
            impact = build_impact_table_cached(asset, event_keys, timeframe, window_minutes, window_before_h, window_after_h)

        if impact.empty:
            st.info("No matching events with fetchable Deribit history for this asset/selection.")
            return impact

        if not impact["actual"].notna().any() or not impact["consensus"].notna().any():
            st.info("Actual/consensus fields are largely empty for these dates, so expectation-alignment "
                    "charts will be sparse — the bundled calendar's own data, not a fetch problem.")

        kpis = macro.summary_kpis(impact)
        st.subheader("At-a-glance summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Events compared", f"{kpis.get('events', 0)}")
        c2.metric("Avg |Actual Move|", f"{kpis.get('avg_abs_actual', np.nan):.2f}%")
        c3.metric("Avg Implied Move", f"{kpis.get('avg_implied', np.nan):.2f}%")
        c4.metric("Move Ratio > 1", f"{kpis.get('priced_outside_pct', np.nan):.1f}%")
        c5, c6, c7 = st.columns(3)
        c5.metric("Expectation alignment", f"{kpis.get('aligned_pct', np.nan):.1f}%")
        c6.metric("Up-first paths", f"{kpis.get('up_first_pct', np.nan):.1f}%")
        c7.metric("Typical first touch", kpis.get("first_touch", "—"))

        if next_by_type:
            st.markdown("---")
            st.subheader("🎯 Scenario Forecast — Next Release")
            for et, row in next_by_type.items():
                render_scenario_forecast(asset, et, row, timeframe, window_minutes, window_before_h, window_after_h)

        st.markdown("---")

        events = _events_by_keys(event_keys)
        ohlc_by_event = fetch_ohlc_by_event_cached(asset, event_keys, window_before_h, window_after_h)

        st.subheader(f"{asset} price timeline — events highlighted")
        st.caption("Daily candlesticks. Each shaded box marks one release's reaction window "
                   "(green = price up over the window, red = down).")
        sel_ts = [pd.Timestamp(t) for t in events["release_time_utc"]] if not events.empty else []
        if sel_ts:
            timeline_start = min(sel_ts) - pd.Timedelta(days=7)
            timeline_end = max(pd.Timestamp.now(tz=UTC), max(sel_ts)) + pd.Timedelta(days=3)
            daily_ohlc = macro.fetch_daily_ohlc_range(asset, int(timeline_start.timestamp() * 1000), int(timeline_end.timestamp() * 1000))
            _show(chart_event_timeline_candles(daily_ohlc, events, asset, event_label), key=f"{asset}_timeline")

        st.subheader(f"{event_label} Bloomberg-style reaction")
        st.caption("Each colored line is one past event's path from release to the selected span. "
                   "White dashed is the average response; green/red dotted are ±1 stdev bounds.")
        _show(chart_bloomberg_reaction(events, ohlc_by_event, bloomberg_minutes, bloomberg_span, event_label, asset),
              key=f"{asset}_bloomberg")

        st.subheader(f"{event_label} path comparison (T=0 at release)")
        st.caption("Each line is one event date, aligned to T=0 at release. Steeper slopes imply faster "
                   "repricing; early reversals suggest two-way flow/whipsaw.")
        _show(chart_event_spider(events, ohlc_by_event, spider_pre_h, spider_post_h), key=f"{asset}_spider")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.caption("Z-Score vs Actual Move: right/up = positive surprise with positive response. "
                       "Points far from the OLS line are outlier reactions.")
            _show(chart_scatter_z_vs_actual(impact, timeframe), key=f"{asset}_scatter_z")
        with col2:
            st.caption("Actual vs Implied Move: computed from release to the next Deribit daily options "
                       "expiry (08:00 UTC), not the reaction timeframe above. Green bars beat the implied "
                       "move (from DVOL); red bars fell short of it.")
            _show(chart_bar_actual_vs_implied(impact), key=f"{asset}_bar_ai")

        st.subheader(f"{event_label} move probability distribution")
        st.caption("Bell curve fitted to the reaction moves of the events loaded above (same selection and "
                   "timeframe as the other charts). Shaded bands are +/-1 and 2 stdev; white ticks are the actual events.")
        _show(chart_bell_curve(impact, timeframe), key=f"{asset}_bell")
        ds = move_distribution_stats(impact)
        if ds:
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Mean / Stdev", f"{ds['mu']:+.2f}% / {ds['sd']:.2f}%")
            b2.metric("P(up) normal | empirical", f"{ds['p_up_norm']*100:.0f}% | {ds['p_up_emp']*100:.0f}%")
            b3.metric("P(beyond 1sd) normal | empirical", f"{ds['p_gt1sd_norm']*100:.0f}% | {ds['p_gt1sd_emp']*100:.0f}%")
            b4.metric("68% / 95% range", f"{ds['mu']-ds['sd']:+.1f}..{ds['mu']+ds['sd']:+.1f}% / {ds['mu']-2*ds['sd']:+.1f}..{ds['mu']+2*ds['sd']:+.1f}%")
            if ds["n"] < 15:
                st.caption(f"Small sample (n={ds['n']}) - raise 'Number of recent events' for a more reliable curve.")

        st.subheader("DVOL Crush")
        st.caption("Mean % change in Deribit's DVOL index at each horizon after release, vs. a T−1h baseline. "
                   "Positive = vol crush (typical post-event pattern); negative = vol expansion.")
        _show(chart_dvol_crush(impact), key=f"{asset}_dvol_crush")

        with st.expander("Asymmetry & distributions", expanded=False):
            st.markdown(
                "**How to read this section** — Asymmetry bars compare upside vs downside excursion per "
                "event. Distribution shows typical move size and tail risk. Move ratio over time (>1 means "
                "realized exceeded implied) shows whether the market has been persistently under/over-pricing "
                "these releases."
            )
            a1, a2 = st.columns(2)
            with a1:
                _show(chart_asymmetry(impact), key=f"{asset}_asym")
            with a2:
                _show(chart_distribution(impact), key=f"{asset}_dist")
            _show(chart_move_ratio_over_time(impact), key=f"{asset}_moveratio")

        with st.expander("Decision vs expectations & path diagnostics", expanded=True):
            st.markdown(
                "**How to read this section** — Decision vs expectations compares the macro surprise "
                "(Actual − Consensus) to the realized move; same-sign quadrants are an *aligned* reaction, "
                "opposite-sign quadrants are *diverged* (positioning/liquidity dominated). Path diagnostics "
                "compares the endpoint move to the max excursion — high excursion with a small close move is a "
                "noisy/mean-reverting path."
            )
            d1, d2 = st.columns(2)
            with d1:
                _show(chart_decision_vs_expectations(impact, timeframe), key=f"{asset}_decision")
            with d2:
                _show(chart_path_dependency(impact, timeframe), key=f"{asset}_pathdiag")

            exp_summary = macro.expectations_summary_table(impact)
            if not exp_summary.empty:
                st.markdown("**Expectations response summary**")
                st.dataframe(exp_summary.round(3), hide_index=True, width="stretch")
            else:
                st.info("No actual/consensus values available for this selection yet.")

        st.subheader("Impact table")
        st.caption("`move_ratio > 1`: realized move exceeded the DVOL-implied move. `response_alignment`: "
                   "whether the move direction matched the surprise direction. `first_extreme`/`time_to_high/"
                   "low_min`: compact path-dependency diagnostics.")
        display_cols = ["date", "reference_month", "event", "actual", "consensus", "surprise", "expectation_bucket", "response_alignment",
                         "z_score", "dvol_before", "implied_move_pct", "actual_move_pct", "move_ratio",
                         "dvol_crush_1h", "dvol_crush_4h", "dvol_crush_24h", "dvol_crush_48h", "dvol_crush_72h",
                         "max_up_pct", "max_down_pct", "range_pct", "pre_event_drift_pct", "first_extreme",
                         "time_to_high_min", "time_to_low_min", "realized_vol_window_pct"]
        available = [c for c in display_cols if c in impact.columns]
        table_df = impact[available].copy()
        numeric_cols = table_df.select_dtypes(include="number").columns
        table_df[numeric_cols] = table_df[numeric_cols].round(3)

        def _highlight_mr(val):
            if pd.isna(val):
                return ""
            return "background-color: rgba(231, 76, 60, 0.25)" if val > 1 else ""

        if "move_ratio" in table_df.columns:
            st.dataframe(table_df.style.map(_highlight_mr, subset=["move_ratio"]), hide_index=True, width="stretch", height=420)
        else:
            st.dataframe(table_df, hide_index=True, width="stretch", height=420)

        return impact


    def _send_chart(fig: go.Figure | None, caption: str) -> bool:
        """Same images-only pattern established in pages/01/06/07/08 — a render
        failure is reported, never silently swapped for a text dump."""
        if fig is None:
            return False
        img = fx_style.fig_to_png(fig)
        if img is None:
            img = fx_style.fig_to_png(fig)  # one retry — kaleido occasionally misfires cold
        if img is None:
            return False
        return send_photo(img, caption=caption[:1024])


    def send_asset_report_to_telegram(asset: str, event_keys: tuple[str, ...], event_label: str, timeframe: str,
                                       spider_pre_h: int, spider_post_h: int, bloomberg_span: str,
                                       only: set | None = None) -> tuple[int, list[str]]:
        """Summary message + charts for one asset. ``only`` = Home blast selection
        (lib/blast.py "macro.*" keys); None = everything."""
        def _on(key: str) -> bool:
            return only is None or key in only
        window_minutes = macro.TIMEFRAME_MINUTES[timeframe]
        bloomberg_minutes = BLOOMBERG_SPAN_MINUTES[bloomberg_span]
        window_before_h = max(4, spider_pre_h)
        window_after_h = max(24, window_minutes // 60 + 4, spider_post_h, bloomberg_minutes // 60 + 1)
        impact = build_impact_table_cached(asset, event_keys, timeframe, window_minutes, window_before_h, window_after_h)
        if impact.empty:
            return 0, [f"{asset} (no data)"]

        events = _events_by_keys(event_keys)
        ohlc_by_event = fetch_ohlc_by_event_cached(asset, event_keys, window_before_h, window_after_h)

        kpis = macro.summary_kpis(impact)
        sent, failed = 0, []
        if _on("summary"):
            if send_message(
                f"📅 <b>Macro Event Impact – {asset}</b>\n\n"
                f"Events compared: {kpis.get('events', 0)}\n"
                f"Avg |Actual Move| ({timeframe}): {kpis.get('avg_abs_actual', float('nan')):.2f}%\n"
                f"Avg Implied Move: {kpis.get('avg_implied', float('nan')):.2f}%\n"
                f"Expectation alignment: {kpis.get('aligned_pct', float('nan')):.1f}%"
            ):
                sent += 1
            else:
                failed.append(f"{asset} - summary message")

        sel_ts = [pd.Timestamp(t) for t in events["release_time_utc"]] if not events.empty else []
        timeline_fig = None
        if sel_ts and _on("timeline"):
            timeline_start = min(sel_ts) - pd.Timedelta(days=7)
            timeline_end = max(pd.Timestamp.now(tz=UTC), max(sel_ts)) + pd.Timedelta(days=3)
            daily_ohlc = macro.fetch_daily_ohlc_range(asset, int(timeline_start.timestamp() * 1000), int(timeline_end.timestamp() * 1000))
            timeline_fig = chart_event_timeline_candles(daily_ohlc, events, asset, event_label)

        charts = [
            ("timeline", lambda: timeline_fig, f"{asset} - Price Timeline"),
            ("bloomberg", lambda: chart_bloomberg_reaction(events, ohlc_by_event, bloomberg_minutes, bloomberg_span, event_label, asset), f"{asset} - Bloomberg Reaction"),
            ("spider", lambda: chart_event_spider(events, ohlc_by_event, spider_pre_h, spider_post_h), f"{asset} - Path Comparison"),
            ("z_scatter", lambda: chart_scatter_z_vs_actual(impact, timeframe), f"{asset} - Z-Score vs Actual Move"),
            ("actual_implied", lambda: chart_bar_actual_vs_implied(impact), f"{asset} - Actual vs Implied Move"),
            ("dvol_crush", lambda: chart_dvol_crush(impact), f"{asset} - DVOL Crush"),
            ("asymmetry", lambda: chart_asymmetry(impact), f"{asset} - Asymmetry"),
            ("distribution", lambda: chart_distribution(impact), f"{asset} - Distribution"),
            ("move_ratio", lambda: chart_move_ratio_over_time(impact), f"{asset} - Move Ratio Over Time"),
            ("decision", lambda: chart_decision_vs_expectations(impact, timeframe), f"{asset} - Decision vs Expectations"),
            ("path_diag", lambda: chart_path_dependency(impact, timeframe), f"{asset} - Path Diagnostics"),
        ]
        for key, build, name in charts:
            if not _on(key):
                continue
            try:
                fig = build()
            except Exception:
                failed.append(f"{name} (build)")
                continue
            if fig is None:
                continue
            if _send_chart(fig, name):
                sent += 1
            else:
                failed.append(name)
        return sent, failed


    def send_all_reports_to_telegram(event_keys: tuple[str, ...], event_label: str, timeframe: str,
                                      spider_pre_h: int, spider_post_h: int, bloomberg_span: str,
                                      assets: list | None = None,
                                      only: set | None = None) -> tuple[int, list[str]]:
        total_sent, total_failed = 0, []
        for asset in (assets or macro.MACRO_ASSETS):
            sent, failed = send_asset_report_to_telegram(asset, event_keys, event_label, timeframe, spider_pre_h, spider_post_h, bloomberg_span, only=only)
            total_sent += sent
            total_failed.extend(failed)
        return total_sent, total_failed


    # ============================================================================
    # MAIN
    # ============================================================================


    def _fmt_sgt(ts) -> str:
        if ts is None or (isinstance(ts, float) and pd.isna(ts)):
            return ""
        try:
            from zoneinfo import ZoneInfo
            sgt = ZoneInfo("Asia/Singapore")
            t = pd.Timestamp(ts)
            if t.tzinfo is None:
                t = t.tz_localize("UTC")
            t = t.tz_convert(sgt); return f"{t.day} {t.strftime('%b %Y, %I:%M %p')} SGT"
        except Exception:
            return str(ts)


    def _show_calendar_status(cal: pd.DataFrame, meta: dict) -> None:
        """Short caption: as-of time, sources, reference vs release date, next NFP."""
        as_of = _fmt_sgt(meta.get("as_of")) or f"{fx_style.local_now():%d %b %Y %H:%M} {fx_style.DISPLAY_TZ_LABEL}"
        bits = [f"Live calendar as of {as_of}."]
        src = meta.get("actuals_source") or "bundled CSV"
        bits.append(f"Actuals: {src} (first prints already in the CSV are kept).")
        cons = meta.get("consensus_source")
        if cons:
            cons_asof = _fmt_sgt(meta.get("consensus_as_of")) or meta.get("consensus_as_of") or ""
            cons_bit = f"Consensus: {cons}" + (f" as of {cons_asof}" if cons_asof else "") + "."
            bits.append(cons_bit)
        else:
            bits.append("No live survey consensus was available; base case falls back to the last print where needed.")
        bits.append("Date = release date; Reference = the month the print is for.")
        stale = meta.get("stale") or []
        if stale:
            labels = ", ".join(f"{s['event']} ({s.get('reference_month') or s['date']})" for s in stale)
            st.warning("Still missing an official actual after the scheduled release: " + labels)
        unpublished = meta.get("unpublished") or []
        for u in unpublished:
            if u.get("note"):
                bits.append(u["note"])
        # Highlight the next NFP so release vs reference is unambiguous.
        nfp = cal[cal["event"] == "NFP"].copy()
        if "actual_num" not in nfp.columns:
            nfp["actual_num"] = pd.to_numeric(nfp.get("actual"), errors="coerce")
        last = nfp.dropna(subset=["actual_num"]).sort_values("date", ascending=False)
        nxt = nfp[nfp["actual_num"].isna()].sort_values("date")
        if not last.empty:
            r = last.iloc[0]
            rel = (f"{r['date'].day} {r['date'].strftime('%b %Y')}" if hasattr(r["date"], "strftime") else str(r["date"]))
            ref = r.get("reference_month") or ""
            bits.append(f"Latest NFP print: {r['actual_num']:+.0f}K for {ref}, released {rel}.")
        if not nxt.empty:
            r = nxt.iloc[0]
            rel = (f"{r['date'].day} {r['date'].strftime('%b %Y')}" if hasattr(r["date"], "strftime") else str(r["date"]))
            ref = r.get("reference_month") or ""
            cons = r.get("consensus")
            cons_bit = ""
            try:
                if pd.notna(cons) and str(cons).strip() != "":
                    cons_bit = f" Consensus {float(cons):+.0f}K."
            except (TypeError, ValueError):
                pass
            bits.append(f"Next NFP: {ref} jobs, scheduled for release {rel} at 8:30 AM ET (9:30 PM SGT).{cons_bit}")
        st.caption(" ".join(bits))


    ASSET_NAMES = {"BTC": "₿ Bitcoin (BTC)", "ETH": "⟠ Ethereum (ETH)"}


    def main() -> None:
        st.title("📅 Macro Event Impact")

        with st.expander("📖 How to Use This Dashboard", expanded=False):
            st.markdown("""
            Explores how **BTC/ETH price and implied vol** react to scheduled US macro releases
            (CPI, FOMC, NFP — from the bundled calendar, topped up live from FRED and a
            public survey-consensus feed), and whether the reaction was already "priced in"
            ahead of time. Scoped to **BTC/ETH only** (both have a Deribit DVOL index —
            SOL/HYPE don't). The **date** is the release date; **Reference** is the month
            the print is for (the October 2026 NFP was released 6 Nov 2026). The scenario
            **base case** is the survey consensus for the next release, not the last print.

            - **Surprise Z-score** — `(actual − consensus) / historical std of that event
              type's surprises` (expanding-window, so early history isn't scored against a
              full-sample std it couldn't have known at the time).
            - **Implied move** — DVOL (annualized) scaled down to the selected reaction
              window: `daily_vol = DVOL/√365`, `implied_move = daily_vol·√(window/1440)·100`.
            - **Move ratio** — actual move ÷ implied move. >1 means the release moved price
              further than options had priced in.
            - **DVOL Crush** — % change in the DVOL index at 1h/4h/24h/48h/72h after release
              vs. a T−1h baseline — the vol-crush that typically follows a scheduled event.
            - **Path diagnostics** — which extreme (high/low) came first and how long each
              took, plus the larger of the two excursions vs. the close-to-close move.
            - **Price timeline** — daily candles with each selected release's reaction window
              shaded. **Bloomberg-style reaction** — every selected event's path overlaid from
              release to the chosen span, plus the mean response ± 1 stdev. **Path comparison
              (spider)** — the same idea over a longer, symmetric pre/post window around T=0.

            **Number of recent events** below sets how many of the most recent past
            releases (matching the type filter) go into every chart and the impact table.

            Release times are recovered via a fixed per-event-type ET lookup (DST-aware,
            `lib/macro.py:RELEASE_TIME_ET`) since the bundled calendar has no `time` column —
            FOMC decisions are pinned to 14:00 ET, everything else to the standard 8:30am ET
            slot most US macro prints share.
            """)

        st.markdown("---")

        _blast_step = blast.active_step("macro")   # Home chart blast; clears the flag if Telegram isn't set up
        if _blast_step is not None:
            blast.banner(_blast_step)
            cache_lib.clear_all_caches()

        cal = _load_calendar()
        if cal is None or cal.empty:
            st.error(f"❌ Could not load the macro events calendar from `{CSV_PATH.name}`.")
            blast.abort("macro", "macro events calendar unavailable")
            return

        _show_calendar_status(cal, _calendar_meta())

        event_types_all = sorted(cal["event"].unique().tolist())

        col1, col2 = st.columns([2, 1])
        with col1:
            event_types = st.multiselect("Event types", event_types_all, default=event_types_all)
        with col2:
            timeframe = st.selectbox("Reaction timeframe", macro.TIMEFRAME_OPTIONS, index=macro.TIMEFRAME_OPTIONS.index("1h"))

        if not event_types:
            st.warning("Select at least one event type.")
            blast.abort("macro", "no event type selected on the page")
            return

        candidates = _candidate_events(event_types)  # most recent first
        if candidates.empty:
            st.warning("No past events match the selected event type(s).")
            blast.abort("macro", "no past events match")
            return
        n_recent = st.number_input(
            f"Number of recent events ({len(candidates)} match the type filter above)",
            min_value=1, max_value=len(candidates), value=min(DEFAULT_RECENT_EVENTS, len(candidates)), step=1,
            help="Pulls in exactly this many of the most recent matching releases — most recent first.",
        )
        picked = candidates.head(int(n_recent))
        event_keys = tuple(sorted(picked["_key"].tolist()))
        event_label = event_types[0] if len(event_types) == 1 else "Selected"

        with st.expander("Path comparison / Bloomberg reaction settings", expanded=False):
            s1, s2, s3 = st.columns(3)
            with s1:
                spider_pre_h = st.selectbox("Spider: hours before T0", SPIDER_HOURS_BEFORE_OPTIONS, index=1)
            with s2:
                spider_post_h = st.selectbox("Spider: hours after T0", SPIDER_HOURS_AFTER_OPTIONS, index=1)
            with s3:
                bloomberg_span = st.selectbox("Bloomberg reaction span", list(BLOOMBERG_SPAN_MINUTES.keys()), index=3)

        st.caption(f"📅 Last updated: {fx_style.local_now():%d %b %Y %H:%M:%S} {fx_style.DISPLAY_TZ_LABEL} — {len(picked)} event(s) selected")
        st.markdown("---")

        if _blast_step is not None:
            # The page's settings (on a fresh visit: the defaults — every event
            # type, last 5 releases, 1h reaction) drive what's sent.
            try:
                with st.spinner("Sending Macro Event Impact reports…"):
                    _sent, _failed = send_all_reports_to_telegram(
                        event_keys, event_label, timeframe, spider_pre_h, spider_post_h, bloomberg_span,
                        assets=blast.assets_for(_blast_step), only=blast.selected(_blast_step))
            except Exception as _exc:  # never leave the flag stuck on a build error
                _sent, _failed = 0, [f"Macro Event Impact failed: {_exc}"]
            blast.finish(_blast_step, _sent, _failed)

        now_utc = pd.Timestamp.now(tz=UTC)
        future = cal[(cal["event"].isin(event_types)) & (cal["release_time_utc"] > now_utc)].sort_values("date")
        # nearest upcoming row per event type, for the per-asset scenario forecast below
        next_by_type = {et: g.iloc[0] for et, g in future.groupby("event") if not g.empty}

        tabs = st.tabs([ASSET_NAMES.get(a, a) for a in macro.MACRO_ASSETS])
        for tab, asset in zip(tabs, macro.MACRO_ASSETS):
            with tab:
                render_asset_tab(asset, event_keys, event_label, timeframe, spider_pre_h, spider_post_h, bloomberg_span, next_by_type)

        if not future.empty:
            st.markdown("---")
            st.subheader("Upcoming events")
            st.caption("Date is the release date (8:30 AM ET for CPI/NFP, 2:00 PM ET for FOMC). "
                       "Reference is the month the print is for.")
            show_cols = [c for c in ["date", "reference_month", "event", "consensus", "prior",
                                      "release_time_utc", "note"] if c in future.columns]
            st.dataframe(future[show_cols].head(20), hide_index=True, width="stretch")

        with st.sidebar:
            cache_lib.render_refresh_button(help="Clear cache and refetch the calendar (FRED actuals and survey consensus), plus price/DVOL from Deribit.")

            st.markdown("---")
            st.subheader("📱 Telegram Reports")
            st.caption("Send Macro Event Impact reports to Telegram")
            if not is_configured():
                st.warning("Telegram not configured — set bot_token and chat_id (see lib/telegram.py).")
            else:
                if st.button("📤 Send All Reports to Telegram", width="stretch", type="primary", key="macro_telegram_all"):
                    with st.spinner("Generating and sending all reports to Telegram..."):
                        sent, failed = send_all_reports_to_telegram(event_keys, event_label, timeframe, spider_pre_h, spider_post_h, bloomberg_span)
                    if failed:
                        st.warning(f"Sent {sent} chart(s). Failed: {', '.join(failed)}")
                    else:
                        st.success(f"Sent {sent} chart(s) to Telegram.")


    main()
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(_mem_hub)
    _mem_hub.reclaim_memory(globals())
