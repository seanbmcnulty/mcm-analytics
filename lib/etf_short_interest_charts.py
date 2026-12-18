"""Figures for spot Bitcoin ETF short interest on the Ecoinometrics page (data in lib.etf_short_interest).

Page look from lib.eco_style (white card, serif headline); titles and captions are our own words."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import eco_style as es
from lib import etf_short_interest as si

CADENCE = "FINRA reports twice a month (settlement around the 15th and month-end), about 7 business days later."

# Stacking order and colours for the all-ETF chart: IBIT first, then the next largest, the rest together.
STACK = [("IBIT", es.ORANGE), ("FBTC", es.TEAL), ("GBTC", "#7B5EA7"), ("BITB", es.YELLOW),
         ("ARKB", "#3B7A57"), ("BTC", "#C97B84")]
OTHERS = ("HODL", "BRRR", "BTCO", "EZBC", "BTCW")
OTHERS_COLOUR = "#B8BFC2"


def _empty(title: str, highlight: str) -> tuple[go.Figure, str]:
    fig = go.Figure()
    es.style(fig, title, highlight, "No short-interest data.", "")
    fig.add_annotation(text="No short-interest data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font=dict(family=es.SERIF, size=18, color=es.MUTED))
    return fig, "No short-interest data."


def _panel_axes(fig: go.Figure) -> None:
    fig.update_xaxes(showgrid=False, linecolor=es.MUTED, tickfont=dict(size=13, color=es.INK, family=es.SERIF))
    fig.update_yaxes(showgrid=True, gridcolor=es.GRID, griddash="dash", gridwidth=1, linecolor=es.MUTED,
                     tickfont=dict(size=13, color=es.INK, family=es.SERIF),
                     title_font=dict(size=14, color=es.INK, family=es.SERIF))
    fig.update_xaxes(tickformat="%b %Y")


def _legend(fig: go.Figure) -> None:
    """Horizontal legend just above the upper panel (these figures carry no in-figure subtitle)."""
    fig.update_layout(showlegend=True, legend=dict(
        orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, traceorder="normal",
        font=dict(family=es.SERIF, size=12, color=es.INK), bgcolor="rgba(255,255,255,0.85)"))


def _usd(v: float) -> str:
    return f"{v / 1e9:,.2f}B USD" if abs(v) >= 1e9 else f"{v / 1e6:,.0f}M USD"


# ------------------------------------------------------------------ 1. IBIT
def figure_ibit_short_interest(df: pd.DataFrame | None) -> tuple[go.Figure, str]:
    title = "Short Interest in IBIT, the Largest Spot Bitcoin ETF"
    if df is None or df.empty or si.ibit_view(df).empty:
        return _empty(title, "IBIT")
    d = si.ibit_view(df).dropna(subset=["usd_short"])
    last = d.iloc[-1]
    peak_day = d["usd_short"].idxmax()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07,
                        specs=[[{"secondary_y": True}], [{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=d.index, y=d["usd_short"] / 1e9, name="IBIT short interest (US$)",
        marker=dict(color=es.ORANGE, line=dict(width=0)),
        customdata=d[["shares_short", "days_to_cover"]].to_numpy(),
        hovertemplate="%{x|%d %b %Y}: %{y:,.2f}B US$<br>%{customdata[0]:,.0f} shares, "
                      "%{customdata[1]:.2f} days to cover<extra></extra>"), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=d.index, y=d["close"], name="IBIT close (right)", mode="lines",
        line=dict(color=es.INK, width=2),
        hovertemplate="%{x|%d %b %Y}: IBIT $%{y:,.2f}<extra></extra>"), row=1, col=1, secondary_y=True)
    fig.add_trace(go.Scatter(
        x=d.index, y=d["shares_short"] / 1e6, name="Shares short (millions)", mode="lines+markers",
        line=dict(color=es.TEAL, width=2), marker=dict(size=5),
        hovertemplate="%{x|%d %b %Y}: %{y:,.1f}M shares short<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=d.index, y=d["days_to_cover"], name="Days to cover (right)", mode="lines",
        line=dict(color=es.MUTED, width=1.5, dash="dot"),
        hovertemplate="%{x|%d %b %Y}: %{y:.2f} days to cover<extra></extra>"), row=2, col=1, secondary_y=True)

    chg = (last["shares_short"] / last["prev_shares_short"] - 1) if last["prev_shares_short"] else float("nan")
    chg_txt = f", {'up' if chg >= 0 else 'down'} {abs(chg):.0%} from the prior settlement" if chg == chg else ""
    sub = (f"As of the {d.index[-1]:%d %b %Y} settlement, {last['shares_short'] / 1e6:,.1f} million IBIT shares were "
           f"sold short, worth {_usd(last['usd_short'])} at the {last['close']:,.2f} USD close{chg_txt}. "
           f"The dollar peak was {_usd(d['usd_short'].max())} on {peak_day:%d %b %Y}.")
    notes = ("Notes: bars = FINRA short interest (open short positions, not daily short-sale volume) on each settlement "
             "date, times that day's IBIT close. " + CADENCE + " Lower panel: shares short and days to cover "
             "(shares short / average daily volume). Source: FINRA Equity Short Interest; Yahoo Finance closes.")
    es.style(fig, title, "IBIT", "", notes, height=760)
    _panel_axes(fig)
    fig.update_yaxes(title_text="Short interest (billion US$)", rangemode="tozero", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="IBIT close (US$)", showgrid=False, rangemode="tozero", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="Shares short (millions)", rangemode="tozero", row=2, col=1)
    fig.update_yaxes(title_text="Days to cover", showgrid=False, rangemode="tozero", row=2, col=1, secondary_y=True,
                     tickfont=dict(size=13, color=es.MUTED, family=es.SERIF))
    _legend(fig)
    fig.update_layout(bargap=0.25, margin=dict(r=80, b=170))
    return fig, sub


# ------------------------------------------------------------------ 2. all spot BTC ETFs
def figure_all_etf_short_interest(df: pd.DataFrame | None) -> tuple[go.Figure, str]:
    title = "Short Interest Across the US Spot Bitcoin ETFs"
    if df is None or df.empty:
        return _empty(title, "Bitcoin")
    w = si.usd_panel(df)
    w = w[w.index >= pd.Timestamp("2024-01-31")]      # first settlement with every January-2024 launch
    if w.empty:
        return _empty(title, "Bitcoin")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
    for t, col in STACK:
        fig.add_trace(go.Bar(x=w.index, y=w[t].fillna(0) / 1e9, name=t, marker=dict(color=col, line=dict(width=0)),
                             hovertemplate="%{x|%d %b %Y} " + t + ": %{y:,.3f}B US$<extra></extra>"), row=1, col=1)
    oth = w[list(OTHERS)].sum(axis=1, min_count=1).fillna(0)
    fig.add_trace(go.Bar(x=w.index, y=oth / 1e9, name="Others (HODL, BRRR, BTCO, EZBC, BTCW)",
                         marker=dict(color=OTHERS_COLOUR, line=dict(width=0)),
                         hovertemplate="%{x|%d %b %Y} others: %{y:,.3f}B US$<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=w.index, y=w["ibit_share"] * 100, name="IBIT share of the total", mode="lines+markers",
                             line=dict(color=es.ORANGE, width=2), marker=dict(size=5),
                             hovertemplate="%{x|%d %b %Y}: IBIT %{y:.1f}% of total<extra></extra>"), row=2, col=1)

    last_day = w.index[-1]
    last = w.iloc[-1]
    peak_day = w["total"].idxmax()
    incomplete = w.index[~w["complete"].astype(bool)]
    sub = (f"As of the {last_day:%d %b %Y} settlement, short positions in the {len(si.TICKERS)} US spot Bitcoin ETFs "
           f"were worth {_usd(last['total'])}; IBIT alone held {last['ibit_share']:.0%} of that. "
           f"The total peaked at {_usd(w['total'].max())} on {peak_day:%d %b %Y}.")
    notes = ("Notes: stacked bars = each ETF's FINRA short interest times its close on the settlement date (as-traded "
             "prices, so share splits do not distort the dollars); \"Others\" = HODL, BRRR, BTCO, EZBC and BTCW. "
             "Lower panel: IBIT's share of the total. " + CADENCE + " Source: FINRA Equity Short Interest; "
             "Yahoo Finance closes.")
    if len(incomplete):
        notes += " Dates missing a price or a report for one ETF: " + ", ".join(f"{d:%d %b %Y}" for d in incomplete) + "."
    es.style(fig, title, "Bitcoin", "", notes, height=760)
    _panel_axes(fig)
    fig.update_layout(barmode="stack", bargap=0.25, margin=dict(b=170))
    fig.update_yaxes(title_text="Short interest (billion US$)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="IBIT share of total", ticksuffix="%", range=[0, 100], row=2, col=1)
    _legend(fig)
    return fig, sub
