"""Figure for the Bitcoin realized profit and loss chart (data and maths in ``lib.btc_onchain``).

White card, dark text, branded ours ("MCM Analytics"), same look as the 10x and
Ecoinometrics charts. Left axis (linear): realized loss and realized profit as a
share of realized cap. Right axis (log): Bitcoin price, realized price, all-time
highs. Pink background bars mark the days realized loss exceeded realized profit.
"""
from __future__ import annotations

import math
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import btc_onchain as oc

BG, INK, MUTED, GRID = "#FFFFFF", "#1A1A1A", "#6B6B6B", "#E6E6E6"
ORANGE, NAVY, RED, GREEN, PINK = "#F7931A", "#1F3A93", "#B3202A", "#2E9E4F", "rgba(255,182,193,0.38)"
FONT = "Poppins, 'Helvetica Neue', Arial, sans-serif"
DAY_MS = 86_400_000
TITLE = "Bitcoin realized profit and loss (% of realized cap)"


def _layout(fig: go.Figure, title: str, subtitle: str, notes: str, height: int = 640) -> None:
    sub = "<br>".join(textwrap.wrap(subtitle, 110)) if subtitle else ""
    top = 60 + (22 * (sub.count("<br>") + 1) if sub else 0)
    fig.update_layout(
        template="plotly_white", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(family=FONT, color=INK, size=14),
        title=dict(text=f"<b>{title}</b>", x=0, xref="paper", xanchor="left", y=0.99, yanchor="top",
                   font=dict(size=22, color=INK)),
        margin=dict(l=70, r=70, t=top + 40, b=120),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK, size=12)),
        hovermode="x unified", hoverlabel=dict(bgcolor=BG, font_color=INK, bordercolor=GRID),
        bargap=0,
    )
    if sub:
        fig.add_annotation(text=sub, xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                           yshift=44, showarrow=False, align="left", font=dict(size=15, color=INK))
    if notes:
        fig.add_annotation(text="<br>".join(textwrap.wrap(notes, 125)), xref="paper", yref="paper", x=0, y=-0.1,
                           xanchor="left", yanchor="top", showarrow=False, align="left",
                           font=dict(size=11, color=MUTED))
    fig.add_annotation(text="MCM Analytics", xref="paper", yref="paper", x=1.0, y=-0.1, xanchor="right",
                       yanchor="top", showarrow=False, font=dict(size=16, color=MUTED))


def figure_realized_pl(df: pd.DataFrame, stats: dict, note: str = "") -> go.Figure:
    """The chart. ``df`` and ``stats`` come from ``btc_onchain.build_frame`` and ``frame_stats``."""
    has_pl = stats["has_pl"]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    ymax = None
    if has_pl:
        top = float(df[["loss_pct", "profit_pct"]].max().max())
        ymax = max(math.ceil(top * 1.1 / 0.0025) * 0.0025, oc.REF_LEVEL * 1.5)   # round up to a 0.25% step
        shade = df.index[df["loss_gt_profit"]]
        fig.add_trace(go.Bar(x=shade, y=[ymax] * len(shade), width=DAY_MS, name="Losses > profit",
                             marker=dict(color=PINK, line=dict(width=0)), hoverinfo="skip"),
                      secondary_y=False)
        fig.add_trace(go.Scatter(x=df.index, y=df["profit_pct"], name="Realized profit (LHS)",
                                 line=dict(color="rgba(46,158,79,0.75)", width=0.9, dash="dash"),
                                 hovertemplate="%{y:.3%}"), secondary_y=False)
        fig.add_trace(go.Scatter(x=df.index, y=df["loss_pct"], name="Realized loss (LHS)",
                                 line=dict(color=RED, width=1.2), fill="tozeroy",
                                 fillcolor="rgba(179,32,42,0.55)", hovertemplate="%{y:.3%}"),
                      secondary_y=False)
        fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y", y0=oc.REF_LEVEL, y1=oc.REF_LEVEL,
                      line=dict(color=MUTED, width=1, dash="dot"), layer="below")
        fig.add_annotation(text="0.3% of realized cap", xref="paper", x=0.005, yref="y", y=oc.REF_LEVEL,
                           yanchor="bottom", xanchor="left", showarrow=False, font=dict(size=10, color=MUTED))
    fig.add_trace(go.Scatter(x=df.index, y=df["realized_price"], name="Realized price (RHS)",
                             line=dict(color=NAVY, width=1.8), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (RHS)",
                             line=dict(color=ORANGE, width=1.8), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    ath = df[df["ath"]]
    if len(ath):
        fig.add_trace(go.Scatter(x=ath.index, y=ath["price"], mode="markers", name="All-time high (RHS)",
                                 marker=dict(color=NAVY, size=5), hovertemplate="All-time high $%{y:,.0f}"),
                      secondary_y=True)
    x0, x1 = df.index[0], df.index[-1]
    for name, d in oc.HALVINGS:
        ts = pd.Timestamp(d)
        if x0 <= ts <= x1:
            fig.add_shape(type="line", xref="x", yref="paper", x0=ts, x1=ts, y0=0, y1=1,
                          line=dict(color=INK, width=1.2, dash="dash"), layer="below")
            fig.add_annotation(text=name, xref="x", yref="paper", x=ts, y=0.995, yanchor="top", xanchor="left",
                               showarrow=False, font=dict(size=11, color=INK))
    lo, hi = float(df["price"].min()), float(df["price"].max())
    if df["realized_price"].notna().any():
        lo, hi = min(lo, float(df["realized_price"].min())), max(hi, float(df["realized_price"].max()))
    sub = (f"Bitcoin &#36;{stats['price']:,.0f} · realized price "
           + (f"&#36;{stats['realized_price']:,.0f}" if stats["realized_price"] else "n/a")
           + (f" · realized loss {stats['loss_pct']:.2%} vs profit {stats['profit_pct']:.2%} of realized cap "
              f"({stats['pl_date']:%d %b %Y})" if has_pl else " · realized profit and loss unavailable right now"))
    notes = ("Realized loss and profit: USD realized on coins moved that day, divided by realized cap (market cap / MVRV); "
             "pink bars = days loss exceeded profit; dotted line = 0.3% of realized cap. "
             "Realized price = price / MVRV. Sources: BGeometrics (realized profit and loss, free tier, fetched live) "
             "and CoinMetrics Community (price, MVRV, market cap)." + (f" {note}" if note else ""))
    _layout(fig, TITLE, sub, notes)
    fig.update_xaxes(showgrid=False, linecolor=MUTED, tickfont=dict(color=INK), tickformat="%b-%y",
                     range=[x0 - pd.Timedelta(days=6), x1 + pd.Timedelta(days=6)])
    fig.update_yaxes(secondary_y=False, title_text="% of realized cap", tickformat=".1%",
                     range=[0, ymax] if has_pl else [0, 1], showgrid=True, gridcolor=GRID, zeroline=False,
                     tickfont=dict(color=INK), visible=True if has_pl else False)
    fig.update_yaxes(secondary_y=True, type="log", range=[math.log10(lo * 0.85), math.log10(hi * 1.2)],
                     tickformat="$,.0f", showgrid=False, tickfont=dict(color=INK), title_text="USD (log scale)")
    return fig
