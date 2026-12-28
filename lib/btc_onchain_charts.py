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

# =========================================================== extended on-chain set (17 Dec 2026)
PURPLE, TEAL, BLUE, GOLD = "#6A3D9A", "#00838F", "#3A7BD5", "#C9A227"
BAND_LOW, BAND_HIGH = "rgba(46,158,79,0.12)", "rgba(179,32,42,0.12)"


def _halvings(fig: go.Figure, x0, x1, row=None, col=None) -> None:
    for name, d in oc.HALVINGS:
        ts = pd.Timestamp(d)
        if x0 <= ts <= x1:
            kw = dict(row=row, col=col) if row is not None else {}
            fig.add_vline(x=ts, line=dict(color=INK, width=1, dash="dash"), opacity=0.6, **kw)


def _axes(fig: go.Figure) -> None:
    fig.update_xaxes(showgrid=False, linecolor=MUTED, tickfont=dict(color=INK), tickformat="%b-%y")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK), linecolor=MUTED)


def _price_log(fig, row, col, secondary=False, title="USD (log scale)"):
    fig.update_yaxes(type="log", tickformat="$,.0f", title_text=title, showgrid=False,
                     tickfont=dict(color=INK), row=row, col=col, secondary_y=secondary)


def figure_mvrv(df: pd.DataFrame) -> go.Figure:
    """MVRV and Bitcoin price (top), MVRV Z-score and NUPL (bottom). ``df`` from ``oc.mvrv_frame``."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, row_heights=[0.58, 0.42],
                        specs=[[{"secondary_y": True}], [{"secondary_y": True}]])
    top_mvrv = max(8.0, float(df.loc[df.index >= "2011-06-01", "mvrv"].max()) * 1.1)
    zmax = max(8.0, float(df["mvrv_z"].max()) * 1.05)
    fig.add_hrect(y0=0, y1=1, fillcolor=BAND_LOW, line_width=0, row=1, col=1)
    fig.add_hline(y=1, line=dict(color=GREEN, width=1, dash="dot"), row=1, col=1,
                  annotation_text="MVRV 1: price = realized price", annotation_position="top left",
                  annotation_font=dict(size=10, color=MUTED))
    fig.add_hrect(y0=3.5, y1=max(3.6, float(df["mvrv"].max()) * 1.05, 200), fillcolor=BAND_HIGH, line_width=0, row=1, col=1)
    fig.add_hline(y=3.5, line=dict(color=RED, width=1, dash="dot"), row=1, col=1,
                  annotation_text="MVRV 3.5: past cycle tops", annotation_position="bottom left",
                  annotation_font=dict(size=10, color=MUTED))
    fig.add_trace(go.Scatter(x=df.index, y=df["mvrv"], name="MVRV", line=dict(color=NAVY, width=1.4),
                             hovertemplate="%{y:.2f}"), row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (log, RHS)",
                             line=dict(color=ORANGE, width=1.3), hovertemplate="$%{y:,.0f}"),
                  row=1, col=1, secondary_y=True)
    z = df["mvrv_z"]
    fig.add_hrect(y0=min(-1.0, float(z.min()) * 1.1), y1=0, fillcolor=BAND_LOW, line_width=0, row=2, col=1)
    fig.add_hrect(y0=7, y1=zmax * 1.2, fillcolor=BAND_HIGH, line_width=0, row=2, col=1)
    fig.add_hline(y=0, line=dict(color=GREEN, width=1, dash="dot"), row=2, col=1)
    fig.add_hline(y=7, line=dict(color=RED, width=1, dash="dot"), row=2, col=1,
                  annotation_text="Z-score 7: past cycle tops", annotation_position="bottom left",
                  annotation_font=dict(size=10, color=MUTED))
    fig.add_trace(go.Scatter(x=df.index, y=z, name="MVRV Z-score", line=dict(color=PURPLE, width=1.4),
                             hovertemplate="%{y:.2f}"), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["nupl"], name="NUPL (RHS)", line=dict(color=TEAL, width=1.2),
                             hovertemplate="%{y:.2f}"), row=2, col=1, secondary_y=True)
    last = df.iloc[-1]
    sub = (f"{df.index[-1]:%d %b %Y}: MVRV {last['mvrv']:.2f} · Z-score {last['mvrv_z']:.2f} · "
           f"NUPL {last['nupl']:.2f} · Bitcoin &#36;{last['price']:,.0f}")
    notes = ("MVRV = market cap / realized cap. MVRV Z-score = (market cap - realized cap) / expanding standard deviation "
             "of market cap. NUPL = 1 - 1 / MVRV (net unrealized profit/loss). Green band: MVRV below 1 or Z-score below 0 "
             "(price under the average holder cost); red band: MVRV above 3.5 or Z-score above 7 (past cycle tops). "
             "Dashed vertical lines = halvings. Source: CoinMetrics Community.")
    _layout(fig, "Bitcoin MVRV and MVRV Z-score", sub, notes, height=820)
    _halvings(fig, df.index[0], df.index[-1], row=1, col=1)
    _axes(fig)
    fig.update_yaxes(title_text="MVRV (log scale)", type="log", row=1, col=1, secondary_y=False, showgrid=True,
                     range=[np.log10(0.3), np.log10(top_mvrv)])
    _price_log(fig, 1, 1, secondary=True)
    fig.update_yaxes(title_text="Z-score", row=2, col=1, secondary_y=False, showgrid=True,
                     range=[min(-1.0, float(z.min()) * 1.1), zmax])
    fig.update_yaxes(title_text="NUPL", row=2, col=1, secondary_y=True, showgrid=False, tickfont=dict(color=TEAL))
    fig.update_annotations(font=dict(family=FONT))
    return _legend_below(fig)


def figure_puell(df: pd.DataFrame) -> go.Figure:
    """Puell Multiple with cycle bands and Bitcoin price on a log right axis. ``df`` from ``oc.puell_frame``."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    top = 6.0   # early-2011 spikes above 6 are clipped so later cycles stay readable
    fig.add_hrect(y0=0, y1=0.5, fillcolor=BAND_LOW, line_width=0)
    fig.add_hrect(y0=4, y1=top, fillcolor=BAND_HIGH, line_width=0)
    fig.add_hline(y=0.5, line=dict(color=GREEN, width=1, dash="dot"), annotation_text="0.5: miner stress / cycle lows",
                  annotation_position="top left", annotation_font=dict(size=10, color=MUTED))
    fig.add_hline(y=4, line=dict(color=RED, width=1, dash="dot"), annotation_text="4: cycle highs",
                  annotation_position="bottom left", annotation_font=dict(size=10, color=MUTED))
    fig.add_trace(go.Scatter(x=df.index, y=df["puell"], name="Puell Multiple (LHS)", line=dict(color=NAVY, width=1.3),
                             hovertemplate="%{y:.2f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (log, RHS)",
                             line=dict(color=ORANGE, width=1.3), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    last = df.iloc[-1]
    sub = f"{df.index[-1]:%d %b %Y}: Puell Multiple {last['puell']:.2f} · Bitcoin &#36;{last['price']:,.0f}"
    notes = ("Puell Multiple = daily value of newly issued Bitcoin in USD (block subsidy) / its 365-day average. "
             "Below 0.5 miner revenue is far under its yearly norm (seen near cycle lows); above 4 it is far above "
             "(seen near cycle highs). The axis stops at 6, so the 2011 and 2013 spikes are clipped. "
             "Dashed vertical lines = halvings. Source: CoinMetrics Community.")
    _layout(fig, "Bitcoin Puell Multiple", sub, notes, height=640)
    _halvings(fig, df.index[0], df.index[-1])
    _axes(fig)
    fig.update_yaxes(title_text="Puell Multiple", range=[0, top], secondary_y=False, showgrid=True)
    _price_log(fig, 1, 1, secondary=True)
    return _legend_below(fig)


def figure_exchange(df: pd.DataFrame, start: str = "2013-01-01") -> go.Figure:
    """Exchange BTC supply and share of supply (top), 30-day net exchange flow (bottom). ``df`` from ``oc.exchange_frame``."""
    df = df[df.index >= pd.Timestamp(start)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.58, 0.42],
                        specs=[[{"secondary_y": True}], [{"secondary_y": False}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["exchange_btc"] / 1e6, name="BTC on exchanges (millions, LHS)",
                             line=dict(color=NAVY, width=1.5), hovertemplate="%{y:.3f}M"), row=1, col=1,
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["exchange_share"], name="Share of supply (RHS)",
                             line=dict(color=TEAL, width=1.2, dash="dot"), hovertemplate="%{y:.1%}"), row=1, col=1,
                  secondary_y=True)
    nf = df["net_flow_30d"]
    fig.add_trace(go.Scatter(x=df.index, y=nf.where(nf >= 0), name="Net inflow, 30-day sum", fill="tozeroy",
                             line=dict(color=RED, width=0.6), fillcolor="rgba(179,32,42,0.55)",
                             hovertemplate="%{y:,.0f} BTC", connectgaps=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=nf.where(nf < 0), name="Net outflow, 30-day sum", fill="tozeroy",
                             line=dict(color=GREEN, width=0.6), fillcolor="rgba(46,158,79,0.55)",
                             hovertemplate="%{y:,.0f} BTC", connectgaps=False), row=2, col=1)
    last = df.iloc[-1]
    yr = df[df.index <= df.index[-1] - pd.Timedelta(days=365)]
    yoy = (f" · a year earlier {yr['exchange_btc'].iloc[-1] / 1e6:.2f}M" if len(yr) else "")
    sub = (f"{df.index[-1]:%d %b %Y}: {last['exchange_btc'] / 1e6:.2f}M BTC on exchanges "
           f"({last['exchange_share']:.1%} of supply){yoy} · 30-day net flow {last['net_flow_30d']:+,.0f} BTC")
    notes = ("Exchange supply = CoinMetrics SplyExNtv (BTC in addresses it labels as exchanges). Net flow = BTC sent to "
             "exchanges minus BTC sent from them; daily values are noisy, so the lower panel shows the rolling 30-day sum "
             "(positive = net inflow, often read as potential selling supply; negative = net outflow). CoinMetrics' exchange "
             "labels build up over the early years, so the chart starts in 2013. Source: CoinMetrics Community.")
    _layout(fig, "Bitcoin exchange supply and 30-day net flow", sub, notes, height=800)
    _halvings(fig, df.index[0], df.index[-1], row=1, col=1)
    _axes(fig)
    fig.update_yaxes(title_text="Million BTC", row=1, col=1, secondary_y=False, showgrid=True)
    fig.update_yaxes(title_text="Share of supply", tickformat=".0%", row=1, col=1, secondary_y=True, showgrid=False)
    fig.update_yaxes(title_text="BTC (30-day sum)", tickformat=",.0f", row=2, col=1, showgrid=True)
    return _legend_below(fig)


def figure_hashrate(df: pd.DataFrame, diff: dict | None = None, start: str = "2010-07-18") -> go.Figure:
    """Hashrate with 30d/60d Hash Ribbons (top) and difficulty with adjustments (bottom)."""
    df = df[df.index >= pd.Timestamp(start)]
    adj = (diff or {}).get("adjustments")
    if adj is not None and len(adj):
        adj = adj[(adj.index >= pd.Timestamp(start)) & (adj["height"] > 0)]
    nxt = (diff or {}).get("next")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.58, 0.42],
                        specs=[[{"secondary_y": False}], [{"secondary_y": True}]])
    cap = df["capitulation"]
    runs, start = [], None
    for ts, flag in cap.items():
        if flag and start is None:
            start = ts
        elif not flag and start is not None:
            runs.append((start, ts))
            start = None
    if start is not None:
        runs.append((start, df.index[-1]))
    for a, b in runs:
        fig.add_vrect(x0=a, x1=b, fillcolor="rgba(179,32,42,0.13)", line_width=0, row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["hashrate"], name="Hashrate (daily)",
                             line=dict(color="rgba(107,107,107,0.45)", width=0.7), hovertemplate="%{y:,.0f} EH/s"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma30"], name="30-day average", line=dict(color=ORANGE, width=1.6),
                             hovertemplate="%{y:,.0f} EH/s"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma60"], name="60-day average", line=dict(color=NAVY, width=1.6),
                             hovertemplate="%{y:,.0f} EH/s"), row=1, col=1)
    rec = df[df["recovery"]]
    if len(rec):
        fig.add_trace(go.Scatter(x=rec.index, y=rec["ma30"], mode="markers", name="Ribbon recovery (30d back above 60d)",
                                 marker=dict(color=GREEN, size=7, symbol="triangle-up"),
                                 hovertemplate="Recovery %{x|%d %b %Y}"), row=1, col=1)
    if runs:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Capitulation (30d below 60d)",
                                 line=dict(color="rgba(179,32,42,0.35)", width=8)), row=1, col=1)
    if adj is not None and len(adj):
        fig.add_trace(go.Scatter(x=adj.index, y=adj["difficulty"] / 1e12, name="Difficulty (trillions, LHS)",
                                 line=dict(color=PURPLE, width=1.5, shape="hv"), hovertemplate="%{y:,.1f}T"),
                      row=2, col=1, secondary_y=False)
        ch = adj["change"] * 100
        fig.add_trace(go.Bar(x=adj.index, y=ch, name="Adjustment (%, RHS)",
                             marker=dict(color=[GREEN if v >= 0 else RED for v in ch]), opacity=0.6,
                             hovertemplate="%{y:+.2f}%"), row=2, col=1, secondary_y=True)
    last = df.iloc[-1]
    sub = (f"{df.index[-1]:%d %b %Y}: hashrate {last['hashrate']:,.0f} EH/s · 30d {last['ma30']:,.0f} · "
           f"60d {last['ma60']:,.0f} EH/s · ribbons " + ("in capitulation (30d below 60d)" if bool(last["capitulation"])
                                                        else "healthy (30d above 60d)"))
    if nxt:
        eta = f", expected around {nxt['eta']:%d %b %Y}" if nxt.get("eta") is not None else ""
        sub += f" · next difficulty adjustment estimate {nxt['change']:+.1%}{eta}"
    notes = ("Hashrate in EH/s (CoinMetrics). Hash Ribbons: when the 30-day average falls below the 60-day (shaded), miners "
             "are capitulating; a recovery marker shows the 30-day crossing back above. Difficulty and its adjustments "
             "come from mempool.space" + ("" if adj is not None and len(adj) else " (unavailable right now)") +
             "; the next-adjustment estimate is mempool.space's projection. Dashed vertical lines = halvings. "
             "Sources: CoinMetrics Community, mempool.space.")
    _layout(fig, "Bitcoin hashrate, Hash Ribbons and difficulty", sub, notes, height=820)
    _halvings(fig, df.index[0], df.index[-1], row=1, col=1)
    _axes(fig)
    fig.update_yaxes(title_text="EH/s", type="log", tickformat="~g", row=1, col=1, showgrid=True)
    fig.update_yaxes(title_text="Difficulty (trillions)", row=2, col=1, secondary_y=False, showgrid=True)
    fig.update_yaxes(title_text="Adjustment %", ticksuffix="%", row=2, col=1, secondary_y=True, showgrid=False,
                     range=[-35, 60])
    return _legend_below(fig)


def _legend_below(fig: go.Figure) -> go.Figure:
    """Legend under the plot (above the notes) so it never collides with the subtitle or panel labels."""
    fig.update_layout(legend=dict(orientation="h", x=0, y=-0.07, yanchor="top", bgcolor="rgba(0,0,0,0)",
                                  font=dict(color=INK, size=12)),
                      margin=dict(b=190))
    for a in fig.layout.annotations:
        if a.yref == "paper" and a.y is not None and a.y < 0:
            a.update(y=-0.22)
    return fig


BG_NOTE = ("BGeometrics free tier: last 4 years only, most series held back about 7 days, fetched live and never "
           "stored in the repository.")


def figure_cohort_realized_price(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if "price" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price", line=dict(color=ORANGE, width=1.6),
                                 hovertemplate="$%{y:,.0f}"))
    if "sth_rp" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["sth_rp"], name="Short-term holder realized price",
                                 line=dict(color=RED, width=1.6), hovertemplate="$%{y:,.0f}"))
    if "lth_rp" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["lth_rp"], name="Long-term holder realized price",
                                 line=dict(color=NAVY, width=1.6), hovertemplate="$%{y:,.0f}"))
    bits = []
    for k, lab in (("sth_rp", "STH"), ("lth_rp", "LTH")):
        s = df[k].dropna() if k in df else pd.Series(dtype=float)
        if len(s):
            bits.append(f"{lab} realized price &#36;{s.iloc[-1]:,.0f} ({s.index[-1]:%d %b %Y})")
    notes = ("Realized price of coins last moved within 155 days (short-term holders) and more than 155 days ago "
             "(long-term holders): the average cost of each group, often watched as support or resistance. " + BG_NOTE +
             " Price: CoinMetrics Community.")
    _layout(fig, "Bitcoin short- and long-term holder realized price", " · ".join(bits), notes, height=620)
    _axes(fig)
    fig.update_yaxes(type="log", tickformat="$,.0f", title_text="USD (log scale)", showgrid=True)
    return _legend_below(fig)


def figure_sopr(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    styles = {"sopr": ("SOPR (all holders)", INK, 1.2), "sth_sopr": ("STH-SOPR", RED, 1.3),
              "lth_sopr": ("LTH-SOPR", NAVY, 1.3)}
    bits = []
    for k, (lab, col, w) in styles.items():
        if k in df:
            s = df[k].rolling(7, min_periods=1).mean()
            fig.add_trace(go.Scatter(x=s.index, y=s, name=f"{lab}, 7-day average", line=dict(color=col, width=w),
                                     hovertemplate="%{y:.3f}"))
            v = df[k].dropna()
            if len(v):
                bits.append(f"{lab} {v.iloc[-1]:.3f} ({v.index[-1]:%d %b %Y})")
    fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dot"), annotation_text="1: sold at cost",
                  annotation_position="top left", annotation_font=dict(size=10, color=MUTED))
    notes = ("SOPR = spent output profit ratio: the price coins moved at divided by the price they were acquired at. "
             "Above 1 holders are selling at a profit, below 1 at a loss. Lines are 7-day averages of the daily values. " +
             BG_NOTE)
    _layout(fig, "Bitcoin SOPR: all holders, short-term and long-term", " · ".join(bits), notes, height=620)
    _axes(fig)
    fig.update_yaxes(title_text="SOPR", showgrid=True)
    return _legend_below(fig)


def figure_supply_pl(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["profit_share"], name="Share of supply in profit (LHS)",
                             line=dict(color=GREEN, width=1.5), hovertemplate="%{y:.1%}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["loss_share"], name="Share of supply in loss (LHS)",
                             line=dict(color=RED, width=1.5), hovertemplate="%{y:.1%}"), secondary_y=False)
    if "price" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (log, RHS)",
                                 line=dict(color=ORANGE, width=1.2), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    fig.add_hline(y=0.5, line=dict(color=MUTED, width=1, dash="dot"))
    ok = df.dropna(subset=["profit_share"])
    last = ok.iloc[-1]
    sub = (f"{ok.index[-1]:%d %b %Y}: {last['profit_share']:.1%} of supply in profit · "
           f"{last['loss_share']:.1%} in loss")
    notes = ("Share of the Bitcoin supply whose last move was at a lower price (in profit) or higher price (in loss) "
             "than that day's price. " + BG_NOTE + " Price: CoinMetrics Community.")
    _layout(fig, "Bitcoin share of supply in profit and in loss", sub, notes, height=620)
    _axes(fig)
    fig.update_yaxes(title_text="Share of supply", tickformat=".0%", range=[0, 1], secondary_y=False, showgrid=True)
    _price_log(fig, 1, 1, secondary=True)
    return _legend_below(fig)


# ------------------------------------------------------------------ network activity and fee share (28 Dec 2026)
def figure_active_addresses(df: pd.DataFrame) -> go.Figure:
    """Daily active addresses, their 30-day average, and Bitcoin price on a log right axis.

    ``df`` from ``oc.active_addresses_frame``.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["active"], name="Active addresses (daily)",
                             line=dict(color="rgba(31,58,147,0.25)", width=0.7), hovertemplate="%{y:,.0f}"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["active_ma"], name="30-day average (LHS)",
                             line=dict(color=NAVY, width=1.8), hovertemplate="%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (log, RHS)",
                             line=dict(color=ORANGE, width=1.2), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    ma = df["active_ma"].dropna()
    last_day = df.index[-1]
    sub = f"{last_day:%d %b %Y}: {df['active'].iloc[-1]:,.0f} active addresses"
    if len(ma):
        sub += f" · 30-day average {ma.iloc[-1]:,.0f}"
        yr = ma[ma.index <= ma.index[-1] - pd.Timedelta(days=365)]
        if len(yr) and yr.iloc[-1] > 0:
            sub += f" ({ma.iloc[-1] / yr.iloc[-1] - 1:+.0%} vs a year earlier)"
    if pd.notna(df["price"].iloc[-1]):
        sub += f" · Bitcoin &#36;{df['price'].iloc[-1]:,.0f}"
    notes = ("Active addresses = the number of unique Bitcoin addresses that sent or received coins that day "
             "(CoinMetrics AdrActCnt). It measures how widely the network is used, not how much value moves: one "
             "exchange or service can use many addresses, and batching or address reuse lowers the count. "
             "Dashed vertical lines = halvings. Source: CoinMetrics Community.")
    _layout(fig, "Bitcoin active addresses", sub, notes, height=640)
    _halvings(fig, df.index[0], df.index[-1])
    _axes(fig)
    fig.update_yaxes(title_text="Active addresses", tickformat=",.0f", secondary_y=False, showgrid=True, rangemode="tozero")
    _price_log(fig, 1, 1, secondary=True)
    return _legend_below(fig)


def figure_fee_share(df: pd.DataFrame) -> go.Figure:
    """Fees as a share of miner revenue (daily and 30-day average), Bitcoin price on a log right axis.

    ``df`` from ``oc.fee_share_frame``.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["fee_share"], name="Fee share of miner revenue (daily)",
                             line=dict(color="rgba(106,61,154,0.28)", width=0.7), hovertemplate="%{y:.1%}"),
                  secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["fee_share_ma"], name="30-day average (LHS)",
                             line=dict(color=PURPLE, width=1.8), hovertemplate="%{y:.1%}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["price"], name="Bitcoin price (log, RHS)",
                             line=dict(color=ORANGE, width=1.2), hovertemplate="$%{y:,.0f}"), secondary_y=True)
    ma = df["fee_share_ma"].dropna()
    sub = f"{df.index[-1]:%d %b %Y}: fees {df['fee_share'].iloc[-1]:.1%} of miner revenue"
    if len(ma):
        sub += f" · 30-day average {ma.iloc[-1]:.1%}"
    if pd.notna(df["price"].iloc[-1]):
        sub += f" · Bitcoin &#36;{df['price'].iloc[-1]:,.0f}"
    notes = ("Fee share = total transaction fees in BTC / (fees + block subsidy), i.e. the part of miners' revenue paid "
             "by users rather than newly issued coins (CoinMetrics FeeTotNtv and IssTotNtv). It rises when block space is "
             "in demand (2017 congestion, 2023-24 inscriptions and Runes, the 2024 halving day) and falls when demand for "
             "block space is weak. As the subsidy halves, fees matter more for miner income; the Puell Multiple instead "
             "tracks the USD value of issuance against its yearly average. The axis stops at 50%, so the 20 Apr 2024 halving-day spike (about 75%) is clipped. Dashed vertical lines = halvings. "
             "Source: CoinMetrics Community.")
    _layout(fig, "Bitcoin fees as a share of miner revenue", sub, notes, height=640)
    _halvings(fig, df.index[0], df.index[-1])
    _axes(fig)
    # The 20 Apr 2024 halving-day spike (about 75%) is clipped so the rest of the history stays readable.
    top = 0.5
    fig.update_yaxes(title_text="Fee share of miner revenue", tickformat=".0%", secondary_y=False, showgrid=True,
                     range=[0, top])
    _price_log(fig, 1, 1, secondary=True)
    return _legend_below(fig)
