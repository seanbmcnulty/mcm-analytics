"""Figures for the 10x Research chart collection (maths in ``lib.tenx``).

White card with dark text and a violet accent, matching the Daily Shot /
Ecoinometrics chart book, branded ours ("MCM Analytics") and drawn from
our own data.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import tenx

BG, INK, MUTED, GRID = "#FFFFFF", "#1A1A1A", "#6B6B6B", "#E6E6E6"
VIOLET, GREY, LILAC = "#7B61FF", "#BFBFBF", "#8E7CC3"
FONT = "Poppins, 'Helvetica Neue', Arial, sans-serif"


def style(fig: go.Figure, title: str, subtitle: str = "", notes: str = "", height: int = 620) -> go.Figure:
    sub = "<br>".join(textwrap.wrap(subtitle, 110)) if subtitle else ""
    top = 60 + 22 * (sub.count("<br>") + 1 if sub else 0)
    fig.update_layout(
        template="plotly_white", paper_bgcolor=BG, plot_bgcolor=BG, height=height,
        font=dict(family=FONT, color=INK, size=14),
        title=dict(text=f"<b>{title}</b>", x=0, xref="paper", xanchor="left", y=0.99, yanchor="top",
                   font=dict(size=22, color=INK)),
        margin=dict(l=70, r=70, t=top + 30, b=110),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK, size=13)),
        hovermode="x unified", hoverlabel=dict(bgcolor=BG, font_color=INK, bordercolor=GRID),
        xaxis=dict(showgrid=False, linecolor=MUTED, tickfont=dict(color=INK), tickformat="%b-%y"),
        yaxis=dict(showgrid=True, gridcolor=GRID, linecolor=MUTED, tickfont=dict(color=INK), zeroline=False),
    )
    if sub:
        fig.add_annotation(text=sub, xref="paper", yref="paper", x=0, y=1.0, xanchor="left", yanchor="bottom",
                           yshift=34, showarrow=False, align="left", font=dict(size=15, color=INK))
    if notes:
        fig.add_annotation(text="<br>".join(textwrap.wrap(notes, 120)), xref="paper", yref="paper", x=0, y=-0.12,
                           xanchor="left", yanchor="top", showarrow=False, align="left",
                           font=dict(size=11, color=MUTED))
    fig.add_annotation(text="MCM Analytics", xref="paper", yref="paper", x=1.0, y=-0.12, xanchor="right",
                       yanchor="top", showarrow=False, font=dict(size=16, color=MUTED))
    return fig


def _empty(title: str, text: str) -> go.Figure:
    fig = go.Figure()
    style(fig, title)
    fig.add_annotation(text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font=dict(color=INK, size=15))
    return fig


def figure_btc_rsi(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin daily RSI"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin closes available")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="Bitcoin (LHS)", line=dict(color=INK, width=2.2),
                             hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["rsi"], name=f"RSI ({stats['n']})", line=dict(color=VIOLET, width=1.6),
                             hovertemplate="%{y:.1f}"), secondary_y=True)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma"], name=f"MA ({stats['ma_n']}d)", line=dict(color=GREY, width=1.2),
                             hovertemplate="%{y:.1f}"), secondary_y=True)
    for lvl in (stats["lo"], stats["hi"]):
        fig.add_trace(go.Scatter(x=[df.index[0], df.index[-1]], y=[lvl, lvl], mode="lines", name=str(lvl),
                                 line=dict(color=GREY, width=1.5), hoverinfo="skip", showlegend=True),
                      secondary_y=True)
    sig = df[df["signal"]]
    if len(sig):
        fig.add_trace(go.Scatter(x=sig.index, y=[8] * len(sig), mode="markers", name="Buy reversal",
                                 marker=dict(symbol="arrow-up", size=22, color=VIOLET, line=dict(color=INK, width=1)),
                                 customdata=sig["rsi"], hovertemplate="RSI %{customdata:.1f}"), secondary_y=True)
    st = stats
    sub = (f"Level {st['level']:,.0f} · RSI {st['rsi']:.1f} · Avg. {st['ma']:.1f} · Dif. {st['diff']:+.1f} · "
           f"View: {st['view']}")
    notes = (f"RSI: Wilder {st['n']}-day on daily closes; MA: {st['ma_n']}-day average of the RSI. Arrow = buy reversal: "
             f"RSI at or below {st['lo']:g} crosses up through its MA (one per 20 days). Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", secondary_y=False, showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    fig.update_yaxes(range=[5, 95], tickmode="linear", tick0=10, dtick=10, secondary_y=True,
                     showgrid=False, tickfont=dict(color=INK))
    return fig


def figure_gold_channel(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Gold (GC)"
    if df is None or df.empty:
        return _empty(title, "No gold closes available")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["gold"], name="Gold", line=dict(color=INK, width=2.4),
                             hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma_slow"], name=f"{stats['ma_slow_n']}d MA",
                             line=dict(color=VIOLET, width=2.4), hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["ma_fast"], name=f"{stats['ma_fast_n']}d MA",
                             line=dict(color=GREY, width=2), hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["relative"], name="Relative to BTC (RHS)",
                             line=dict(color=LILAC, width=1.3), hovertemplate="%{y:+.1f}%"), secondary_y=True)
    ch = stats.get("channel")
    if ch is not None:
        x0 = max(ch.start, df.index[0])
        x1 = df.index[-1] + pd.Timedelta(days=10)
        for which in ("upper", "lower"):
            fig.add_trace(go.Scatter(x=[x0, x1], y=[ch.at(x0, which), ch.at(x1, which)], mode="lines",
                                     name="Channel" if which == "upper" else None, showlegend=which == "upper",
                                     line=dict(color=GREY, width=1.5), hoverinfo="skip"), secondary_y=False)
    st = stats
    sub = f"Gold {st['gold']:,.0f} · {st['ma_fast_n']}d MA {st['ma_fast']:,.0f} · {st['ma_slow_n']}d MA {st['ma_slow']:,.0f}"
    if ch is not None:
        sub += (f" · channel {st['chan_lower']:,.0f}–{st['chan_upper']:,.0f} "
                f"({st['chan_pos'] * 100:.0f}% up from the lower line)")
    sub += f" · gold vs BTC 1y: {st['relative']:+.0f} pp"
    notes = ("Channel: least-squares trend of the daily close from the highest close of the last 400 days, with "
             "parallel lines through the largest move above and below it. Relative to BTC: gold's trailing "
             f"{st['rel_days']}-day return minus Bitcoin's, percentage points. Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", secondary_y=False, showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    fig.update_yaxes(ticksuffix="%", tickmode="auto", nticks=10, secondary_y=True, showgrid=False,
                     tickfont=dict(color=INK))
    return fig


def figure_btc_channel(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin downward channel"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin closes available")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="Bitcoin", line=dict(color=INK, width=1.8),
                             hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["fast"], name=f"{stats['fast_n']} MA",
                             line=dict(color=LILAC, width=2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["slow"], name=f"{stats['slow_n']} MA",
                             line=dict(color=VIOLET, width=2), hovertemplate="$%{y:,.0f}"))
    ch = stats.get("channel")
    if ch is not None:
        x0 = max(ch.start, df.index[0])
        x1 = df.index[-1] + pd.Timedelta(days=10)
        for which in ("upper", "lower"):
            fig.add_trace(go.Scatter(x=[x0, x1], y=[ch.at(x0, which), ch.at(x1, which)], mode="lines",
                                     name="Channel" if which == "upper" else None, showlegend=which == "upper",
                                     line=dict(color=GREY, width=1.6), hoverinfo="skip"))
    st = stats
    sub = f"Bitcoin {st['close']:,.0f} · {st['fast_n']} MA {st['fast']:,.0f} · {st['slow_n']} MA {st['slow']:,.0f}"
    if ch is not None:
        sub += (f" · channel {st['chan_lower']:,.0f}–{st['chan_upper']:,.0f} "
                f"({st['chan_pos'] * 100:.0f}% up from the lower line)")
    notes = ("Channel: least-squares trend of the daily close from the highest close since Oct 2025, with "
             f"parallel lines through the largest move above and below it. Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    return fig


def figure_btc_coin(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin vs. Coinbase"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin / Coinbase closes available")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["btc"], name="Bitcoin (LHS)", line=dict(color=INK, width=2),
                             hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["other"], name="Coinbase (RHS)", line=dict(color=VIOLET, width=2),
                             hovertemplate="$%{y:,.2f}"), secondary_y=True)
    st = stats
    sub = f"BTC {st['btc']:,.0f} · COIN ${st['other']:,.2f}"
    if "btc_chg" in st:
        sub += f" · last {st['chg_days']}d: BTC {st['btc_chg']:+.0f}%, COIN {st['other_chg']:+.0f}%"
    if np.isfinite(st.get("corr", np.nan)):
        sub += f" · {st['corr_days']}d return correlation {st['corr']:.2f}"
    notes = ("BTC shown on Coinbase trading days only (no weekend points). Correlation of daily log returns. "
             f"Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", secondary_y=False, showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    fig.update_yaxes(tickformat=",.0f", tickmode="auto", nticks=10, secondary_y=True, showgrid=False,
                     tickfont=dict(color=INK))
    return fig


def figure_btc_gold(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin vs. gold"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin / gold closes available")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=df.index, y=df["btc"], name="Bitcoin (LHS)", line=dict(color=INK, width=2),
                             hovertemplate="$%{y:,.0f}"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["other"], name="Gold futures (RHS)", line=dict(color=VIOLET, width=2),
                             hovertemplate="$%{y:,.0f}"), secondary_y=True)
    st = stats
    sub = f"BTC {st['btc']:,.0f} · gold ${st['other']:,.0f}"
    if "btc_chg" in st:
        sub += f" · last {st['chg_days']}d: BTC {st['btc_chg']:+.0f}%, gold {st['other_chg']:+.0f}%"
    if np.isfinite(st.get("corr", np.nan)):
        sub += f" · {st['corr_days']}d return correlation {st['corr']:.2f}"
    notes = ("BTC shown on gold trading days only (no weekend points). Correlation of daily log returns. "
             f"Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", secondary_y=False, showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    fig.update_yaxes(tickformat=",.0f", tickmode="auto", nticks=10, secondary_y=True, showgrid=False,
                     tickfont=dict(color=INK))
    return fig


def figure_btc_triangle(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin: narrowing range above $58,000"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin closes available")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["hi"], name=f"{stats['band_n']}-day closing high",
                             line=dict(color=GREY, width=1.5, shape="hv"), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["lo"], name=f"{stats['band_n']}-day closing low",
                             line=dict(color=GREY, width=1.5, shape="hv"), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["slow"], name=f"{stats['slow_n']}-day average",
                             line=dict(color=VIOLET, width=2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["fast"], name=f"{stats['fast_n']}-day average",
                             line=dict(color=LILAC, width=2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="Bitcoin close", line=dict(color=INK, width=2.2),
                             hovertemplate="$%{y:,.0f}"))
    fig.add_hline(y=58000, line=dict(color=VIOLET, width=1.5, dash="dash"),
                  annotation_text="$58,000 support", annotation_position="bottom right")
    st = stats
    sub = (f"BTC {st['close']:,.0f} · {st['to_support']:+.1f}% vs $58,000 · "
           f"{st['fast_n']}d avg {st['fast']:,.0f} · {st['slow_n']}d avg {st['slow']:,.0f}")
    style(fig, title, sub, f"Daily closes only. Bands use closes, not intraday highs and lows. Source: {source}.")
    fig.update_yaxes(tickformat=",.0f")
    return fig


def figure_btc_slide(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin: the slide from the October high"
    if df is None or df.empty:
        return _empty(title, "No Bitcoin candles available")
    st = stats
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                 name="BTC daily", increasing=dict(line=dict(color=GREY, width=1), fillcolor=BG),
                                 decreasing=dict(line=dict(color=INK, width=1), fillcolor=INK), showlegend=True))
    fig.add_trace(go.Scatter(x=df.index, y=df["slow"], name=f"{st['slow_n']}-day average",
                             line=dict(color=VIOLET, width=2.2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=df.index, y=df["fast"], name=f"{st['fast_n']}-day average",
                             line=dict(color=LILAC, width=2.2), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=[st["high_date"], st["low_date"]], y=[st["high"], st["low"]], mode="lines+markers",
                             name=f"High to low: {st['fall']:.0f}%", line=dict(color=VIOLET, width=2, dash="dot"),
                             marker=dict(size=8, color=VIOLET), hovertemplate="$%{y:,.0f}"))
    fig.add_annotation(x=st["high_date"], y=st["high"], text=f"High {st['high']:,.0f}", showarrow=True, ax=40, ay=-30,
                       font=dict(color=INK, size=13), arrowcolor=MUTED)
    fig.add_annotation(x=st["low_date"], y=st["low"], text=f"Low {st['low']:,.0f}", showarrow=True, ax=-60, ay=25,
                       font=dict(color=INK, size=13), arrowcolor=MUTED)
    sub = (f"BTC {st['close']:,.0f} · high to low {st['fall']:.1f}% in {st['weeks']:.0f} weeks · "
           f"{st['from_low']:+.1f}% off the low · {st['fast_n']}d avg {st['fast']:,.0f} · "
           f"{st['slow_n']}d avg {st['slow']:,.0f}")
    notes = ("Daily candles on UTC days. High: the highest intraday high from the October top; low: the lowest "
             "intraday low after it. Averages are of the daily close. A day Yahoo did not return is left out. "
             f"Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(tickformat="%d %b")
    fig.update_yaxes(tickformat=",.0f")
    return fig


def figure_btc_iv1w(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin 1-week implied volatility (%)"
    if df is None or df.empty:
        return _empty(title, "No implied volatility estimate available")
    st = stats
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["iv_max"], name="1-week ATM IV, highest sample of the day",
                             line=dict(color=LILAC, width=1), opacity=0.7, hovertemplate="%{y:.0f}%"))
    if "dvol" in df and df["dvol"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["dvol"], name="Deribit DVOL (30-day)",
                                 line=dict(color=GREY, width=1.5), hovertemplate="%{y:.0f}%"))
    fig.add_trace(go.Scatter(x=df.index, y=df["iv"], name="1-week ATM IV, daily average",
                             line=dict(color=VIOLET, width=2), hovertemplate="%{y:.0f}%"))
    fig.add_annotation(x=st["peak_date"], y=st["peak"], text=f"{st['peak']:.0f}", showarrow=True, ax=-30, ay=-25,
                       font=dict(color=INK, size=13), arrowcolor=MUTED)
    sub = (f"Latest {st['iv']:.0f}% (day's high {st['iv_max']:.0f}%) · highest daily average {st['peak']:.0f}% · "
           f"highest sample {st['peak_max']:.0f}% · median since start {st['median']:.0f}%")
    if "dvol" in st:
        sub += f" · DVOL {st['dvol']:.0f}%"
    notes = ("MCM estimate, not Glassnode's series: six samples per UTC day of Deribit BTC option trades within 5% of "
             "the money, median IV per expiry, interpolated in total variance to 7 days. From late 2024 only (Deribit's "
             f"free trade history keeps about two years). Source: {source}. DVOL: Deribit, UTC daily close.")
    style(fig, title, sub, notes)
    fig.update_yaxes(ticksuffix="%", tickformat=".0f")
    return fig


def figure_crypto_cap_volume(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Crypto market cap and trading volume"
    if df is None or df.empty:
        return _empty(title, "No crypto market cap / volume data available")
    st = stats
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df.index, y=df["vol"], name="Crypto trading volume (RHS)",
                         marker=dict(color=VIOLET), opacity=0.75, hovertemplate="%{y:,.0f}bn USD"),
                  secondary_y=True)
    fig.add_trace(go.Scatter(x=df.index, y=df["cap"], name="Crypto market cap (LHS)",
                             line=dict(color=INK, width=2.4), hovertemplate="%{y:.2f}tn USD"),
                  secondary_y=False)
    fig.add_annotation(x=st["peak_date"], y=st["peak"], text=f"{st['peak']:.2f}", showarrow=True, ax=-35, ay=-30,
                       font=dict(color=INK, size=13), arrowcolor=MUTED, yref="y")
    for d in st["spikes"]:
        v = float(df.loc[d, "vol"])
        fig.add_trace(go.Scatter(x=[d], y=[v], mode="text", text=[f"{v:.0f}"], textposition="top center",
                                 textfont=dict(color=VIOLET, size=13), showlegend=False, hoverinfo="skip"),
                      secondary_y=True)
    sub = (f"Market cap {st['cap']:.2f}tn USD · {st['from_peak']:+.0f}% vs the peak of {st['peak']:.2f}tn · "
           f"volume {st['vol']:.0f}bn USD (30-day median {st['vol_median_30']:.0f}bn)")
    notes = ("Daily 00:00 UTC snapshots: total crypto market capitalisation and trading volume over the prior 24h. "
             "Labels mark the market-cap peak and the largest volume spikes (at least 25 days "
             f"apart). Source: {source}.")
    style(fig, title, sub, notes)
    # Left axis starts near the lowest market cap (as in the 10x chart, 1.5tn) so the swings show.
    lo = float(np.floor(df["cap"].min() * 2) / 2) - 0.5
    fig.update_yaxes(tickformat=".1f", ticksuffix="tn", secondary_y=False, showgrid=True, gridcolor=GRID,
                     tickfont=dict(color=INK), range=[max(lo, 0.0), float(df["cap"].max()) * 1.2])
    fig.update_yaxes(tickformat=",.0f", ticksuffix="bn", secondary_y=True, showgrid=False,
                     tickfont=dict(color=INK), range=[0, float(df["vol"].max()) * 1.15])
    fig.update_layout(bargap=0.1)
    return fig


def figure_btc_etf_cum(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Bitcoin spot ETF cumulative flows vs Bitcoin"
    if df is None or df.empty:
        return _empty(title, "No ETF flow data available")
    st = stats
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=df.index, y=df["cum"], name="Spot Bitcoin ETF cumulative flows (LHS)",
                         marker=dict(color=VIOLET), hovertemplate="%{y:,.1f}bn USD"), secondary_y=False)
    fig.add_trace(go.Scatter(x=df.index, y=df["btc"], name="Bitcoin (RHS)", line=dict(color=INK, width=2.2),
                             connectgaps=True, hovertemplate="%{y:,.0f} USD"), secondary_y=True)
    fig.add_annotation(x=st["peak_date"], y=st["peak"], text=f"{st['peak']:.1f}bn", showarrow=True, ax=-30, ay=-25,
                       font=dict(color=INK, size=13), arrowcolor=MUTED, yref="y")
    fig.add_annotation(x=st["date"], y=st["cum"], text=f"{st['cum']:.1f}bn", showarrow=True, ax=20, ay=-35,
                       font=dict(color=INK, size=13), arrowcolor=MUTED, yref="y")
    sub = (f"Cumulative net flow {st['cum']:.1f}bn USD, {-st['from_peak']:.1f}bn below its {st['peak']:.1f}bn peak "
           f"· BTC {st['btc']:,.0f} USD")
    notes = ("Daily US spot Bitcoin ETF net flows summed from 11 Jan 2024; Bitcoin shown on ETF trading days. "
             f"Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(tickformat=",.0f", ticksuffix="bn", secondary_y=False, showgrid=True,
                     gridcolor=GRID, tickfont=dict(color=INK), rangemode="tozero")
    fig.update_yaxes(tickformat=",.0f", secondary_y=True, showgrid=False, tickfont=dict(color=INK))
    fig.update_layout(bargap=0.1)
    return fig



def figure_crypto_breadth(df: pd.DataFrame, stats: dict, source: str) -> go.Figure:
    title = "Crypto breadth: share above 50-day and 200-day averages"
    if df is None or df.empty:
        return _empty(title, "No crypto breadth data available")
    st = stats
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["pct50"], name="% above 50D MA",
                             line=dict(color=VIOLET, width=2.4), hovertemplate="%{y:.1f}%"))
    fig.add_trace(go.Scatter(x=df.index, y=df["pct200"], name="% above 200D MA",
                             line=dict(color=INK, width=2.2), hovertemplate="%{y:.1f}%"))
    for d in st.get("buys", []):
        y = float(df.loc[d, "pct50"])
        fig.add_annotation(x=d, y=y, text="<b>buy</b>", showarrow=True, arrowhead=2, arrowsize=1.1,
                           arrowwidth=2, arrowcolor=VIOLET, ax=-18, ay=-48,
                           font=dict(color=INK, size=14))
    for d in st.get("sells", []):
        y = float(df.loc[d, "pct50"])
        ax, ay = (36, -16) if y >= 70 else (0, -44)
        fig.add_annotation(x=d, y=y, text="<b>sell</b>", showarrow=True, arrowhead=2, arrowsize=1.1,
                           arrowwidth=2, arrowcolor=VIOLET, ax=ax, ay=ay,
                           font=dict(color=INK, size=14))
    sig_txt = f" · latest cross: {st['last_signal']}" if st.get("last_signal") else ""
    sub = (f"{st['pct50']:.1f}% above 50D MA vs {st['pct200']:.1f}% above 200D MA "
           f"({st['n']} major tokens){sig_txt}")
    notes = (f"Weekly (Sunday) closes of {st['n']} major non-stablecoin crypto tokens; buy/sell mark where "
             f"% above 50D MA crosses above/below % above 200D MA. Source: {source}.")
    style(fig, title, sub, notes)
    fig.update_yaxes(range=[0, 105], dtick=10, ticksuffix="%", tickformat=".0f",
                     showgrid=True, gridcolor=GRID, tickfont=dict(color=INK))
    return fig

def _source(prices: "tenx.Prices", cols) -> str:
    parts = []
    for c in cols:
        how = prices.source.get(c, "none")
        how = {"live": "live", "csv": "committed CSV" if c in tenx.EXTRA_SERIES else "committed CSV of Yahoo closes",
               "live+csv": "live + committed CSV", "none": "unavailable"}[how]
        parts.append(f"{tenx.SYMBOL_LABELS[c]} [{how}]")
    return "; ".join(parts)


# Window starts are fixed so each chart keeps the same left edge as the 10x
# original; the right edge is always the latest close in ``prices`` (live
# Yahoo, falling back to the committed CSV). No chart is cut off at the post date.
def build_btc_rsi(prices):
    df, st = tenx.rsi_frame(prices.df["BTC"], start="2024-07-01")
    return figure_btc_rsi(df, st, _source(prices, ["BTC"])), st


def build_gold_channel(prices):
    df, st = tenx.gold_frame(prices.df["GOLD"], prices.df["BTC"], start="2025-10-01")
    return figure_gold_channel(df, st, _source(prices, ["GOLD", "BTC"])), st


def build_btc_coin(prices):
    df, st = tenx.pair_frame(prices.df["BTC"], prices.df["COIN"], start="2023-12-01")
    return figure_btc_coin(df, st, _source(prices, ["BTC", "COIN"])), st


def build_btc_channel(prices):
    df, st = tenx.channel_frame(prices.df["BTC"], start="2024-07-01")
    return figure_btc_channel(df, st, _source(prices, ["BTC"])), st


def build_btc_gold(prices):
    df, st = tenx.pair_frame(prices.df["BTC"], prices.df["GOLD"], start="2023-01-01")
    return figure_btc_gold(df, st, _source(prices, ["BTC", "GOLD"])), st


def build_btc_triangle(prices):
    df, st = tenx.range_frame(prices.df["BTC"], start="2026-08-15")
    return figure_btc_triangle(df, st, _source(prices, ["BTC"])), st


def build_btc_slide(prices):
    df, st = tenx.slide_frame(prices.extra.get("BTC_OHLC", pd.DataFrame()), start="2026-08-25",
                              peak_after="2026-10-01")
    return figure_btc_slide(df, st, _source(prices, ["BTC_OHLC"])), st


def build_btc_iv1w(prices):
    df, st = tenx.iv_frame(prices.extra.get("IV1W", pd.DataFrame(columns=["iv", "iv_max"])),
                           prices.extra.get("DVOL"))
    return figure_btc_iv1w(df, st, _source(prices, ["IV1W"])), st


def build_crypto_cap_volume(prices):
    df, st = tenx.crypto_frame(prices.extra.get("CRYPTO", pd.DataFrame()))
    return figure_crypto_cap_volume(df, st, _source(prices, ["CRYPTO"])), st


def build_btc_etf_cum(prices):
    from lib import ecoinometrics as eco
    res = eco.fetch_etf_flows_result(live=True)
    df, st = tenx.etf_cum_frame(res.df, prices.df["BTC"])
    src = "Farside (live)" if res.source == "live" else "Farside (committed data/etf_flows.csv)"
    return figure_btc_etf_cum(df, st, f"{src}; " + _source(prices, ["BTC"])), st


def build_crypto_breadth(prices):
    df, st = tenx.breadth_frame(prices.extra.get("BREADTH", pd.DataFrame()))
    return figure_crypto_breadth(df, st, _source(prices, ["BREADTH"])), st


BUILDERS = {"crypto_ma_breadth": build_crypto_breadth, "btc_channel": build_btc_channel, "btc_etf_cum": build_btc_etf_cum, "btc_gold": build_btc_gold, "crypto_cap_volume": build_crypto_cap_volume, "btc_slide_candles": build_btc_slide, "btc_iv1w": build_btc_iv1w, "btc_triangle": build_btc_triangle, "btc_rsi": build_btc_rsi, "gold_channel": build_gold_channel, "btc_coin": build_btc_coin}
