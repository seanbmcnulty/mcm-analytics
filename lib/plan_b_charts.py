"""Figures for the Plan B page (data and maths in lib.plan_b).

Our own versions of PlanB's (@100trillionUSD) recurring Bitcoin charts: white card, dark text, branded
"MCM Analytics", the same layout helper as the Bitcoin On-Chain charts. The halving-cycle colour scale
(red right after a halving, through orange, yellow and green, to blue just before the next one) follows
the idea of PlanB's charts; titles, wording and data are ours.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import plan_b as pb
from lib.btc_onchain_charts import _layout, BG, INK, MUTED, GRID, ORANGE, NAVY, RED, GREEN

CYCLE_SCALE = "Jet"          # 0 = blue (next halving close) ... high = red (just after a halving)
STAGE_COLORS = {"Below realized price": "#1F5FBF", "Bear": "#5AA9E6", "Recovery": "#2E9E4F",
                "Distribution": "#F2A541", "Bull": "#B3202A"}
GREY = "#8C8C8C"
ASSET_COLORS = {"BTC": ORANGE, "GC=F": "#C9A227", "^GSPC": NAVY, "^NDX": "#6A4C93", "TLT": "#2E9E4F", "VNQ": "#8C564B"}

TITLE_S2F = "Bitcoin stock-to-flow model and S2F multiple"
TITLE_WMA = "Bitcoin vs its 200-week moving average, colored by the average's monthly growth"
TITLE_AMGM = "Bitcoin 200-week arithmetic vs geometric mean"
TITLE_RSI = "Bitcoin 14-month RSI through the halving cycles"
TITLE_CYCLE = "Bitcoin market cycle: realized price and 2-year / 5-month cost-basis proxies"
TITLE_HALVING = "Bitcoin halving cycles indexed to halving day"
TITLE_RR = "Return and risk: Bitcoin vs traditional assets"
TITLE_SPX = "Bitcoin vs S&P 500 on log scales"


PRICE_TICKS = [0.01, 0.1, 1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000]
PRICE_TEXT = ["$0.01", "$0.1", "$1", "$10", "$100", "$1k", "$10k", "$100k", "$1M", "$10M"]
MULT_TICKS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]


def _price_axis(fig, row=None, title="USD (log)"):
    kw = dict(type="log", title_text=title, tickvals=PRICE_TICKS, ticktext=PRICE_TEXT)
    if row is None:
        fig.update_yaxes(**kw)
    else:
        fig.update_yaxes(row=row, col=1, **kw)


def _mult_axis(fig, row=None, title="Multiple (log)"):
    kw = dict(type="log", title_text=title, tickvals=MULT_TICKS, ticktext=[f"{v:g}x" for v in MULT_TICKS])
    if row is None:
        fig.update_yaxes(**kw)
    else:
        fig.update_yaxes(row=row, col=1, **kw)


def _push_notes(fig, y=-0.19, bottom=160):
    """Move the notes / brand line below an x-axis title (single-panel charts with a titled x axis)."""
    for a in fig.layout.annotations:
        if a.yref == "paper" and a.y == -0.1:
            a.y = y
    fig.update_layout(margin=dict(b=bottom))


def _usd(v: float) -> str:
    return f"&#36;{v:,.0f}"


def _halving_lines(fig, rows=(1,), est=True):
    for h in pb.HALVING_DATES:
        for r in rows:
            fig.add_vline(x=h, line=dict(color=GREY, width=1, dash="dot"), row=r, col=1)
    if est:
        for r in rows:
            fig.add_vline(x=pb.NEXT_HALVING_EST, line=dict(color=GREY, width=1, dash="dash"), row=r, col=1)


def _axes(fig, rows: int):
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=INK, tickfont=dict(color=INK))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=INK, tickfont=dict(color=INK))


def _cycle_bar(title: str = "Months to next halving") -> dict:
    return dict(title=dict(text=title, side="right"), thickness=12, len=0.55, y=0.72, x=1.02)


# ------------------------------------------------------------------ 1. stock-to-flow
def figure_s2f(df: pd.DataFrame, fit: dict) -> go.Figure:
    m = df.resample("ME").last().dropna(subset=["price"])
    m = m[m.index >= pd.Timestamp("2010-07-31")]
    mth = pb.months_to_next_halving(m.index)
    d = df.dropna(subset=["sf"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["model_classic"], name="Classic PlanB model (365-day S2F, 2019 parameters)",
                             line=dict(color=GREY, width=1.3, dash="dot"), hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["model_fit"], name=f"Our refit (463-day S2F, b={fit['b']:.2f})",
                             line=dict(color=INK, width=1.6), hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=m.index, y=m["price"], mode="markers", name="BTC monthly close",
                             marker=dict(size=6, color=mth, colorscale=CYCLE_SCALE, cmin=0, cmax=48,
                                         colorbar=_cycle_bar(), line=dict(width=0)),
                             customdata=np.round(mth, 0), hovertemplate="%{y:$,.0f} · %{customdata:.0f} months to halving"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["multiple"], name="S2F multiple (price / our refit)",
                             line=dict(color=ORANGE, width=1.3), hovertemplate="%{y:.2f}x"), row=2, col=1)
    fig.add_hline(y=1, line=dict(color=INK, width=1, dash="dash"), row=2, col=1)
    _halving_lines(fig, rows=(1, 2))
    _price_axis(fig, row=1)
    _mult_axis(fig, 2)
    last = d.iloc[-1]
    sub = (f"Stock-to-flow {last['sf']:.0f} (365-day flow) · BTC {_usd(last['price'])} vs our refit "
           f"{_usd(last['model_fit'])} ({last['multiple']:.2f}x) and the classic model {_usd(last['model_classic'])} "
           f"({last['multiple_classic']:.2f}x) · {d.index[-1]:%d %b %Y}")
    notes = (f"Stock = CoinMetrics circulating supply; flow = coins added over the last 365 days. Classic model: PlanB's "
             f"March 2019 fit, market value = e^14.6 x S2F^3.3. Our refit: least squares of ln(market cap) on ln(463-day "
             f"average S2F) over {fit['n']} month-ends from {fit['first']:%b %Y} (R² {fit['r2']:.2f}), an in-sample fit, "
             f"not a forecast. Dots: monthly closes colored by months to the next halving (the dashed line is an estimate "
             f"for halving 5, {pb.NEXT_HALVING_EST:%b %Y}). Source: CoinMetrics Community.")
    _layout(fig, TITLE_S2F, sub, notes, height=760)
    _axes(fig, 2)
    return fig


# ------------------------------------------------------------------ 2. 200-week moving average heatmap
def figure_wma(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["close"])
    g = d["wma_growth_m"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["wma"], name="200-week moving average", line=dict(color=INK, width=1.8),
                             hovertemplate="%{y:$,.0f}"), row=1, col=1)
    ok = g.notna()
    fig.add_trace(go.Scatter(x=d.index[ok], y=d["close"][ok], mode="markers", name="BTC weekly close",
                             marker=dict(size=4, color=(g[ok] * 100).clip(lower=0, upper=16), colorscale=CYCLE_SCALE,
                                         cmin=0, cmax=16, colorbar=_cycle_bar("200WMA monthly growth (%)"),
                                         line=dict(width=0)),
                             customdata=(g[ok] * 100), hovertemplate="%{y:$,.0f} · 200WMA %{customdata:+.1f}% a month"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index[~ok], y=d["close"][~ok], mode="markers", name="Weekly close (before 200WMA)",
                             marker=dict(size=4, color=GREY), hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["multiple"], name="Price / 200WMA", line=dict(color=ORANGE, width=1.3),
                             hovertemplate="%{y:.2f}x"), row=2, col=1)
    fig.add_hline(y=1, line=dict(color=INK, width=1, dash="dash"), row=2, col=1)
    _price_axis(fig, row=1)
    _mult_axis(fig, 2)
    last = d.dropna(subset=["wma"]).iloc[-1]
    sub = (f"BTC {_usd(last['close'])} vs 200-week MA {_usd(last['wma'])} ({last['multiple']:.2f}x) · the average rose "
           f"{last['wma_growth_m']:+.1%} over the last 4 weeks · week of {d.dropna(subset=['wma']).index[-1]:%d %b %Y}")
    notes = ("Weekly closes (Friday; the latest week is to date). Dot colour = the 200-week average's change over the "
             "previous 4 weeks, 0% (blue) to 16%+ (red); a falling average shows as blue. Price below the average "
             "(multiple under 1) has marked the deepest bear-market lows. Source: CoinMetrics Community.")
    _layout(fig, TITLE_WMA, sub, notes, height=760)
    _axes(fig, 2)
    return fig


# ------------------------------------------------------------------ 3. arithmetic vs geometric mean
def figure_am_gm(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["wma", "gma"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC weekly close", line=dict(color=ORANGE, width=1.2),
                             hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["wma"], name="200-week arithmetic mean", line=dict(color=INK, width=1.6),
                             hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["gma"], name="200-week geometric mean", line=dict(color=NAVY, width=1.6, dash="dash"),
                             hovertemplate="%{y:$,.0f}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["am_gm_spread"], name="Arithmetic / geometric - 1", fill="tozeroy",
                             line=dict(color=RED, width=1.2), fillcolor="rgba(179,32,42,0.25)",
                             hovertemplate="%{y:.1%}"), row=2, col=1)
    _price_axis(fig, row=1)
    fig.update_yaxes(type="log", title_text="Spread (log)", tickvals=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5],
                     ticktext=["0.5%", "1%", "2%", "5%", "10%", "20%", "50%", "100%", "200%", "500%"], row=2, col=1)
    last = d.iloc[-1]
    sub = (f"200-week arithmetic mean {_usd(last['wma'])} vs geometric mean {_usd(last['gma'])}: spread "
           f"{last['am_gm_spread']:.1%} · week of {d.index[-1]:%d %b %Y}")
    notes = ("The arithmetic mean of volatile prices runs above the geometric mean (the average of log prices); the gap "
             "widens in strong bull runs (prices far above their long-run average) and narrows when the market goes "
             "sideways or down. Weekly closes (Friday). Source: CoinMetrics Community.")
    _layout(fig, TITLE_AMGM, sub, notes, height=700)
    _axes(fig, 2)
    return fig


# ------------------------------------------------------------------ 4. monthly RSI
def figure_rsi(df: pd.DataFrame) -> go.Figure:
    d = df.dropna(subset=["close"])
    r = d.dropna(subset=["rsi"])
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], mode="lines", name="BTC monthly close", showlegend=False,
                             line=dict(color=GRID, width=1), hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=r.index, y=r["close"], mode="markers", name="Monthly close (colour = RSI)",
                             marker=dict(size=7, color=r["rsi"], colorscale=CYCLE_SCALE, cmin=30, cmax=90,
                                         colorbar=dict(title=dict(text="RSI", side="right"), thickness=12, len=0.45,
                                                       y=0.78, x=1.02), line=dict(width=0)),
                             customdata=r["rsi"], hovertemplate="%{y:$,.0f} · RSI %{customdata:.0f}"), row=1, col=1)
    fig.add_hrect(y0=80, y1=100, fillcolor="rgba(179,32,42,0.10)", line_width=0, row=2, col=1)
    fig.add_hrect(y0=0, y1=45, fillcolor="rgba(31,95,191,0.10)", line_width=0, row=2, col=1)
    fig.add_trace(go.Scatter(x=r.index, y=r["rsi"], mode="lines", line=dict(color=GREY, width=1), showlegend=False,
                             hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=r.index, y=r["rsi"], mode="markers", name="14-month RSI (colour = months to halving)",
                             marker=dict(size=7, color=r["months_to_halving"], colorscale=CYCLE_SCALE, cmin=0, cmax=48,
                                         colorbar=dict(title=dict(text="Months to halving", side="right"), thickness=12,
                                                       len=0.38, y=0.2, x=1.02), line=dict(width=0)),
                             customdata=r["months_to_halving"],
                             hovertemplate="RSI %{y:.0f} · %{customdata:.0f} months to halving"), row=2, col=1)
    for y, txt in ((80, "Bull-peak zone (80+)"), (45, "Cycle-floor zone (<45)")):
        fig.add_hline(y=y, line=dict(color=MUTED, width=1, dash="dash"), row=2, col=1,
                      annotation_text=txt, annotation_position="top left", annotation_font=dict(size=11, color=MUTED))
    _halving_lines(fig, rows=(1, 2))
    _price_axis(fig, row=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    last = r.iloc[-1]
    sub = (f"14-month RSI {last['rsi']:.0f} ({r.index[-1]:%b %Y}, month to date) · BTC {_usd(last['close'])} · "
           f"{last['months_to_halving']:.0f} months to the next halving (estimate)")
    notes = ("Wilder's 14-period RSI of monthly closes. Top: monthly closes coloured by RSI (blue = weak, red = 80+). "
             "Bottom: the RSI coloured by months to the next halving. Bull-market peaks have pushed the monthly RSI "
             "into the 80s-90s; bear-market floors have come with RSI near or below 45. Halving 5 is estimated at "
             f"{pb.NEXT_HALVING_EST:%b %Y}. Source: CoinMetrics Community.")
    _layout(fig, TITLE_RSI, sub, notes, height=780)
    _axes(fig, 2)
    return fig


# ------------------------------------------------------------------ 5. market cycle
def figure_cycle(df: pd.DataFrame) -> go.Figure:
    d = df[df.index >= pd.Timestamp("2011-06-30")]
    fig = go.Figure()
    for name, col, color, dash in (("Realized price (CoinMetrics)", "realized_price", GREY, "solid"),
                                   ("2-year proxy (730-day avg price)", "p2y", NAVY, "solid"),
                                   ("5-month proxy (150-day avg price)", "p5m", GREEN, "dash")):
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=name, line=dict(color=color, width=1.8, dash=dash),
                                 hovertemplate="%{y:$,.0f}"))
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], mode="lines", line=dict(color=GRID, width=1), showlegend=False,
                             hoverinfo="skip"))
    for st_ in pb.STAGES:
        s = d[d["stage"] == st_]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(x=s.index, y=s["close"], mode="markers", name=f"Monthly close: {st_.lower()}",
                                 marker=dict(size=8, color=STAGE_COLORS[st_], line=dict(width=0)),
                                 hovertemplate="%{y:$,.0f} · " + st_ + "<extra></extra>"))
    for h in pb.HALVING_DATES:
        fig.add_vline(x=h, line=dict(color=GREY, width=1, dash="dot"))
    _price_axis(fig)
    last = d.iloc[-1]
    trend = "rising" if bool(last["rp_rising"]) else "falling"
    sub = (f"{d.index[-1]:%b %Y} (to date): BTC {_usd(last['close'])} · realized price {_usd(last['realized_price'])} "
           f"({trend}) · 2-year proxy {_usd(last['p2y'])} · 5-month proxy {_usd(last['p5m'])} · stage: {last['stage']}")
    notes = ("Realized price = CoinMetrics realized cap / supply (market cap / MVRV / supply), the average price at which "
             "every coin last moved. PlanB's 2-year and 5-month realized prices need coin-age data that is not free, so "
             "the 730-day and 150-day average prices stand in as cost-basis proxies. Stages (our rule, at each month-end): "
             "below realized price; bull = above both proxies; bear = below both; recovery = between them with the "
             "5-month proxy rising; distribution = between them with it falling. Source: CoinMetrics Community.")
    _layout(fig, TITLE_CYCLE, sub, notes, height=700)
    fig.update_layout(legend=dict(orientation="v", x=1.01, y=1.0, yanchor="top", xanchor="left"),
                      margin=dict(r=300))
    _axes(fig, 1)
    return fig


# ------------------------------------------------------------------ 6. halving cycles
def figure_halving_paths(paths: dict) -> go.Figure:
    fig = go.Figure()
    colors = [NAVY, GREEN, "#F2A541", RED]
    keys = list(paths)
    for i, k in enumerate(keys):
        s = paths[k]
        last = i == len(keys) - 1
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=k, line=dict(color=colors[i % len(colors)],
                                                                            width=2.6 if last else 1.4),
                                 hovertemplate="day %{x}: %{y:.2f}x"))
    fig.add_vline(x=0, line=dict(color=INK, width=1, dash="dash"))
    fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dot"))
    _mult_axis(fig, title="Price / price on halving day (log)")
    fig.update_xaxes(title_text="Days from halving")
    cur = paths[keys[-1]]
    peaks = ", ".join(f"{k.split(' (')[0]} {paths[k].max():.1f}x" for k in keys)
    sub = (f"Current cycle: day {int(cur.index[-1])}, {cur.iloc[-1]:.2f}x the halving-day price "
           f"(peak {cur.max():.2f}x) · cycle peaks: {peaks}")
    notes = ("Each line is Bitcoin's daily close divided by its close on the halving day, from a year before to four years "
             "after (2012, 2016, 2020, 2024 halvings). Each cycle's multiple has been smaller than the last. "
             "Source: CoinMetrics Community.")
    _layout(fig, TITLE_HALVING, sub, notes, height=640)
    _push_notes(fig)
    _axes(fig, 1)
    return fig


# ------------------------------------------------------------------ 7. return and risk
def figure_risk_return(rr: pd.DataFrame, label: str) -> go.Figure:
    fig = go.Figure()
    for _, row in rr.iterrows():
        fig.add_trace(go.Scatter(x=[row["vol"]], y=[row["return"]], mode="markers+text", name=row["asset"],
                                 text=[row["asset"]], textposition="top center",
                                 marker=dict(size=16, color=ASSET_COLORS.get(row["symbol"], GREY), line=dict(width=0)),
                                 hovertemplate=(f"{row['asset']}<br>return %{{y:.1%}} a year<br>volatility %{{x:.1%}}"
                                                f"<br>return/risk {row['ratio']:.2f}<extra></extra>")))
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_xaxes(title_text="Annualized volatility", tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(title_text="Annualized return", tickformat=".0%")
    btc = rr[rr["symbol"] == "BTC"]
    best = rr.sort_values("ratio", ascending=False).iloc[0]
    sub = (f"Last {label} to {rr['last'].max():%d %b %Y}: "
           + (f"Bitcoin {btc['return'].iloc[0]:+.1%} a year at {btc['vol'].iloc[0]:.0%} volatility "
              f"(return/risk {btc['ratio'].iloc[0]:.2f}); " if len(btc) else "")
           + f"best return/risk: {best['asset']} ({best['ratio']:.2f})")
    notes = ("Annualized return = compound annual growth of weekly (Friday) closes; volatility = standard deviation of "
             "weekly log returns x √52; return/risk = return / volatility (a Sharpe ratio with a 0% risk-free rate). "
             "Bitcoin: CoinMetrics. Gold futures (GC=F), S&P 500 and Nasdaq 100 are price only; TLT and VNQ are "
             "dividend-adjusted. Source: Yahoo Finance, CoinMetrics Community.")
    _layout(fig, TITLE_RR, sub, notes, height=620)
    _push_notes(fig)
    fig.update_layout(showlegend=False, hovermode="closest")
    _axes(fig, 1)
    return fig


# ------------------------------------------------------------------ 8. BTC vs S&P 500
def figure_btc_spx(df: pd.DataFrame, info: dict) -> go.Figure:
    yrs = df.index.year
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["spx"], y=df["btc"], mode="markers", name="Month-end closes",
                             marker=dict(size=7, color=yrs, colorscale="Viridis",
                                         colorbar=dict(title=dict(text="Year", side="right"), thickness=12)),
                             customdata=np.array([f"{d:%b %Y}" for d in df.index]),
                             hovertemplate="%{customdata}<br>S&P %{x:,.0f}<br>BTC %{y:$,.0f}<extra></extra>"))
    xs = np.exp(np.linspace(np.log(df["spx"].min()), np.log(df["spx"].max()), 60))
    fig.add_trace(go.Scatter(x=xs, y=np.exp(info["a"] + info["b"] * np.log(xs)), mode="lines",
                             name=f"Fit: BTC ∝ S&P^{info['b']:.2f}", line=dict(color=RED, width=2),
                             hovertemplate="S&P %{x:,.0f} → %{y:$,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[info["spx"]], y=[info["btc"]], mode="markers", name="Latest",
                             marker=dict(size=14, color=ORANGE, symbol="star", line=dict(color=INK, width=1)),
                             hovertemplate="Latest: S&P %{x:,.0f}, BTC %{y:$,.0f}<extra></extra>"))
    fig.update_xaxes(type="log", title_text="S&P 500 (log)", tickvals=[1000, 1500, 2000, 3000, 4000, 5000, 7000, 10000],
                     ticktext=["1,000", "1,500", "2,000", "3,000", "4,000", "5,000", "7,000", "10,000"])
    _price_axis(fig, title="Bitcoin, USD (log)")
    sub = (f"{info['date']:%b %Y} (to date): S&P {info['spx']:,.0f}, BTC {_usd(info['btc'])}; the fitted line puts BTC at "
           f"{_usd(info['fit_now'])} for that S&P level ({info['btc'] / info['fit_now']:.2f}x of fit) · R² {info['r2']:.2f}")
    notes = (f"Least-squares line through ln(BTC) against ln(S&P 500) on {info['n']} month-end closes from "
             f"{info['first']:%b %Y}. Both rose with money growth, so the fit mostly captures a shared trend: an in-sample "
             "relationship, not a forecast. Source: Yahoo Finance (^GSPC), CoinMetrics Community.")
    _layout(fig, TITLE_SPX, sub, notes, height=640)
    _push_notes(fig)
    fig.update_layout(hovermode="closest")
    _axes(fig, 1)
    return fig
