"""Figures for the three Ecoinometrics-inspired charts added 2026-12-05.

Maths and data live in ``lib.eco_macro_btc``. These builders only draw, in the
page's Ecoinometrics look (``lib.eco_style``: white card, dark type). Titles are
our own words.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lib import eco_style as es
from lib import eco_macro_btc as emb
from lib import eco_more

BAND_FILL = "rgba(240,150,40,0.55)"      # main band: within one residual sigma
TAIL_FILL = "rgba(245,30,10,0.35)"       # strong deviation: one to two sigma


def _k(v: float) -> str:
    return f"${v / 1000:,.0f}K"


def _kt(v: float) -> str:
    """Same, for subtitles: two '$' signs in one text would be read as maths by Plotly's renderer."""
    return f"USD {v / 1000:,.0f}K"


def _empty(fig: go.Figure, text: str) -> go.Figure:
    fig.add_annotation(text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font=dict(family=es.SERIF, size=18, color=es.MUTED))
    return fig


# ------------------------------------------------------- 1. ETF-flow price range
def figure_etf_flow_price_range(model: emb.FlowPriceModel | None) -> go.Figure:
    fig = go.Figure()
    notes_base = ("Notes: MCM's own model, not the Ecoinometrics one: the 30-session BTC log return regressed on the "
                  "trailing 30-session net US spot ETF flow (BTC); bands are one and two residual standard "
                  "deviations. Source: Farside, Deribit BTC-PERP.")
    if model is None:
        es.style(fig, "Bitcoin Against Its ETF-Flow Range", "ETF-Flow", "No model available.", notes_base)
        return _empty(fig, "No ETF flow / price data")
    m = model
    dens = emb.lognormal_density(m)
    ymax = float(dens["density"].max())
    fig.add_trace(go.Scatter(x=dens["price"], y=dens["density"], mode="lines", line=dict(color=es.RED, width=3),
                             hoverinfo="skip"))
    for lo, hi, col in ((m.lo2, m.lo1, TAIL_FILL), (m.lo1, m.hi1, BAND_FILL), (m.hi1, m.hi2, TAIL_FILL)):
        p = np.linspace(lo, hi, 120)
        fig.add_trace(go.Scatter(x=p, y=emb.lognormal_pdf(m, p), mode="lines", line=dict(width=0),
                                 fill="tozeroy", fillcolor=col, hoverinfo="skip"))
    fig.add_shape(type="line", x0=m.expected, x1=m.expected, y0=0, y1=float(emb.lognormal_pdf(m, m.expected)),
                  line=dict(color=es.RED, width=2.5, dash="dash"))
    fig.add_shape(type="line", x0=m.actual, x1=m.actual, y0=0, y1=ymax * 1.08, line=dict(color=es.INK, width=3))
    es.note(fig, m.expected, float(emb.lognormal_pdf(m, m.expected)),
            f"Expected price<br><b>{_k(m.expected)}</b>", color=es.RED, ay=-40, ax=40)
    es.note(fig, m.actual, ymax * 1.08, f"Actual price ({m.actual_date:%d %b})<br><b>{_k(m.actual)}</b>",
            color=es.INK, ay=-5, ax=-70)
    es.note(fig, m.lo1, float(emb.lognormal_pdf(m, m.lo1)), f"−1σ<br>{_k(m.lo1)}", color="#C26A00", ay=-45, ax=-35)
    es.note(fig, m.hi1, float(emb.lognormal_pdf(m, m.hi1)), f"+1σ<br>{_k(m.hi1)}", color="#C26A00", ay=-45, ax=35)
    where = ("inside the one-σ band" if abs(m.z) <= 1 else
             "outside the one-σ band but inside two σ" if abs(m.z) <= 2 else "beyond two σ")
    es.style(fig, "Bitcoin Against Its ETF-Flow Range", "ETF-Flow",
             f"The last 30 sessions of net spot-ETF flow ({m.roll_flow:,.0f} BTC to {m.flow_date:%d %b %Y}) imply "
             f"{_kt(m.expected)}, a one-σ range of {_kt(m.lo1)} to {_kt(m.hi1)}. Bitcoin at {_kt(m.actual)} sits {where} "
             f"({m.z:+.1f}σ).",
             notes_base + f" R² {m.r2:.2f}, {m.n_obs} windows.")
    fig.update_yaxes(showticklabels=False, zeroline=False, title_text="Model-implied density")
    fig.update_xaxes(title_text="Bitcoin price", tickprefix="$", tickformat="~s")
    return fig


# --------------------------------------------------- 2. Nasdaq-100 12-month return
def figure_ndx_12m(rets: pd.DataFrame | None, years: int = emb.ROLL_YEARS, shown_years: int = 10) -> go.Figure:
    fig = go.Figure()
    notes = ("Notes: Nasdaq-100 price index (^NDX), not total return. A 12-month return uses the last close on or "
             f"before the date one year earlier. The dashed line is the trailing {years}-year arithmetic mean of "
             "the daily 12-month returns. Source: Yahoo Finance.")
    d = None if rets is None else rets.dropna(subset=["ret", "avg"])
    if d is None or d.empty:
        es.style(fig, "Nasdaq-100 Against Its 10-Year Norm", "Nasdaq-100", "No history available.", notes)
        return _empty(fig, "No Nasdaq-100 history")
    d = d[d["date"] >= d["date"].iloc[-1] - pd.DateOffset(years=shown_years)].reset_index(drop=True)
    above, below = emb.split_by_average(d)
    for part, col, name in ((above, es.RED, "Above its 10-year average"), (below, es.TEAL, "Below its 10-year average")):
        fig.add_trace(go.Scatter(x=part["date"], y=part["y"], mode="lines", line=dict(color=col, width=2.2),
                                 name=name, connectgaps=False,
                                 hovertemplate="%{x|%d %b %Y}: %{y:.1f}%<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=d["date"], y=d["avg"], mode="lines", line=dict(color=es.INK, width=2.2, dash="dash"),
                             name=f"{years}-year average", hovertemplate="%{x|%d %b %Y}: %{y:.1f}%<extra>average</extra>"))
    fig.add_hline(y=0, line_color=es.MUTED, line_width=1.2)
    last = d.iloc[-1]
    gap = float(last["ret"] - last["avg"])
    es.note(fig, last["date"], float(last["ret"]), f"<b>{last['ret']:.1f}%</b><br>{last['date']:%d %b %Y}",
            color=es.TEAL if gap < 0 else es.RED, ax=-55, ay=45)
    side = "below" if gap < 0 else "above"
    es.style(fig, "Nasdaq-100 Against Its 10-Year Norm", "Nasdaq-100",
             f"The Nasdaq-100's trailing 12-month return is {last['ret']:.1f}%, {abs(gap):.0f} points {side} its "
             f"{years}-year average of {last['avg']:.1f}%.", notes, yfmt=".0f")
    fig.update_yaxes(ticksuffix="%", title_text="Rolling 12-month return")
    fig.update_layout(showlegend=True, legend=dict(x=0.01, y=0.99, xanchor="left", yanchor="top",
                                                   bgcolor="rgba(255,255,255,0.8)"))
    return fig


# ---------------------------------------------------- 3. BTC through Fed hike cycles
CYCLE_COLOURS = (es.ORANGE, es.TEAL, es.RED)


def figure_hike_cycles(cycles: dict | None) -> go.Figure:
    fig = go.Figure()
    notes = ("Notes: BTC total return from the close on the first rate-hike decision of each cycle (the FOMC Wednesday, "
             "the business day before FRED's DFEDTARU rises). Dots mark each hike decision; a closed cycle ends at "
             "its last hike, the open one at the latest close. Source: FRED (DFEDTARU), Deribit BTC-PERP.")
    if not cycles:
        es.style(fig, "Bitcoin Through The Fed's Hiking Cycles", "Bitcoin", "No hike decisions in the data.", notes)
        return _empty(fig, "No hiking cycles")
    names = {}
    for i, (cyc, c) in enumerate(sorted(cycles.items())):
        col = CYCLE_COLOURS[i % len(CYCLE_COLOURS)]
        label = f"{c['start']:%b %Y} cycle" + (f" ({c['n_hikes']} hike{'s' if c['n_hikes'] != 1 else ''}" +
                                                (", still open)" if c["open"] else ")"))
        names[cyc] = label
        p = c["path"]
        fig.add_trace(go.Scatter(x=p["day"], y=p["ret"], mode="lines", line=dict(color=col, width=2.8), name=label,
                                 customdata=p["date"].dt.strftime("%d %b %Y"),
                                 hovertemplate="%{customdata}, day %{x}: %{y:.1f}%<extra>" + label + "</extra>"))
        dots = c["dots"]
        if len(dots):
            fig.add_trace(go.Scatter(x=dots["day"], y=dots["ret"], mode="markers", showlegend=False,
                                     marker=dict(color=es.INK, size=10, line=dict(color="#FFFFFF", width=1)),
                                     customdata=np.column_stack([dots["date"].dt.strftime("%d %b %Y"), dots["upper"]]),
                                     hovertemplate="Hike decision %{customdata[0]}, target to %{customdata[1]}%: "
                                                   "%{y:.1f}%<extra></extra>"))
        last = p.iloc[-1]
        es.note(fig, last["day"], last["ret"], f"<b>{last['ret']:+.1f}%</b><br>{last['date']:%d %b %Y}",
                color=col, ax=-70 if c["open"] else 35, ay=60 if c["open"] else -35)
    fig.add_hline(y=0, line_color=es.INK, line_width=1.2)
    parts = "; ".join(f"{names[k]} {c['last_ret']:+.0f}%" for k, c in sorted(cycles.items()))
    es.style(fig, "Bitcoin Through The Fed's Hiking Cycles", "Bitcoin",
             f"Bitcoin's return from each cycle's first hike decision: {parts}. Each dot is a hike decision, "
             "so a hike was not always followed by a lower price.", notes, yfmt="+.0f")
    fig.update_yaxes(ticksuffix="%", title_text="Bitcoin total return since the first hike decision")
    fig.update_xaxes(title_text="Days since the cycle's first hike decision")
    fig.update_layout(showlegend=True, legend=dict(x=0.99, y=0.99, xanchor="right", yanchor="top",
                                                   bgcolor="rgba(255,255,255,0.8)"))
    return fig



# ---------------------------------- BTC 12-month returns by Nasdaq regime
def figure_btc_by_nasdaq_regime(df: pd.DataFrame | None, stats: dict | None) -> go.Figure:
    """Strip plot: month-end Bitcoin 12-month returns in two columns, by whether the
    Nasdaq-100's 12-month return was below or above its trailing 10-year average."""
    fig = go.Figure()
    notes = ("Notes: one dot per month-end. 12-month returns vs the close one year earlier. The Nasdaq-100 average is "
             "the trailing 10-year mean of its daily 12-month returns. Black bars mark the medians. Price indices. "
             "Source: Yahoo Finance (^NDX), CoinMetrics (Bitcoin price).")
    if df is None or df.empty or not stats:
        es.style(fig, "Bitcoin's 12-Month Returns By Nasdaq Regime", "Bitcoin", "No history available.", notes)
        return _empty(fig, "No overlapping history")
    groups = (("below", 0.0, es.TEAL, "Nasdaq-100 below its 10-year average"),
              ("above", 1.0, es.RED, "Nasdaq-100 above its 10-year average"))
    for side, xc, col, name in groups:
        g = df[df["regime"] == side].sort_values("btc_ret").reset_index(drop=True)
        if g.empty:
            continue
        jit = eco_more.swarm_offsets(g["btc_ret"].to_numpy(), radius_x=14.0, radius_y=1.0, step=0.5)
        scale = 0.045
        fig.add_trace(go.Scatter(x=xc + jit * scale, y=g["btc_ret"], mode="markers", name=name,
                                 marker=dict(size=9, color=col, opacity=0.85),
                                 customdata=np.stack([g["date"].dt.strftime("%b %Y"), g["ndx_ret"]], axis=-1),
                                 hovertemplate="%{customdata[0]}: Bitcoin %{y:+.0f}%, Nasdaq-100 "
                                               "%{customdata[1]:+.1f}%<extra>" + name + "</extra>"))
        med = stats[side]["median"]
        if np.isfinite(med):
            fig.add_shape(type="line", x0=xc - 0.2, x1=xc + 0.2, y0=med, y1=med,
                          line=dict(color=es.INK, width=5))
            if side == "below":
                lx, anchor = xc - 0.56, "right"
            else:
                lx, anchor = xc + 0.40, "left"
            fig.add_annotation(x=lx, y=med, text=f"<b>median {med:+.0f}%</b>", showarrow=False,
                               xanchor=anchor, yanchor="middle",
                               font=dict(family=es.SERIF, size=13, color=es.INK))
    fig.add_hline(y=0, line_color=es.MUTED, line_width=1.2)
    a, b = stats["above"], stats["below"]
    latest = stats["latest"]
    sub = (f"Month-end readings from {stats['first_date']:%b %Y} to {stats['last_date']:%b %Y}. "
           f"Median Bitcoin 12-month return: {b['median']:+.0f}% when the Nasdaq-100 lagged its 10-year average, "
           f"{a['median']:+.0f}% when it beat it. ")
    if b["n_above_200"] == 0 and a["n_above_200"] > 0:
        sub += f"All {a['n_above_200']} readings above +200% came with the Nasdaq-100 ahead of its average. "
    side_word = "below" if latest["regime"] == "below" else "above"
    sub += (f"Latest ({latest['date']:%d %b %Y}): Nasdaq-100 {latest['ndx_ret']:+.1f}% against an average of "
            f"{latest['ndx_avg']:.1f}%, {side_word} it.")
    es.style(fig, "Bitcoin's Big Years Came When The Nasdaq Was Strong", "Bitcoin", sub, notes, height=680)
    fig.update_yaxes(title_text="Bitcoin 12-month return", ticksuffix="%")
    fig.update_xaxes(tickvals=[0, 1], ticktext=["Nasdaq-100 below<br>its 10-year average",
                                                "Nasdaq-100 above<br>its 10-year average"],
                     range=[-1.15, 1.8], showgrid=False)
    fig.update_layout(showlegend=False)
    return fig
