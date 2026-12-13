"""Figures for the three Ecoinometrics-inspired charts added 2026-12-13 (maths in ``lib.eco_recovery`` and
``lib.fomc_dots``). Page look from ``lib.eco_style`` (white card, serif type); titles are our own words."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from lib import eco_style as es
from lib import eco_recovery as er
from lib import fomc_dots as fd


def _empty(fig: go.Figure, text: str) -> go.Figure:
    fig.add_annotation(text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
                       font=dict(family=es.SERIF, size=18, color=es.MUTED))
    return fig


# --------------------------------------------------- 1. ETF inflow / outflow days in a row
def figure_day_streaks(streaks: pd.DataFrame | None, months: int = 12) -> go.Figure:
    fig = go.Figure()
    title = "Days in a Row of Bitcoin ETF Inflows and Outflows"
    notes = ("Notes: each bar is one US trading day; its height is how many days in a row the spot Bitcoin ETFs "
             "have taken in net money (up, red) or lost it (down, teal). Zero-flow placeholder days are skipped. "
             "Source: Farside Investors.")
    if streaks is None or streaks.empty:
        es.style(fig, title, "Bitcoin", "No ETF flow data.", notes)
        return _empty(fig, "No ETF flow data")
    d = streaks[streaks["date"] >= streaks["date"].iloc[-1] - pd.DateOffset(months=months)]
    up, dn = d[d["run"] > 0], d[d["run"] < 0]
    for part, col, name in ((up, es.RED, "Net inflow days in a row"), (dn, es.TEAL, "Net outflow days in a row")):
        fig.add_trace(go.Bar(x=part["date"], y=part["run"], name=name, marker=dict(color=col, line=dict(width=0)),
                             customdata=part["flow"], hovertemplate="%{x|%d %b %Y}: day %{y} in a row, "
                                                                    "net flow %{customdata:,.1f}<extra></extra>"))
    hi, lo = d.loc[d["run"].idxmax()], d.loc[d["run"].idxmin()]
    if hi["run"] > 0:
        es.note(fig, hi["date"], hi["run"], f"Longest inflow run in view:<br>{int(hi['run'])} days", color=es.RED, ay=-35, ax=-45)
    if lo["run"] < 0:
        es.note(fig, lo["date"], lo["run"], f"Longest outflow run in view:<br>{int(-lo['run'])} days", color=es.TEAL, ay=35, ax=60)
    last = d.iloc[-1]
    kind = "inflows" if last["run"] > 0 else "outflows"
    es.note(fig, last["date"], last["run"], f"{last['date']:%d %b}: {int(abs(last['run']))} day{'s' if abs(last['run']) != 1 else ''} of {kind}",
            color=es.INK, ay=-45 if last["run"] > 0 else 45, ax=-60)
    # most recent inflow run: say where it ended
    runs = d[d["run"] > 0]
    sub = (f"The longest run of net inflows in the last {months} months was {int(hi['run'])} days and the longest run of "
           f"outflows {int(-lo['run'])} days. As of {last['date']:%d %b %Y} the ETFs are on day {int(abs(last['run']))} "
           f"of {kind}.")
    es.style(fig, title, "Bitcoin", sub, notes)
    fig.update_yaxes(title_text="Consecutive days of net inflows (up) or outflows (down)", zeroline=True)
    fig.update_xaxes(tickformat="%b %Y")
    fig.update_layout(bargap=0.15)
    return fig


# --------------------------------------------------- 2. recovery time against drawdown depth
def figure_recovery_time(dd: pd.DataFrame | None, fit: tuple[float, float] | None) -> go.Figure:
    fig = go.Figure()
    title = "How Long Bitcoin Takes to Recover From a Drawdown"
    notes = ("Notes: daily closes (Bitstamp to Jul 2018, Deribit BTC-PERP after). A drawdown starts at an all-time-high close "
             "and ends on the first close back at or above that peak; depth is the lowest close in between and recovery "
             "time runs from that low to the recovery. Drawdowns of 5% or more that were open on or after 1 Jan 2014. "
             "Dashed line: least squares of depth on log recovery time, finished drawdowns only. Source: Bitstamp, Deribit.")
    if dd is None or dd.empty:
        es.style(fig, title, "Bitcoin", "No drawdowns in the data.", notes)
        return _empty(fig, "No drawdowns")
    done = dd[~dd["ongoing"].astype(bool)].dropna(subset=["recovery_days"])
    cur = dd[dd["ongoing"].astype(bool)]
    fig.add_trace(go.Scatter(
        x=done["recovery_days"], y=done["depth"] * 100, mode="markers", name="Recovered drawdowns",
        marker=dict(size=11, color=es.ORANGE, line=dict(color="#FFFFFF", width=0.8)),
        customdata=np.column_stack([pd.to_datetime(done["peak_date"]).dt.strftime("%d %b %Y"),
                                    pd.to_datetime(done["trough_date"]).dt.strftime("%d %b %Y"),
                                    pd.to_datetime(done["recovered"]).dt.strftime("%d %b %Y")]),
        hovertemplate="Peak %{customdata[0]}<br>Low %{customdata[1]}<br>Recovered %{customdata[2]}"
                      "<br>%{x:.0f} days from the low, max drawdown %{y:.1f}%<extra></extra>"))
    sub = f"{len(done)} drawdowns of 5% or more have recovered since 2014; the deeper the drawdown, the longer the recovery."
    if fit is not None:
        a, b = fit
        x_lo = 1.0 if b >= 0 else max(1.0, 10 ** ((-0.5 - a) / b))      # start where the fit is below 0%
        xs = np.logspace(np.log10(x_lo), np.log10(max(1000, float(done["recovery_days"].max()) * 1.3)), 60)
        fig.add_trace(go.Scatter(x=xs, y=np.clip(a + b * np.log10(xs), -100, 0), mode="lines", name="Log-linear fit",
                                 line=dict(color=es.INK, width=2, dash="dash"), hoverinfo="skip"))
    if len(cur):
        c = cur.iloc[0]
        depth = float(c["depth"]) * 100
        fig.add_trace(go.Scatter(x=[1], y=[depth], mode="markers", name="Current drawdown (open)",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=es.RED, width=3.5)),
                                 hovertemplate=f"Open drawdown: peak {pd.Timestamp(c['peak_date']):%d %b %Y}, low "
                                               f"{pd.Timestamp(c['trough_date']):%d %b %Y}, max {depth:.1f}%<extra></extra>"))
        es.note(fig, 0, depth, f"Open drawdown: {depth:.0f}% at the<br>{pd.Timestamp(c['trough_date']):%d %b %Y} low;<br>"
                               f"recovery clock at day {int(c['low_age'])}", color=es.RED, ax=95, ay=-55,
                xref="x", yref="y")
        exp = er.expected_recovery_days(float(c["depth"]), fit)
        if exp is not None:
            fig.add_trace(go.Scatter(x=[exp], y=[depth], mode="markers", name="Fit at the open drawdown's depth",
                                     marker=dict(size=14, symbol="diamond-open", color=es.RED,
                                                 line=dict(width=2.5, color=es.RED)),
                                     hovertemplate=f"The fit implies about {exp:,.0f} days from the low<extra></extra>"))
            es.note(fig, np.log10(exp), depth, f"Fit at {depth:.0f}%:<br>about {exp:,.0f} days<br>({exp / 365:.1f} years)",
                    color=es.RED, ax=-20, ay=60, xref="x", yref="y")
            sub += (f" The open {depth:.0f}% drawdown (low {pd.Timestamp(c['trough_date']):%d %b %Y}) would take about "
                    f"{exp:,.0f} days ({exp / 365:.1f} years) to recover on that line, a rough guide only.")
    es.style(fig, title, "Bitcoin", sub, notes)
    fig.update_xaxes(type="log", title_text="Time from the low to recovery (calendar days, log scale)",
                     range=[np.log10(0.7), np.log10(max(1500, float(done["recovery_days"].max()) * 1.5))],
                     tickvals=[1, 3, 10, 30, 100, 300, 1000], ticktext=["1", "3", "10", "30", "100", "300", "1,000"],
                     showgrid=True, gridcolor=es.GRID, griddash="dash")
    fig.update_yaxes(ticksuffix="%", title_text="Maximum drawdown reached", range=[-100, 2])
    fig.update_layout(showlegend=True, legend=dict(x=0.99, y=0.99, xanchor="right", yanchor="top",
                                                   bgcolor="rgba(255,255,255,0.85)"))
    return fig


# --------------------------------------------------- 3. FOMC dot plot
def figure_fomc_dots(dots: pd.DataFrame | None, meeting: str, current_mid: float | None = None,
                     precovid_mid: float | None = None) -> go.Figure:
    fig = go.Figure()
    title = "Where Fed Officials See the Funds Rate Heading"
    mtg = pd.Timestamp(meeting) if meeting else None
    notes = (f"Notes: each dot is one FOMC participant's projection of the midpoint of the target range for the federal "
             f"funds rate at the end of the year (or over the longer run), from the Summary of Economic Projections"
             f"{f' of the {mtg:%d %b %Y} meeting' if mtg is not None else ''}. Red diamonds are the medians. "
             "Source: Federal Reserve Board.")
    if dots is None or dots.empty:
        es.style(fig, title, "Fed Officials", "No projections available.", notes)
        return _empty(fig, "No FOMC projections")
    horizons = list(dict.fromkeys(dots["horizon"]))
    ypos = {h: i for i, h in enumerate(horizons)}
    xs, ys = [], []
    for h in horizons:
        for _, r in dots[dots["horizon"] == h].iterrows():
            n = int(r["count"])
            for k in range(n):
                xs.append(float(r["rate"]))
                ys.append(ypos[h] + (k - (n - 1) / 2) * 0.052)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name="Participant",
                             marker=dict(size=9, color="rgba(74,154,181,0.65)", line=dict(color="#FFFFFF", width=0.6)),
                             hoverinfo="skip"))
    med = {h: fd.median_rate(dots, h) for h in horizons}
    xmax = max(5.2, float(dots["rate"].max()) + 0.35)
    fig.add_trace(go.Scatter(x=[med[h] for h in horizons], y=[ypos[h] for h in horizons], mode="markers",
                             name="Median", text=[f"Median {med[h]:.1f}%" for h in horizons],
                             marker=dict(size=14, symbol="diamond", color=es.RED, line=dict(color="#FFFFFF", width=1)),
                             hovertemplate="%{text}<extra></extra>"))
    for h in horizons:     # labels in a right-hand gutter so they never sit on the dots
        fig.add_annotation(x=xmax + 0.45, y=ypos[h], text=f"Median {med[h]:.1f}%", showarrow=False, xanchor="right",
                           font=dict(family=es.SERIF, size=13, color=es.RED))
    for x, label, dash in ((current_mid, "Current target midpoint", "dash"), (precovid_mid, "Before COVID (Feb 2020)", "dot")):
        if x is not None:
            fig.add_shape(type="line", x0=x, x1=x, y0=-0.55, y1=len(horizons) - 0.4, line=dict(color=es.INK, width=2, dash=dash))
            fig.add_annotation(x=x, y=len(horizons) - 0.4, text=f"{label}<br>{x:.3f}%".replace(".000", ""),
                               showarrow=False, yanchor="bottom", xanchor="left" if x > 3 else "center",
                               xshift=4 if x > 3 else 0, font=dict(family=es.SERIF, size=12, color=es.INK))
    cnt = {h: fd.participants(dots, h) for h in horizons}
    yr = [h for h in horizons if h != "Longer run"]
    bits = ", ".join(f"{med[h]:.1f}% for {h}" for h in yr[:3])
    sub = f"Median projections for the year-end funds rate: {bits}."
    if current_mid is not None:
        sub += f" The target range is now {current_mid - 0.125:.2f}% to {current_mid + 0.125:.2f}%."
    es.style(fig, title, "Fed Officials", sub, notes)
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(horizons))),
                     ticktext=[("Longer run" if h == "Longer run" else h) for h in horizons],
                     range=[len(horizons) - 0.2, -0.55], showgrid=False, zeroline=False, title_text="Projection for")
    xlo = min(dots["rate"].min(), precovid_mid or 99) - 0.3
    fig.update_xaxes(range=[xlo, xmax + 0.5], ticksuffix="%", tickformat=".1f",
                     showgrid=True, gridcolor=es.GRID, griddash="dash", title_text="Midpoint of the target range for the federal funds rate")
    fig.update_layout(showlegend=False)
    return fig
