"""Figures for spot Bitcoin ETF short interest on the Ecoinometrics page (data in lib.etf_short_interest).

Page look from lib.eco_style (white card, serif headline); titles and captions are our own words."""
from __future__ import annotations

import textwrap

import numpy as np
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
TEAL_DEEP, SAGE, CARD_BG = "#23766A", "#B9D5CE", "#EEF4F2"
FLOAT_NA = "no float input within " + str(si.FLOAT_MAX_GAP_DAYS) + " days of the settlement"


def _fmt_m(v: float) -> str:
    return f"{v / 1e6:,.1f}M"


def _fmt_float(v: float) -> str:
    return f"{v / 1e9:,.3f}B" if v >= 1e9 else f"{v / 1e6:,.1f}M"


def _day(ts, year: bool = False) -> str:
    return f"{ts:%d %b %Y}" if year else f"{ts:%d %b}"


def _verb(chg: float | None) -> str:
    if chg is None:
        return ""
    if chg >= 0.15:
        return "jumped"
    if chg > 0:
        return "rose"
    if chg <= -0.15:
        return "dropped"
    return "slipped"


def _wrap_detail(det: str, width: int = 26) -> str:
    """Card detail line broken after commas first, then at word boundaries, so it fits a narrow card."""
    parts = det.replace(", ", ",|").split("|")
    return "<br>".join(w for part in parts for w in textwrap.wrap(part, width))


def ibit_summary_fields(snap: dict | None) -> list[tuple[str, str, str]]:
    """(label, value, detail) for the four summary cards; "N/A" and a reason wherever an input is missing."""
    if not snap:
        return []
    ch, fl, adv, dtc = snap["change"], snap["float_shares"], snap["avg_volume"], snap["days_to_cover"]
    if ch is None:
        change_txt = "no prior settlement to compare"
    else:
        change_txt = f"{ch:+.1%} vs {_day(snap['prior_date'])} ({_fmt_m(snap['prior_shares'])})"
    return [
        ("SETTLEMENT DATE", f"{snap['settlement']:%d %b %Y}",
         f"prior: {_day(snap['prior_date'], True)}" if snap["prior_date"] is not None else "first settlement shown"),
        ("SHARES SOLD SHORT", _fmt_m(snap["shares"]), change_txt),
        ("PERCENT OF PUBLIC FLOAT", f"{snap['pct_float']:.2%}" if snap["pct_float"] is not None else "N/A",
         f"float {_fmt_float(fl)}, as of {snap['float_as_of']:%d %b %Y}" if fl else FLOAT_NA),
        ("DAYS TO COVER", f"{dtc:.2f} days" if dtc is not None else "N/A",
         f"at {adv / 1e6:,.2f}M average daily volume" if adv else "no average volume reported"),
    ]


def ibit_source_lines(snap: dict | None) -> list[str]:
    """Separate source and date labels for the short-interest series, the float and the average volume."""
    if not snap:
        return []
    when = f"{snap['settlement']:%d %b %Y}"
    fl_src = (f"Public float: {snap['float_source']}. As of {snap['float_as_of']:%d %b %Y}."
              if snap["float_shares"] else f"Public float: unavailable ({FLOAT_NA}), so the float percentage is N/A.")
    adv_src = (f"Average volume: FINRA average daily volume reported with the {when} settlement "
               f"({snap['avg_volume']:,.0f} shares). Days to cover = shares short / this volume"
               + (f"; FINRA itself publishes {snap['finra_days_to_cover']:.2f} (it does not go below 1)."
                  if snap["finra_days_to_cover"] else ".")
               if snap["avg_volume"] else
               "Average volume: not reported with this settlement, so days to cover is N/A.")
    return [
        f"Short interest: FINRA consolidated equity short interest, open short positions at each settlement date "
        f"(twice a month, published about 7 business days later; latest {when}). Not daily short-sale volume.",
        fl_src, adv_src,
        "Equity-market context, not an ETF squeeze trigger: for stocks, 10% of float is elevated and 20% with 5+ days "
        "to cover are stricter squeeze screens. IBIT shares can be created and redeemed, so these do not apply directly.",
    ]


def figure_ibit_short_interest(df: pd.DataFrame | None, floats: pd.DataFrame | None = None) -> tuple[go.Figure, str]:
    title = "IBIT Short Interest by Settlement Date"
    d = si.ibit_recent(df)
    snap = si.ibit_snapshot(df, floats)
    if d.empty or not snap:
        return _empty(title, "IBIT")
    ch = snap["change"]
    if ch is not None:
        title = f"IBIT short interest {_verb(ch)} {abs(ch):.0%} at the {_day(snap['settlement'])} settlement"
    n = len(d)
    height, top, bot = 980, 350, 330
    plot_h = height - top - bot
    notes_px = top + plot_h + 50

    def yp(px: float) -> float:          # pixels below the top of the figure -> paper y
        return 1 + (top - px) / plot_h

    colours = [SAGE] * (n - 1) + [TEAL_DEEP]
    vals = d["shares_short"] / 1e6
    labels = [f"{v:,.1f}" for v in vals]
    labels[-1] = f"<b>{labels[-1]}</b>"
    xs = [f"{x:%b %d}" for x in d.index]
    ticks = xs[:-1] + [f"<b>{xs[-1]}</b>"]
    fig = go.Figure(go.Bar(
        x=xs, y=vals, marker=dict(color=colours, line=dict(width=0)), name="IBIT shares sold short",
        text=labels, textposition="outside", cliponaxis=False,
        textfont=dict(family=es.SERIF, size=14, color=[es.MUTED] * (n - 1) + [TEAL_DEEP]),
        customdata=list(zip([f"{x:%d %b %Y}" for x in d.index], d["shares_short"])),
        hovertemplate="%{customdata[0]}: %{customdata[1]:,.0f} shares sold short<extra></extra>"))
    sub = (f"Open short positions by settlement date, {_day(d.index[0], True)} to {_day(d.index[-1], True)} "
           f"(latest {n} settlements)")
    # Layout is pixel-planned for a Streamlit column from about 440px up: wrapped title, subtitle, details and notes,
    # a 2 x 2 card grid (roomy even when narrow), and the watermark on its own row below the last source line.
    es.style(fig, "<br>".join(textwrap.wrap(title, 34)), "IBIT", "", "", height=height)
    fig.update_layout(bargap=0.3, margin=dict(l=65, r=20, t=top, b=bot),
                      title=dict(font=dict(family=es.SERIF, size=22, color=es.INK), y=1, yanchor="top", pad=dict(t=30)))
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=xs, tickmode="array", tickvals=xs,
                     ticktext=ticks, tickfont=dict(size=14, color=es.INK, family=es.SERIF))
    fig.update_yaxes(title_text="Shares short (millions)", rangemode="tozero", range=[0, float(vals.max()) * 1.18],
                     title_font=dict(size=14, color=es.INK, family=es.SERIF))
    fig.add_annotation(text="<br>".join(textwrap.wrap(sub, 50)), xref="paper", yref="paper", x=0, y=yp(84),
                       xanchor="left", yanchor="top", showarrow=False, align="left",
                       font=dict(family=es.SERIF, size=14, color=es.MUTED))
    cards = ibit_summary_fields(snap)
    gap, cw, ch_px, row_px = 0.02, 0.49, 94, 132
    for i, (lab, val, det) in enumerate(cards):
        x0 = (i % 2) * (cw + gap)
        y_top = row_px + (i // 2) * (ch_px + 10)
        fig.add_shape(type="rect", xref="paper", yref="paper", x0=x0, x1=x0 + cw, y0=yp(y_top + ch_px), y1=yp(y_top),
                      fillcolor=CARD_BG, line=dict(width=0), layer="below")
        for txt, off, size, col in ((lab, 9, 10, es.MUTED), (f"<b>{val}</b>", 24, 24, TEAL_DEEP),
                                    (_wrap_detail(det), 58, 11, es.MUTED)):
            fig.add_annotation(text=txt, xref="paper", yref="paper", x=x0, xshift=12, y=yp(y_top + off),
                               xanchor="left", yanchor="top", showarrow=False, align="left",
                               font=dict(family=es.SERIF, size=size, color=col))
    notes = "<br>".join("<br>".join(textwrap.wrap(s, 62)) for s in ibit_source_lines(snap))
    n_lines = notes.count("<br>") + 1
    fig.add_annotation(text=notes, xref="paper", yref="paper", x=0, y=yp(notes_px), xanchor="left",
                       yanchor="top", showarrow=False, align="left", font=dict(size=11, color=es.MUTED))
    for a in fig.layout.annotations:     # es.style's own footer sits where our notes are; keep only the brand
        if a.text == "MCM Analytics":    # watermark: own row below the last source line, right-aligned
            a.y = yp(notes_px + 14 * n_lines + 16)
            a.yanchor = "top"
            a.font = dict(family=es.SERIF, size=18, color=es.MUTED)
    fig.layout.annotations = tuple(a for a in fig.layout.annotations if (a.text or "").strip())
    parts = [f"As of the {snap['settlement']:%d %b %Y} settlement, {snap['shares']:,.0f} IBIT shares were sold short"]
    if ch is not None:
        parts.append(f"{'up' if ch >= 0 else 'down'} {abs(ch):.1%} from {_day(snap['prior_date'], True)}")
    if snap["pct_float"] is not None:
        parts.append(f"{snap['pct_float']:.2%} of the public float")
    if snap["days_to_cover"] is not None:
        parts.append(f"{snap['days_to_cover']:.2f} days to cover at average volume")
    return fig, parts[0] + (" (" + "; ".join(parts[1:]) + ")" if len(parts) > 1 else "") + "."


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
    dtc = w["ibit_days_to_cover"] if "ibit_days_to_cover" in w.columns else si.ibit_days_to_cover(df).reindex(w.index)
    ib = si.ibit_view(df).reindex(w.index)
    fig.add_trace(go.Scatter(
        x=w.index, y=dtc, name="IBIT days to cover", mode="lines+markers",
        line=dict(color=es.ORANGE, width=2), marker=dict(size=5),
        customdata=list(zip(ib["shares_short"], ib["avg_daily_volume"], dtc * 100)),
        hovertemplate=("%{x|%d %b %Y}: %{y:.2f} days to cover<br>%{customdata[0]:,.0f} shares short / "
                       "%{customdata[1]:,.0f} average daily volume (%{customdata[2]:.0f}% of ADV)<extra></extra>"),
    ), row=2, col=1)
    have = dtc.dropna()
    median = float(have.median()) if len(have) else None
    if median is not None:
        fig.add_hline(y=median, line=dict(color=es.MUTED, width=1.2, dash="dot"), row=2, col=1)
        fig.add_annotation(
            text=f"median {median:.2f}", xref="x2 domain", yref="y2", x=0.995, y=median,
            xanchor="right", yanchor="bottom", yshift=2, showarrow=False,
            font=dict(family=es.SERIF, size=12, color=es.MUTED), bgcolor="rgba(255,255,255,0.75)")

    last_day = w.index[-1]
    last = w.iloc[-1]
    peak_day = w["total"].idxmax()
    incomplete = w.index[~w["complete"].astype(bool)]
    last_dtc = dtc.iloc[-1] if len(dtc) else np.nan
    sub = (f"As of the {last_day:%d %b %Y} settlement, short positions in the {len(si.TICKERS)} US spot Bitcoin ETFs "
           f"were worth {_usd(last['total'])}. The total peaked at {_usd(w['total'].max())} on {peak_day:%d %b %Y}.")
    if pd.notna(last_dtc):
        sub += f" IBIT shorts equalled {last_dtc:.2f} days of its average daily volume"
        if median is not None:
            sub += f", against a median of {median:.2f} days since {have.index[0]:%b %Y}"
        sub += "."
    notes = ("Notes: stacked bars = each ETF's FINRA short interest times its close on the settlement date (as-traded "
             "prices, so share splits do not distort the dollars); \"Others\" = HODL, BRRR, BTCO, EZBC and BTCW. "
             "Lower panel: IBIT days to cover = IBIT shares sold short / the average daily volume FINRA reports for "
             "that settlement (about the prior two weeks of trading). A higher reading means the short position is "
             "large relative to how much IBIT trades, i.e. more crowded; the dotted line is the median. Computed, "
             "because FINRA's published days to cover never goes below 1. " + CADENCE + " Source: FINRA Equity "
             "Short Interest; Yahoo Finance closes.")
    if len(incomplete):
        notes += " Dates missing a price or a report for one ETF: " + ", ".join(f"{d:%d %b %Y}" for d in incomplete) + "."
    # Extra height goes to the bottom margin: the notes sit at a fixed fraction of the plot height,
    # and with the lower-panel explanation they run to about 9 lines, which 760px clipped.
    es.style(fig, title, "Bitcoin", "", notes, height=840)
    _panel_axes(fig)
    fig.update_layout(barmode="stack", bargap=0.25, margin=dict(b=290))
    fig.update_yaxes(title_text="Short interest (billion US$)", rangemode="tozero", row=1, col=1)
    top = float(have.max()) if len(have) else 1.0
    fig.update_yaxes(title_text="IBIT days to cover", range=[0, max(1.0, top * 1.2)], tickformat=".2f", row=2, col=1)
    _legend(fig)
    return fig, sub
