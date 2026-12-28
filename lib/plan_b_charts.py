"""Figures for the Plan B page (data and maths in lib.plan_b).

Our own versions of PlanB's (@100trillionUSD) recurring Bitcoin charts: white card, dark text, branded
"MCM Analytics", the same layout helper as the Bitcoin On-Chain charts. The halving-cycle colour scale
(red right after a halving, through orange, yellow and green, to blue just before the next one) follows
the idea of PlanB's charts; titles, wording and data are ours.
"""
from __future__ import annotations

import math
import textwrap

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


# ------------------------------------------------------------------ label placement (return and risk)
LABEL_FONT = 12
LABEL_GAP = 7          # px between a marker's edge and its label
_FONT_FILES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _text_width(text: str, size: int = LABEL_FONT) -> float:
    """Label width in px (measured with a sans font when one is installed, else estimated)."""
    # Use the widest installed sans font, then pad it: Streamlit Cloud can draw labels in a wider face
    # than this machine, and an underestimated width lets neighbouring labels overlap.
    widths = []
    try:
        from PIL import ImageFont
        for path in _FONT_FILES:
            try:
                widths.append(float(ImageFont.truetype(path, size).getlength(text)))
            except OSError:
                continue
    except Exception:
        pass
    base = max(widths) if widths else 0.62 * size * len(text)
    return max(base * 1.12, 0.62 * size * len(text))


def _auto_range(lo: float, hi: float, nticks: float) -> tuple[float, float]:
    """Plotly's linear autorange: 5% padding, pushed out to the next tick ("ticks" autorange options)."""
    span = (hi - lo) or abs(hi) or 1.0
    a, b = lo - 0.05 * span, hi + 0.05 * span
    raw = (b - a) / max(nticks, 1)
    mag = 10 ** math.floor(math.log10(raw))
    err = raw / mag
    step = (10 if err > 7.5 else 5 if err > 3.5 else 2 if err > 1.5 else 1) * mag
    return math.floor(a / step + 1e-9) * step, math.ceil(b / step - 1e-9) * step


def risk_return_ranges(xs, ys, plot_w: float, plot_h: float):
    """Axis ranges the return-and-risk chart is drawn with (x starts at 0, y includes 0)."""
    xs, ys = list(xs), list(ys)
    x1 = _auto_range(min(0.0, min(xs)), max(xs), plot_w / 80)[1]
    y0, y1 = _auto_range(min(0.0, min(ys)), max(0.0, max(ys)), plot_h / 60)
    return (0.0, x1), (y0, y1)


def place_point_labels(xs, ys, labels, width: float, height: float, margin: dict, marker_size: float = 15,
                       font_size: int = LABEL_FONT, ranges=None) -> list[dict]:
    """Pick a spot for each point label so labels avoid each other, the markers and the plot edges.

    Works in pixels of a reference figure size (the Streamlit chart scales with its container, so the
    placement is approximate on very narrow screens). Each label tries positions around its marker
    (above first, as before, then below, beside and diagonal, then further out) and keeps the cheapest
    one. Returns dicts with the label centre offset from its marker in px (dx, dy; y down) and whether a
    thin leader line is needed because the label sits away from its marker.
    """
    xs, ys, labels = list(xs), list(ys), list(labels)
    n = len(xs)
    if n == 0:
        return []
    plot_w = width - margin["l"] - margin["r"]
    plot_h = height - margin["t"] - margin["b"]
    (x0, x1), (y0, y1) = ranges or risk_return_ranges(xs, ys, plot_w, plot_h)
    pts = [((x - x0) / (x1 - x0) * plot_w, plot_h - (y - y0) / (y1 - y0) * plot_h) for x, y in zip(xs, ys)]
    sizes = [(_text_width(t, font_size) + 4, font_size * 1.25 + 2) for t in labels]
    r = marker_size / 2
    g = LABEL_GAP

    def candidates(i):
        w, h = sizes[i]
        out = []
        for k, extra in enumerate((0, 12, 24, 38, 54, 72, 92)):
            gg = g + extra
            spots = [
                (0, -(r + gg + h / 2)),            # above (the old default)
                (0, r + gg + h / 2),               # below
                (r + gg + w / 2, 0),               # right
                (-(r + gg + w / 2), 0),            # left
                (r + gg * 0.7 + w / 2, -(r + gg * 0.7 + h / 2)),    # upper right
                (-(r + gg * 0.7 + w / 2), -(r + gg * 0.7 + h / 2)),  # upper left
                (r + gg * 0.7 + w / 2, r + gg * 0.7 + h / 2),      # lower right
                (-(r + gg * 0.7 + w / 2), r + gg * 0.7 + h / 2),   # lower left
            ]
            for j, (dx, dy) in enumerate(spots):
                out.append((dx, dy, k, j))
        return out

    def box(i, dx, dy):
        cx, cy = pts[i][0] + dx, pts[i][1] + dy
        w, h = sizes[i]
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def overlap(a, b, pad=0.0):
        ix = min(a[2], b[2] + pad) - max(a[0], b[0] - pad)
        iy = min(a[3], b[3] + pad) - max(a[1], b[1] - pad)
        return ix > 0 and iy > 0

    def leader_seg(i, dx, dy):
        """Segment from the marker edge to the label box edge (only meaningful for displaced labels)."""
        cx, cy = pts[i][0] + dx, pts[i][1] + dy
        w, h = sizes[i]
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        # exit distances from marker centre and from label centre along the line
        t_box = min((w / 2) / abs(ux) if ux else 1e9, (h / 2) / abs(uy) if uy else 1e9)
        if d - t_box <= r + 13:
            return None
        return ((pts[i][0] + ux * (r + 1), pts[i][1] + uy * (r + 1)), (cx - ux * t_box, cy - uy * t_box))

    def seg_hits_box(seg, b):
        (ax_, ay_), (bx_, by_) = seg
        # Liang-Barsky clip
        t0, t1 = 0.0, 1.0
        ddx, ddy = bx_ - ax_, by_ - ay_
        for p_, q_ in ((-ddx, ax_ - b[0]), (ddx, b[2] - ax_), (-ddy, ay_ - b[1]), (ddy, b[3] - ay_)):
            if p_ == 0:
                if q_ < 0:
                    return False
                continue
            t = q_ / p_
            if p_ < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
        return True

    def segs_cross(s1, s2):
        def orient(p, q, r_):
            return (q[0] - p[0]) * (r_[1] - p[1]) - (q[1] - p[1]) * (r_[0] - p[0])
        d1, d2 = orient(s2[0], s2[1], s1[0]), orient(s2[0], s2[1], s1[1])
        d3, d4 = orient(s1[0], s1[1], s2[0]), orient(s1[0], s1[1], s2[1])
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    def cost(i, dx, dy, k, j, chosen):
        b = box(i, dx, dy)
        c = 3.0 * k + (0 if j == 0 else 1.0) + 0.3 * j
        if b[0] < 2 or b[2] > plot_w - 2 or b[1] < 2 or b[3] > plot_h - 2:
            c += 500
        for m, (mx, my) in enumerate(pts):
            if overlap(b, (mx - r, my - r, mx + r, my + r), pad=1.5):
                c += 600
        for m, (ox, oy) in chosen.items():
            if overlap(b, box(m, ox, oy), pad=7):
                c += 800  # overlapping text is worse than a leader line crossing a label
        # leader lines must not run through other labels, and labels must not sit on other leader lines
        seg = leader_seg(i, dx, dy)
        if seg:
            for m, (mx, my) in enumerate(pts):
                if m != i and seg_hits_box(seg, (mx - r - 2, my - r - 2, mx + r + 2, my + r + 2)):
                    c += 150
        for m, (ox, oy) in chosen.items():
            if seg and seg_hits_box(seg, box(m, ox, oy)):
                c += 180
            oseg = leader_seg(m, ox, oy)
            if oseg and seg_hits_box(oseg, b):
                c += 180
            if seg and oseg and segs_cross(seg, oseg):
                c += 150
        # a label far from its marker should not sit closer to another marker than to its own
        if k > 0:
            cx, cy = pts[i][0] + dx, pts[i][1] + dy
            own = math.hypot(dx, dy)
            for m, (mx, my) in enumerate(pts):
                if m != i and math.hypot(cx - mx, cy - my) < own * 0.8:
                    c += 40
        return c

    chosen: dict[int, tuple[float, float]] = {}
    ring: dict[int, int] = {}
    # most crowded points first
    order = sorted(range(n), key=lambda i: -sum(
        1 for m in range(n) if m != i and math.hypot(pts[i][0] - pts[m][0], pts[i][1] - pts[m][1]) < 140))
    for i in order:
        best = min(candidates(i), key=lambda c: cost(i, *c, chosen))
        chosen[i] = (best[0], best[1])
        ring[i] = best[2]
    # relaxation passes: re-place each label given all the others
    for _ in range(4):
        moved = False
        for i in range(n):
            others = {m: v for m, v in chosen.items() if m != i}
            best = min(candidates(i), key=lambda c: cost(i, *c, others))
            if (best[0], best[1]) != chosen[i]:
                chosen[i] = (best[0], best[1])
                ring[i] = best[2]
                moved = True
        if not moved:
            break
    out = []
    for i in range(n):
        dx, dy = chosen[i]
        w, h = sizes[i]
        # distance from marker centre to the nearest edge of the label box
        gx = max(abs(dx) - w / 2, 0)
        gy = max(abs(dy) - h / 2, 0)
        gap = math.hypot(gx, gy) - r
        out.append({"dx": dx, "dy": dy, "leader": gap > 13})
    return out



# ------------------------------------------------------------------ 7. return and risk
RR_WIDTH, RR_HEIGHT = 1000, 700      # reference size for label placement (the page stretches the chart)
RR_NOTE_WRAP = 100
GROUP_ORDER = ("Bitcoin", "Stock indices", "Commodities", "Bonds and real estate")
GROUP_COLORS = {"Bitcoin": ORANGE, "Stock indices": NAVY, "Commodities": "#C9A227", "Bonds and real estate": "#2E9E4F"}
GROUP_SYMBOLS = {"Bitcoin": "circle", "Stock indices": "circle", "Commodities": "diamond", "Bonds and real estate": "square"}


def figure_risk_return(rr: pd.DataFrame, label: str) -> go.Figure:
    fig = go.Figure()
    rr = rr.reset_index(drop=True)
    groups = [pb.ASSET_GROUPS.get(s, "Stock indices") for s in rr["symbol"]]
    notes = ("Annualized return = compound annual growth of weekly (Friday) closes; volatility = standard deviation of "
             "weekly log returns x √52; return/risk = return / volatility (a Sharpe ratio with a 0% risk-free rate). "
             "Bitcoin: CoinMetrics. Stock indices (S&P 500, Nasdaq 100, STI, Nikkei 225, Euro Stoxx 50, FTSE 100, KOSPI, Shanghai Composite, "
             "Hang Seng) are price indices in local currency; gold, silver, WTI crude oil and copper are front-month "
             "futures (GC=F, SI=F, CL=F, HG=F). TLT and VNQ are dividend-adjusted. "
             "Source: Yahoo Finance, CoinMetrics Community.")
    # Same wrap and bottom margin as the final layout, so label placement uses the plot height actually drawn.
    note_lines = len(textwrap.wrap(notes, RR_NOTE_WRAP))
    bottom = 124 + 15 * note_lines
    btc = rr[rr["symbol"] == "BTC"]
    best = rr.sort_values("ratio", ascending=False).iloc[0]
    sub = (f"Last {label} to {rr['last'].max():%d %b %Y}: "
           + (f"Bitcoin {btc['return'].iloc[0]:+.1%} a year at {btc['vol'].iloc[0]:.0%} volatility "
              f"(return/risk {btc['ratio'].iloc[0]:.2f}); " if len(btc) else "")
           + f"best return/risk: {best['asset']} ({best['ratio']:.2f})")
    probe = go.Figure()
    _layout(probe, TITLE_RR, sub, notes, height=RR_HEIGHT)
    top = probe.layout.margin.t
    margin = dict(l=70, r=70, t=top, b=bottom)
    ranges = risk_return_ranges(rr["vol"], rr["return"], RR_WIDTH - 140, RR_HEIGHT - top - bottom)
    spots = place_point_labels(rr["vol"], rr["return"], rr["asset"], RR_WIDTH, RR_HEIGHT,
                               margin, marker_size=15, ranges=ranges)
    # If a label would sit below the plot (on the axis ticks), give the axis a little more room and place again.
    plot_w = RR_WIDTH - margin["l"] - margin["r"]
    plot_h = RR_HEIGHT - margin["t"] - margin["b"]
    for _ in range(2):
        (x0, x1), (y0, y1) = ranges
        outside = False
        for i, row in rr.iterrows():
            sp = spots[i]
            py = plot_h - (row["return"] - y0) / (y1 - y0) * plot_h
            h = LABEL_FONT * 1.25 + 2
            if py + sp["dy"] + h / 2 > plot_h - 2 or py + sp["dy"] - h / 2 < 2:
                outside = True
                break
        if not outside:
            break
        ranges = ((x0, x1), (y0 - 0.05, y1))
        spots = place_point_labels(rr["vol"], rr["return"], rr["asset"], RR_WIDTH, RR_HEIGHT,
                                   margin, marker_size=15, ranges=ranges)
    for grp in GROUP_ORDER:
        idx = [i for i, g in enumerate(groups) if g == grp]
        if not idx:
            continue
        part = rr.loc[idx]
        fig.add_trace(go.Scatter(
            x=part["vol"], y=part["return"], mode="markers", name=grp, legendgroup=grp,
            marker=dict(size=15, color=GROUP_COLORS[grp], symbol=GROUP_SYMBOLS[grp],
                        line=dict(width=1, color="white")),
            customdata=np.stack([part["asset"], part["ratio"]], axis=1),
            hovertemplate=("%{customdata[0]}<br>return %{y:.1%} a year<br>volatility %{x:.1%}"
                           "<br>return/risk %{customdata[1]:.2f}<extra></extra>")))
    for i, row in rr.iterrows():
        sp = spots[i]
        fig.add_annotation(
            x=row["vol"], y=row["return"], text=row["asset"], xanchor="center", yanchor="middle",
            showarrow=bool(sp["leader"]), ax=sp["dx"], ay=sp["dy"], axref="pixel", ayref="pixel",
            xshift=0 if sp["leader"] else sp["dx"], yshift=0 if sp["leader"] else -sp["dy"],
            font=dict(size=LABEL_FONT, color=INK), bgcolor="rgba(255,255,255,0.72)",
            arrowhead=0, arrowwidth=1, arrowcolor="#9A9A9A", standoff=8)
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    fig.update_xaxes(title_text="Annualized volatility", tickformat=".0%", range=list(ranges[0]))
    fig.update_yaxes(title_text="Annualized return", tickformat=".0%", range=list(ranges[1]))
    _layout(fig, TITLE_RR, sub, notes, height=RR_HEIGHT)
    # Wrap the notes narrower than the shared 125 characters and leave room under them, so the lines end
    # before the "MCM Analytics" brand on ordinary desktop widths and nothing is clipped at the bottom.
    lines = textwrap.wrap(notes, RR_NOTE_WRAP)
    for a in fig.layout.annotations:
        if a.yref == "paper" and a.text.startswith("Annualized return ="):
            a.text = "<br>".join(lines)
    bottom = 124 + 15 * len(lines)
    _push_notes(fig, bottom=bottom)
    fig.update_layout(
        width=None, showlegend=True, hovermode="closest",
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12, color=INK), itemsizing="constant"))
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
