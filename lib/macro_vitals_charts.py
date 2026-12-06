"""Figures for the Macro Vitals page (chart list and maths in ``lib.macro_vitals``).

One builder per chart ``kind``; each takes (chart, Ctx) and returns (figure, info).
``info`` carries ``as_of`` (last data date), ``source`` (human-readable source
with live / committed-CSV status) and ``latest`` (the latest values, as text).
Same white house style as the Daily Shot part of MCM Macro Charts (``lib.dailyshot_charts.style``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib import macro_vitals as mv
from lib.dailyshot_charts import GRID, INK, MUTED, NEG, PALETTE, POS, style

HOW = {"live": "live", "csv": "committed CSV", "live+csv": "live + CSV", "none": "unavailable"}


@dataclass
class Ctx:
    fred: pd.DataFrame                     # date index, one column per FRED id
    source: dict                           # id -> "live" | "csv" | "live+csv" | "none"
    meetings: list = field(default_factory=list)   # Kalshi, via mv.parse_meetings
    kalshi_error: str = ""
    fetched: pd.Timestamp | None = None


class NoData(ValueError):
    pass


def _s(ctx: Ctx, sid: str) -> pd.Series:
    if sid not in ctx.fred.columns:
        raise NoData(f"{sid}: no data")
    s = ctx.fred[sid].dropna()
    if s.empty:
        raise NoData(f"{sid}: no data")
    return s


def _fred_src(ctx: Ctx, ids) -> str:
    how = ", ".join(sorted({HOW[ctx.source.get(i, "none")] for i in ids}))
    return f"FRED ({', '.join(ids)}; {how})"


def _fmt(v: float, unit: str) -> str:
    return f"{v:,.0f}k" if unit == "k" else f"{v:,.2f}{unit}"


def _dstr(ts, monthly=False) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts:%b %Y}" if monthly else f"{ts:%d %b %Y}"


def _is_monthly(s: pd.Series) -> bool:
    return len(s) > 3 and float(np.median(np.diff(s.index.values).astype("timedelta64[D]").astype(float))) >= 27


def _tag_all(fig, tags):
    """End-of-line value labels from [(series, colour, text)]. The higher line's label sits above
    its dot and the lowest below, so two lines that finish close together stay readable."""
    order = sorted(range(len(tags)), key=lambda i: tags[i][0].iloc[-1])
    for rank, i in enumerate(order):
        s, color, text = tags[i]
        pos = "middle right" if len(tags) == 1 else ("top right" if rank == len(tags) - 1 else
                                                     "bottom right" if rank == 0 else "middle right")
        fig.add_scatter(x=[s.index[-1]], y=[s.iloc[-1]], mode="markers+text", text=[text], textposition=pos,
                        marker=dict(color=color, size=7), showlegend=False, hoverinfo="skip", cliponaxis=False)


def _pad_right(fig):
    """Leave room on the right of the plot for the end-of-line value labels."""
    fig.update_layout(margin=dict(l=60, r=90, t=70, b=40))


def _info(as_of, source, latest):
    return {"as_of": pd.Timestamp(as_of), "source": source, "latest": latest}


# ---------------------------------------------------------------------- kinds
def k_lines(c, ctx):
    a = c.args
    unit, scale = a.get("unit", ""), a.get("scale", 1.0)
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (sid, lab) in enumerate(a["series"]):
        full = _s(ctx, sid) * scale
        s = mv.window(full, a["years"])
        fig.add_scatter(x=s.index, y=s, name=lab, line=dict(color=PALETTE[i % 6], width=2))
        tags.append((s, PALETTE[i % 6], _fmt(s.iloc[-1], unit)))
        ends.append(s.index[-1])
        parts.append(f"{lab} {_fmt(s.iloc[-1], unit)}")
        if a.get("ma"):
            m = mv.window(full.rolling(a["ma"]).mean(), a["years"])
            fig.add_scatter(x=m.index, y=m, name=f"{a['ma']}-period avg",
                            line=dict(color=PALETTE[(i + 1) % 6], width=1.3, dash="dash"))
    if a.get("target") is not None:
        fig.add_hline(y=a["target"], line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text="2% goal", annotation_position="bottom left")
    if a.get("zero"):
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    _tag_all(fig, tags)
    style(fig, c.title)
    if unit.strip() in ("%", "pp"):
        fig.update_yaxes(ticksuffix=unit)
    _pad_right(fig)
    monthly = all(_is_monthly(ctx.fred[sid].dropna()) for sid, _ in a["series"])
    return fig, _info(max(ends), _fred_src(ctx, c.ids), f"{'; '.join(parts)} ({_dstr(max(ends), monthly)})")


def k_yoy(c, ctx):
    a = c.args
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (sid, lab) in enumerate(a["series"]):
        y = mv.window(mv.yoy(_s(ctx, sid)), a["years"])
        if y.empty:
            raise NoData(f"{sid}: no year-on-year data")
        fig.add_scatter(x=y.index, y=y, name=lab, line=dict(color=PALETTE[i % 6], width=2))
        tags.append((y, PALETTE[i % 6], f"{y.iloc[-1]:.1f}%"))
        ends.append(y.index[-1])
        parts.append(f"{lab} {y.iloc[-1]:.1f}%")
    if a.get("target") is not None:
        fig.add_hline(y=a["target"], line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text="2% goal", annotation_position="bottom left")
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    _tag_all(fig, tags)
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    _pad_right(fig)
    return fig, _info(max(ends), _fred_src(ctx, c.ids), f"{'; '.join(parts)} y/y ({_dstr(max(ends), True)})")


def k_cleveland(c, ctx):
    a = c.args
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (sid, lab) in enumerate([(a["trim"], "Trimmed-mean CPI"), (a["med"], "Median CPI")]):
        raw = _s(ctx, sid)
        avg = mv.window(mv.rolling_mean_dated(raw, 12), a["years"])
        mo = mv.window(raw, a["years"])
        fig.add_scatter(x=mo.index, y=mo, name=f"{lab}, monthly", line=dict(color=PALETTE[i], width=1),
                        opacity=0.3, showlegend=False)
        fig.add_scatter(x=avg.index, y=avg, name=f"{lab}, 12-month average", line=dict(color=PALETTE[i], width=2.4))
        tags.append((avg, PALETTE[i], f"{avg.iloc[-1]:.1f}%"))
        ends.append(avg.index[-1])
        parts.append(f"{lab} {avg.iloc[-1]:.1f}% (12m avg), {raw.iloc[-1]:.1f}% (latest month, annualised)")
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    _tag_all(fig, tags)
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    _pad_right(fig)
    return fig, _info(max(ends), _fred_src(ctx, c.ids), f"{'; '.join(parts)} ({_dstr(max(ends), True)})")


def k_bars(c, ctx):
    a = c.args
    raw = _s(ctx, a["series"])
    if a["mode"] == "diff":
        base = mv.monthly_change(raw)
    elif a["mode"] == "pct_ann":
        base = mv.pct_annualised(raw, 1)
    else:
        base = raw
    base = base * a.get("scale", 1.0)
    s = mv.window(base, a["years"])
    if s.empty:
        raise NoData(f"{a['series']}: no data")
    unit = a.get("unit", "")
    fig = go.Figure()
    fig.add_bar(x=s.index, y=s, name=c.title, marker_color=[POS if v >= 0 else NEG for v in s], showlegend=False)
    if a.get("ma"):
        avg = mv.pct_annualised(raw, a["ma"]) if a["mode"] == "pct_ann" else base.rolling(a["ma"]).mean()
        m = mv.window(avg, a["years"])
        fig.add_scatter(x=m.index, y=m, name=f"{a['ma']}-{a.get('ma_unit', 'month')} average", line=dict(color=INK, width=2))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    if unit == "%":
        fig.update_yaxes(ticksuffix="%")
    elif unit == "k":
        fig.update_yaxes(ticksuffix="k", tickformat=",")
    ma_txt = ""
    if a.get("ma"):
        avg_all = mv.pct_annualised(raw, a["ma"]) if a["mode"] == "pct_ann" else base.rolling(a["ma"]).mean()
        ma_txt = f"; {a['ma']}-{a.get('ma_unit', 'month')} average {_fmt(avg_all.dropna().iloc[-1], unit)}"
    return fig, _info(s.index[-1], _fred_src(ctx, c.ids), f"{_fmt(s.iloc[-1], unit)}{ma_txt} ({_dstr(s.index[-1], True)})")


def k_jolts(c, ctx):
    a = c.args
    op = mv.window(_s(ctx, a["openings"]) / 1000, a["years"])
    qu = mv.window(_s(ctx, a["quits"]), a["years"])
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=op.index, y=op, name="Job openings (millions, left)", marker_color="#B8C4E6")
    fig.add_scatter(x=qu.index, y=qu, name="Quits rate (%, right)", line=dict(color=NEG, width=2.2), secondary_y=True)
    style(fig, c.title)
    fig.update_yaxes(showgrid=False, ticksuffix="%", secondary_y=True)
    fig.update_yaxes(ticksuffix="m", secondary_y=False)
    end = max(op.index[-1], qu.index[-1])
    return fig, _info(end, _fred_src(ctx, c.ids),
                      f"Openings {op.iloc[-1]:.1f}m, quits rate {qu.iloc[-1]:.1f}% ({_dstr(end, True)})")


def k_ratio(c, ctx):
    a = c.args
    r = mv.window(mv.ratio(_s(ctx, a["num"]), _s(ctx, a["den"])), a["years"])
    if r.empty:
        raise NoData(f"{a['num']}/{a['den']}: no overlapping data")
    fig = go.Figure()
    fig.add_scatter(x=r.index, y=r, name=a["label"], line=dict(color=PALETTE[0], width=2.2))
    fig.add_hline(y=1.0, line=dict(color=MUTED, width=1, dash="dot"))
    _tag_all(fig, [(r, PALETTE[0], f"{r.iloc[-1]:.2f}")])
    style(fig, c.title)
    _pad_right(fig)
    peak = r.max()
    return fig, _info(r.index[-1], _fred_src(ctx, c.ids),
                      f"{r.iloc[-1]:.2f} openings per unemployed worker ({_dstr(r.index[-1], True)}); "
                      f"{peak:.2f} at the {_dstr(r.idxmax(), True)} peak of the window")


def k_beveridge(c, ctx):
    a = c.args
    both = pd.concat([_s(ctx, a["x"]).rename("x"), _s(ctx, a["y"]).rename("y")], axis=1, join="inner").dropna()
    if len(both) < 3:
        raise NoData("Beveridge curve: not enough overlapping months")
    rec = both.iloc[-a["recent"]:]
    fig = go.Figure()
    fig.add_scatter(x=both["x"], y=both["y"], mode="lines", line=dict(color="#C9CED6", width=0.8),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=both["x"], y=both["y"], mode="markers", name="Month",
                    marker=dict(size=6, color=both.index.year, colorscale="Viridis", showscale=True,
                                colorbar=dict(title="Year", thickness=12, len=0.7)),
                    customdata=[f"{d:%b %Y}" for d in both.index],
                    hovertemplate="%{customdata}<br>Unemployment %{x:.1f}%<br>Openings rate %{y:.1f}%<extra></extra>")
    fig.add_scatter(x=rec["x"], y=rec["y"], mode="lines+markers", name=f"Last {a['recent']} months",
                    line=dict(color=NEG, width=2), marker=dict(size=7, color=NEG))
    fig.add_scatter(x=[rec["x"].iloc[-1]], y=[rec["y"].iloc[-1]], mode="markers+text",
                    text=[f"{both.index[-1]:%b %Y}"], textposition="top right", showlegend=False, hoverinfo="skip",
                    marker=dict(size=11, color=NEG, line=dict(color=INK, width=1.5)), cliponaxis=False)
    style(fig, c.title)
    fig.update_xaxes(title_text="Unemployment rate (%)", ticksuffix="%")
    fig.update_yaxes(title_text="Job openings rate (%)", ticksuffix="%")
    end = both.index[-1]
    return fig, _info(end, _fred_src(ctx, c.ids),
                      f"unemployment {both['x'].iloc[-1]:.1f}%, openings rate {both['y'].iloc[-1]:.1f}% ({_dstr(end, True)})")


def k_tightness(c, ctx):
    a = c.args
    ratio = mv.ratio(_s(ctx, "JTSJOL"), _s(ctx, "UNEMPLOY"))
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (sid, lab, sign) in enumerate(a["lines"]):
        raw = ratio if sid == "RATIO" else _s(ctx, sid)
        z = mv.window(mv.sd_from_base(raw, a["base"], a["since"], sign), a["years"])
        if z.empty:
            raise NoData(f"{sid}: no data for the tightness gauge")
        fig.add_scatter(x=z.index, y=z, name=lab, line=dict(color=PALETTE[i % 6], width=2))
        ends.append(z.index[-1])
        parts.append(f"{lab} {z.iloc[-1]:+.1f}")
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)     # no end labels: five lines finish close together; the caption lists each value
    fig.update_yaxes(title_text="Standard deviations from Feb 2020")
    return fig, _info(max(ends), _fred_src(ctx, c.ids), f"{'; '.join(parts)} sd ({_dstr(max(ends), True)})")


def k_gdpnow(c, ctx):
    a = c.args
    act = mv.window(_s(ctx, a["actual"]), a["years"])
    now = _s(ctx, a["now"])
    now = now[now.index > act.index[0] - pd.DateOffset(days=1)]
    if now.empty:
        raise NoData("GDPNow: no data")
    fig = go.Figure()
    fig.add_bar(x=act.index, y=act, name="Reported real GDP (BEA)", marker_color="#B8C4E6")
    fig.add_scatter(x=now.index, y=now, mode="markers", name="Atlanta Fed GDPNow estimate",
                    marker=dict(color=NEG, size=10, symbol="diamond"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(tickformat="%b %Y", dtick="M6")
    last_q = now.index[-1]
    cur = f"GDPNow {now.iloc[-1]:.1f}% for the quarter starting {_dstr(last_q, True)}"
    if last_q in act.index:
        cur += f" (reported {act.loc[last_q]:.1f}%)"
    else:
        cur += f"; last reported {act.iloc[-1]:.1f}% ({_dstr(act.index[-1], True)})"
    return fig, _info(max(last_q, act.index[-1]), _fred_src(ctx, c.ids), cur)


def k_fedrange(c, ctx):
    a = c.args
    up, lo = _s(ctx, a["upper"]), _s(ctx, a["lower"])
    ef = mv.window(_s(ctx, a["effr"]), a["years"])
    start = ef.index[0]
    up, lo = up[up.index >= start], lo[lo.index >= start]
    fig = go.Figure()
    fig.add_scatter(x=up.index, y=up, name="Target range", line=dict(color="#7F95CC", width=1, shape="hv"))
    fig.add_scatter(x=lo.index, y=lo, name="Target range (lower)", line=dict(color="#7F95CC", width=1, shape="hv"),
                    fill="tonexty", fillcolor="rgba(31,58,147,0.16)", showlegend=False)
    fig.add_scatter(x=ef.index, y=ef, name="Effective fed funds rate", line=dict(color=POS, width=2))
    _tag_all(fig, [(ef, POS, f"{ef.iloc[-1]:.2f}%")])
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    _pad_right(fig)
    end = max(up.index[-1], ef.index[-1])
    return fig, _info(end, _fred_src(ctx, c.ids),
                      f"Target {lo.iloc[-1]:.2f}-{up.iloc[-1]:.2f}%, effective rate {ef.iloc[-1]:.2f}% ({_dstr(end)})")


def k_g10(c, ctx):
    a = c.args
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (sid, lab) in enumerate(a["series"]):
        raw = _s(ctx, sid)
        s = raw if sid != "DGS10" else mv.month_average(raw)
        s = mv.window(s, a["years"])
        fig.add_scatter(x=s.index, y=s, name=lab, line=dict(color=PALETTE[i % 6], width=2.4 if sid == "DGS10" else 1.6))
        ends.append(s.index[-1])
        parts.append(f"{lab} {s.iloc[-1]:.2f}% ({_dstr(s.index[-1], True)})")
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    return fig, _info(max(ends), _fred_src(ctx, c.ids), "; ".join(parts))


def _need_meetings(ctx):
    if not ctx.meetings:
        raise NoData(ctx.kalshi_error or "Kalshi: no FOMC markets")


def k_kalshi_path(c, ctx):
    _need_meetings(ctx)
    up = _s(ctx, c.args["upper"])
    ms = ctx.meetings[:mv.PATH_MEETINGS]
    x = [m["label"] for m in ms]
    y = [m["expected"] for m in ms]
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines+markers+text", text=[f"{v:.2f}%" for v in y], textposition="top center",
                    name="Market-implied upper bound", line=dict(color=POS, width=2.4), marker=dict(size=9))
    fig.add_hline(y=float(up.iloc[-1]), line=dict(color=NEG, width=1.4, dash="dash"),
                  annotation_text=f"Today's upper bound {up.iloc[-1]:.2f}%", annotation_position="bottom left")
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%", range=[min(min(y), float(up.iloc[-1])) - 0.3, max(max(y), float(up.iloc[-1])) + 0.3])
    return fig, _info(ctx.fetched or pd.Timestamp.now(), "Kalshi public FOMC markets (live, KXFED); today's range from "
                      f"{_fred_src(ctx, c.ids)}",
                      "; ".join(f"{m['label']} {m['expected']:.2f}%" for m in ms[:3]))


def k_kalshi_next(c, ctx):
    _need_meetings(ctx)
    two = ctx.meetings[:2]
    grid = sorted({round(b * 4) / 4 for m in two for b, q in m["dist"][1:-1] if q >= 0.02})   # tail buckets not drawn
    if not grid:
        raise NoData("Kalshi: no liquid strikes")
    lo, hi = min(grid), max(grid)
    cells = [round(lo + 0.25 * i, 2) for i in range(int(round((hi - lo) / 0.25)) + 1)]
    fig = go.Figure()
    parts = []
    for i, m in enumerate(two):
        by = {round(b * 4) / 4: q for b, q in m["dist"]}
        ys = [by.get(b, 0.0) * 100 for b in cells]
        fig.add_bar(x=[f"{b - 0.25:.2f}-{b:.2f}%" for b in cells], y=ys, name=f"After {m['label']} meeting",
                    marker_color=PALETTE[i], text=[f"{v:.0f}%" if v >= 3 else "" for v in ys], textposition="outside")
        top = max(m["dist"], key=lambda t: t[1])
        parts.append(f"{m['label']}: most likely {top[0] - 0.25:.2f}-{top[0]:.2f}% ({top[1] * 100:.0f}%)")
    style(fig, c.title)
    fig.update_layout(barmode="group")
    fig.update_yaxes(ticksuffix="%", range=[0, 108])
    fig.update_xaxes(title_text="Target range after the meeting", type="category")
    return fig, _info(ctx.fetched or pd.Timestamp.now(), "Kalshi public FOMC markets (live, KXFED)", "; ".join(parts))


def k_cycles(c, ctx):
    a = c.args
    raw = _s(ctx, a["series"])
    cyc = mv.cycle_growth(raw, a["peaks"])
    if cyc.empty:
        raise NoData(f"{a['series']}: no complete business cycle in the data")
    avg = mv.long_run_growth(raw)
    first = raw.dropna().index[0]
    fig = go.Figure()
    fig.add_bar(x=cyc["label"], y=cyc["growth"], showlegend=False,
                marker_color=[PALETTE[1] if o else PALETTE[0] for o in cyc["ongoing"]],
                text=[f"{v:.1f}%" for v in cyc["growth"]], textposition="outside", cliponaxis=False,
                hovertemplate="%{x}: %{y:.2f}% a year<extra></extra>")
    fig.add_scatter(x=cyc["label"], y=[avg] * len(cyc), mode="lines", name=f"Average since {first.year}: {avg:.1f}%",
                    line=dict(color=INK, width=1.4, dash="dot"), hoverinfo="skip")
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%", rangemode="tozero", range=[0, max(cyc["growth"].max(), avg) * 1.18])
    fig.update_xaxes(type="category", title_text="Business cycle, peak to peak (last bar: 2019 peak to latest)")
    fig.update_layout(hovermode="closest")
    last = cyc.iloc[-1]
    end = raw.dropna().index[-1]
    latest = (f"{last['label']} {last['growth']:.1f}% a year vs {avg:.1f}% average since {first.year} "
              f"(Q{end.quarter} {end.year})")
    return fig, _info(end, _fred_src(ctx, c.ids), latest)


KINDS = {"lines": k_lines, "yoy": k_yoy, "cleveland": k_cleveland, "bars": k_bars, "jolts": k_jolts,
         "gdpnow": k_gdpnow, "fedrange": k_fedrange, "g10": k_g10, "kalshi_path": k_kalshi_path,
         "kalshi_next": k_kalshi_next,
         "ratio": k_ratio, "beveridge": k_beveridge, "tightness": k_tightness,
         "cycles": k_cycles}


def build(chart: mv.Chart, ctx: Ctx):
    return KINDS[chart.kind](chart, ctx)
