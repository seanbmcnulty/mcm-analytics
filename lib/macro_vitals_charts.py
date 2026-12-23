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
    revisions: pd.DataFrame | None = None  # BLS CES revisions (lib.data_hub.ces_revisions_frame)
    revisions_source: str = "none"         # "live" | "csv" | "live+csv" | "none"
    census_country: pd.DataFrame | None = None   # Census goods imports by partner (data_hub.census_country_imports_frame)
    census_country_source: str = "none"          # "live" | "csv" | "none"
    epop_compare: pd.DataFrame | None = None     # OECD EPOP comparison (data/oecd_epop_compare.csv); None = read it
    bea_iip: pd.DataFrame | None = None         # BEA IIP table 1.1 (data_hub.bea_iip_frame); None = committed CSV
    bea_iip_source: str = "csv"                 # "live" | "csv" | "none"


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
    if unit == "$bn":
        return f"{'-' if v < 0 else ''}${abs(v):,.1f}bn"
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
    when = _qstr(max(ends)) if a.get("quarter") else _dstr(max(ends), monthly)
    src = _fred_src(ctx, c.ids) if c.ids else ""
    if a.get("source_note"):
        src = f"{src}; {a['source_note']}" if src else a["source_note"]
    return fig, _info(max(ends), src, f"{'; '.join(parts)} ({when})")


def k_spread_bp(c, ctx):
    """Difference of two daily rate series (percent) shown in basis points."""
    a = c.args
    sa, sb = _s(ctx, a["a"]), _s(ctx, a["b"])
    d = ((sa - sb.reindex(sa.index).ffill()) * 100).dropna()
    d = mv.window(d, a["years"])
    if d.empty:
        raise NoData(f"{a['a']}-{a['b']}: no overlapping data")
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d, name=a["label"], line=dict(color=PALETTE[0], width=1.6))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    _tag_all(fig, [(d, PALETTE[0], f"{d.iloc[-1]:+.0f} bp")])
    style(fig, c.title)
    fig.update_yaxes(ticksuffix=" bp")
    _pad_right(fig)
    return fig, _info(d.index[-1], _fred_src(ctx, c.ids), f"{a['label']} {d.iloc[-1]:+.0f} bp ({_dstr(d.index[-1])})")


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
    line_txt = ""
    if a.get("line"):
        ls = mv.window(_s(ctx, a["line"]), a["years"])
        fig.add_scatter(x=ls.index, y=ls, name=a.get("line_name", a["line"]), line=dict(color=INK, width=2))
        if len(ls):
            line_txt = f"; {a.get('line_name', a['line']).lower()} {_fmt(ls.iloc[-1], unit)}"
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    if unit == "%":
        fig.update_yaxes(ticksuffix="%")
    elif unit == "$bn":
        fig.update_yaxes(tickprefix="$", ticksuffix="bn", tickformat=",.0f")
    elif unit == "k":
        fig.update_yaxes(ticksuffix="k", tickformat=",")
    ma_txt = ""
    if a.get("ma"):
        avg_all = mv.pct_annualised(raw, a["ma"]) if a["mode"] == "pct_ann" else base.rolling(a["ma"]).mean()
        ma_txt = f"; {a['ma']}-{a.get('ma_unit', 'month')} average {_fmt(avg_all.dropna().iloc[-1], unit)}"
    last = s.index[-1]
    when = (f"Q{(last.month - 1) // 3 + 1} {last.year}" if a.get("ma_unit") == "quarter" or a.get("line")
            else _dstr(last, True))
    return fig, _info(s.index[-1], _fred_src(ctx, c.ids), f"{_fmt(s.iloc[-1], unit)}{ma_txt}{line_txt} ({when})")


def k_bars_pair(c, ctx):
    """Two price indexes as grouped bars of month-on-month change, annualised."""
    a = c.args
    fig = go.Figure()
    parts, ends = [], []
    for i, (sid, lab) in enumerate(a["series"]):
        s = mv.window(mv.pct_annualised(_s(ctx, sid), 1), a["years"])
        if s.empty:
            raise NoData(f"{sid}: no data")
        fig.add_bar(x=s.index, y=s, name=lab, marker_color=PALETTE[i])
        parts.append(f"{lab} {s.iloc[-1]:.2f}%")
        ends.append(s.index[-1])
    fig.update_layout(barmode="group")
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    return fig, _info(max(ends), _fred_src(ctx, c.ids), f"{'; '.join(parts)} ({_dstr(max(ends), True)})")


def k_gdp_share(c, ctx):
    """Quarterly flows as % of nominal GDP. Monthly series are summed over each full quarter and annualised."""
    a = c.args
    gdp = _s(ctx, "GDP")
    fig = go.Figure()
    ends, parts, tags = [], [], []
    for i, (lab, comps, freq, scale) in enumerate(a["parts"]):
        tot = None
        for sid, w in comps:
            s = _s(ctx, sid) * w
            if freq == "m":
                q = s.resample("QS").sum(min_count=3) * 4
            else:
                q = s
            tot = q if tot is None else tot.add(q, fill_value=float("nan"))
        num = (tot * scale).dropna()
        share = (num / gdp.reindex(num.index) * 100).dropna()
        w_ = mv.window(share, a["years"])
        if w_.empty:
            raise NoData(f"{lab}: no overlap with GDP")
        fig.add_scatter(x=w_.index, y=w_, name=lab, line=dict(color=PALETTE[i % 6], width=2))
        tags.append((w_, PALETTE[i % 6], f"{w_.iloc[-1]:.1f}%"))
        ends.append(w_.index[-1])
        parts.append(f"{lab} {w_.iloc[-1]:.1f}% of GDP")
    end = max(ends)
    _tag_all(fig, tags)
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    _pad_right(fig)
    return fig, _info(end, _fred_src(ctx, c.ids),
                      f"{'; '.join(parts)} (Q{(end.month - 1) // 3 + 1} {end.year}, annualised)")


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
    src = _fred_src(ctx, c.ids)
    if any(sid == "SGS10Y" for sid, _ in a["series"]):
        src += "; Singapore: MAS SGS benchmark 10-year yield, monthly average (committed CSV)"
    return fig, _info(max(ends), src, "; ".join(parts))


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


REV_SRC = "BLS CES revisions table (cesnaicsrev.htm, total nonfarm, SA; {how})"


def _latest_report(rev: pd.DataFrame) -> str:
    """Revision made by the latest jobs report: the 2nd estimate of the month before the newest 1st estimate,
    and the 3rd estimate of the month before that."""
    f = rev["first"].dropna()
    if len(f) < 3:
        return ""
    m = f.index[-1]
    m1, m2 = m - pd.DateOffset(months=1), m - pd.DateOffset(months=2)
    r1 = rev["rev2_1"].get(m1, np.nan)
    r2 = rev["rev3_2"].get(m2, np.nan)
    if np.isnan(r1) or np.isnan(r2):
        return ""
    return (f"the {m:%b %Y} report revised the two prior months by {r1 + r2:+,.0f}k combined "
            f"({m1:%b} {r1:+,.0f}k, {m2:%b} {r2:+,.0f}k)")


def k_revisions(c, ctx):
    a = c.args
    rev = ctx.revisions
    if rev is None or rev.empty or a["col"] not in rev.columns:
        raise NoData("BLS payroll revisions table: no data")
    emp = ctx.fred[a["emp"]].dropna() if a["emp"] in ctx.fred.columns else pd.Series(dtype=float)
    yr = mv.revisions_by_year(rev, emp if len(emp) else None, a["col"])
    if yr.empty:
        raise NoData("BLS payroll revisions table: no revisions")
    last_month = rev[a["col"]].dropna().index[-1]
    last_y = int(yr.index[-1])
    ytd = f" (to {last_month:%b})" if last_month.month < 12 else ""
    x = [str(y) for y in yr.index]
    fig = go.Figure()
    src = REV_SRC.format(how=HOW[ctx.revisions_source])
    if a["how"] == "abs":
        if yr["abs_scaled"].isna().all():
            raise NoData(f"{a['emp']}: no employment data to rescale by")
        y = yr["abs_scaled"]
        hover = [f"{yy}: {s_:,.0f}k in today's jobs<br>unscaled {r_:,.0f}k = {p_:.3f}% of {e_ / 1000:,.1f}M jobs"
                 f"<br>{int(n_)} months" for yy, s_, r_, p_, e_, n_ in
                 zip(x, y, yr["abs"], yr["abs_pct"], yr["emp"], yr["n"])]
        colors = [PALETTE[1] if yy == last_y else PALETTE[0] for yy in yr.index]
        fig.add_bar(x=x, y=y, marker_color=colors, showlegend=False, hovertext=hover, hoverinfo="text")
        avg = y.mean()
        fig.add_scatter(x=x, y=[avg] * len(x), mode="lines", name=f"Average {x[0]}-{x[-1]}: {avg:,.0f}k",
                        line=dict(color=INK, width=1.4, dash="dot"), hoverinfo="skip")
        style(fig, c.title)
        fig.update_yaxes(ticksuffix="k", tickformat=",", rangemode="tozero",
                         title_text=f"Thousands of jobs at {emp.index[-1]:%b %Y} employment")
        r = yr.iloc[-1]
        latest = (f"{last_y}{ytd} average {r['abs']:,.0f}k a month ({r['abs_pct']:.3f}% of {r['emp'] / 1000:,.0f}M jobs; "
                  f"{r['abs_scaled']:,.0f}k in today's jobs) vs {avg:,.0f}k average since {x[0]}")
        src = f"{src}; {_fred_src(ctx, (a['emp'],))}"
    else:
        y = yr["net"]
        fig.add_bar(x=x, y=y, marker_color=[POS if v >= 0 else NEG for v in y], showlegend=False,
                    hovertext=[f"{yy}: {v:+,.0f}k a month<br>{int(n_)} months" for yy, v, n_ in zip(x, y, yr["n"])],
                    hoverinfo="text")
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        style(fig, c.title)
        fig.update_yaxes(ticksuffix="k", tickformat=",", title_text="Thousands of jobs a month")
        n, sgn = mv.sign_streak(y)
        word = "negative" if sgn < 0 else "positive"
        run = f"{n} {word} year{'s' if n != 1 else ''} in a row"
        if n > 1 and mv.longest_streak(y.iloc[:-n], sgn) < n:
            run += f", the longest such run since {x[0]}"
        latest = f"{last_y}{ytd} average {y.iloc[-1]:+,.0f}k a month; {run}"
    rep = _latest_report(rev)
    if rep:
        latest += f"; {rep}"
    fig.update_xaxes(type="category", tickangle=-60, nticks=len(x))
    fig.update_layout(hovermode="closest")
    return fig, _info(last_month, src, latest)


CENSUS_COUNTRY_SRC = ("Census Bureau, US trade in goods by partner (foreign-trade/balance/country.xlsx; "
                     "Census basis, NSA; {how})")


def _signed_bn(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}${abs(v):,.0f}bn"


def k_country_change(c, ctx):
    a = c.args
    df = ctx.census_country
    if df is None or df.empty:
        raise NoData("Census goods imports by partner: no data")
    ch = mv.imports_change_by_country(df, a.get("years_apart", 2))
    if ch.empty:
        raise NoData("Census goods imports by partner: no comparable 12-month windows")
    end, base = ch.attrs["end"], ch.attrs["base"]
    thr = float(a.get("min_abs_bn", 5.0))
    keep = ch["change"].abs() >= thr - 1e-9
    always = set(a.get("always", ()))
    forced = ch["country"].isin(always) & ~keep          # e.g. Singapore, shown even under the threshold
    sel = ch[keep | forced].sort_values("change", ascending=True)   # plotly draws bottom-up
    if sel.empty:
        raise NoData(f"Census goods imports by partner: no partner changed by ${thr:,.0f}bn")
    span_now = f"12 months to {end:%b %Y}"
    span_then = f"12 months to {base:%b %Y}"
    hover = [f"{n}<br>{span_then}: ${b:,.1f}bn<br>{span_now}: ${w:,.1f}bn<br>Change: {v:+,.1f} $bn"
             for n, b, w, v in zip(sel["country"], sel["then"], sel["now"], sel["change"])]
    forced_rows = sel["country"].isin(always) & (sel["change"].abs() < thr - 1e-9)
    labels = [f"{n} (always shown)" if f else n for n, f in zip(sel["country"], forced_rows)]
    sel = sel.assign(label=labels)
    fig = go.Figure()
    fig.add_bar(x=sel["change"], y=sel["label"], orientation="h", showlegend=False,
                marker=dict(color=[POS if v >= 0 else NEG for v in sel["change"]],
                            pattern=dict(shape=["/" if f else "" for f in forced_rows], fgcolor="white",
                                         size=6)),
                hovertext=hover, hoverinfo="text",
                text=[_signed_bn(v).replace("bn", "") for v in sel["change"]], textposition="outside",
                cliponaxis=False, textfont=dict(color=INK))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    style(fig, c.title, height=max(430, 26 * len(sel) + 110))
    lo, hi = float(sel["change"].min()), float(sel["change"].max())
    pad = 0.16 * (hi - lo)
    fig.update_xaxes(range=[lo - pad, hi + pad], tickprefix="$", ticksuffix="bn", title_text=
                     f"Change, {span_now} vs {span_then} ($bn)")
    fig.update_yaxes(type="category", showgrid=False)
    fig.update_layout(hovermode="closest")
    wn, wt = ch.attrs["world_now"], ch.attrs["world_then"]
    pct = (wn / wt - 1) * 100 if wt else float("nan")
    latest = (f"{span_now} vs {span_then}: imports from all countries {'+' if wn >= wt else '−'}"
              f"${abs(wn - wt):,.0f}bn ({pct:+.1f}%), from ${wt:,.0f}bn to ${wn:,.0f}bn")
    ups, downs = sel[sel["change"] > 0], sel[sel["change"] < 0]
    if len(ups):
        up = ups.iloc[-1]
        latest += f"; biggest rise {up['country']} {_signed_bn(up['change'])}"
    if len(downs):
        down = downs.iloc[0]
        latest += (", " if len(ups) else "; ") + f"biggest fall {down['country']} {_signed_bn(down['change'])}"
    for n, v, f in zip(sel["country"], sel["change"], forced_rows):
        if f:
            latest += (f"; {n} {'+' if v >= 0 else '−'}${abs(v):,.1f}bn "
                       f"(always shown, under the ${thr:,.0f}bn threshold)")
    src = CENSUS_COUNTRY_SRC.format(how=HOW[ctx.census_country_source])
    return fig, _info(end, src, latest)


def k_corp_flows(c, ctx):
    """All-US-corporation cash flow and capital spending: nonfinancial + financial Z.1 series added together."""
    a = c.args
    cf = sum(_s(ctx, i) for i in a["cf"]).dropna()
    cx = sum(_s(ctx, i) for i in a["capex"]).dropna()
    cf, cx = cf.align(cx, join="inner")
    if cf.empty:
        raise NoData("corporate cash flow / capex: no overlapping data")
    cf, cx = cf / 1000.0, cx / 1000.0          # $mn -> $bn
    fig = go.Figure()
    if a["mode"] == "levels":
        w_cf, w_cx = mv.window(cf, a["years"]), mv.window(cx, a["years"])
        fig.add_scatter(x=w_cf.index, y=w_cf, name="Cash flow", line=dict(color=PALETTE[0], width=2))
        fig.add_scatter(x=w_cx.index, y=w_cx, name="Capital spending", line=dict(color=PALETTE[1], width=2))
        _tag_all(fig, [(w_cf, PALETTE[0], f"{w_cf.iloc[-1]:,.0f}"), (w_cx, PALETTE[1], f"{w_cx.iloc[-1]:,.0f}")])
        style(fig, c.title)
        fig.update_yaxes(tickprefix="$", ticksuffix="bn")
        latest = (f"Cash flow ${cf.iloc[-1]:,.0f}bn, capital spending ${cx.iloc[-1]:,.0f}bn "
                  f"({_dstr(cf.index[-1])}, SAAR)")
    else:
        sur = ((cf.rolling(4).sum() - cx.rolling(4).sum()) / cx.rolling(4).sum() * 100).dropna()
        w = mv.window(sur, a["years"])
        fig.add_scatter(x=w.index, y=w, name="Financing surplus", line=dict(color=PALETTE[0], width=2))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        _tag_all(fig, [(w, PALETTE[0], f"{w.iloc[-1]:.1f}%")])
        style(fig, c.title)
        fig.update_yaxes(ticksuffix="%")
        latest = f"{sur.iloc[-1]:.1f}% of capital spending, four-quarter basis ({_dstr(sur.index[-1])})"
    _pad_right(fig)
    return fig, _info(cf.index[-1], _fred_src(ctx, c.ids), latest)


EPOP_SRC = ("OECD Labour Force Statistics (employment and population by age and sex, annual); other advanced "
            "economies = 24 OECD economies re-weighted to the US age mix and averaged by population, committed CSV")


def _epop_compare_frame() -> pd.DataFrame:
    from lib import data_hub
    p = data_hub.DATA_DIR / mv.EPOP_COMPARE_CSV
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if df.empty or "year" not in df.columns:
        return pd.DataFrame()
    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    return df.dropna(subset=["year"]).set_index("year").sort_index()


def k_epop_compare(c, ctx):
    """Annual employment-population ratio: US vs other advanced economies (lines) and their gap (bars)."""
    a = c.args
    g = a["group"]
    df = ctx.epop_compare if ctx.epop_compare is not None else _epop_compare_frame()
    us_col, oa_col = f"us_{g}", f"oae_{g}"
    if df is None or df.empty or us_col not in df.columns:
        raise NoData("OECD employment-population comparison: no data")
    d = df[[us_col, oa_col]].apply(pd.to_numeric, errors="coerce").dropna()
    d = d[d.index >= a.get("start", d.index.min())]
    if d.empty:
        raise NoData("OECD employment-population comparison: no data in range")
    gap = d[us_col] - d[oa_col]
    years = [int(y) for y in d.index]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=years, y=gap, name="US minus others (pp, right)", marker_color="rgba(150,150,150,0.45)",
                hovertemplate="%{x}: %{y:+.1f} pp<extra></extra>", secondary_y=True)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1), secondary_y=True)
    fig.add_scatter(x=years, y=d[us_col], name="United States", mode="lines",
                    line=dict(color=NEG, width=2.4), hovertemplate="%{x}: %{y:.1f}%<extra>US</extra>")
    fig.add_scatter(x=years, y=d[oa_col], name="Other advanced economies", mode="lines",
                    line=dict(color=PALETTE[0], width=2.4),
                    hovertemplate="%{x}: %{y:.1f}%<extra>Other advanced economies</extra>")
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%", secondary_y=False,
                     title_text="Percent of women aged 25-54" if g == "w2554" else "Percent of population aged 15+")
    fig.update_yaxes(ticksuffix=" pp", showgrid=False, secondary_y=True, title_text="US minus others")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.18))
    last = int(d.index[-1])
    prev = d.index[-2] if len(d) > 1 else None
    def chg(col):
        return f" ({d[col].loc[prev]:.1f}% in {int(prev)})" if prev is not None else ""
    latest = (f"{last}: US {d[us_col].iloc[-1]:.1f}%{chg(us_col)}; other advanced economies "
              f"{d[oa_col].iloc[-1]:.1f}%{chg(oa_col)}; gap {gap.iloc[-1]:+.1f} pp")
    return fig, _info(pd.Timestamp(last, 12, 31), EPOP_SRC, latest)



# ------------------- external balances: current account, financial account, IIP (18 Dec 2026)
def _qstr(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"Q{(ts.month - 1) // 3 + 1} {ts.year}"


def _pct_gdp(ctx: Ctx, sid: str, gdp: pd.Series) -> pd.Series:
    """Quarterly flow (millions of dollars, SA) as an annualised % of nominal GDP (billions, SAAR)."""
    s = _s(ctx, sid)
    return (s * 4e-3 / gdp.reindex(s.index) * 100).dropna()


def _since(s: pd.Series, start) -> pd.Series:
    return s[s.index >= pd.Timestamp(start)]


def _gdp_bn(ctx: Ctx) -> pd.Series:
    return _s(ctx, "GDP")


CA_COLORS = {"Goods": "#7F8C8D", "Services": "#1F3A93", "Primary income": "#8E44AD", "Secondary income": "#D4A017"}
FA_COLORS = {"Direct investment": "#D4A017", "Portfolio investment": "#8C8C8C", "Other investment": "#4F81BD",
             "Reserve assets": "#222222"}


def k_ca_components(c, ctx):
    """Current-account component balances as stacked bars, % of GDP annualised, with the total as a line."""
    a = c.args
    gdp = _gdp_bn(ctx)
    fig = go.Figure()
    parts = []
    for lab, sid in a["parts"]:
        s = _since(_pct_gdp(ctx, sid, gdp), a["start"])
        if s.empty:
            raise NoData(f"{sid}: no data")
        fig.add_bar(x=s.index, y=s, name=lab, marker_color=CA_COLORS.get(lab, PALETTE[5]),
                    hovertemplate="%{y:.2f}%<extra>" + lab + "</extra>")
        parts.append(f"{lab.lower()} {s.iloc[-1]:+.1f}%")
    tlab, tsid = a["total"]
    tot = _since(_pct_gdp(ctx, tsid, gdp), a["start"])
    fig.add_scatter(x=tot.index, y=tot, name=tlab, mode="lines+markers", line=dict(color="#E07B39", width=2.4),
                    marker=dict(size=5))
    fig.update_layout(barmode="relative", bargap=0.25)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(dtick="M3", tickformat="Q%q<br>%Y")
    end = tot.index[-1]
    return fig, _info(end, _fred_src(ctx, c.ids),
                      f"{tlab} {tot.iloc[-1]:.1f}% of GDP; " + "; ".join(parts) + f" ({_qstr(end)}, annualised)")


def k_fin_account(c, ctx):
    """Financial-account transactions: assets bought abroad and liabilities to foreigners, stacked by type."""
    a = c.args
    gdp = _gdp_bn(ctx)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=("Net US purchases of foreign assets", "Net foreign purchases of US assets"))
    seen = set()
    ends = []
    for col, (comps, total) in enumerate(((a["assets"], a["assets_total"]),
                                          (a["liabilities"], a["liabilities_total"])), start=1):
        for lab, sid in comps:
            s = _since(_pct_gdp(ctx, sid, gdp), a["start"])
            if s.empty:
                raise NoData(f"{sid}: no data")
            fig.add_bar(x=s.index, y=s, name=lab, marker_color=FA_COLORS.get(lab, PALETTE[5]),
                        legendgroup=lab, showlegend=lab not in seen, row=1, col=col,
                        hovertemplate="%{y:.2f}%<extra>" + lab + "</extra>")
            seen.add(lab)
        tlab, tsid = total
        t = _since(_pct_gdp(ctx, tsid, gdp), a["start"])
        fig.add_scatter(x=t.index, y=t, name="Total", mode="lines+markers", line=dict(color="#E07B39", width=2.4),
                        marker=dict(size=5), legendgroup="Total", showlegend=col == 1, row=1, col=col)
        ends.append(t.index[-1])
    fig.update_layout(barmode="relative", bargap=0.25)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title, height=480)
    # legend under the panels so it does not sit on the panel titles
    fig.update_layout(legend=dict(orientation="h", x=0, y=-0.12, yanchor="top"), margin=dict(t=90, b=70))
    for ann in fig.layout.annotations:
        if ann.text in ("Net US purchases of foreign assets", "Net foreign purchases of US assets"):
            ann.yshift = 6
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(dtick="M12", tickformat="%Y")
    end = max(ends)
    ta = _pct_gdp(ctx, a["assets_total"][1], gdp)
    tl = _pct_gdp(ctx, a["liabilities_total"][1], gdp)
    fdi_in = _since(_pct_gdp(ctx, "IEAIDI", gdp), a["start"])
    net = _s(ctx, a["net"])
    parts = [f"Net US purchases of foreign assets {ta.iloc[-1]:.1f}% of GDP",
             f"net foreign purchases of US assets {tl.iloc[-1]:.1f}%",
             f"net lending (+) / borrowing (-) from financial-account transactions "
             f"{'-' if net.iloc[-1] < 0 else '+'}${abs(net.iloc[-1]) / 1000:,.1f}bn"]
    if len(fdi_in):
        top = "its highest in the period shown" if fdi_in.index[-1] == fdi_in.idxmax() else \
            f"below its {fdi_in.max():.1f}% peak in {_qstr(fdi_in.idxmax())} in the period shown"
        parts.append(f"foreign direct investment into the US {fdi_in.iloc[-1]:.1f}%, {top}")
    return fig, _info(end, _fred_src(ctx, c.ids) + "; excluding financial derivatives",
                      "; ".join(parts) + f" ({_qstr(end)}, annualised)")


def _iip_frame(ctx: Ctx):
    from lib import data_hub
    if ctx.bea_iip is not None:
        return ctx.bea_iip, ctx.bea_iip_source
    return data_hub.read_csv(data_hub.BEA_IIP_CSV), "csv"


def k_iip_gdp(c, ctx):
    """US IIP assets, liabilities (lines) and net position (bars), all as % of nominal GDP."""
    a = c.args
    iip, how = _iip_frame(ctx)
    if iip is None or iip.empty or not {"IIP_ASSETS", "IIP_LIABILITIES", "IIP_NET"} <= set(iip.columns):
        raise NoData("BEA international investment position: no data")
    gdp = _gdp_bn(ctx)
    sh = pd.DataFrame({k: iip[k] / 1000.0 / gdp.reindex(iip.index) * 100
                       for k in ("IIP_ASSETS", "IIP_LIABILITIES", "IIP_NET")}).dropna()
    sh = mv.window(sh, a["years"])
    if sh.empty:
        raise NoData("BEA international investment position: no overlap with GDP")
    fig = go.Figure()
    fig.add_bar(x=sh.index, y=sh["IIP_NET"], name="Net international investment position",
                marker_color="#B5B5B5")
    fig.add_scatter(x=sh.index, y=sh["IIP_ASSETS"], name="US assets abroad", line=dict(color=PALETTE[0], width=2.2))
    fig.add_scatter(x=sh.index, y=sh["IIP_LIABILITIES"], name="Foreign-owned US assets (liabilities)",
                    line=dict(color="#E07B39", width=2.2))
    _tag_all(fig, [(sh["IIP_ASSETS"], PALETTE[0], f"{sh['IIP_ASSETS'].iloc[-1]:.1f}%"),
                   (sh["IIP_LIABILITIES"], "#E07B39", f"{sh['IIP_LIABILITIES'].iloc[-1]:.1f}%")])
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    fig.update_yaxes(ticksuffix="%")
    _pad_right(fig)
    end = sh.index[-1]
    ya = end - pd.DateOffset(years=1)
    txt = (f"US assets {sh['IIP_ASSETS'].iloc[-1]:.1f}% of GDP, liabilities {sh['IIP_LIABILITIES'].iloc[-1]:.1f}%, "
           f"net {sh['IIP_NET'].iloc[-1]:.1f}% (${iip['IIP_NET'].loc[end] / 1e6:,.2f}tn)")
    if ya in sh.index:
        txt += (f"; a year earlier {sh.at[ya, 'IIP_ASSETS']:.1f}%, {sh.at[ya, 'IIP_LIABILITIES']:.1f}% and "
                f"{sh.at[ya, 'IIP_NET']:.1f}%")
    src = f"BEA international investment position, table 1.1 ({HOW.get(how, how)}); nominal GDP: " + \
        _fred_src(ctx, ("GDP",))
    return fig, _info(end, src, txt + f" ({_qstr(end)})")

KINDS = {
         "corp_flows": k_corp_flows, "gdp_share": k_gdp_share,"lines": k_lines, "spread_bp": k_spread_bp, "yoy": k_yoy, "cleveland": k_cleveland, "bars": k_bars, "bars_pair": k_bars_pair, "jolts": k_jolts,
         "gdpnow": k_gdpnow, "fedrange": k_fedrange, "g10": k_g10, "kalshi_path": k_kalshi_path,
         "kalshi_next": k_kalshi_next,
         "ratio": k_ratio, "beveridge": k_beveridge, "tightness": k_tightness,
         "cycles": k_cycles, "revisions": k_revisions,
         "epop_compare": k_epop_compare,
         "country_change": k_country_change}


# ------------------------------------------- grocery CPI vs scanner data (18 Dec 2026)
GROCERY_SRC = ("BLS CPI-U, not seasonally adjusted (committed CSV of real BLS values); RESET Demonstration "
               "Project CPI-Emulating food-at-home indices from checkout scanner data "
               "(reset.isr.umich.edu, committed CSV of real RESET values)")
CPI_COLOR, SCANNER_COLOR = PALETTE[0], PALETTE[3]


def _grocery_frames(ctx):
    reset = getattr(ctx, "reset_grocery", None)
    bls = getattr(ctx, "bls_grocery", None)
    return (mv.reset_grocery_frame() if reset is None else reset,
            mv.bls_grocery_frame() if bls is None else bls)


def _pct(v, d=1):
    return "n/a" if v is None or pd.isna(v) else f"{v:.{d}f}%"


def _bar_labels(vals, d=1):
    return ["" if pd.isna(v) else f"{v:.{d}f}" for v in vals]


def k_grocery_scanner(c, ctx):
    reset, bls = _grocery_frames(ctx)
    t = mv.grocery_scanner_table(reset, bls, c.args.get("years", 2))
    if t.empty or t[["cpi", "scanner"]].isna().all().all():
        raise NoData("Grocery CPI vs scanner data: no data")
    end, start = t.attrs["end"], t.attrs["start"]
    labels = [x.replace("\n", "<br>") for x in t["label"]]
    span = f"{start:%b %Y} to {end:%b %Y}"
    fig = go.Figure()
    fig.add_bar(x=labels, y=t["cpi"], name="Official CPI (BLS)", marker_color=CPI_COLOR,
                text=_bar_labels(t["cpi"]), textposition="outside", cliponaxis=False,
                hovertemplate="%{x}<br>CPI: %{y:.2f}% a year<extra></extra>")
    fig.add_bar(x=labels, y=t["scanner"], name="Scanner data (RESET, CPI-style index)", marker_color=SCANNER_COLOR,
                text=_bar_labels(t["scanner"]), textposition="outside", cliponaxis=False,
                hovertemplate="%{x}<br>Scanner: %{y:.2f}% a year<extra></extra>")
    style(fig, c.title, height=470)
    fig.update_layout(barmode="group", hovermode="closest", legend=dict(orientation="h", x=0, y=1.02))
    fig.update_yaxes(title_text=f"Average yearly change, {span} (%)", zeroline=True, zerolinecolor=MUTED)
    fig.update_xaxes(type="category", tickfont=dict(size=11))
    vals = pd.concat([t["cpi"], t["scanner"]]).dropna()
    if len(vals):
        lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
        fig.update_yaxes(range=[lo - 0.08 * (hi - lo) - 0.3, hi + 0.12 * (hi - lo) + 0.3])
    f = t[t["code"] == "F11"].iloc[0]
    latest = (f"groceries overall, CPI {_pct(f['cpi'])} a year vs scanner {_pct(f['scanner'])} ({span})")
    parts = []
    for _, r in t[t["code"] != "F11"].iterrows():
        parts.append(f"{r['label'].replace(chr(10), ' ')} {_pct(r['cpi'])} vs {_pct(r['scanner'])}")
    if parts:
        latest += "; " + ", ".join(parts)
    return fig, _info(end, GROCERY_SRC, latest)


def k_scanner_macro(c, ctx):
    reset, bls = _grocery_frames(ctx)
    years = c.args.get("years", 2)
    t = mv.scanner_macro_table(reset, bls, ctx.fred, years)
    if t.empty or t["official"].isna().all():
        raise NoData("Inflation and growth with scanner grocery data: no data")
    end, start = t.attrs["end"], t.attrs["start"]
    span = f"{start:%b %Y} to {end:%b %Y}"
    labels = list(t["label"])
    if t.attrs.get("gdp_end") is not None:
        ge = t.attrs["gdp_end"]
        labels[-1] = f"Real GDP<br>({ge - pd.DateOffset(years=years):%b %Y} to {ge:%b %Y})"
    fig = go.Figure()
    fig.add_bar(x=labels, y=t["official"], name="As published", marker_color=CPI_COLOR,
                text=_bar_labels(t["official"], 2), textposition="outside", cliponaxis=False,
                hovertemplate="%{x}<br>Published: %{y:.2f}% a year<extra></extra>")
    fig.add_bar(x=labels, y=t["scanner"], name="With scanner grocery prices", marker_color=SCANNER_COLOR,
                text=_bar_labels(t["scanner"], 2), textposition="outside", cliponaxis=False,
                hovertemplate="%{x}<br>With scanner groceries: %{y:.2f}% a year<extra></extra>")
    style(fig, c.title, height=450)
    fig.update_layout(barmode="group", hovermode="closest", legend=dict(orientation="h", x=0, y=1.02))
    fig.update_yaxes(title_text="Average yearly change (%)", zeroline=True, zerolinecolor=MUTED)
    vals = pd.concat([t["official"], t["scanner"]]).dropna()
    if len(vals):
        lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
        fig.update_yaxes(range=[lo - 0.08 * (hi - lo) - 0.2, hi + 0.12 * (hi - lo) + 0.2])
    by = t.set_index("label")
    adj = t.attrs["adj"]
    latest = "; ".join(f"{lab} {_pct(by.at[lab, 'official'], 2)} published vs {_pct(by.at[lab, 'scanner'], 2)} "
                       f"with scanner groceries" for lab in by.index)
    latest += (f". Groceries: CPI {_pct(t.attrs['grocery_cpi'], 2)} vs scanner {_pct(t.attrs['grocery_scanner'], 2)} "
               f"a year ({span}); grocery share of the CPI {t.attrs['weight'] * 100:.1f}%, "
               f"headline adjustment {adj:+.2f} pp a year")
    src = GROCERY_SRC + "; headline and core CPI (NSA) and real GDP from FRED"
    how = sorted({HOW.get(ctx.source.get(i, "none"), "unavailable") for i in c.ids})
    src += f" ({', '.join(how)})"
    as_of = end
    return fig, _info(as_of, src, latest)


KINDS.update({"grocery_scanner": k_grocery_scanner, "scanner_macro": k_scanner_macro})
KINDS.update({"ca_components": k_ca_components, "fin_account": k_fin_account,
              "iip_gdp": k_iip_gdp})



# ------------------------- household surveys: UMich components and inflation expectations (18 Dec 2026)
UMICH_SRC = "University of Michigan Surveys of Consumers, free monthly tables (sca.isr.umich.edu; committed CSV of real values)"
SCE_SRC = ("New York Fed Survey of Consumer Expectations, free monthly workbook "
           "(newyorkfed.org; committed CSV of real values)")


def _surveys(ctx) -> pd.DataFrame:
    got = getattr(ctx, "consumer_surveys", None)
    return mv.consumer_surveys_frame() if got is None else got


def _survey_lines(c, ctx, lines, unit):
    df = _surveys(ctx)
    fig = go.Figure()
    tags, drawn = [], []
    for i, (col, lab, dash) in enumerate(lines):
        if col not in df.columns:
            continue
        full = df[col].dropna()
        if full.empty:
            continue
        s = mv.window(full, c.args["years"])
        color = PALETTE[i % 6]
        fig.add_scatter(x=s.index, y=s, name=lab, line=dict(color=color, width=2, dash=dash),
                        hovertemplate=f"{lab}: %{{y:.1f}}{'%' if unit == '%' else ''}<extra>%{{x|%b %Y}}</extra>")
        tags.append((s, color, f"{s.iloc[-1]:.1f}{'%' if unit == '%' else ''}"))
        drawn.append((lab, s))
    if not drawn:
        raise NoData("household survey data: no data")
    _survey_tags(fig, tags)
    style(fig, c.title)
    if unit == "%":
        fig.update_yaxes(ticksuffix="%")
    fig.update_layout(margin=dict(l=60, r=70, t=70, b=40))
    return fig, drawn


def _survey_tags(fig, tags, gap_px=24, span_px=280):
    """End-of-line labels stacked so they never overlap, even when lines end in different months
    or on the same value. Labels are spread vertically (in pixels) to keep at least ``gap_px``
    between neighbours, keeping their value order."""
    if not tags:
        return
    ys = [float(t[0].iloc[-1]) for t in tags]
    vals = [v for t in tags for v in t[0].tolist()]
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    px = lambda v: (v - lo) / rng * span_px  # noqa: E731
    order = sorted(range(len(tags)), key=lambda i: ys[i])
    pos = [px(ys[i]) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap_px)
    shift = (sum(px(ys[i]) for i in order) - sum(pos)) / len(pos)   # keep the stack centred
    # one label column just right of the latest month, so a line that ends a month earlier
    # (the New York Fed) does not push its label into the next month's labels
    x_lab = max(t[0].index[-1] for t in tags)
    for k, i in enumerate(order):
        s, color, text = tags[i]
        fig.add_scatter(x=[s.index[-1]], y=[ys[i]], mode="markers", marker=dict(color=color, size=7),
                        showlegend=False, hoverinfo="skip", cliponaxis=False)
        fig.add_annotation(x=x_lab, y=ys[i], text=text, showarrow=False, xanchor="left",
                           xshift=8, yshift=pos[k] + shift - px(ys[i]), font=dict(color=color, size=11))


def _ya(s):
    t = s.index[-1] - pd.DateOffset(years=1)
    return s.get(t)


def k_umich_components(c, ctx):
    fig, drawn = _survey_lines(c, ctx, [("UMICH_ICC", "Current conditions", "solid"),
                                        ("UMICH_ICE", "Expectations", "solid")], "")
    parts = []
    for lab, s in drawn:
        txt = f"{lab} {s.iloc[-1]:.1f} ({_dstr(s.index[-1], True)})"
        ya = _ya(s)
        if ya is not None and pd.notna(ya):
            txt += f", {ya:.1f} a year earlier"
        parts.append(txt)
    end = max(s.index[-1] for _, s in drawn)
    return fig, _info(end, UMICH_SRC, "; ".join(parts))


def k_household_infl_exp(c, ctx):
    fig, drawn = _survey_lines(c, ctx, [("UMICH_PX1", "Michigan, next year", "solid"),
                                        ("UMICH_PX5", "Michigan, next 5-10 years", "solid"),
                                        ("NYFED_SCE_1Y", "New York Fed, 1 year ahead", "dash"),
                                        ("NYFED_SCE_5Y", "New York Fed, 5 years ahead", "dash")], "%")
    parts = [f"{lab} {s.iloc[-1]:.1f}% ({_dstr(s.index[-1], True)})" for lab, s in drawn]
    end = max(s.index[-1] for _, s in drawn)
    return fig, _info(end, f"{UMICH_SRC}; {SCE_SRC}", "; ".join(parts))


KINDS.update({"umich_components": k_umich_components, "household_infl_exp": k_household_infl_exp})

def build(chart: mv.Chart, ctx: Ctx):
    return KINDS[chart.kind](chart, ctx)


# ------------------------- contributions to PCE inflation (23 Dec 2026)
PCE_CONTRIB_COLORS = {"H": PALETTE[0], "S": PALETTE[1], "G": PALETTE[2], "F": PALETTE[3]}


def k_pce_contributions(c, ctx):
    t = mv.pce_contributions(ctx.fred)
    if t.empty:
        raise NoData("PCE contributions: no data")
    t = mv.window(t, c.args.get("years", 4))
    fig = go.Figure()
    for k, lab in mv.PCE_CONTRIB_PARTS:
        fig.add_bar(x=t.index, y=t[k], name=lab, marker_color=PCE_CONTRIB_COLORS[k],
                    hovertemplate="%{y:+.2f} pp<extra>" + lab + "</extra>")
    fig.add_scatter(x=t.index, y=t["headline"], name="Headline PCE, monthly change annualised",
                    mode="lines+markers", line=dict(color=INK, width=2), marker=dict(size=4))
    fig.update_layout(barmode="relative", bargap=0.2)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    style(fig, c.title)
    fig.update_yaxes(ticksuffix=" pp", title_text="Percentage points, annual rate")
    last = t.iloc[-1]
    txt = f"headline PCE {last['headline']:.1f}% annualised; " + "; ".join(
        f"{lab.lower()} {last[k]:+.1f} pp" for k, lab in mv.PCE_CONTRIB_PARTS)
    return fig, _info(t.index[-1], _fred_src(ctx, c.ids) + "; BEA",
                      txt + f" ({_dstr(t.index[-1], True)})")


KINDS.update({"pce_contributions": k_pce_contributions})
