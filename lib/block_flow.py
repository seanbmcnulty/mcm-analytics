"""
Shared block-trade analytics + Streamlit page renderer for non-Deribit venues.

``pages/02_Block_Trades_-_Derive.py`` and ``pages/02_Block_Trades_-_Paradex.py``
are thin wrappers around :func:`render_page`.  The layout, charts and Telegram
sending mirror ``pages/02_Block_Trades_-_Deribit.py``; that page is left
untouched.

A venue object (see ``lib.derive.VENUE`` / ``lib.paradex.VENUE``) supplies (and may set an optional ``notice``
string, shown as a warning at the top of the page):

    key, title, icon, assets, default_min_sizes, has_mark, perp_label, definition
    fetch_all(start_ms, end_ms, assets) -> {"frames": {asset: df}, "meta": {...}}
    fetch_spot(asset) -> float
    fetch_hist_spot(asset, start_ms, end_ms) -> DataFrame[timestamp (SGT), close]
    feed_status(meta) -> Optional[str]
    fetch_own(start_ms, end_ms) -> dict   (optional; lib.own_trades — our own block trades, read-only
                                           private API, for the "won vs market" view)

Trade frames use one schema (all USD-quoted, USDC-settled, linear options):
    timestamp (SGT tz-aware), instrument_name, strike, expiry, option_type ('C'/'P'),
    direction ('buy'/'sell' = taker side), abs_amount, amount (signed), price,
    mark_price (NaN if the venue has none), index_price (NaN allowed), iv (% or NaN),
    block_id, is_block

Differences from the Deribit page (all because these venues are USD-quoted):
* premium = amount * price (no * spot — Deribit BTC/ETH are coin-margined)
* Greeks use each trade's own IV (backed out of price when the venue gives none)
  instead of one flat per-asset vol
* bubble/marker sizes scale with premium, since block sizes differ wildly by asset
"""

from __future__ import annotations

import concurrent.futures
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.colors as pcolors
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from lib import blast
from lib import cache as cache_lib
from lib import deribit
from lib import fx_style
from lib import telegram
from lib.constants import TTL_MEDIUM, TTL_SHORT, TTL_SLOW
from lib.telegram_caption import caption_from_title

SGT = timezone(timedelta(hours=8))
BG = "#FFFFFF"
TEXT = "#000000"
SECONDARY = "#3790C7"
YEAR = 365.25 * 86400
DEFAULT_IV = {"BTC": 0.60, "ETH": 0.65, "SOL": 0.75, "HYPE": 0.90}
TENOR_EDGES = [0, 7, 30, 90, 365, float("inf")]
TENOR_LABELS = ["0d-1w", "1w-1m", "1m-3m", "3m-1y", "1y+"]


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------
def implied_vol(price, S, K, T, is_call, lo=1e-3, hi=8.0, iters=60):
    """Vectorised Black-Scholes implied vol (r=0, USD price per 1 underlying) in
    decimal.  NaN where the price is outside no-arbitrage bounds or the solve
    pins to the search bounds."""
    price, S, K, T = (np.asarray(x, dtype=float) for x in np.broadcast_arrays(price, S, K, T))
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), price.shape)
    with np.errstate(all="ignore"):
        intrinsic = np.where(is_call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
        upper = np.where(is_call, S, K)
        a = np.full(price.shape, lo)
        b = np.full(price.shape, hi)

        def bs(sig):
            sq = sig * np.sqrt(T)
            d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / sq
            d2 = d1 - sq
            call = S * norm.cdf(d1) - K * norm.cdf(d2)
            return np.where(is_call, call, call - S + K)

        for _ in range(iters):
            mid = 0.5 * (a + b)
            below = bs(mid) < price
            a = np.where(below, mid, a)
            b = np.where(below, b, mid)
        iv = 0.5 * (a + b)
        bad = (~np.isfinite(price) | ~np.isfinite(S) | ~np.isfinite(K) | ~np.isfinite(T)
               | (S <= 0) | (K <= 0) | (T <= 0) | (price <= intrinsic + 1e-9)
               | (price >= upper) | (iv >= hi - 1e-4) | (iv <= lo + 1e-4))
        iv = np.where(bad, np.nan, iv)
    return iv


def enrich(df: pd.DataFrame, spot: float, asset: str, has_mark: bool) -> pd.DataFrame:
    """Add IV, Greeks, dollar Greeks, premium, aggression and bucket columns."""
    if df.empty:
        return df
    df = df.copy()
    now = pd.Timestamp.now(tz="UTC")
    exp_utc = (pd.to_datetime(df["expiry"]).dt.tz_localize("UTC") + pd.Timedelta(hours=8))
    ts_utc = df["timestamp"].dt.tz_convert("UTC")
    tte_now = ((exp_utc - now).dt.total_seconds() / YEAR).clip(lower=0.001)
    tte_trade = ((exp_utc - ts_utc).dt.total_seconds() / YEAR)

    px = df["index_price"].where(df["index_price"] > 0)
    px = px.fillna(spot if spot and spot > 0 else np.nan)
    df["index_price"] = px

    if "iv" not in df.columns:
        df["iv"] = np.nan
    missing = df["iv"].isna()
    if missing.any():
        solved = implied_vol(df.loc[missing, "price"].values, px[missing].values,
                             df.loc[missing, "strike"].values, tte_trade[missing].values,
                             (df.loc[missing, "option_type"] == "C").values)
        df.loc[missing, "iv"] = solved * 100.0

    # Greeks are the risk the block *transferred at execution*: trade-time spot
    # and time-to-expiry (not "now" — that zeroes out every option that has since
    # expired inside the lookback window).  Floor T at one hour.
    sigma = (df["iv"] / 100.0).where(df["iv"] > 0).fillna(DEFAULT_IV.get(asset, 0.80)).values
    fallback = spot if spot and spot > 0 else (float(np.nanmedian(px)) if px.notna().any() else np.nan)
    S = px.fillna(fallback).values
    K = df["strike"].values
    T = tte_trade.clip(lower=1 / (365.25 * 24)).values
    sqrt_T = np.sqrt(T)
    with np.errstate(all="ignore"):
        d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * sqrt_T)
    is_call = (df["option_type"] == "C").values
    amt = df["amount"].values

    df["tte"] = T
    df["delta"] = np.where(is_call, norm.cdf(d1), norm.cdf(d1) - 1)
    df["gamma"] = norm.pdf(d1) / (S * sigma * sqrt_T)
    df["vega"] = S * norm.pdf(d1) * sqrt_T * 0.01
    df["dollar_delta"] = df["delta"] * amt * S
    df["dollar_gamma_1pct"] = df["gamma"] * amt * S ** 2 * 0.01
    df["dollar_vega"] = df["vega"] * amt
    df["gross_notional"] = df["abs_amount"] * df["strike"]

    df["minute"] = df["timestamp"].dt.floor("min")
    df["direction_str"] = np.where(df["direction"] == "buy", "Buy", "Sell")
    df["expiry_str"] = df["expiry"].dt.strftime("%d%b%y").str.upper()
    df["vega_usd"] = df["dollar_vega"]
    df["dollar_gamma"] = df["dollar_gamma_1pct"]
    df["vega_usd_30d"] = df["vega_usd"] * np.sqrt((30 / 365.25) / df["tte"])

    # USD-quoted linear options: premium needs no * spot.  Signed: buyer pays (+).
    df["premium_usd"] = df["amount"] * df["price"]
    df["abs_premium_usd"] = df["premium_usd"].abs()
    if has_mark:
        df["aggression_usd"] = (df["price"] - df["mark_price"]) * df["amount"]
        df["edge"] = ((df["mark_price"] - df["price"]) * df["amount"]).abs()
    else:
        df["aggression_usd"] = np.nan
        df["edge"] = np.nan
    abs_vega = df["vega_usd"].abs()
    df["edge_vol"] = np.where(abs_vega > 0, df["aggression_usd"] / abs_vega, np.nan)

    a = df["delta"].abs()
    call_side = df["delta"] > 0
    df["delta_bucket"] = np.select(
        [(a >= 0.35) & (a <= 0.65),
         call_side & (a >= 0.15) & (a < 0.35), call_side & (a > 0) & (a < 0.15),
         ~call_side & (a >= 0.15) & (a < 0.35), ~call_side & (a > 0) & (a < 0.15)],
        ["ATM", "25D Call", "10D Call", "25D Put", "10D Put"], default="Unknown")
    return df


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def create_expiry_table(df: pd.DataFrame, has_mark: bool) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    d = df.assign(net_puts=np.where(df["option_type"] == "P", df["amount"], 0.0),
                  net_calls=np.where(df["option_type"] == "C", df["amount"], 0.0))
    agg = {"dollar_delta": "sum", "dollar_gamma_1pct": "sum", "dollar_vega": "sum",
           "net_puts": "sum", "net_calls": "sum", "gross_notional": "sum", "abs_premium_usd": "sum"}
    if has_mark:
        agg["edge"] = "sum"
    g = d.groupby("expiry").agg(agg).reset_index().sort_values("expiry")
    g["Expiry"] = g["expiry"].dt.strftime("%d-%b-%Y")
    g = g.rename(columns={"dollar_delta": "Delta", "dollar_gamma_1pct": "Gamma (1%)",
                          "dollar_vega": "Vega", "net_puts": "Net Puts", "net_calls": "Net Calls",
                          "gross_notional": "Gross Notional", "abs_premium_usd": "Premium", "edge": "Edge"})
    cols = ["Expiry", "Delta", "Vega", "Gamma (1%)", "Net Puts", "Net Calls", "Gross Notional", "Premium"]
    if has_mark:
        cols.append("Edge")
    total = {c: g[c].sum() for c in cols if c != "Expiry"}
    total["Expiry"] = "Total"
    return pd.concat([g[cols], pd.DataFrame([total])[cols]], ignore_index=True)


def style_statistics_table(df: pd.DataFrame):
    if df.empty:
        return df
    out = df.copy()
    for c in ("Delta", "Vega", "Gamma (1%)", "Edge", "Premium"):
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "$0")
    for c in ("Net Puts", "Net Calls", "Gross Notional"):
        if c in out.columns:
            out[c] = out[c].apply(lambda x: f"{x:,.2f}" if c.startswith("Net") else f"{x:,.0f}")

    def colour(v):
        if isinstance(v, str):
            try:
                n = float(v.replace("$", "").replace(",", ""))
                return "color: red" if n < 0 else "color: green" if n > 0 else ""
            except ValueError:
                return ""
        return ""

    cols = [c for c in ("Delta", "Vega", "Gamma (1%)", "Net Puts", "Net Calls") if c in out.columns]
    sty = out.style
    return sty.map(colour, subset=cols) if hasattr(sty, "map") else sty.applymap(colour, subset=cols)


def build_packages(df: pd.DataFrame) -> pd.DataFrame:
    """One row per block package (legs sharing a block_id; unlabelled legs stand alone)."""
    if df.empty:
        return pd.DataFrame()
    d = df.copy()
    d["_pkg"] = d["block_id"].where(d["block_id"].notna(), d["trade_id"] if "trade_id" in d else d.index.astype(str))
    rows = []
    for pkg, g in d.groupby("_pkg", sort=False):
        g = g.sort_values(["expiry", "strike", "option_type"])
        legs = " / ".join(
            f"{'+' if r.direction == 'buy' else '-'}{r.abs_amount:g} {r.expiry_str} {r.strike:g}{r.option_type}"
            for r in g.itertuples())
        rows.append({
            "Time (SGT)": g["timestamp"].min().strftime("%m-%d %H:%M:%S"),
            "Legs": len(g),
            "Structure (taker side)": legs,
            "Net premium $": g["premium_usd"].sum(),
            "Net delta $": g["dollar_delta"].sum(),
            "Net vega $": g["dollar_vega"].sum(),
            "Gross premium $": g["abs_premium_usd"].sum(),
            "Perp hedge": g["hedge_size"].iloc[0] if "hedge_size" in g else 0.0,
            "Won": ("🏆 won" if g["won"].any() else "ours (taker)" if g["ours"].any() else "")
                   if "won" in g else None,
            "_t": g["timestamp"].min(),
        })
    out = pd.DataFrame(rows).sort_values("_t", ascending=False).drop(columns="_t")
    if not (out["Perp hedge"] != 0).any():
        out = out.drop(columns="Perp hedge")  # venue gives no hedge legs (or none in window)
    if out["Won"].isna().all():
        out = out.drop(columns="Won")         # no own-trade data for this venue
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _layout(fig, title, h=400, **kw):
    base = dict(title=title, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TEXT),
                height=h, margin=dict(l=40, r=40, t=40, b=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))
    base.update(kw)
    fig.update_layout(**base)
    fx_style.add_watermark(fig)
    return fx_style.apply_theme(fig)


def _empty(title):
    return _layout(go.Figure(), title)


def _sizes(prem, lo=7.0, hi=46.0):
    p = pd.Series(prem, dtype=float).abs().fillna(0.0)
    m = p.max()
    if not m or m <= 0:
        return pd.Series(lo, index=p.index)
    return lo + (hi - lo) * np.sqrt(p / m)


def plot_scatter(data, hist_spot, dvol, asset, perp_label):
    has_dvol = dvol is not None and not dvol.empty
    title = f"{asset} Block Trades Over Time ({perp_label}{' & DVOL' if has_dvol else ''})"
    if data.empty:
        return _empty(f"{asset} Block Trades Over Time: No Data")
    df = data.copy()
    df["minute_n"] = df["timestamp"].dt.floor("min").dt.tz_localize(None)
    g = df.groupby(["minute_n", "instrument_name", "strike", "expiry_str", "option_type"]).agg(
        amount=("amount", "sum"), price=("price", "mean"), prem=("abs_premium_usd", "sum")).reset_index()
    fig = go.Figure()
    for sign in (1, -1):
        for opt in ("C", "P"):
            t = g[(np.sign(g["amount"]) == sign) & (g["option_type"] == opt)]
            if t.empty:
                continue
            hover = [f"{r.minute_n:%Y-%m-%d %H:%M} SGT<br>{r.instrument_name}<br>Amount: {r.amount:,.3f}"
                     f"<br>Avg price: {r.price:,.2f}<br>Premium: ${r.prem:,.0f}" for r in t.itertuples()]
            fig.add_trace(go.Scatter(
                x=t["minute_n"], y=t["strike"], mode="markers", text=hover, hoverinfo="text",
                marker=dict(size=_sizes(t["prem"]), color="green" if sign == 1 else "red",
                            symbol="square" if opt == "P" else "circle", opacity=0.75,
                            line=dict(width=1, color="white")),
                name=f'{"Buy" if sign == 1 else "Sell"} {opt}'))
    if hist_spot is not None and not hist_spot.empty:
        fig.add_trace(go.Scatter(x=hist_spot["timestamp"].dt.tz_localize(None), y=hist_spot["close"],
                                 mode="lines", name=f"{asset} {perp_label}", yaxis="y2",
                                 line=dict(color=SECONDARY, width=1.5)))
    extra = dict(xaxis_title="Timestamp (SGT)", yaxis_title="Option Strike",
                 yaxis2=dict(title=f"{asset} {perp_label}", overlaying="y", side="right", showgrid=False))
    if dvol is not None and not dvol.empty:
        fig.add_trace(go.Scatter(x=dvol.index.tz_localize(None), y=dvol.values, mode="lines",
                                 name="DVOL (Deribit)", yaxis="y3", line=dict(color="orange", width=1.5)))
        extra["yaxis3"] = dict(title="DVOL", overlaying="y", side="right", position=0.95, showgrid=False)
    return _layout(fig, title, h=600, **extra)


def plot_strike_vs_expiry(data, asset):
    if data.empty:
        return _empty(f"{asset} Aggregated Trades by Expiry and Strike: No Data")
    agg = data.groupby(["strike", "expiry", "expiry_str", "option_type"]).agg(
        amount=("amount", "sum"), prem=("abs_premium_usd", "sum")).reset_index()
    agg["direction"] = np.where(agg["amount"] >= 0, "Buy", "Sell")
    sizeref = 2.0 * max(float(agg["prem"].max()), 1.0) / (40 ** 2)
    order = agg[["expiry_str", "expiry"]].drop_duplicates().sort_values("expiry")["expiry_str"].tolist()
    fig = go.Figure()
    for d, colr in (("Buy", "green"), ("Sell", "red")):
        for opt, sym in (("C", "circle"), ("P", "square")):
            s = agg[(agg["direction"] == d) & (agg["option_type"] == opt)]
            if s.empty:
                continue
            fig.add_trace(go.Scatter(
                x=s["expiry_str"], y=s["strike"], mode="markers", hoverinfo="text",
                text=[f"Expiry: {r.expiry_str}<br>Strike: {r.strike:,.6g}<br>{d} {opt}<br>"
                      f"Premium: ${r.prem:,.0f}<br>Net amount: {r.amount:,.3f}" for r in s.itertuples()],
                marker=dict(size=s["prem"], sizemode="area", sizeref=max(sizeref, 1e-12), sizemin=4,
                            color=colr, symbol=sym, opacity=0.75, line=dict(width=1, color="white")),
                name=f"{d} {opt}"))
    lo, hi = max(agg["strike"].min(), 1e-6), max(agg["strike"].max(), agg["strike"].min() + 1e-6)
    ticks = np.unique(np.round(np.geomspace(lo, hi, 10), 4))
    return _layout(fig, f"{asset} Aggregated Trades by Expiry and Strike (bubble = premium)", h=500,
                   xaxis_title="Expiry Date", yaxis_title="Strike (Log Scale)",
                   xaxis=dict(type="category", categoryorder="array", categoryarray=order),
                   yaxis=dict(type="log", tickvals=ticks, ticktext=[f"{t:,.4g}" for t in ticks],
                              ticks="outside", showline=True, linewidth=1, linecolor="black", mirror=True))


def _heatmap(data, asset, value, title, scale, zsym, cbar):
    if data.empty:
        return _empty(f"{asset} {title}: No Data")
    p = data.groupby(["strike", "expiry"])[value].sum().reset_index().pivot(
        index="expiry", columns="strike", values=value).fillna(0).sort_index()
    p = p.reindex(sorted(p.columns), axis=1)
    m = float(np.max(np.abs(p.values))) or 1.0
    fig = go.Figure(go.Heatmap(
        z=p.values, x=list(p.columns), y=list(p.index.strftime("%Y-%m-%d")), colorscale=scale,
        zmin=-m if zsym else 0, zmax=m,
        colorbar=dict(title=cbar, bgcolor=BG, bordercolor=TEXT, tickfont=dict(color=TEXT)),
        hovertemplate="Strike: %{x}<br>Expiry: %{y}<br>%{z}<extra></extra>"))
    return _layout(fig, f"{asset} {title}",
                   xaxis=dict(title="Strike", type="category", categoryorder="array", categoryarray=list(p.columns)),
                   yaxis=dict(title="Expiry", type="category", categoryorder="array",
                              categoryarray=list(p.index.strftime("%Y-%m-%d"))))


def plot_net_heatmap(data, asset):
    return _heatmap(data, asset, "amount", "Option Strike vs Expiry Net Flow Heatmap",
                    [[0, "red"], [0.5, "white"], [1, "green"]], True, "Net Contracts")


def plot_gross_heatmap(data, asset):
    return _heatmap(data, asset, "abs_amount", "Gross Volume Heatmap",
                    [[0, "white"], [0.5, "#66b2ff"], [1, "#0000ff"]], False, "Gross Contracts")


def plot_cumulative_flow(data, asset):
    if data.empty:
        return _empty(f"{asset} Cumulative Flow: No Data")
    fig = go.Figure()
    for lab, mask, colr, w in (
            ("Total Volume", data["abs_amount"].notna(), SECONDARY, 2), ("Cumulative Buys", data["direction"] == "buy", "green", 1.5),
            ("Cumulative Sells", data["direction"] == "sell", "red", 1.5), ("Cumulative Calls", data["option_type"] == "C", "blue", 1.5),
            ("Cumulative Puts", data["option_type"] == "P", "purple", 1.5)):
        s = data[mask].groupby("minute")["abs_amount"].sum().cumsum()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=lab, line=dict(color=colr, width=w)))
    return _layout(fig, f"{asset} Cumulative Volume Over Time", xaxis_title="Date (SGT)", yaxis_title="Contracts")


def plot_iv_surface(data, asset, with_note):
    f = data[(data["strike"] > 0) & data["iv"].notna() & (data["iv"] > 0)] if not data.empty else data
    if f.empty:
        return _empty(f"{asset} Traded IV Surface: No IV Data")
    f = f.assign(_w=f["abs_amount"], _ivw=f["iv"] * f["abs_amount"])
    exps = f[["expiry", "expiry_str"]].drop_duplicates().sort_values("expiry")
    n = len(exps)
    cols = (pcolors.sample_colorscale("Turbo", [i / (n - 1) for i in range(n)]) if n > 1
            else pcolors.sample_colorscale("Turbo", [0.5]))
    fig = go.Figure()
    for (_, r), colr in zip(exps.iterrows(), cols):
        e = f[f["expiry"] == r["expiry"]]
        sums = e.groupby("strike")[["_ivw", "_w"]].sum()
        line = (sums["_ivw"] / sums["_w"]).rename("v").reset_index().sort_values("strike")
        if len(line) > 1:
            fig.add_trace(go.Scatter(x=line["strike"], y=line["v"], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=colr, width=2, dash="dot"), opacity=0.6, legendgroup=r["expiry_str"]))
        for side, sym in (("Buy", "triangle-up"), ("Sell", "triangle-down")):
            s = e[e["direction_str"] == side]
            if s.empty:
                continue
            fig.add_trace(go.Scatter(
                x=s["strike"], y=s["iv"], mode="markers", hoverinfo="text", legendgroup=r["expiry_str"],
                name=f"{r['expiry_str']} ({side})", showlegend=(side == "Buy"),
                text=[f"{side} {x.option_type}<br>{r['expiry_str']}<br>Strike: {x.strike:,.6g}<br>"
                      f"Size: {x.abs_amount:,.3f}<br>IV: {x.iv:.1f}%" for x in s.itertuples()],
                marker=dict(size=_sizes(s["abs_premium_usd"], 6, 30), color=colr, symbol=sym, opacity=0.8,
                            line=dict(width=1, color="white"))))
    return _layout(fig, f"{asset} Traded IV Surface (Coloured by Tenor)", xaxis_title="Strike (Log Scale)",
                   yaxis_title="Implied Volatility (%)", xaxis=dict(type="log"),
                   legend=dict(x=1.02, y=1, bordercolor="rgba(0,0,0,0.2)", borderwidth=1),
                   margin=dict(l=40, r=120, t=40, b=40))


def plot_term_structure_flow(data, asset):
    if data.empty:
        return _empty(f"{asset} Term Structure Flow: No Data")
    agg = data.groupby(["expiry", "expiry_str", "option_type"])["abs_amount"].sum().reset_index().sort_values("expiry")
    fig = go.Figure()
    for opt, colr, nm in (("C", "blue", "Calls"), ("P", "purple", "Puts")):
        s = agg[agg["option_type"] == opt]
        if not s.empty:
            fig.add_trace(go.Bar(x=s["expiry_str"], y=s["abs_amount"], name=nm, marker_color=colr))
    return _layout(fig, f"{asset} Term Structure Flow (Total Traded Volume)", xaxis_title="Expiry",
                   yaxis_title="Absolute Volume", barmode="stack",
                   xaxis=dict(categoryorder="array", categoryarray=list(agg["expiry_str"].unique())))


def plot_put_call(data, asset):
    if data.empty:
        return _empty(f"{asset} Flow & Put/Call Ratio: No Data")
    d = data.assign(call_vol=np.where(data["option_type"] == "C", data["abs_amount"], 0.0),
                    put_vol=np.where(data["option_type"] == "P", data["abs_amount"], 0.0))
    g = d.groupby("minute")[["call_vol", "put_vol"]].sum().cumsum()
    g["pc"] = np.where(g["call_vol"] > 0, g["put_vol"] / g["call_vol"], 0.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g["call_vol"], mode="lines", name="Cumul. Calls", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=g.index, y=g["put_vol"], mode="lines", name="Cumul. Puts", line=dict(color="purple")))
    fig.add_trace(go.Scatter(x=g.index, y=g["pc"], mode="lines", name="Put/Call Ratio", yaxis="y2",
                             line=dict(color="#CC9900", dash="dot")))
    return _layout(fig, f"{asset} Flow & Put/Call Ratio", xaxis_title="Time (SGT)", yaxis_title="Cumulative Volume",
                   yaxis2=dict(title="Put/Call Ratio", overlaying="y", side="right", range=[0, max(3, g["pc"].max() * 1.2)]))


def plot_delta_term(data, asset):
    f = data.dropna(subset=["iv", "expiry"]) if not data.empty else data
    f = f[(f["delta_bucket"] != "Unknown") & (f["iv"] > 0)] if not f.empty else f
    if f.empty:
        return _empty(f"{asset} Traded Term Structure by Delta: No Data")
    f = f.assign(_w=f["abs_amount"], _ivw=f["iv"] * f["abs_amount"])
    a = f.groupby(["expiry", "expiry_str", "delta_bucket"])[["_ivw", "_w"]].sum().reset_index()
    a["v"] = a["_ivw"] / a["_w"]
    a = a.sort_values("expiry")
    styles = {"10D Call": ("#33CCFF", "dot"), "25D Call": ("#3366FF", "dash"), "ATM": ("#CC9900", "solid"),
              "25D Put": ("#CC66FF", "dash"), "10D Put": ("#9933FF", "dot")}
    fig = go.Figure()
    for b, (colr, dash) in styles.items():
        s = a[a["delta_bucket"] == b]
        if not s.empty:
            fig.add_trace(go.Scatter(x=s["expiry_str"], y=s["v"], mode="lines+markers", name=b,
                                     line=dict(color=colr, width=2, dash=dash), marker=dict(size=8, color=colr)))
    return _layout(fig, f"{asset} Traded Term Structure by Delta", xaxis_title="Expiry Date",
                   yaxis_title="VWAP Implied Volatility (%)",
                   xaxis=dict(categoryorder="array", categoryarray=list(a["expiry_str"].unique())),
                   legend=dict(x=1.02, y=1, bordercolor="rgba(0,0,0,0.2)", borderwidth=1),
                   margin=dict(l=40, r=120, t=40, b=40))


def _vega_bars(data, asset, group, col, title, ytitle, spot=0.0):
    f = data[data[col].notna()] if not data.empty else data
    if f.empty:
        return _empty(f"{asset} {title}: No Data")
    by_strike = group == "strike"
    keys = ["strike", "option_type"] if by_strike else ["expiry", "expiry_str", "option_type"]
    a = f.groupby(keys, as_index=False).agg(v=(col, "sum"), gross=("abs_amount", "sum"), net=("amount", "sum"))
    if by_strike:
        cat = sorted(a["strike"].unique())
        xa = dict(title="Strike", type="category", categoryorder="array", categoryarray=cat)
    else:
        cat = a[["expiry", "expiry_str"]].drop_duplicates().sort_values("expiry")["expiry_str"].tolist()
        xa = dict(title="Expiry", categoryorder="array", categoryarray=cat)
    fig = go.Figure()
    xcol = "strike" if by_strike else "expiry_str"
    for opt, colr, nm in (("C", "blue", "Calls"), ("P", "purple", "Puts")):
        s = a[a["option_type"] == opt]
        if s.empty:
            continue
        fig.add_trace(go.Bar(x=s[xcol], y=s["v"], name=nm, marker_color=colr,
                             customdata=np.stack([s["net"], s["gross"]], axis=-1),
                             hovertemplate="%{x}<br>$%{y:,.0f}<br>Net: %{customdata[0]:,.3f}<br>Gross: %{customdata[1]:,.3f}"
                                           f"<extra>{nm}</extra>"))
    fig.add_hline(y=0, line_color="rgba(0,0,0,0.3)")
    if by_strike and spot and spot > 0 and cat:
        near = min(cat, key=lambda k: abs(k - spot))
        # category axis of numeric labels: add_vline needs the index (plotly.py#3013)
        fig.add_vline(x=cat.index(near), line_dash="dot", line_color="rgba(0,0,0,0.6)",
                      annotation_text="spot", annotation_font=dict(color=TEXT, size=10))
    return _layout(fig, f"{asset} {title}", barmode="relative", xaxis=xa,
                   yaxis=dict(title=ytitle, tickprefix="$", tickformat="~s"))


def plot_cumulative_aggression(data, asset):
    f = data[data["aggression_usd"].notna()] if not data.empty else data
    if f.empty:
        return _empty(f"{asset} Aggression: No Data")
    f = f.copy()
    tot = f.groupby("minute")["aggression_usd"].sum().cumsum()
    fig = go.Figure(go.Scatter(x=tot.index, y=tot.values, mode="lines", name="Total", line=dict(color=TEXT, width=2)))
    f["tb"] = pd.cut(f["tte"] * 365.25, bins=TENOR_EDGES, labels=TENOR_LABELS, right=False)
    cols = dict(zip(TENOR_LABELS, pcolors.sample_colorscale("Turbo", [i / 4 for i in range(5)])))
    for b in TENOR_LABELS:
        if (f["tb"] == b).any():
            s = f[f["tb"] == b].groupby("minute")["aggression_usd"].sum().cumsum()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=b, line=dict(color=cols[b], width=1.5)))
    fig.add_hline(y=0, line_color="rgba(0,0,0,0.3)")
    return _layout(fig, f"{asset} Aggression - Cumulative Premium Through Mark (>0 = takers paying up)",
                   xaxis_title="Time (SGT)", yaxis=dict(title="Cum. $ through mark", tickprefix="$", tickformat="~s"))


# Chart order of build_figs, as Home blast selector keys (lib/blast.py "bt.chart.*").
CHART_KEYS = ("scatter", "strike_expiry", "net_heatmap", "gross_heatmap", "cumulative",
              "iv_surface", "term_flow", "put_call", "delta_term", "vega_expiry",
              "vega_strike", "vega_expiry_w", "vega_strike_w", "aggression")


# Opt-in blast item (lib/blast.py "bt.chart.won"): only venues with a fetch_own hook (OKX, Paradex)
# and only when their API keys are configured.
OWN_CHART_KEYS = ("won",)
WON_GOLD = "#D4A017"


def tag_own(df: pd.DataFrame, own: dict) -> pd.DataFrame:
    """Add ``ours`` (any role) and ``won`` (we were the maker = our quote won the ticket) by block id."""
    if df is None or df.empty:
        return df
    d = df.copy()
    role = d["block_id"].map(own or {}) if "block_id" in d else pd.Series(None, index=d.index)
    d["ours"] = role.notna()
    d["won"] = role.eq("maker")
    return d


def own_summary(data: dict) -> dict:
    """Block and premium counts, ours vs the whole public tape, across the given frames."""
    n = n_won = n_ours = 0
    prem = prem_won = 0.0
    for df in data.values():
        if df is None or df.empty:
            continue
        pk = df.assign(_pkg=df["block_id"].where(df["block_id"].notna(), df.get("trade_id")))
        n += pk["_pkg"].nunique()
        prem += float(df["abs_premium_usd"].sum())
        if "won" in df:
            n_won += pk.loc[pk["won"], "_pkg"].nunique()
            n_ours += pk.loc[pk["ours"], "_pkg"].nunique()
            prem_won += float(df.loc[df["won"], "abs_premium_usd"].sum())
    return {"blocks": n, "won": n_won, "ours": n_ours, "premium": prem, "premium_won": prem_won,
            "block_share": n_won / n if n else 0.0, "premium_share": prem_won / prem if prem else 0.0}


def add_won_overlay(fig, data):
    """Gold rings around the minutes where we won a block (on-page scatter only, never sent)."""
    if fig is None or data is None or data.empty or "won" not in data or not data["won"].any():
        return fig
    w = data[data["won"]].copy()
    w["minute_n"] = w["timestamp"].dt.floor("min").dt.tz_localize(None)
    g = w.groupby(["minute_n", "instrument_name", "strike"]).agg(prem=("abs_premium_usd", "sum")).reset_index()
    allp = data["abs_premium_usd"]
    m = float(allp.abs().max() or 1.0)
    size = 7.0 + (46.0 - 7.0) * np.sqrt(g["prem"].abs() / m) + 8
    fig.add_trace(go.Scatter(
        x=g["minute_n"], y=g["strike"], mode="markers", name="Won by us",
        hoverinfo="text", text=[f"Won by us<br>{r.instrument_name}<br>Premium: ${r.prem:,.0f}" for r in g.itertuples()],
        marker=dict(size=size, symbol="circle-open", color=WON_GOLD, line=dict(width=3, color=WON_GOLD))))
    return fig


def plot_won_vs_market(data, asset, venue_title):
    """Gross premium by tenor: blocks we won vs the rest of the public tape."""
    if data is None or data.empty or "won" not in data:
        return _empty(f"{asset} {venue_title} Blocks Won vs Market: No Data")
    d = data.copy()
    d["tenor"] = pd.cut(d["tte"] * 365.25, TENOR_EDGES, labels=TENOR_LABELS, right=False)
    g = d.groupby(["tenor", "won"], observed=False)["abs_premium_usd"].sum().unstack(fill_value=0.0)
    for c in (True, False):
        if c not in g:
            g[c] = 0.0
    s = own_summary({asset: d})
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(g.index.astype(str)), y=g[True].values, name="Won by us", marker_color=WON_GOLD))
    fig.add_trace(go.Bar(x=list(g.index.astype(str)), y=g[False].values, name="Rest of market", marker_color="#B0B7C3"))
    title = (f"{asset} {venue_title} Blocks Won vs Market ({s['won']}/{s['blocks']} blocks, "
             f"{s['premium_share']:.0%} of premium)")
    return _layout(fig, title, xaxis_title="Tenor", barmode="stack",
                   yaxis=dict(title="Gross premium (USD)", tickprefix="$", tickformat="~s"))


def build_figs(data, hist_spot, dvol, spot, asset, venue):
    """The ordered chart list for one asset (also what is sent to Telegram)."""
    figs = [
        plot_scatter(data, hist_spot, dvol, asset, venue.perp_label),
        plot_strike_vs_expiry(data, asset),
        plot_net_heatmap(data, asset),
        plot_gross_heatmap(data, asset),
        plot_cumulative_flow(data, asset),
        plot_iv_surface(data, asset, False),
        plot_term_structure_flow(data, asset),
        plot_put_call(data, asset),
        plot_delta_term(data, asset),
        _vega_bars(data, asset, "expiry", "vega_usd", "Net Vega Flow by Expiry (buy +, sell -)", "Net Vega (USD)"),
        _vega_bars(data, asset, "strike", "vega_usd", "Net Vega by Strike (session, buy +, sell -)", "Net Vega (USD)", spot),
        _vega_bars(data, asset, "expiry", "vega_usd_30d", "Weighted Vega Flow by Expiry (30d-equiv, buy +, sell -)",
                   "30d-Weighted Vega (USD)"),
        _vega_bars(data, asset, "strike", "vega_usd_30d", "Weighted Vega by Strike (30d-equiv, session, buy +, sell -)",
                   "30d-Weighted Vega (USD)", spot),
    ]
    if venue.has_mark:
        figs.append(plot_cumulative_aggression(data, asset))
    return figs


# ---------------------------------------------------------------------------
# Telegram (same render path as pages/02_Block_Trades_-_Deribit.py)
# ---------------------------------------------------------------------------
def _render_png(fig):
    try:
        png = fig.to_image(format="png", width=1200, height=800)
        fx_style.record_kaleido_render()
        return png, None
    except Exception as e:  # kaleido / chromium problems surface here
        return None, str(e)


def _send_chart(fig, base):
    if fig is None:
        return False, f"{base}: no chart to send"
    t = getattr(getattr(fig, "layout", None), "title", None)
    cap = caption_from_title(getattr(t, "text", None) if t else None, base)
    themed = fx_style.apply_theme(fig, "light")
    png, err = _render_png(themed)
    if png is None:
        png, err = _render_png(themed)
    if png is None:
        return False, f"{base}: failed to **render**" + (f" ({err})" if err else "")
    return (True, None) if telegram.send_photo(png, cap) else (False, f"{base}: failed to **send**")


def _send_many(pairs, label, venue_title):
    if not pairs:
        st.warning(f"Nothing to send for {label}.")
        return 0, []
    ok_n = bad_n = 0
    reasons = []
    bar = st.progress(0.0) if len(pairs) > 1 else None
    try:
        with st.spinner(f"Sending {label} to Telegram..."):
            for i, (name, fig) in enumerate(pairs, 1):
                ok, why = _send_chart(fig, f"{name} {venue_title} block trades")
                ok_n += ok
                bad_n += (not ok)
                if why:
                    reasons.append(why)
                if bar:
                    bar.progress(i / len(pairs))
    finally:
        fx_style.release_image_engine()
        if bar:
            bar.empty()
    if ok_n:
        st.success(f"Sent {ok_n} chart(s) to Telegram." + (f" ({bad_n} failed.)" if bad_n else ""))
    else:
        st.error("Failed to send charts to Telegram.")
    if reasons:
        with st.expander(f"⚠️ {len(reasons)} chart(s) had trouble"):
            for r in reasons:
                st.markdown(f"- {r}")
    return ok_n, reasons


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
_VENUES: dict = {}


@st.cache_data(ttl=TTL_SLOW, show_spinner=False, max_entries=16)
def _cached_listed(venue_key: str) -> list:
    """Every underlying with live options on the venue."""
    return list(_VENUES[venue_key].listed())


@st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
def _cached_all(venue_key: str, start_ms: int, assets: tuple):
    v = _VENUES[venue_key]
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    return v.fetch_all(start_ms, end_ms, list(assets))


@st.cache_data(ttl=TTL_SHORT, show_spinner=False, max_entries=16)
def _cached_spot(venue_key: str, asset: str) -> float:
    return float(_VENUES[venue_key].fetch_spot(asset) or 0.0)


@st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
def _cached_hist(venue_key: str, asset: str, start_ms: int):
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    return _VENUES[venue_key].fetch_hist_spot(asset, start_ms, end_ms)


@st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
def _cached_dvol(asset: str, start_ms: int) -> pd.Series:
    """Deribit DVOL (BTC/ETH only) — reference vol overlay, not venue data."""
    if asset not in ("BTC", "ETH"):
        return pd.Series(dtype=float)
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    df = deribit.get_dvol(asset, resolution="60", start_ms=start_ms, end_ms=end_ms)
    if df is None or df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(SGT)
    return out.set_index("timestamp")["close"].sort_index()


@st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
def _cached_own(venue_key: str, start_ms: int) -> dict:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    return _VENUES[venue_key].fetch_own(start_ms, end_ms)


def _style_packages(pk: pd.DataFrame, fmt: dict):
    sty = pk.style.format({k: v for k, v in fmt.items() if k in pk.columns})
    if "Won" in pk.columns:
        sty = sty.apply(lambda r: ["background-color: #FFF4C2" if r["Won"] == "🏆 won" else ""] * len(r), axis=1)
    return sty


def _render_own_tab(venue, own, data, active, start_sgt):
    st.markdown(f'<div class="asset-header">🏆 Tickets Won vs Market — {venue.title}</div>', unsafe_allow_html=True)
    if own is None or not own.get("configured"):
        st.info(f"Showing the public tape only. Add read-only {venue.title} API keys to Streamlit secrets "
                f"(`[{venue.key}]`, see `secrets.toml.example`) to mark the blocks we won.")
        return
    if own.get("error"):
        st.warning(f"Couldn't load our {venue.title} trades: {own['error']}")
        return
    s = own_summary({a: data[a] for a in active})
    c = st.columns(4)
    c[0].metric("Blocks won", f"{s['won']}", f"of {s['blocks']} on the tape", delta_color="off")
    c[1].metric("Share of blocks", f"{s['block_share']:.1%}")
    c[2].metric("Premium won", f"${s['premium_won']:,.0f}", f"{s['premium_share']:.1%} of ${s['premium']:,.0f}",
                delta_color="off")
    rfq = own.get("rfq")
    if rfq:
        traded = rfq["won"] + rfq["lost"]
        c[3].metric("RFQ win rate", f"{rfq['won'] / traded:.0%}" if traded else "—",
                    f"{rfq['won']} won / {rfq['lost']} traded away", delta_color="off")
    else:
        c[3].metric("All our won blocks", f"{own['n_won']}", "maker side", delta_color="off")
    notes = [f"Window from {start_sgt:%d %b %H:%M} SGT. A ticket counts as won when our quote filled it "
             "(we were the maker); blocks we initiated show as 'ours (taker)'."]
    off_tape = own["n_blocks"] - s["ours"]
    if off_tape > 0:
        notes.append(f"{off_tape} of our blocks aren't in the charted option legs (perp/futures-only packages, "
                     "an underlying below its minimum size, or not yet published on the public tape).")
    if rfq:
        notes.append(f"RFQs sent to us: {rfq['total']} — {rfq['won']} won, {rfq['lost']} traded with another maker, "
                     f"{rfq['no_trade']} expired or cancelled without a trade. 'Traded away' can include RFQs "
                     "we didn't quote.")
    else:
        notes.append(f"{venue.title} doesn't publish lost RFQs, so there is no win rate: share of the tape only.")
    st.caption(" ".join(notes))
    for a in active:
        if "won" not in data[a]:
            continue
        st.plotly_chart(plot_won_vs_market(data[a], a, venue.title), width="stretch", key=f"{venue.key}_{a}_won")
    won_pk = []
    for a in active:
        df = data[a]
        if "won" in df and df["ours"].any():
            pk = build_packages(df[df["ours"]])
            pk.insert(0, "Underlying", a)
            won_pk.append(pk)
    if won_pk:
        st.subheader("Our blocks")
        pk = pd.concat(won_pk, ignore_index=True).sort_values("Time (SGT)", ascending=False)
        st.dataframe(_style_packages(pk, {"Net premium $": "${:,.0f}", "Net delta $": "${:,.0f}",
                                          "Net vega $": "${:,.0f}", "Gross premium $": "${:,.0f}",
                                          "Perp hedge": "{:+,.3f}"}),
                     width="stretch", hide_index=True)


def _anchor(now):
    am = now.replace(hour=7, minute=0, second=0, microsecond=0)
    pm = now.replace(hour=19, minute=0, second=0, microsecond=0)
    if now >= pm:
        return pm
    if now >= am:
        return am
    return (now - timedelta(days=1)).replace(hour=19, minute=0, second=0, microsecond=0)


def _par(fn, keys, workers=8):
    """{key: fn(key)} in parallel; a failing call yields None instead of raising."""
    def safe(k):
        try:
            return fn(k)
        except Exception:
            return None
    if not keys:
        return {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(keys), workers)) as ex:
        return dict(zip(keys, ex.map(safe, keys)))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def order_view_assets(assets: List[str], active: List[str], core: List[str]) -> List[str]:
    """Choose the underlyings shown in the single-view selector.

    Active underlyings come first (BTC first if active, then ETH, then remaining active in their
    premium-sorted order). When the window has zero blocks across the venue, fall back to core
    underlyings so the user still has an empty-state view to inspect.
    """
    if active:
        lead = [a for a in ("BTC", "ETH") if a in active]
        rest = [a for a in active if a not in lead]
        return lead + rest
    return list(core) if core else list(assets)


def render_page(venue) -> None:
    _VENUES[venue.key] = venue
    core = list(venue.assets)

    st.set_page_config(page_title=f"Block Trades — {venue.title}", page_icon="📊", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown("""
<style>
.main-header {background: linear-gradient(90deg,#1E4D7A 0%,#3790C7 100%); padding:1rem; border-radius:.5rem;
  color:#fff; text-align:center; font-weight:bold; margin-bottom:1rem;}
.asset-header {background-color:#1E4D7A; padding:.5rem; border-radius:.5rem; color:#fff; text-align:center;
  font-weight:bold; margin-bottom:1rem;}
</style>""", unsafe_allow_html=True)
    st.markdown(f'<div class="main-header"><h1>📊 BLOCK TRADES - {venue.title.upper()}</h1></div>',
                unsafe_allow_html=True)

    # Optional standing notice from the venue (e.g. a known region block), shown before any fetch so it
    # is visible even when the fetch below fails.
    notice = getattr(venue, "notice", None)
    if notice:
        st.warning(notice)

    # Home chart blast (lib/blast.py): fresh data, then the selected charts
    # are sent after the figures are built (bottom of this function).
    page_id = f"bt_{venue.key}"
    blast_step = blast.active_step(page_id)
    if blast_step is not None:
        blast.banner(blast_step, f"refreshing {venue.title} block trades and sending the "
                                 "selected charts to Telegram…")
        cache_lib.clear_all_caches()

    # Every underlying with live options gets a tab + a min-size filter.
    listed = _cached_listed(venue.key)
    base_assets = core + sorted(a for a in listed if a not in core)

    with st.sidebar:
        st.header("⚙️ Dashboard Controls")
        mode = st.radio("Time Window", ["Last 24 Hours", "Last 12 Hours", "Last 7 Days", "Custom Start Time"], index=0,
                        key=f"{venue.key}_mode")
        now_sg = datetime.now(SGT)
        if mode == "Last 24 Hours":
            start_sgt = now_sg - timedelta(hours=24)
        elif mode == "Last 12 Hours":
            start_sgt = now_sg - timedelta(hours=12)
        elif mode == "Last 7 Days":
            start_sgt = now_sg - timedelta(days=7)
        else:
            anc = _anchor(now_sg)
            d = st.date_input("Start Date", value=anc.date(), key=f"{venue.key}_d")
            t = st.time_input("Start Time (SGT)", value=anc.time(), key=f"{venue.key}_t")
            start_sgt = datetime.combine(d, t).replace(tzinfo=SGT)
        # minute-rounded so the cache key is stable within a minute
        start_ms = int(start_sgt.astimezone(timezone.utc).replace(second=0, microsecond=0).timestamp() * 1000)

        with st.expander(f"Minimum Block Sizes ({len(base_assets)} underlyings, 0 = show all)"):
            min_sizes = {}
            for a in base_assets:
                min_sizes[a] = st.number_input(f"{a} Min Size", min_value=0.0,
                                               value=float(venue.default_min_sizes.get(a, 0.0)),
                                               step=0.001, format="%g", key=f"{venue.key}_min_{a}")
        st.divider()
        if st.checkbox("Auto-refresh (60s)", value=False, key=f"{venue.key}_auto"):
            time.sleep(60)
            st.rerun()
        cache_lib.render_refresh_button()
        st.divider()
        st.subheader("Telegram")
        if telegram.is_configured():
            st.success("Telegram ready")
        else:
            st.warning("Telegram not configured")
            st.caption(telegram.config_status())
        # Send-to-Telegram image buttons are drawn into this container (bottom
        # of the sidebar) once the per-underlying figures exist.
        tg_box = st.container()

    with st.spinner(f"Fetching {venue.title} block trades..."):
        try:
            payload = _cached_all(venue.key, start_ms, tuple(base_assets))
        except Exception as e:
            st.error(f"{venue.title} fetch failed: {e}")
            blast.stop(page_id, f"{venue.title} fetch failed: {e}")
        frames, meta = payload["frames"], payload["meta"]
        raw_active = [a for a in base_assets if frames.get(a) is not None and not frames[a].empty]
        spots = _par(lambda a: _cached_spot(venue.key, a), raw_active)

    data = {}
    for a in base_assets:
        raw = frames.get(a)
        f = raw[raw["abs_amount"] >= min_sizes[a]].copy() if raw is not None and not raw.empty else pd.DataFrame()
        data[a] = enrich(f, spots.get(a) or 0.0, a, venue.has_mark) if not f.empty else pd.DataFrame()

    # Our own block trades (OKX / Paradex, read-only keys in secrets): tag won tickets on the tape.
    own = None
    if getattr(venue, "fetch_own", None):
        try:
            own = _cached_own(venue.key, start_ms)
        except Exception as e:
            own = {"configured": True, "error": str(e)[:200], "own": {}}
        if own and own.get("configured") and not own.get("error"):
            data = {a: tag_own(df, own.get("own", {})) for a, df in data.items()}

    # Logical order: the core assets first, then the rest by premium traded (busiest first), then name.
    def _prem(a):
        return float(data[a]["abs_premium_usd"].sum()) if not data[a].empty else 0.0
    assets = core + sorted((a for a in base_assets if a not in core), key=lambda a: (-_prem(a), a))
    active = [a for a in assets if not data[a].empty]

    with st.spinner("Fetching spot history and DVOL..."):
        hists = _par(lambda a: _cached_hist(venue.key, a, start_ms), active)
        dvols = _par(lambda a: _cached_dvol(a, start_ms), [a for a in active if a in ("BTC", "ETH")])
    hists = {a: (hists.get(a) if hists.get(a) is not None else pd.DataFrame()) for a in assets}
    dvols = {a: (dvols.get(a) if dvols.get(a) is not None else pd.Series(dtype=float)) for a in assets}

    st.caption(venue.definition)
    note = venue.feed_status(meta)
    if note:
        st.info(note)

    inactive = [a for a in assets if data[a].empty]
    view_assets = order_view_assets(assets, active, core)
    # Headline: show active underlyings (or core when window is empty); collapse zero-block
    # underlyings behind an expander so Derive/Paradex don't flood the top with zero-count cards.
    headline_assets = active if active else core
    for r in range(0, len(headline_assets), 6):
        row_assets = headline_assets[r:r + 6]
        for c, a in zip(st.columns(min(6, max(1, len(row_assets)))), row_assets):
            n = len(data[a])
            c.metric(f"{a} Blocks", f"{n}", f"${_prem(a):,.0f} premium" if n else None, delta_color="off")
    if inactive and active:
        with st.expander(f"Inactive underlyings ({len(inactive)} with 0 blocks in this window)", expanded=False):
            notes_inact = []
            for a in inactive:
                n_raw = 0 if frames.get(a) is None else len(frames[a])
                notes_inact.append(f"**{a}** ({n_raw} below {min_sizes[a]:g} min)" if n_raw else f"**{a}**")
            st.caption("No qualifying block trades in this window: " + ", ".join(notes_inact) + ".")

    has_own = bool(own and own.get("configured") and not own.get("error"))
    if has_own:
        s_own = own_summary({a: data[a] for a in active})
        st.success(f"🏆 We won {s_own['won']} of {s_own['blocks']} blocks in this window "
                   f"({s_own['premium_share']:.1%} of premium). Won blocks are ringed in gold on the trade "
                   "charts and shaded in the package tables; see the Won vs Market view.")

    # Lazy figure builders: only build Plotly figures for the chosen underlying (or on-demand for
    # Telegram / Home blast), avoiding st.tabs building 100-250+ unused charts every rerun.
    _figs_cache: Dict[str, List[go.Figure]] = {}
    def _get_figs(a: str) -> List[go.Figure]:
        if a not in _figs_cache:
            _figs_cache[a] = build_figs(data[a], hists[a], dvols[a], spots.get(a) or 0.0, a, venue)
        return _figs_cache[a]

    _won_cache: Dict[str, go.Figure] = {}
    def _get_won_fig(a: str) -> go.Figure:
        if a not in _won_cache:
            _won_cache[a] = plot_won_vs_market(data[a], a, venue.title)
        return _won_cache[a]

    n_charts = (14 if venue.has_mark else 13) if active else 0

    tg_ok = telegram.is_configured()
    btc_eth = [a for a in ("BTC", "ETH") if a in active]
    with tg_box:
        st.caption("Send charts to Telegram (as images):" if tg_ok else f"Telegram not configured: {telegram.config_status()}")
        pick = st.selectbox("Underlying", active or ["—"], key=f"{venue.key}_tg_pick", label_visibility="collapsed",
                            disabled=not (tg_ok and active))
        c_one = st.button("🖼️ Send selected", key=f"{venue.key}_tg_one", width="stretch", disabled=not (tg_ok and active),
                          help=f"Send the selected underlying's {n_charts} charts as images.")
        c_pair = st.button("🖼️ BTC+ETH", key=f"{venue.key}_tg_pair", width="stretch", disabled=not (tg_ok and btc_eth))
        c_all = st.button("📤 All with data", key=f"{venue.key}_tg_all", width="stretch", disabled=not (tg_ok and active),
                          help=f"Send every underlying that has blocks ({len(active)} x {n_charts} charts).")

    extra = getattr(venue, "extra_tab", None)       # optional (title, render_fn) venue-specific view
    own_tab = bool(getattr(venue, "fetch_own", None))
    view_options = (
        [f"📈 {a}" for a in view_assets]
        + ["📊 ALL (2x2 Grid)", "📋 Block Trade Statistics"]
        + (["🏆 Won vs Market"] if own_tab else [])
        + ([extra[0]] if extra else [])
    )
    view_key = f"{venue.key}_view"
    if st.session_state.get(view_key) not in view_options:
        st.session_state[view_key] = view_options[0]
    picked_view = st.segmented_control("View", view_options, key=view_key, label_visibility="collapsed")
    current_view = picked_view if picked_view in view_options else st.session_state.get(view_key, view_options[0])

    if current_view.startswith("📈 "):
        a = current_view[2:].strip()
        st.markdown(f'<div class="asset-header">{a} Option Block Flow Analysis — {venue.title}</div>',
                    unsafe_allow_html=True)
        df = data[a]
        if df.empty:
            n_raw = 0 if frames.get(a) is None else len(frames[a])
            st.info(f"No {a} blocks in this window"
                    + (f" at/above the {min_sizes[a]:g} minimum size ({n_raw} below it)." if n_raw else "."))
        else:
            fs = _get_figs(a)
            k = f"{venue.key}_{a}"
            st.plotly_chart(add_won_overlay(go.Figure(fs[0]), df) if has_own else fs[0],
                            width="stretch", key=f"{k}_scatter")
            st.plotly_chart(fs[1], width="stretch", key=f"{k}_strike_expiry")
            c1, c2 = st.columns(2)
            c1.plotly_chart(fs[2], width="stretch", key=f"{k}_net_heat")
            c2.plotly_chart(fs[3], width="stretch", key=f"{k}_gross_heat")
            st.plotly_chart(fs[4], width="stretch", key=f"{k}_cum")
            st.divider()
            st.subheader(f"{a} Flow Analytics")
            st.plotly_chart(fs[5], width="stretch", key=f"{k}_iv")
            c3, c4 = st.columns(2)
            c3.plotly_chart(fs[6], width="stretch", key=f"{k}_term")
            c4.plotly_chart(fs[7], width="stretch", key=f"{k}_pc")
            st.plotly_chart(fs[8], width="stretch", key=f"{k}_delta")
            c5, c6 = st.columns(2)
            c5.plotly_chart(fs[9], width="stretch", key=f"{k}_vega_exp")
            c6.plotly_chart(fs[10], width="stretch", key=f"{k}_vega_strike")
            c7, c8 = st.columns(2)
            c7.plotly_chart(fs[11], width="stretch", key=f"{k}_wvega_exp")
            c8.plotly_chart(fs[12], width="stretch", key=f"{k}_wvega_strike")
            if venue.has_mark:
                st.plotly_chart(fs[13], width="stretch", key=f"{k}_aggr")
            st.divider()
            st.subheader(f"{a} Block Packages")
            pk = build_packages(df)
            fmt = {"Net premium $": "${:,.0f}", "Net delta $": "${:,.0f}",
                   "Net vega $": "${:,.0f}", "Gross premium $": "${:,.0f}"}
            if "Perp hedge" in pk.columns:
                fmt["Perp hedge"] = "{:+,.3f}"
            st.dataframe(_style_packages(pk, fmt), width="stretch", hide_index=True)

    elif current_view == "📊 ALL (2x2 Grid)":
        st.markdown(f'<div class="asset-header">📊 ALL {venue.title} Block Trades Overview</div>', unsafe_allow_html=True)
        grid_assets = core if core else view_assets[:4]
        for r in range(0, len(grid_assets), 2):
            cc = st.columns(2)
            for c, a in zip(cc, grid_assets[r:r + 2]):
                c.plotly_chart(plot_scatter(data[a], hists[a], dvols[a], a, venue.perp_label),
                               width="stretch", key=f"{venue.key}_grid_{a}")

    elif current_view == "📋 Block Trade Statistics":
        st.markdown('<div class="asset-header">📋 Block Trade Statistics (Greeks & Expiry Breakdown)</div>',
                    unsafe_allow_html=True)
        if not active:
            st.info("No block trades in this window.")
        else:
            stat_key = f"{venue.key}_stat_asset"
            if st.session_state.get(stat_key) not in active:
                st.session_state[stat_key] = active[0]
            stat_pick = st.segmented_control("Asset", active, key=stat_key, label_visibility="collapsed")
            a = stat_pick if stat_pick in active else active[0]
            st.subheader(f"{a} Greeks & Volume by Expiry")
            st.dataframe(style_statistics_table(create_expiry_table(data[a], venue.has_mark)), width="stretch")
            st.caption("Greeks are dollar Greeks at execution using each trade's own (price-implied) IV; "
                       "Delta/Vega/Gamma are signed from the taker's side (buy +, sell -).")

    elif own_tab and current_view == "🏆 Won vs Market":
        _render_own_tab(venue, own, data, active, start_sgt)
        if has_own and active:
            if st.button("🏆 Send won-vs-market charts to Telegram", key=f"{venue.key}_tg_won",
                         disabled=not tg_ok):
                _send_many([(a, _get_won_fig(a)) for a in active], "won vs market", venue.title)

    elif extra and current_view == extra[0]:
        extra[1]()

    if c_one and pick in active:
        _send_many([(pick, f) for f in _get_figs(pick)], pick, venue.title)
    if c_pair and btc_eth:
        _send_many([(a, f) for a in btc_eth for f in _get_figs(a)], "BTC+ETH", venue.title)
    if c_all:
        _send_many([(a, f) for a in active for f in _get_figs(a)], "all underlyings", venue.title)

    if blast_step is not None:
        want = blast.selected(blast_step)
        b_assets = blast.assets_for(blast_step)
        sendable = [a for a in b_assets if a in active]
        pairs = [(a, f) for a in sendable for k, f in zip(CHART_KEYS, _get_figs(a)) if k in want]
        if "won" in want and has_own:
            pairs += [(a, _get_won_fig(a)) for a in sendable]
        if pairs:
            n_ok, why = _send_many(pairs, ", ".join(sendable), venue.title)
        else:
            n_ok, why = 0, []
        idle = [a for a in b_assets if a not in active]
        notes = [f"no blocks for {', '.join(idle)}"] if idle else []
        if "won" in want and not has_own:
            notes.append("won-vs-market chart skipped (no read-only API keys for this venue)"
                         if getattr(venue, "fetch_own", None) else "won-vs-market chart is OKX/Paradex only")
        blast.finish(blast_step, n_ok, why, note=("; ".join(notes) or None))
