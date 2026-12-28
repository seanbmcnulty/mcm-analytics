"""Plan B page: data and maths for our own versions of PlanB's (@100trillionUSD) recurring Bitcoin charts.

Added 17 Dec 2026 at Sean's request ("a Plan B page with all of his charts"). Everything here is
rebuilt from free public data, with our own titles and wording; no PlanB images or text are kept.

Sources
- CoinMetrics Community, through the committed data/btc_onchain_coinmetrics.csv and the shared
  live top-up job of the Bitcoin On-Chain page (lib.btc_onchain): price, market cap, supply
  (stock-to-flow), MVRV (realized price). Partial days are dropped by that loader.
- Yahoo Finance weekly closes for Gold (GC=F), S&P 500 (^GSPC), Nasdaq 100 (^NDX), TLT, VNQ, the STI
  (^STI), Nikkei 225, Euro Stoxx 50, FTSE 100, Hang Seng, KOSPI, Shanghai Composite, and silver, WTI crude and copper futures,
  committed as data/plan_b_cross_asset.csv (adjusted closes where Yahoo has them) and topped up live.
- No BGeometrics data is used on this page.

Approximations are labeled on the charts: PlanB's 2-year and 5-month realized prices need UTXO-age
data that is not free, so the page shows 730-day and 150-day average prices as cost-basis proxies
next to the true CoinMetrics realized price. The next halving date is an estimate.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from lib import btc_onchain as oc

DATA_DIR = oc.DATA_DIR
CROSS_CSV = "plan_b_cross_asset.csv"
CROSS_ASSETS = {
    "GC=F": "Gold",
    "^GSPC": "S&P 500",
    "^NDX": "Nasdaq 100",
    "TLT": "US long Treasuries (TLT)",
    "VNQ": "US real estate (VNQ)",
    # Added 28 Dec 2026 (Sean: "can we add more assets to this? Maybe STI, few other indices and commods?").
    "^STI": "STI (Singapore)",
    "^N225": "Nikkei 225",
    "^STOXX50E": "Euro Stoxx 50",
    "^FTSE": "FTSE 100",
    "^HSI": "Hang Seng",
    # Added 28 Dec 2026 (Sean: "add Kospi to this as well and China stocks").
    # CSI 300 (000300.SS) has no Yahoo history (only the latest quote), so mainland China is the Shanghai Composite.
    "^KS11": "KOSPI",
    "000001.SS": "Shanghai Composite",
    "SI=F": "Silver",
    "CL=F": "WTI crude oil",
    "HG=F": "Copper",
}
# Asset group, used to colour the return-and-risk scatter by type.
ASSET_GROUPS = {
    "BTC": "Bitcoin",
    "GC=F": "Commodities", "SI=F": "Commodities", "CL=F": "Commodities", "HG=F": "Commodities",
    "^GSPC": "Stock indices", "^NDX": "Stock indices", "^STI": "Stock indices", "^N225": "Stock indices",
    "^STOXX50E": "Stock indices", "^FTSE": "Stock indices", "^HSI": "Stock indices",
    "^KS11": "Stock indices", "000001.SS": "Stock indices",
    "TLT": "Bonds and real estate", "VNQ": "Bonds and real estate",
}
CROSS_START = "2009-01-01"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
YAHOO_UA = {"User-Agent": "Mozilla/5.0 (mcm-analytics)"}
WEEK_RULE = "W-FRI"          # weekly closes on Fridays, so stocks, bonds and Bitcoin line up

HALVING_DATES = tuple(pd.Timestamp(d) for _, d in oc.HALVINGS)
# Estimated date of halving 5 (block 1,050,000): tip was 980,502 on 17 Dec 2026 and blocks since halving 4
# have averaged ~9.95 minutes, so ~69,500 blocks are ~480 days away. An estimate, labeled as such.
NEXT_HALVING_EST = pd.Timestamp("2028-04-11")
ALL_HALVINGS = HALVING_DATES + (NEXT_HALVING_EST,)

# PlanB's original stock-to-flow model (March 2019): market value = exp(14.6) * SF ** 3.3.
CLASSIC_S2F = (14.6, 3.3)
S2F_FLOW_DAYS = 365          # flow = coins mined over the last 365 days
S2F_SMOOTH_DAYS = 463        # PlanB's later version averages the ratio over 463 days
WMA_WEEKS = 200
RSI_MONTHS = 14
RP2Y_DAYS, RP5M_DAYS = 730, 150
RR_WINDOWS = {"1 year": 1, "3 years": 3, "5 years": 5, "10 years": 10}
STAGES = ("Below realized price", "Bear", "Recovery", "Distribution", "Bull")


# ------------------------------------------------------------------ Bitcoin series
def btc_daily(cm: pd.DataFrame) -> pd.DataFrame:
    """Daily price, market cap, supply and realized price from the wide CoinMetrics frame (finished days)."""
    df = pd.DataFrame({
        "price": cm["PriceUSD"],
        "mcap": cm["CapMrktCurUSD"],
        "supply": cm["SplyCur"],
        "mvrv": cm["CapMVRVCur"],
    }).astype(float)
    df["realized_price"] = df["mcap"] / df["mvrv"] / df["supply"]
    df = df[df["price"] > 0]
    return df


def monthly_close(price: pd.Series) -> pd.Series:
    """Last close of each calendar month (the current month is month-to-date)."""
    s = price.dropna()
    out = s.resample("ME").last().dropna()
    out.index = out.index.normalize()
    return out


def months_to_next_halving(idx) -> np.ndarray:
    """Months (30.44 days) from each date to the next halving (halving 5 is an estimate)."""
    idx = pd.DatetimeIndex(idx)
    nxt = np.array([next((h for h in ALL_HALVINGS if h > d), ALL_HALVINGS[-1]) for d in idx], dtype="datetime64[ns]")
    return np.clip((nxt - idx.values) / np.timedelta64(1, "D") / 30.44, 0, None)


# ------------------------------------------------------------------ stock-to-flow
def s2f_frame(cm: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Daily stock-to-flow ratio, the classic PlanB model and our own refit; -> (frame, fit info).

    Stock is CoinMetrics circulating supply; flow is the supply added over the last 365 days. The refit is
    an ordinary least-squares line through month-end ln(market cap) against ln(463-day average S2F).
    """
    d = btc_daily(cm)
    sup = cm["SplyCur"].astype(float)
    flow = sup - sup.shift(S2F_FLOW_DAYS)
    ratio = (sup / flow).where(flow > 0)
    sf = ratio.reindex(d.index)
    sf463 = ratio.rolling(S2F_SMOOTH_DAYS, min_periods=S2F_SMOOTH_DAYS).mean().reindex(d.index)
    out = pd.DataFrame({"price": d["price"], "mcap": d["mcap"], "supply": d["supply"], "sf": sf, "sf463": sf463})
    a0, b0 = CLASSIC_S2F
    out["model_classic"] = np.exp(a0) * out["sf"] ** b0 / out["supply"]
    m = out[["mcap", "sf463"]].resample("ME").last().dropna()
    m = m[(m["mcap"] > 0) & (m["sf463"] > 0)]
    x, y = np.log(m["sf463"].to_numpy()), np.log(m["mcap"].to_numpy())
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    r2 = 1 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    out["model_fit"] = np.exp(a) * out["sf463"] ** b / out["supply"]
    out["multiple"] = out["price"] / out["model_fit"]
    out["multiple_classic"] = out["price"] / out["model_classic"]
    fit = {"a": float(a), "b": float(b), "r2": float(r2), "n": int(len(m)),
           "first": m.index[0], "last": m.index[-1]}
    return out, fit


# ------------------------------------------------------------------ 200-week averages
def weekly_close(price: pd.Series) -> pd.Series:
    """Friday closes (the last finished day of each Friday-ending week)."""
    s = price.dropna()
    return s.resample(WEEK_RULE).last().dropna()


def wma_frame(price: pd.Series) -> pd.DataFrame:
    """Weekly close, 200-week arithmetic and geometric means, monthly growth of the 200WMA and the multiple."""
    w = weekly_close(price)
    w = w[w > 0]
    sma = w.rolling(WMA_WEEKS, min_periods=WMA_WEEKS).mean()
    gma = np.exp(np.log(w).rolling(WMA_WEEKS, min_periods=WMA_WEEKS).mean())
    out = pd.DataFrame({"close": w, "wma": sma, "gma": gma})
    out["wma_growth_m"] = out["wma"].pct_change(4, fill_method=None)       # ~one month of weekly steps
    out["multiple"] = out["close"] / out["wma"]
    out["am_gm_spread"] = out["wma"] / out["gma"] - 1
    return out


# ------------------------------------------------------------------ monthly RSI
def rsi(series: pd.Series, n: int = RSI_MONTHS) -> pd.Series:
    """Wilder's RSI (smoothing alpha 1/n)."""
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out = 100 - 100 / (1 + up / dn)
    return out.where(dn > 0, 100.0).where(up.notna())


def rsi_frame(price: pd.Series) -> pd.DataFrame:
    m = monthly_close(price)
    out = pd.DataFrame({"close": m, "rsi": rsi(m)})
    out["months_to_halving"] = months_to_next_halving(out.index)
    return out


# ------------------------------------------------------------------ market cycle / realized prices
def stage_for(close: float, rp: float, p5m: float, p2y: float, p5m_prev: float) -> str | None:
    """Rule-based cycle stage for one month-end (see STAGES)."""
    if any(pd.isna(v) for v in (close, rp, p5m, p2y)):
        return None
    if close < rp:
        return "Below realized price"
    if close > p5m and close > p2y:
        return "Bull"
    if close < p5m and close < p2y:
        return "Bear"
    rising = pd.notna(p5m_prev) and p5m >= p5m_prev
    return "Recovery" if rising else "Distribution"


def cycle_frame(cm: pd.DataFrame) -> pd.DataFrame:
    """Month-end close, CoinMetrics realized price, 730-day and 150-day average prices and the stage."""
    d = btc_daily(cm)
    d["p2y"] = d["price"].rolling(RP2Y_DAYS, min_periods=RP2Y_DAYS).mean()
    d["p5m"] = d["price"].rolling(RP5M_DAYS, min_periods=RP5M_DAYS).mean()
    m = d[["price", "realized_price", "p2y", "p5m"]].resample("ME").last().dropna(subset=["price"])
    m.index = m.index.normalize()
    m = m.rename(columns={"price": "close"})
    prev = m["p5m"].shift(1)
    m["stage"] = [stage_for(c, r, a, b, p) for c, r, a, b, p in
                  zip(m["close"], m["realized_price"], m["p5m"], m["p2y"], prev)]
    m["rp_rising"] = m["realized_price"].diff() > 0
    return m


# ------------------------------------------------------------------ halving cycles
def halving_paths(price: pd.Series, before: int = 365, after: int = 1460) -> dict:
    """{label: Series indexed by days from halving, price / price on halving day}."""
    s = price.dropna()
    out = {}
    for i, h in enumerate(HALVING_DATES, start=1):
        if h not in s.index:
            continue
        base = float(s.loc[h])
        seg = s.loc[h - pd.Timedelta(days=before): h + pd.Timedelta(days=after)]
        if seg.empty or base <= 0:
            continue
        ser = seg / base
        ser.index = (seg.index - h).days
        out[f"Halving {i} ({h:%b %Y})"] = ser
    return out


# ------------------------------------------------------------------ cross-asset data
def parse_yahoo_weekly(payload: dict, symbol: str) -> pd.Series:
    """Yahoo v8 chart JSON -> weekly (Friday) closes, adjusted for dividends when Yahoo gives adjclose."""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        raise RuntimeError(f"Yahoo {symbol}: no result")
    r0 = res[0]
    ts = r0.get("timestamp") or []
    ind = r0.get("indicators") or {}
    adj = ((ind.get("adjclose") or [{}])[0] or {}).get("adjclose")
    close = ((ind.get("quote") or [{}])[0] or {}).get("close")
    vals = adj if adj and any(v is not None for v in adj) else close
    if not ts or not vals:
        raise RuntimeError(f"Yahoo {symbol}: no closes")
    idx = pd.to_datetime(pd.Series(ts), unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    s = pd.Series(pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy(), index=pd.DatetimeIndex(idx), name=symbol)
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0]
    return s.resample(WEEK_RULE).last().dropna()


def drop_open_week(df: pd.DataFrame, today=None) -> pd.DataFrame:
    """Drop a trailing week whose Friday close is not in yet (Friday on or after today, UTC)."""
    if df is None or df.empty:
        return df
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    return df[df.index < today]


def fetch_cross_asset(get=None, timeout: float = 20, start: str | None = None, range_: str = "2y", today=None) -> pd.DataFrame:
    """Live weekly closes for CROSS_ASSETS (a short range for the top-up, or from start for the CSV)."""
    get = get or requests.get
    cols, errors = {}, []
    for sym in CROSS_ASSETS:
        if start:
            params = {"period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
                      "period2": int(time.time()) + 86400, "interval": "1d", "events": "div"}
        else:
            params = {"range": range_, "interval": "1d", "events": "div"}
        try:
            r = get(YAHOO_URL.format(sym=sym), params=params, headers=YAHOO_UA, timeout=timeout)
            r.raise_for_status()
            cols[sym] = parse_yahoo_weekly(r.json(), sym)
        except Exception as ex:
            errors.append(f"{sym}: {type(ex).__name__}")
    if not cols:
        raise RuntimeError("Yahoo returned no cross-asset data (" + "; ".join(errors) + ")")
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    return drop_open_week(df, today=today)


def read_cross_csv(data_dir: Path | None = None) -> pd.DataFrame | None:
    path = Path(data_dir or DATA_DIR) / CROSS_CSV
    try:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    except Exception:
        return None
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df.sort_index() if len(df) else None


def merge_cross(csv: pd.DataFrame | None, live: pd.DataFrame | None) -> pd.DataFrame | None:
    """Committed weekly closes topped up with live ones.

    Adjusted closes are rescaled by every new dividend, so the live series is chained onto the CSV at the
    last shared week (ratio on that week) rather than pasted over it."""
    parts = [p for p in (csv, live) if p is not None and len(p)]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0].copy()
    out = csv.copy()
    for c in live.columns:
        lv = live[c].dropna()
        if c not in out.columns:
            out[c] = np.nan
        base = out[c].dropna()
        shared = base.index.intersection(lv.index)
        if len(shared):
            k = float(base.loc[shared[-1]]) / float(lv.loc[shared[-1]])
            new = lv[lv.index > shared[-1]] * k
        elif base.empty:
            new = lv
        else:
            continue
        out = out.reindex(out.index.union(new.index))
        out.loc[new.index, c] = new.to_numpy()
    return out.sort_index()


def write_cross_csv(data_dir: Path | None = None, get=None, today=None) -> dict:
    """Rebuild data/plan_b_cross_asset.csv from Yahoo (weekly closes since 2009)."""
    df = fetch_cross_asset(get=get, start=CROSS_START, today=today)
    missing = [sym for sym in CROSS_ASSETS if sym not in df.columns or df[sym].dropna().empty]
    if missing:
        # Keep the committed CSV rather than overwrite it with one that lost an asset.
        raise RuntimeError("Yahoo cross-asset download incomplete, CSV not rewritten (missing: " + ", ".join(missing) + ")")
    df = df[list(CROSS_ASSETS)]
    path = Path(data_dir or DATA_DIR) / CROSS_CSV
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "date"
    out.to_csv(path, float_format="%.6g")
    return {"file": str(path), "rows": len(df), "first": df.index[0], "last": df.index[-1]}


def weekly_panel(cm: pd.DataFrame, cross: pd.DataFrame | None) -> pd.DataFrame:
    """Bitcoin (CoinMetrics) plus the cross assets as one weekly (Friday) panel."""
    btc = weekly_close(btc_daily(cm)["price"]).rename("BTC")
    panel = pd.concat([btc] + ([cross] if cross is not None else []), axis=1, sort=True).sort_index()
    ends = [panel[c].last_valid_index() for c in panel.columns if panel[c].notna().any()]
    return panel[panel.index <= min(ends)]   # a common last week, so every asset covers the same window


def risk_return(panel: pd.DataFrame, years: int) -> pd.DataFrame:
    """Annualized return (CAGR), annualized volatility (weekly log returns x sqrt 52) and their ratio per asset."""
    end = panel.index[-1]
    start = end - pd.DateOffset(years=years)
    rows = []
    for c in panel.columns:
        s = panel[c].loc[start - pd.Timedelta(days=6):end].dropna()
        if len(s) < 26 * years or s.index[0] > start + pd.Timedelta(days=14):
            continue
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1
        vol = float(np.log(s).diff().dropna().std() * np.sqrt(52))
        rows.append({"asset": "Bitcoin" if c == "BTC" else CROSS_ASSETS.get(c, c), "symbol": c,
                     "return": float(cagr), "vol": vol, "ratio": float(cagr) / vol if vol > 0 else np.nan,
                     "first": s.index[0], "last": s.index[-1]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ BTC vs S&P 500
def btc_spx_fit(cm: pd.DataFrame, cross: pd.DataFrame | None, start: str = "2012-01-01"):
    """Month-end BTC and S&P 500 closes and the fitted line ln(BTC) = a + b ln(SPX) from start on.

    -> (frame, info) or None when there is not enough data."""
    if cross is None or "^GSPC" not in cross:
        return None
    btc = monthly_close(btc_daily(cm)["price"])
    spx = cross["^GSPC"].dropna().resample("ME").last().dropna()
    spx.index = spx.index.normalize()
    df = pd.concat([btc.rename("btc"), spx.rename("spx")], axis=1, sort=True).dropna()
    df = df[df.index >= pd.Timestamp(start)]
    if len(df) < 24:
        return None
    x, y = np.log(df["spx"].to_numpy()), np.log(df["btc"].to_numpy())
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    r2 = 1 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    df["fit"] = np.exp(a + b * x)
    last = df.iloc[-1]
    info = {"a": float(a), "b": float(b), "r2": float(r2), "n": len(df), "spx": float(last["spx"]),
            "btc": float(last["btc"]), "fit_now": float(last["fit"]), "date": df.index[-1],
            "first": df.index[0]}
    return df, info
