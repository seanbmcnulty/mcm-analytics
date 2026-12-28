"""Short interest in the US spot Bitcoin ETFs (IBIT first), for the Ecoinometrics page.

Added 18 Dec 2026 at Sean's request ("a time series chart of short interest on iBit ... and actually
all the ETFs", built in the Ecoinometrics style).

Sources
- FINRA Equity Short Interest, consolidated dataset (free, public, no key):
  POST https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest
  Semi-monthly positions as of the settlement date (about the 15th and the last business day of
  each month), published about 7 business days later. This is short *interest* (open short
  positions), not FINRA's daily short-sale *volume*.
- Daily closes from Yahoo Finance's chart API (query1.finance.yahoo.com/v8/finance/chart/<sym>).
  Yahoo serves ARKB's history only for the last few sessions, so ARKB closes come from TBIT, the
  symbol Yahoo now files the same ARK 21Shares Bitcoin ETF under (identical closes on shared days).

Share splits: Yahoo closes are split-adjusted, FINRA share counts are as reported on the day.
Each close is put back on the as-traded basis (undoing later splits) before it is multiplied by
the shares short, so USD short interest = as-reported shares x as-traded close.

Ticker reuse: FINRA lists IBIT before Jan 2024 as an unrelated Defiance fund and BTC in 2021 as a
ClearShares fund, so rows are kept only when the issue name mentions Bitcoin (and, for BTC, the
Grayscale Mini Trust). GBTC is kept from its conversion to a spot ETF (11 Jan 2024).

The committed data/btc_etf_short_interest.csv lets the page draw at once; the page tops it up live
in the background (lib.data_hub.topup). Nothing is written to disk at runtime.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_NAME = "btc_etf_short_interest.csv"

FINRA_URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
UA = {"User-Agent": "Mozilla/5.0 (mcm-analytics)"}

# ticker -> (display name, Yahoo symbol for closes, first settlement date kept, name must contain)
ETFS: dict[str, tuple[str, str, str, str]] = {
    "IBIT": ("iShares Bitcoin Trust (IBIT)", "IBIT", "2024-01-11", "bitcoin"),
    "FBTC": ("Fidelity Wise Origin Bitcoin Fund (FBTC)", "FBTC", "2024-01-11", "bitcoin"),
    "GBTC": ("Grayscale Bitcoin Trust (GBTC)", "GBTC", "2024-01-11", "bitcoin"),
    "BTC": ("Grayscale Bitcoin Mini Trust (BTC)", "BTC", "2024-07-01", "mini trust"),
    "BITB": ("Bitwise Bitcoin ETF (BITB)", "BITB", "2024-01-11", "bitcoin"),
    "ARKB": ("ARK 21Shares Bitcoin ETF (ARKB)", "TBIT", "2024-01-11", "bitcoin"),
    "HODL": ("VanEck Bitcoin ETF (HODL)", "HODL", "2024-01-11", "bitcoin"),
    "BRRR": ("CoinShares Bitcoin ETF (BRRR)", "BRRR", "2024-01-11", "bitcoin"),
    "BTCO": ("Invesco Galaxy Bitcoin ETF (BTCO)", "BTCO", "2024-01-11", "bitcoin"),
    "EZBC": ("Franklin Bitcoin ETF (EZBC)", "EZBC", "2024-01-11", "bitcoin"),
    "BTCW": ("WisdomTree Bitcoin Fund (BTCW)", "BTCW", "2024-01-11", "bitcoin"),
}
TICKERS = tuple(ETFS)
PRICE_START = "2024-01-01"
FLOAT_CSV = "ibit_float_inputs.csv"
FLOAT_MAX_GAP_DAYS = 45     # a float input further than this from the settlement is not used (shown as N/A)
IBIT_BARS = 7               # settlements drawn on the IBIT bar chart
COLUMNS = ["settlement_date", "ticker", "shares_short", "prev_shares_short", "avg_daily_volume",
           "days_to_cover", "close", "close_date", "usd_short"]


# ------------------------------------------------------------------ FINRA
def parse_finra(payload, ticker: str) -> pd.DataFrame:
    """FINRA consolidated short interest JSON (list of rows) -> rows for one spot BTC ETF."""
    if not isinstance(payload, list):
        raise ValueError("FINRA short interest: unexpected payload")
    _, _, first, must = ETFS[ticker]
    rows = []
    for r in payload:
        if not isinstance(r, dict) or str(r.get("symbolCode", "")).upper() != ticker:
            continue
        name = str(r.get("issueName", "")).lower()
        if must not in name:
            continue
        d = pd.to_datetime(r.get("settlementDate"), errors="coerce")
        if pd.isna(d) or d < pd.Timestamp(first):
            continue
        rows.append({
            "settlement_date": d.normalize(),
            "ticker": ticker,
            "shares_short": pd.to_numeric(r.get("currentShortPositionQuantity"), errors="coerce"),
            "prev_shares_short": pd.to_numeric(r.get("previousShortPositionQuantity"), errors="coerce"),
            "avg_daily_volume": pd.to_numeric(r.get("averageDailyVolumeQuantity"), errors="coerce"),
            "days_to_cover": pd.to_numeric(r.get("daysToCoverQuantity"), errors="coerce"),
        })
    df = pd.DataFrame(rows, columns=COLUMNS[:6])
    if df.empty:
        return df
    df = df.dropna(subset=["shares_short"])
    return df.drop_duplicates("settlement_date", keep="last").sort_values("settlement_date").reset_index(drop=True)


def fetch_finra(ticker: str, post=None, timeout: float = 30) -> pd.DataFrame:
    post = post or requests.post
    body = {"limit": 5000, "compareFilters": [
        {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": ticker}]}
    r = post(FINRA_URL, json=body, headers={"Accept": "application/json", "Content-Type": "application/json"},
             timeout=timeout)
    r.raise_for_status()
    return parse_finra(r.json(), ticker)


# ------------------------------------------------------------------ prices
def parse_yahoo(payload: dict, name: str) -> tuple[pd.Series, list[tuple[pd.Timestamp, float]]]:
    """Yahoo chart JSON -> (split-adjusted closes on the exchange date, [(split date, new/old ratio)])."""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        raise ValueError(f"Yahoo {name}: empty result")
    res = res[0]
    ts = res.get("timestamp") or []
    closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    tz = (res.get("meta") or {}).get("exchangeTimezoneName") or "America/New_York"
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    s = pd.Series(pd.to_numeric(pd.Series(closes, dtype="float64"), errors="coerce").to_numpy(), index=idx, name=name)
    s = s[s.notna() & (s > 0)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    splits = []
    for v in ((res.get("events") or {}).get("splits") or {}).values():
        try:
            day = pd.to_datetime(int(v["date"]), unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
            ratio = float(v["numerator"]) / float(v["denominator"])
            if ratio > 0:
                splits.append((day, ratio))
        except Exception:
            continue
    return s, sorted(splits)


def as_traded(close: pd.Series, splits: list[tuple[pd.Timestamp, float]]) -> pd.Series:
    """Undo Yahoo's split adjustment: closes before a split are multiplied back by new/old."""
    out = close.astype(float).copy()
    for day, ratio in splits:
        out[out.index < day] = out[out.index < day] * ratio
    return out


def fetch_yahoo(symbol: str, get=None, timeout: float = 20) -> tuple[pd.Series, list]:
    get = get or requests.get
    params = {"period1": int(pd.Timestamp(PRICE_START, tz="UTC").timestamp()),
              "period2": int(time.time()) + 86400, "interval": "1d", "events": "splits"}
    r = get(YAHOO_URL.format(sym=symbol), params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return parse_yahoo(r.json(), symbol)


def price_on_or_before(px: pd.Series, day: pd.Timestamp, max_gap_days: int = 7):
    """(close, date) of the last close on or before ``day``; (nan, NaT) if none within the gap."""
    if px is None or px.empty:
        return np.nan, pd.NaT
    prior = px[px.index <= day]
    if prior.empty or (day - prior.index[-1]).days > max_gap_days:
        return np.nan, pd.NaT
    return float(prior.iloc[-1]), prior.index[-1]


def add_prices(si: pd.DataFrame, prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Attach the as-traded close on (or just before) each settlement date and USD short interest."""
    out = si.copy()
    closes, dates = [], []
    for _, row in out.iterrows():
        c, d = price_on_or_before(prices.get(row["ticker"]), row["settlement_date"])
        closes.append(c)
        dates.append(d)
    out["close"] = closes
    out["close_date"] = pd.to_datetime(pd.Series(dates, index=out.index))
    out["usd_short"] = out["shares_short"] * out["close"]
    return out[COLUMNS]


# ------------------------------------------------------------------ live + CSV
def fetch_all(post=None, get=None) -> pd.DataFrame:
    """Live FINRA short interest for all spot BTC ETFs with Yahoo closes. Raises if FINRA gives nothing."""
    si_parts, prices, errors = [], {}, []

    def one(t):
        si = fetch_finra(t, post=post)
        try:
            px, splits = fetch_yahoo(ETFS[t][1], get=get)
            px = as_traded(px, splits)
        except Exception:
            px = pd.Series(dtype=float)
        return t, si, px

    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in [ex.submit(one, t) for t in TICKERS]:
            try:
                t, si, px = fut.result()
                if len(si):
                    si_parts.append(si)
                prices[t] = px
            except Exception as e:   # noqa: BLE001
                errors.append(type(e).__name__)
    if not si_parts:
        raise RuntimeError("FINRA short interest unavailable (" + ", ".join(errors) + ")")
    return add_prices(pd.concat(si_parts, ignore_index=True), prices)


def read_csv(data_dir: Path | None = None) -> pd.DataFrame | None:
    path = Path(data_dir or DATA_DIR) / CSV_NAME
    try:
        df = pd.read_csv(path, parse_dates=["settlement_date", "close_date"])
    except Exception:
        return None
    for c in ("shares_short", "prev_shares_short", "avg_daily_volume", "days_to_cover", "close", "usd_short"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[COLUMNS].sort_values(["settlement_date", "ticker"]).reset_index(drop=True) if len(df) else None


def merge(csv: pd.DataFrame | None, live: pd.DataFrame | None) -> pd.DataFrame | None:
    """Live rows win on a shared (settlement date, ticker); the CSV fills anything live missed.

    A live row without a close (Yahoo failed for that ETF) keeps the CSV close when there is one."""
    parts = [p for p in (csv, live) if p is not None and len(p)]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0].copy().reset_index(drop=True)
    c = csv.set_index(["settlement_date", "ticker"])
    lv = live.set_index(["settlement_date", "ticker"])
    out = lv.combine_first(c)
    shared = lv.index.intersection(c.index)
    for col in ("shares_short", "prev_shares_short", "avg_daily_volume", "days_to_cover"):
        out.loc[shared, col] = lv.loc[shared, col].combine_first(c.loc[shared, col])
    need = out["close"].isna()
    if need.any():
        out.loc[need, "close"] = c["close"].reindex(out.index)[need]
        out.loc[need, "close_date"] = c["close_date"].reindex(out.index)[need]
    out["usd_short"] = out["shares_short"] * out["close"]
    out = out.reset_index()[COLUMNS]
    return out.sort_values(["settlement_date", "ticker"]).reset_index(drop=True)


def write_csv(data_dir: Path | None = None, post=None, get=None) -> dict:
    """Refresh helper: rebuild data/btc_etf_short_interest.csv from FINRA and Yahoo."""
    df = merge(read_csv(data_dir), fetch_all(post=post, get=get))
    path = Path(data_dir or DATA_DIR) / CSV_NAME
    out = df.copy()
    out["settlement_date"] = out["settlement_date"].dt.strftime("%Y-%m-%d")
    out["close_date"] = out["close_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, float_format="%.6g")
    return {"file": str(path), "rows": len(df), "first": df["settlement_date"].min(),
            "last": df["settlement_date"].max(), "tickers": sorted(df["ticker"].unique())}


# ------------------------------------------------------------------ views
def usd_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Settlement date x ticker USD short interest, plus total, IBIT share and a complete-date flag."""
    w = df.pivot_table(index="settlement_date", columns="ticker", values="usd_short", aggfunc="last").sort_index()
    shares = df.pivot_table(index="settlement_date", columns="ticker", values="shares_short", aggfunc="last")
    for t in TICKERS:
        if t not in w.columns:
            w[t] = np.nan
        if t not in shares.columns:
            shares[t] = np.nan
    w = w[list(TICKERS)]
    shares = shares[list(TICKERS)]
    expected = shares.notna().cummax()          # an ETF is expected once it has reported at least once
    w["complete"] = (~expected | w.notna()).all(axis=1)
    w["total"] = w.sum(axis=1, min_count=1)
    w["ibit_share"] = w["IBIT"] / w["total"]
    dtc = ibit_days_to_cover(df)
    w["ibit_days_to_cover"] = dtc.reindex(w.index)
    return w


def ibit_days_to_cover(df: pd.DataFrame) -> pd.Series:
    """IBIT days to cover at each settlement: shares short / FINRA average daily volume.

    Computed here rather than taken from FINRA's daysToCoverQuantity, which FINRA floors at 1
    (IBIT is usually well under one day). NaN where the average volume is missing or not positive.
    Both inputs are share counts reported on the same settlement, so a split cannot distort the ratio."""
    d = df[df["ticker"] == "IBIT"].dropna(subset=["settlement_date"]).sort_values("settlement_date")
    d = d.drop_duplicates("settlement_date", keep="last").set_index("settlement_date")
    shares = pd.to_numeric(d["shares_short"], errors="coerce")
    adv = pd.to_numeric(d["avg_daily_volume"], errors="coerce")
    out = shares / adv.where(adv > 0)
    out = out.where(shares >= 0)
    out.name = "ibit_days_to_cover"
    return out


def ibit_view(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["ticker"] == "IBIT"].sort_values("settlement_date").set_index("settlement_date")
    return d[["shares_short", "prev_shares_short", "avg_daily_volume", "days_to_cover", "close", "usd_short"]]


# ------------------------------------------------------------------ IBIT snapshot (ratios for the summary strip)
def _pos(x) -> float | None:
    """x as a finite float > 0, else None (missing, NaN, zero or negative)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def read_float_inputs(data_dir: Path | None = None) -> pd.DataFrame | None:
    """Dated public-float inputs (as_of_date, public_float_shares, source) or None if the file is missing/empty."""
    path = Path(data_dir or DATA_DIR) / FLOAT_CSV
    try:
        df = pd.read_csv(path, parse_dates=["as_of_date"])
        df["public_float_shares"] = pd.to_numeric(df["public_float_shares"], errors="coerce")
    except Exception:
        return None
    df = df.dropna(subset=["as_of_date", "public_float_shares"])
    df = df[df["public_float_shares"] > 0]
    return df[["as_of_date", "public_float_shares", "source"]].sort_values("as_of_date").reset_index(drop=True) \
        if len(df) else None


def pick_float(floats: pd.DataFrame | None, settlement: pd.Timestamp, max_gap_days: int = FLOAT_MAX_GAP_DAYS):
    """The float input closest in time to the settlement (an earlier one wins a tie) within max_gap_days.

    Returns (shares, as_of_date, source) or None. Never falls back to a stale or invented number."""
    if floats is None or len(floats) == 0 or pd.isna(settlement):
        return None
    gap = (floats["as_of_date"] - settlement).abs().dt.days
    ok = floats[gap <= max_gap_days]
    if ok.empty:
        return None
    g = (ok["as_of_date"] - settlement).dt.days
    order = pd.DataFrame({"abs": g.abs(), "later": (g > 0).astype(int)}, index=ok.index).sort_values(["abs", "later"])
    row = ok.loc[order.index[0]]
    return float(row["public_float_shares"]), row["as_of_date"], str(row.get("source", "") or "")


def ibit_snapshot(df: pd.DataFrame | None, floats: pd.DataFrame | None = None) -> dict | None:
    """Latest verified IBIT settlement and its ratios, all computed from the inputs (no stored labels).

    Keys: settlement, shares, prior_date, prior_shares, change (fraction), float_shares, float_as_of, float_source,
    pct_float (fraction), avg_volume, days_to_cover (shares / avg volume), finra_days_to_cover. Anything that cannot be
    computed is None. Returns None when there is no IBIT settlement at all."""
    if df is None or len(df) == 0:
        return None
    d = df[df["ticker"] == "IBIT"].dropna(subset=["shares_short"]).sort_values("settlement_date")
    d = d[d["shares_short"] > 0]
    if d.empty:
        return None
    last = d.iloc[-1]
    shares = float(last["shares_short"])
    prior_date = prior_shares = change = None
    if len(d) > 1:
        p = d.iloc[-2]
        prior_date, prior_shares = p["settlement_date"], _pos(p["shares_short"])
        if prior_shares:
            change = shares / prior_shares - 1
    fl = pick_float(floats, last["settlement_date"])
    pct_float = (shares / fl[0]) if fl else None
    adv = _pos(last.get("avg_daily_volume"))
    return {"settlement": last["settlement_date"], "shares": shares, "prior_date": prior_date,
            "prior_shares": prior_shares, "change": change,
            "float_shares": fl[0] if fl else None, "float_as_of": fl[1] if fl else None,
            "float_source": fl[2] if fl else None, "pct_float": pct_float,
            "avg_volume": adv, "days_to_cover": (shares / adv) if adv else None,
            "finra_days_to_cover": _pos(last.get("days_to_cover"))}


def ibit_recent(df: pd.DataFrame | None, n: int = IBIT_BARS) -> pd.DataFrame:
    """The last n IBIT settlements (shares_short > 0), oldest first, indexed by settlement date."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["shares_short"])
    d = df[df["ticker"] == "IBIT"].dropna(subset=["shares_short"]).sort_values("settlement_date")
    return d[d["shares_short"] > 0].set_index("settlement_date").tail(n)
