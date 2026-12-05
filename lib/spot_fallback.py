"""Free BTC / ETH spot candles for when Deribit cannot be reached (5 Dec 2026).

Streamlit Cloud's shared IPs are sometimes refused by Deribit, and every chart
that needs current BTC / ETH prices then froze on its committed CSV. This module
gives ``lib.deribit.get_tradingview_ohlc(..., fallback=True)`` a last resort: real
hourly spot candles from Bitstamp, then Coinbase, then Kraken (all public, no
key), folded into the same bars Deribit would have returned.

* Only whole-hour resolutions (60, 120, 180, 360, 720 minutes and 1D) are built.
  Finer ones ("1", "5", "15", "30") return ``None``: hourly spot cannot make them
  and nothing is synthesised.
* Deribit's daily bar opens at 08:00 UTC, so "1D" bars are cut at 08:00 UTC and
  stamped with their open time, exactly like the tradingview endpoint. Multi-hour
  bars are cut from 00:00 UTC.
* The newest bar is still open, as it is on Deribit.
* Spot is not the perpetual: expect a basis of a few tenths of a percent. The
  returned frame says so in ``df.attrs["source"]``.
* Windows longer than ``MAX_DAYS`` return ``None``; those pages keep their
  committed CSV for the older part and only need the recent days from here.
"""
from __future__ import annotations

import threading
import time

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics/1.0; +https://mcm-analytics.streamlit.app)"}
TIMEOUT = 8
MAX_DAYS = 120
CACHE_TTL = 120.0

PAIRS = {
    "BTC": {"bitstamp": "btcusd", "coinbase": "BTC-USD", "kraken": "XBTUSD"},
    "ETH": {"bitstamp": "ethusd", "coinbase": "ETH-USD", "kraken": "ETHUSD"},
}
SOURCE_NAMES = {"bitstamp": "Bitstamp", "coinbase": "Coinbase", "kraken": "Kraken"}
ORDER = ("bitstamp", "coinbase", "kraken")
COLS = ["timestamp", "open", "high", "low", "close", "volume"]

_lock = threading.Lock()
_cache: dict = {}
_last: dict = {"source": None, "at": 0.0, "errors": []}


def asset_for(instrument: str) -> str | None:
    """'BTC-PERPETUAL' -> 'BTC' (only the two perpetuals Deribit has DVOL for)."""
    name = str(instrument or "").upper()
    for a in PAIRS:
        if name == f"{a}-PERPETUAL":
            return a
    return None


def last_used() -> dict:
    """``{"source", "at", "errors"}`` of the latest fallback pull (for page notes)."""
    with _lock:
        return dict(_last)


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLS)
    for c in COLS[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype("int64"), unit="s")
    return (df.dropna(subset=["open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True))


def _json(get, url, params):
    r = get(url, params=params, headers=UA, timeout=TIMEOUT)
    status = getattr(r, "status_code", 200)
    if status != 200:
        raise RuntimeError(f"HTTP {status}")
    return r.json()


def _bitstamp(asset, start_s, end_s, get):
    rows, cur = [], start_s
    for _ in range(4):                       # 1000 hourly bars (41 days) per call
        data = _json(get, f"https://www.bitstamp.net/api/v2/ohlc/{PAIRS[asset]['bitstamp']}/",
                     {"step": 3600, "limit": 1000, "start": int(cur), "end": int(end_s)})
        got = (data.get("data") or {}).get("ohlc") or []
        rows += [[int(g["timestamp"]), g["open"], g["high"], g["low"], g["close"], g["volume"]] for g in got]
        if len(got) < 1000:
            break
        cur = int(got[-1]["timestamp"]) + 3600
    return rows


def _coinbase(asset, start_s, end_s, get):
    rows, cur = [], int(start_s)
    while cur < end_s:                       # 300 hourly bars (12.5 days) per call
        nxt = min(cur + 300 * 3600, int(end_s))
        iso = lambda s: pd.Timestamp(s, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        data = _json(get, f"https://api.exchange.coinbase.com/products/{PAIRS[asset]['coinbase']}/candles",
                     {"granularity": 3600, "start": iso(cur), "end": iso(nxt)})
        # Coinbase rows: [time, low, high, open, close, volume]
        rows += [[int(r[0]), r[3], r[2], r[1], r[4], r[5]] for r in data]
        cur = nxt
    return rows


def _kraken(asset, start_s, end_s, get):
    data = _json(get, "https://api.kraken.com/0/public/OHLC",
                 {"pair": PAIRS[asset]["kraken"], "interval": 60, "since": int(start_s)})
    if data.get("error"):
        raise RuntimeError(str(data["error"])[:80])
    res = data.get("result") or {}
    key = next((k for k in res if k != "last"), None)
    # Kraken rows: [time, open, high, low, close, vwap, volume, count]
    return [[int(r[0]), r[1], r[2], r[3], r[4], r[6]] for r in (res.get(key) or [])]


_FETCHERS = {"bitstamp": _bitstamp, "coinbase": _coinbase, "kraken": _kraken}


def fetch_hourly(asset: str, start_ms: int, end_ms: int, get=None, sources=ORDER):
    """-> (hourly DataFrame, source name, errors). Tries each source in turn; the first
    one that returns candles covering the end of the window wins. Raises nothing."""
    get = get or requests.get
    errors, best = [], (None, None)
    start_s, end_s = int(start_ms // 1000), int(end_ms // 1000)
    for src in sources:
        try:
            df = _frame(_FETCHERS[src](asset, start_s, end_s, get))
        except Exception as ex:  # noqa: BLE001 - recorded, next source tried
            errors.append(f"{SOURCE_NAMES[src]}: {type(ex).__name__}: {str(ex)[:80]}")
            continue
        df = df[(df["timestamp"] >= pd.Timestamp(start_s - 3600, unit="s"))
                & (df["timestamp"] <= pd.Timestamp(end_s, unit="s"))]
        if df.empty:
            errors.append(f"{SOURCE_NAMES[src]}: no candles")
            continue
        # A source whose newest candle is more than 3 hours old is not "current".
        if df["timestamp"].iloc[-1] < pd.Timestamp(end_s, unit="s") - pd.Timedelta(hours=3) \
                and end_s > time.time() - 3 * 3600:
            errors.append(f"{SOURCE_NAMES[src]}: stale (newest {df['timestamp'].iloc[-1]:%Y-%m-%d %H:%M} UTC)")
            best = best if best[0] is not None else (df, src)
            continue
        return df, SOURCE_NAMES[src], errors
    if best[0] is not None:
        return best[0], SOURCE_NAMES[best[1]], errors
    return pd.DataFrame(columns=COLS), None, errors


def to_bars(hourly: pd.DataFrame, resolution) -> pd.DataFrame | None:
    """Hourly spot candles -> Deribit-style bars (``None`` for unsupported resolutions)."""
    res = str(resolution).upper()
    if res == "1D":
        hours, offset = 24, pd.Timedelta(hours=8)
    else:
        try:
            minutes = int(res)
        except ValueError:
            return None
        if minutes < 60 or minutes % 60 or minutes > 720:
            return None
        hours, offset = minutes // 60, pd.Timedelta(0)
    if hourly is None or hourly.empty:
        return None
    step = pd.Timedelta(hours=hours)
    t = pd.to_datetime(hourly["timestamp"])
    midnight = t.dt.normalize()
    bucket_start = midnight + offset + ((t - midnight - offset) // step) * step
    g = hourly.assign(bucket=bucket_start).groupby("bucket", sort=True)
    out = pd.DataFrame({
        "timestamp": list(g.groups.keys()),
        "open": g["open"].first().values, "high": g["high"].max().values,
        "low": g["low"].min().values, "close": g["close"].last().values,
        "volume": g["volume"].sum().values,
    })
    return out.reset_index(drop=True)


def ohlc(instrument: str, resolution, start_ms: int, end_ms: int, get=None) -> pd.DataFrame | None:
    """Deribit-shaped candles for a BTC / ETH perpetual from free spot data, or ``None``.

    Columns match ``lib.deribit.get_tradingview_ohlc`` (timestamp naive UTC, open, high,
    low, close, volume). ``df.attrs["source"]`` names the exchange."""
    asset = asset_for(instrument)
    if asset is None:
        return None
    res = str(resolution).upper()
    if res != "1D" and not (res.isdigit() and int(res) >= 60 and int(res) % 60 == 0 and int(res) <= 720):
        return None
    if end_ms - start_ms > MAX_DAYS * 86_400_000:
        return None
    # Daily bars open at 08:00 UTC: start one bar early so the first one is whole.
    pad = 86_400_000 if res == "1D" else 0
    key = (asset, res, int(start_ms // 600_000), int(end_ms // 600_000))
    now = time.time()
    with _lock:
        hit = _cache.get(key)
    if hit and now - hit[0] < CACHE_TTL:
        return hit[1].copy() if hit[1] is not None else None
    hourly, source, errors = fetch_hourly(asset, start_ms - pad, end_ms, get=get)
    bars = to_bars(hourly, res) if source else None
    if bars is not None:
        bars = bars[(bars["timestamp"] >= pd.Timestamp(start_ms // 1000 - 3600, unit="s")) & bars["close"].notna()]
        bars = bars.reset_index(drop=True)
        if bars.empty:
            bars = None
    if bars is not None:
        bars.attrs["source"] = f"{source} {asset}-USD spot hourly candles (Deribit unreachable)"
    with _lock:
        _cache[key] = (now, bars.copy() if bars is not None else None)
        _last.update(source=source, at=now, errors=errors)
    return bars
