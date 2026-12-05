"""Free BTC / ETH spot candles for when Deribit cannot be reached (5 Dec 2026).

Streamlit Cloud's shared IPs are sometimes refused by Deribit, and every chart
that needs current BTC / ETH prices then froze on its committed CSV. This module
gives ``lib.deribit.get_tradingview_ohlc(..., fallback=True)`` a last resort: real
hourly spot candles from Bitstamp, then Coinbase, then Kraken (all public, no
key), folded into the same bars Deribit would have returned.

* Every resolution Deribit's tradingview endpoint offers is built: 1, 3, 5, 10, 15,
  30, 60, 120, 180, 360, 720 minutes and 1D. Each is aggregated from the source's
  native candles (1, 5, 15, 30 or 60 minutes, whichever is the largest that divides
  the bar), never interpolated.
* Intraday bars are cut on the UTC clock (epoch-aligned, like Deribit's). Deribit's
  daily bar opens at 08:00 UTC, so "1D" bars are cut at 08:00 UTC and stamped with
  their open time, exactly like the tradingview endpoint.
* The newest bar is still open, as it is on Deribit.
* Spot is not the perpetual: expect a basis of a few tenths of a percent. The
  returned frame says so in ``df.attrs["source"]``.
* Windows longer than ``MAX_DAYS`` days, or needing more than ``MAX_BASE_BARS``
  native candles, return ``None``; those pages keep their committed CSV for the
  older part and only need the recent days from here.
"""
from __future__ import annotations

import threading
import time

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics/1.0; +https://mcm-analytics.streamlit.app)"}
TIMEOUT = 8
MAX_DAYS = 120
MAX_BASE_BARS = 50_000            # native candles per call of ``ohlc`` (1m x 30d = 43,200)
RESOLUTIONS = ("1", "3", "5", "10", "15", "30", "60", "120", "180", "360", "720", "1D")
CACHE_TTL = 120.0

PAIRS = {
    "BTC": {"bitstamp": "btcusd", "coinbase": "BTC-USD", "kraken": "XBTUSD"},
    "ETH": {"bitstamp": "ethusd", "coinbase": "ETH-USD", "kraken": "ETHUSD"},
}
SOURCE_NAMES = {"bitstamp": "Bitstamp", "coinbase": "Coinbase", "kraken": "Kraken"}
ORDER = ("bitstamp", "coinbase", "kraken")
# Native candle sizes (seconds) each exchange serves, largest first.
NATIVE = {"bitstamp": (3600, 1800, 900, 300, 60), "coinbase": (3600, 900, 300, 60),
          "kraken": (3600, 1800, 900, 300, 60)}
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


def _bitstamp(asset, start_s, end_s, base, get):
    # Bitstamp answers the NEWEST ``limit`` candles at or before ``end``, so page
    # backwards: each page's ``end`` is just before the oldest candle already held.
    rows, cur_end = [], int(end_s)
    for _ in range(MAX_BASE_BARS // 1000 + 2):          # 1000 native candles per call
        data = _json(get, f"https://www.bitstamp.net/api/v2/ohlc/{PAIRS[asset]['bitstamp']}/",
                     {"step": base, "limit": 1000, "start": int(start_s), "end": cur_end})
        got = (data.get("data") or {}).get("ohlc") or []
        rows += [[int(g["timestamp"]), g["open"], g["high"], g["low"], g["close"], g["volume"]] for g in got]
        if len(got) < 1000:
            break
        oldest = min(int(g["timestamp"]) for g in got)
        if oldest <= start_s:
            break
        cur_end = oldest - 1
    return rows


def _coinbase(asset, start_s, end_s, base, get):
    rows, cur = [], int(start_s)
    iso = lambda s: pd.Timestamp(s, unit="s", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    while cur < end_s:                                  # 300 native candles per call
        nxt = min(cur + 300 * base, int(end_s))
        data = _json(get, f"https://api.exchange.coinbase.com/products/{PAIRS[asset]['coinbase']}/candles",
                     {"granularity": base, "start": iso(cur), "end": iso(nxt)})
        # Coinbase rows: [time, low, high, open, close, volume]
        rows += [[int(r[0]), r[3], r[2], r[1], r[4], r[5]] for r in data]
        cur = nxt
    return rows


def _kraken(asset, start_s, end_s, base, get):
    rows, cur = [], int(start_s)
    for _ in range(MAX_BASE_BARS // 700 + 2):           # about 720 native candles per call
        data = _json(get, "https://api.kraken.com/0/public/OHLC",
                     {"pair": PAIRS[asset]["kraken"], "interval": base // 60, "since": cur})
        if data.get("error"):
            raise RuntimeError(str(data["error"])[:80])
        res = data.get("result") or {}
        key = next((k for k in res if k != "last"), None)
        # Kraken rows: [time, open, high, low, close, vwap, volume, count]
        got = [[int(r[0]), r[1], r[2], r[3], r[4], r[6]] for r in (res.get(key) or [])]
        rows += got
        nxt = int(res.get("last") or 0)
        if len(got) < 600 or nxt <= cur or nxt >= end_s:
            break
        cur = nxt
    return rows


_FETCHERS = {"bitstamp": _bitstamp, "coinbase": _coinbase, "kraken": _kraken}


def res_seconds(resolution) -> int | None:
    """Deribit resolution ('1' .. '720' minutes, '1D') -> seconds, or None if unsupported."""
    res = str(resolution).upper()
    if res not in RESOLUTIONS:
        return None
    return 86_400 if res == "1D" else int(res) * 60


def base_for(source: str, res_s: int) -> int | None:
    """Largest native candle size of ``source`` that divides a bar of ``res_s`` seconds."""
    return next((n for n in NATIVE[source] if res_s % n == 0), None)


def fetch_candles(asset: str, start_ms: int, end_ms: int, res_s: int = 3600, get=None, sources=ORDER):
    """-> (native candles DataFrame, source name, errors). Tries each source in turn at its
    own native size for a ``res_s`` bar; the first one whose newest candle is current wins.
    Raises nothing."""
    get = get or requests.get
    errors, best = [], (None, None)
    start_s, end_s = int(start_ms // 1000), int(end_ms // 1000)
    for src in sources:
        base = base_for(src, res_s)
        if base is None:
            errors.append(f"{SOURCE_NAMES[src]}: no native candle size for {res_s // 60} min bars")
            continue
        try:
            df = _frame(_FETCHERS[src](asset, start_s, end_s, base, get))
        except Exception as ex:  # noqa: BLE001 - recorded, next source tried
            errors.append(f"{SOURCE_NAMES[src]}: {type(ex).__name__}: {str(ex)[:80]}")
            continue
        df = df[(df["timestamp"] >= pd.Timestamp(start_s - base, unit="s"))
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


def fetch_hourly(asset: str, start_ms: int, end_ms: int, get=None, sources=ORDER):
    """Hourly candles (kept for callers that only need whole hours)."""
    return fetch_candles(asset, start_ms, end_ms, 3600, get=get, sources=sources)


def to_bars(candles: pd.DataFrame, resolution) -> pd.DataFrame | None:
    """Native spot candles -> Deribit-style bars (``None`` for unsupported resolutions)."""
    res_s = res_seconds(resolution)
    if res_s is None or candles is None or candles.empty:
        return None
    t = pd.to_datetime(candles["timestamp"])
    if res_s == 86_400:
        offset, step = pd.Timedelta(hours=8), pd.Timedelta(days=1)
    else:
        offset, step = pd.Timedelta(0), pd.Timedelta(seconds=res_s)
    midnight = t.dt.normalize()
    bucket_start = midnight + offset + ((t - midnight - offset) // step) * step
    g = candles.assign(bucket=bucket_start).groupby("bucket", sort=True)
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
    res_s = res_seconds(resolution)
    if asset is None or res_s is None:
        return None
    res = str(resolution).upper()
    if end_ms - start_ms > MAX_DAYS * 86_400_000:
        return None
    # Daily bars open at 08:00 UTC: start one bar early so the first one is whole.
    pad = 86_400_000 if res == "1D" else 0
    smallest = min(base_for(src, res_s) or res_s for src in ORDER)
    if (end_ms - start_ms + pad) / (smallest * 1000) > MAX_BASE_BARS:
        return None
    key = (asset, res, int(start_ms // 600_000), int(end_ms // 600_000))
    now = time.time()
    with _lock:
        hit = _cache.get(key)
    if hit and now - hit[0] < CACHE_TTL:
        return hit[1].copy() if hit[1] is not None else None
    candles, source, errors = fetch_candles(asset, start_ms - pad, end_ms, res_s, get=get)
    bars = to_bars(candles, res) if source else None
    if bars is not None:
        bars = bars[(bars["timestamp"] >= pd.Timestamp(start_ms // 1000 - res_s, unit="s")) & bars["close"].notna()]
        bars = bars.reset_index(drop=True)
        if bars.empty:
            bars = None
    if bars is not None:
        bars.attrs["source"] = f"{source} {asset}-USD spot candles (Deribit unreachable)"
    with _lock:
        _cache[key] = (now, bars.copy() if bars is not None else None)
        _last.update(source=source, at=now, errors=errors)
    return bars
