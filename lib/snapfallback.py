"""
Delayed-data fallback for when the live Deribit API is unreachable from the
app's server (e.g. Cloudflare 403 "bot check" on Streamlit Cloud's IPs).

The GitHub Actions recorder ("Record vol snapshots", every 15 min) publishes
real Deribit data to the ``snapshots`` branch:

* ``data/snapshots/{ASSET}_expiry.csv`` — per-listed-expiry ATM / 10d / 25d IV
* ``data/snapshots/market.csv``         — index price, perp mark, funding,
  perp OI and option-book totals per asset (written by
  scripts/record_snapshot.py from this PR on)

When a live call falls back to a snapshot, callers here serve the latest
recorded row and mark the current thread as "using snapshot data" so the page
can show a single note: ``Snapshot data · as of 20:15 SGT``. Chart titles and
Telegram captions are left alone. Nothing is ever synthesized: fields the
snapshots don't carry stay blank.
"""
from __future__ import annotations

import io
import threading
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

SGT = timezone(timedelta(hours=8))
MARKET_FILE = "market.csv"
_TTL = 300.0
_MISS_TTL = 60.0
_TIMEOUT = 6.0
# Snapshots older than this aren't used (the recorder itself would have to be
# down for hours); the page stays blank with a note instead.
MAX_AGE_H = 6.0

_tls = threading.local()
_market_cache: tuple[float, pd.DataFrame | None] | None = None
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Usage tracking (per thread: MCM Bot runs commands on worker threads)
# ---------------------------------------------------------------------------

def begin() -> None:
    """Start tracking snapshot use for the work about to run on this thread."""
    _tls.used = None


def mark(ts) -> None:
    """Record that data as of ``ts`` (UTC timestamp) was served from snapshots."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    prev = getattr(_tls, "used", None)
    _tls.used = ts if prev is None else min(prev, ts)


def used():
    """Oldest snapshot timestamp served on this thread since ``begin()``, or None."""
    return getattr(_tls, "used", None)


def deribit_blocked() -> bool:
    """True when the most recent live Deribit call failed (or the breaker is open)."""
    from lib import deribit
    st = deribit.last_status()
    return st.get("ok") is False or bool(st.get("breaker_open"))


def as_of_clock(ts) -> str:
    """Snapshot timestamp as ``HH:MM SGT``."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return f"{ts.tz_convert(SGT).strftime('%H:%M')} SGT"


# Kept as a synonym so older call sites / comments stay readable.
as_of_text = as_of_clock


def caption(ts) -> str:
    """One-line page note when snapshot fallback is in use. Neutral on
    purpose: the data is typically only a few minutes old, so we don't
    say 'Delayed' or show a warning."""
    return f"Snapshot data · as of {as_of_clock(ts)}"


# ---------------------------------------------------------------------------
# Market snapshot (prices / funding / OI / option activity)
# ---------------------------------------------------------------------------

def _remote_base() -> str:
    from lib import history
    return history._REMOTE_SNAPSHOT_BASE


def _fetch_market(get=None) -> pd.DataFrame | None:
    get = get or (lambda url: requests.get(url, timeout=_TIMEOUT))
    try:
        resp = get(f"{_remote_base()}/{MARKET_FILE}")
        if resp.status_code != 200 or not resp.text:
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601", errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
        return df if not df.empty else None
    except Exception:  # noqa: BLE001
        return None


def market_frame(get=None) -> pd.DataFrame | None:
    global _market_cache
    with _lock:
        # A miss (404 / timeout) is retried after a minute, not the full TTL.
        if _market_cache is not None and time.time() - _market_cache[0] < (
                _TTL if _market_cache[1] is not None else _MISS_TTL):
            return _market_cache[1]
    df = _fetch_market(get)
    with _lock:
        _market_cache = (time.time(), df)
    return df


def latest_market(asset: str, now: datetime | None = None) -> tuple[dict, pd.Timestamp | None]:
    """Latest recorded market fields for ``asset`` (``index``, ``perp_mark``,
    ``funding``, ``perp_oi``, ``opt_oi``, ``opt_volume``, ``opt_count``) and
    their timestamp. Empty dict when there is no recent row."""
    df = market_frame()
    if df is None:
        return {}, None
    now = now or datetime.now(timezone.utc)
    col = f"{asset}_index"
    if col not in df:
        return {}, None
    rows = df[df[col].notna()]
    if rows.empty:
        return {}, None
    row = rows.iloc[-1]
    ts = row["timestamp"]
    if (pd.Timestamp(now) - ts) > pd.Timedelta(hours=MAX_AGE_H):
        return {}, None
    out = {}
    for f in ("index", "perp_mark", "funding", "perp_oi", "opt_oi", "opt_volume", "opt_count"):
        v = row.get(f"{asset}_{f}")
        if v is not None and pd.notna(v):
            out[f] = float(v)
    return out, ts


def dvol_daily(asset: str, now: datetime | None = None, df: pd.DataFrame | None = None) -> pd.Series:
    """Daily DVOL closes from the 15-minute recorder rows (about the last 30 days).

    Index is the UTC date, like ``lib.data_hub.dvol_daily``; each value is the
    last recorded DVOL of that UTC day, so today's value is the newest row. Real
    Deribit values read from the ``snapshots`` branch (not blocked from Streamlit
    Cloud), never interpolated. Raises ``RuntimeError`` when the recorder has no
    recent DVOL (older than ``MAX_AGE_H``)."""
    frame = df if df is not None else market_frame()
    col = f"{asset}_dvol"
    if frame is None or col not in frame:
        raise RuntimeError(f"no recorded {asset} DVOL snapshots")
    rows = frame[frame[col].notna() & (frame[col] > 0)]
    if rows.empty:
        raise RuntimeError(f"no recorded {asset} DVOL snapshots")
    now = now or datetime.now(timezone.utc)
    newest = rows["timestamp"].iloc[-1]
    if (pd.Timestamp(now) - newest) > pd.Timedelta(hours=MAX_AGE_H):
        raise RuntimeError(f"newest {asset} DVOL snapshot is from {newest:%d %b %H:%M} UTC")
    day = rows["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    s = pd.Series(rows[col].astype(float).values, index=day.values, name=asset)
    s = s.groupby(level=0).last().sort_index()
    s.index.name = "date"
    return s


def market_value(asset: str, field: str) -> float | None:
    """One market field from the latest snapshot, marking the thread as using snapshot data."""
    vals, ts = latest_market(asset)
    v = vals.get(field)
    if v is not None:
        mark(ts)
    return v


# ---------------------------------------------------------------------------
# Vol surface (per listed expiry)
# ---------------------------------------------------------------------------

def latest_expiry_vols(asset: str, now: datetime | None = None):
    """``({field: {dte: iv}}, ts)`` from the latest per-expiry snapshot, with
    the same field names as ``surface.option_vols_by_dte`` (35d buckets are not
    recorded per expiry and stay empty). ``({}, None)`` when unavailable."""
    from lib import history
    df = history.load_expiry_snapshots(asset)
    if df is None or df.empty:
        return {}, None
    now = now or datetime.now(timezone.utc)
    ts = df["timestamp"].max()
    if (pd.Timestamp(now) - pd.Timestamp(ts)) > pd.Timedelta(hours=MAX_AGE_H):
        return {}, None
    sub = df[df["timestamp"] == ts]
    today = now.date()
    out: dict[str, dict[int, float]] = {k: {} for k in
                                        ("atm", "call10", "call25", "call35", "put10", "put25", "put35")}
    for _, r in sub.iterrows():
        d = (r["expiry"] - today).days
        if d < 0:
            continue
        for f in history.EXPIRY_FIELDS:
            v = r.get(f)
            if v is not None and pd.notna(v) and float(v) > 0:
                out[f][int(d)] = float(v)
    if not out["atm"]:
        return {}, None
    return out, pd.Timestamp(ts)


def reset_cache() -> None:
    global _market_cache
    with _lock:
        _market_cache = None
