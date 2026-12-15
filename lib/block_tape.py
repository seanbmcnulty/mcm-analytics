"""Recorded Deribit option trades for the Block Trades - Deribit page (15 Dec 2026).

Since about 5 Dec 2026 Cloudflare in front of Deribit answers HTTP 403 to
Streamlit Cloud's servers, and from 14 Dec 2026 the Block Trades - Deribit page
showed 0 blocks for every asset: its trades feed had no fallback. The
"Record vol snapshots" GitHub Action (every 15 min, where Deribit is reachable)
already publishes files named ``relay_*.json`` to the ``snapshots`` branch, and
its copy step picks up that name pattern, so the recorder writes the last 26
hours of Deribit option trades there as ``relay_trades_{CURRENCY}.json``
(BTC, ETH and the USDC feed that carries SOL/XRP/AVAX/HYPE and the USDC books).
No workflow change is needed. The page reads those files over HTTPS when the
live Deribit call returns nothing, and says how old they are.

Only real Deribit trades are stored, trimmed to the fields the page uses.
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

CURRENCIES = ("BTC", "ETH", "USDC")
KEEP_HOURS = 26.0
FIELDS = ("trade_id", "timestamp", "instrument_name", "direction", "amount", "price", "mark_price", "iv",
          "index_price", "block_trade_id")
REMOTE_BASE = "https://raw.githubusercontent.com/seanbmcnulty/mcm-analytics/snapshots/data/snapshots"
FORMAT_VERSION = 1
MAX_AGE_H = 6.0          # a tape older than this is not served (recorder down)
TTL = 240.0              # re-read a published tape at most every 4 min
TIMEOUT = 20.0
UA = {"User-Agent": "mcm-analytics/1.0"}


def filename(currency: str) -> str:
    return f"relay_trades_{currency}.json"   # gzip bytes; the .json name matches the workflow's relay_*.json copy


# ------------------------------------------------------------------ recorder
def fetch_trades(currency: str, start_ms: int, end_ms: int, get=None, max_pages: int = 60) -> list[dict]:
    """All option trades of ``currency`` in [start_ms, end_ms], walking Deribit's 1000-row pages."""
    get = get or requests.get
    out, cursor = [], int(start_ms)
    for _ in range(max_pages):
        r = get("https://www.deribit.com/api/v2/public/get_last_trades_by_currency_and_time",
                params={"currency": currency, "kind": "option", "start_timestamp": cursor,
                        "end_timestamp": int(end_ms), "count": 1000, "sorting": "asc"}, timeout=TIMEOUT)
        r.raise_for_status()
        res = r.json().get("result") or {}
        trades = res.get("trades") or []
        if not trades:
            break
        out.extend(trades)
        if not res.get("has_more"):
            break
        nxt = int(trades[-1]["timestamp"]) + 1
        if nxt <= cursor:
            break
        cursor = nxt
    seen, uniq = set(), []
    for t in out:
        tid = t.get("trade_id")
        if tid in seen:
            continue
        seen.add(tid)
        uniq.append(t)
    return uniq


def encode(currency: str, trades: list[dict], recorded_at: datetime | None = None) -> bytes:
    recorded_at = recorded_at or datetime.now(timezone.utc)
    rows = [[t.get(f) for f in FIELDS] for t in trades]
    payload = {"version": FORMAT_VERSION, "currency": currency, "recorded_at": recorded_at.isoformat(),
               "fields": list(FIELDS), "rows": rows}
    return gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)


def record(dirs, get=None, now_ms: int | None = None, currencies=CURRENCIES) -> dict[str, str]:
    """Fetch and write one tape per currency into each directory. Never raises."""
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    status = {}
    for cur in currencies:
        try:
            trades = fetch_trades(cur, now_ms - int(KEEP_HOURS * 3600_000), now_ms, get=get)
            if not trades:
                status[cur] = "no trades returned; previous tape kept"
                continue
            blob = encode(cur, trades)
            for d in dirs:
                Path(d).mkdir(parents=True, exist_ok=True)
                tmp = Path(d) / (filename(cur) + ".tmp")
                tmp.write_bytes(blob)
                tmp.replace(Path(d) / filename(cur))
            status[cur] = f"{len(trades)} trades, {len(blob) // 1024} KB"
        except Exception as exc:  # noqa: BLE001 - the recorder must never fail the run
            status[cur] = f"error: {type(exc).__name__}: {str(exc)[:120]}"
    return status


# ------------------------------------------------------------------ app side
_lock = threading.Lock()
_cache: dict[str, tuple[float, dict | None]] = {}
_last_error: dict[str, str] = {}


def decode(blob: bytes) -> dict:
    rec = json.loads(gzip.decompress(blob).decode("utf-8"))
    if not isinstance(rec, dict) or rec.get("version") != FORMAT_VERSION:
        raise ValueError("unknown tape format")
    return rec


def _download(currency: str, get=None) -> dict | None:
    get = get or requests.get
    try:
        r = get(f"{REMOTE_BASE}/{filename(currency)}", timeout=TIMEOUT, headers=UA)
        if r.status_code != 200:
            _last_error[currency] = f"tape HTTP {r.status_code}"
            return None
        return decode(r.content)
    except Exception as exc:  # noqa: BLE001
        _last_error[currency] = f"tape unreachable ({type(exc).__name__})"
        return None


def load(currency: str, get=None) -> dict | None:
    with _lock:
        hit = _cache.get(currency)
        if hit and time.time() - hit[0] < TTL:
            return hit[1]
    rec = _download(currency, get=get)
    with _lock:
        _cache[currency] = (time.time(), rec)
    return rec


def reset_cache() -> None:
    with _lock:
        _cache.clear()
        _last_error.clear()


def tape_trades(currency: str, start_dt_utc: datetime, get=None, now: datetime | None = None):
    """(trades list, recorded_at Timestamp) from the published tape, trades at or after ``start_dt_utc``.

    (None, None) when there is no usable tape. ``trades`` are dicts with the Deribit field names.
    """
    rec = load(currency, get=get)
    if not rec:
        return None, None
    try:
        recorded = pd.Timestamp(rec["recorded_at"])
        recorded = recorded.tz_localize("UTC") if recorded.tzinfo is None else recorded
    except Exception:  # noqa: BLE001
        return None, None
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    if now - recorded > pd.Timedelta(hours=MAX_AGE_H):
        _last_error[currency] = f"newest tape is from {recorded:%d %b %H:%M} UTC"
        return None, None
    fields = rec.get("fields") or list(FIELDS)
    start_ms = int(pd.Timestamp(start_dt_utc).timestamp() * 1000)
    trades = [dict(zip(fields, row)) for row in rec.get("rows") or []]
    trades = [t for t in trades if t.get("timestamp") is not None and int(t["timestamp"]) >= start_ms]
    return trades, recorded


def last_error(currency: str) -> str:
    return _last_error.get(currency, "")
