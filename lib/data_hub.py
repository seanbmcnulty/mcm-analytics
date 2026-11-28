"""Shared, cached fetchers for free public data (FRED, Yahoo Finance, Kalshi).

Started with the Macro Vitals page (29 Nov 2026) so the next page that needs
FRED / Yahoo / Kalshi data reads through one client instead of growing another
page-local one. Other pages are not migrated yet.

* ``fred_series(id)`` / ``fred_series_many(ids)``: keyless
  ``fredgraph.csv``. ``fred_series_many`` makes ONE comma-separated request
  (``?id=A,B,C``) and, if that request fails or leaves an id out, retries just
  those ids one by one in parallel. A committed CSV (``fallback_csv``) of real
  FRED values fills whatever live did not return (FRED often times out from
  Streamlit Cloud). Live values win on a shared date; nothing is filled in.
* ``yahoo_close(symbol)``: daily closes from Yahoo's chart API.
* ``kalshi_fed_events()``: Kalshi's public FOMC "fed funds rate after meeting"
  markets (``KXFED``). No API key is needed. Raises on failure: there is no
  committed fallback, because a stale odds snapshot would be misleading.
* ``run_parallel(calls)``: run several of the above at once (4-8 workers).

Every ``@st.cache_data`` wrapper has a 1 hour TTL. The plain ``fetch_*`` /
``parse_*`` functions underneath take an injectable ``get`` so tests need no
network. Call ``clear_cache()`` (the "Refresh data" button) to drop all of them.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TTL = 3600
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}
FRED_TIMEOUT = 12
PROBE_TIMEOUT = 6
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
YAHOO_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2/events"
KALSHI_SERIES = "KXFED"
MAX_WORKERS = 6


# ----------------------------------------------------------------- parsing
def parse_fred_csv(text: str) -> pd.DataFrame:
    """fredgraph.csv (one or several ids) -> DataFrame indexed by date, one float column per id.

    FRED writes "." for a missing value; those rows stay NaN (never filled).
    """
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise ValueError("FRED: no series columns")
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    out = df.apply(pd.to_numeric, errors="coerce")
    out.index.name = "date"
    return out


def parse_yahoo_chart(payload: dict, name: str) -> pd.Series:
    """Yahoo v8 chart JSON -> Series of daily closes on the exchange's calendar date."""
    res = (payload.get("chart") or {}).get("result") or []
    if not res:
        raise ValueError(f"Yahoo {name}: empty result")
    res = res[0]
    ts = res.get("timestamp") or []
    closes = ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    if len(ts) != len(closes):
        raise ValueError(f"Yahoo {name}: {len(ts)} timestamps vs {len(closes)} closes")
    tz = (res.get("meta") or {}).get("exchangeTimezoneName") or "America/New_York"
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    s = pd.Series(pd.to_numeric(pd.Series(closes, dtype="float64"), errors="coerce").values, index=idx, name=name)
    s = s[s.notna() & (s > 0)]
    s = s[~s.index.duplicated(keep="last")]
    s.index.name = "date"
    return s.sort_index()


def merge_live_csv(live: dict, csv: pd.DataFrame, names) -> tuple[pd.DataFrame, dict]:
    """Live values win on a shared date; the CSV supplies the dates live did not return.

    ``source[name]`` is "live", "live+csv", "csv" or "none".
    """
    cols, source = {}, {}
    for name in names:
        lv = live.get(name)
        lv = lv.dropna() if lv is not None else None
        cv = csv[name].dropna() if name in csv.columns else pd.Series(dtype=float)
        if lv is not None and len(lv):
            extra = cv[~cv.index.isin(lv.index)]
            s = pd.concat([lv, extra]).sort_index()
            source[name] = "live+csv" if len(extra) else "live"
        elif len(cv):
            s, source[name] = cv, "csv"
        else:
            s, source[name] = pd.Series(dtype=float), "none"
        cols[name] = s
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    return df, source


def read_csv(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    p = (data_dir or DATA_DIR) / name
    if not p.exists():
        return pd.DataFrame().rename_axis("date")
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


# ----------------------------------------------------------- plain fetchers
def fetch_fred_one(sid: str, get=None, timeout: float = FRED_TIMEOUT) -> pd.Series:
    get = get or requests.get
    r = get(FRED_URL, params={"id": sid}, headers=FRED_UA, timeout=timeout)
    r.raise_for_status()
    df = parse_fred_csv(r.text)
    if sid not in df.columns or df[sid].dropna().empty:
        raise ValueError(f"FRED {sid}: no rows")
    return df[sid].dropna()


def fetch_fred_many(ids, get=None, timeout: float = FRED_TIMEOUT, workers: int = MAX_WORKERS):
    """({id: Series}, [errors]). One combined request first; per-id retries only for what it missed.

    A combined request merges every series onto one date index, so each column is
    ``dropna``-ed back to that series' own observations.
    """
    get = get or requests.get
    ids = list(dict.fromkeys(ids))
    got: dict[str, pd.Series] = {}
    unreachable = False
    try:
        r = get(FRED_URL, params={"id": ",".join(ids)}, headers=FRED_UA, timeout=timeout)
        r.raise_for_status()
        df = parse_fred_csv(r.text)
        for sid in ids:
            if sid in df.columns and df[sid].notna().any():
                got[sid] = df[sid].dropna()
    except Exception as e:
        unreachable = isinstance(e, (requests.ConnectionError, requests.Timeout, TimeoutError, ConnectionError))
    todo = [i for i in ids if i not in got]
    errors: list[str] = []
    if todo and unreachable:
        # FRED often times out from Streamlit Cloud. One short probe decides whether per-id
        # retries are worth their timeouts; if it fails too, give up at once (the caller
        # falls back to the committed CSV) instead of waiting out a timeout per batch.
        try:
            got[todo[0]] = fetch_fred_one(todo[0], get, min(timeout, PROBE_TIMEOUT))
            todo = todo[1:]
        except Exception as e:
            return got, sorted(f"{i}: {type(e).__name__}" for i in todo)
    if todo:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
            futs = {ex.submit(fetch_fred_one, i, get, timeout): i for i in todo}
            for f in cf.as_completed(futs):
                try:
                    got[futs[f]] = f.result()
                except Exception as e:
                    errors.append(f"{futs[f]}: {type(e).__name__}")
    return got, sorted(errors)


def fetch_yahoo_close(symbol: str, get=None, range_: str = "5y", timeout: float = 8) -> pd.Series:
    get = get or requests.get
    r = get(YAHOO_URL.format(sym=symbol), params={"range": range_, "interval": "1d"}, headers=YAHOO_UA,
            timeout=timeout)
    r.raise_for_status()
    return parse_yahoo_chart(r.json(), symbol)


def fetch_kalshi_fed_events(get=None, timeout: float = 15, limit: int = 20) -> list[dict]:
    """Open KXFED events with their nested markets, as Kalshi returns them (JSON dicts)."""
    get = get or requests.get
    r = get(KALSHI_URL, params={"series_ticker": KALSHI_SERIES, "status": "open",
                                "with_nested_markets": "true", "limit": limit}, timeout=timeout)
    r.raise_for_status()
    events = r.json().get("events") or []
    if not events:
        raise ValueError("Kalshi: no open KXFED events")
    return events


# ------------------------------------------------------------ cached (1 h)
@st.cache_data(ttl=TTL, show_spinner=False)
def fred_series(sid: str) -> pd.Series:
    """One FRED series (live only; raises on failure)."""
    return fetch_fred_one(sid)


@st.cache_data(ttl=TTL, show_spinner=False)
def fred_series_many(ids: tuple, fallback_csv: str | None = None):
    """(DataFrame, {id: source}, [errors]) for ``ids`` (a tuple, so it hashes).

    ``fallback_csv`` names a wide CSV under ``data/`` (date + one column per id) of
    real earlier FRED values for whatever live does not return.
    """
    ids = tuple(ids)
    live, errors = fetch_fred_many(ids)
    csv = read_csv(fallback_csv) if fallback_csv else pd.DataFrame().rename_axis("date")
    df, source = merge_live_csv(live, csv, ids)
    if not live and errors:
        errors = ["FRED unreachable (charts use the committed CSV)"]
    elif errors:
        errors = [f"FRED: {len(errors)} of {len(ids)} series failed live"]
    return df, source, errors


@st.cache_data(ttl=TTL, show_spinner=False)
def yahoo_close(symbol: str) -> pd.Series:
    return fetch_yahoo_close(symbol)


@st.cache_data(ttl=TTL, show_spinner=False)
def kalshi_fed_events() -> list[dict]:
    return fetch_kalshi_fed_events()


def clear_cache() -> None:
    for fn in (fred_series, fred_series_many, yahoo_close, kalshi_fed_events):
        fn.clear()


def run_parallel(calls: dict, workers: int = MAX_WORKERS) -> dict:
    """{name: (callable, args)} -> {name: result, or the Exception it raised}.

    Each worker thread gets the Streamlit script context, so the cached
    functions above work inside the pool without "missing ScriptRunContext".
    """
    import threading
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:
        add_script_run_ctx, ctx = None, None

    def init():
        if add_script_run_ctx and ctx:
            add_script_run_ctx(threading.current_thread(), ctx)

    out: dict = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(calls) or 1)), initializer=init) as ex:
        futs = {ex.submit(fn, *args): name for name, (fn, args) in calls.items()}
        for f in cf.as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except Exception as e:
                out[futs[f]] = e
    return out
