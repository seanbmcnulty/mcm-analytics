"""Shared, cached fetchers for free public data (FRED, Yahoo Finance, US Treasury,
Deribit DVOL, Kalshi), used by Macro Vitals, Daily Shot, Ecoinometrics, 10x
Research and the VIX vs DVOL page.

Started with the Macro Vitals page (29 Nov 2026); the other pages moved onto it
the same day so one series is fetched once per hour for the whole app, not once
per page.

Process-wide store
------------------
``fred_many`` / ``yahoo_many`` / ``treasury_years`` keep each series (FRED id,
Yahoo symbol + range, Treasury year) in one in-process store with a TTL, so a
series Daily Shot fetched is reused by Ecoinometrics, 10x or Macro Vitals, and
the store also works from background threads (no Streamlit context needed).
An injected ``get`` (tests) bypasses the store.

FRED batching
-------------
Official API first: with a key (``fred_api_key()``: st.secrets ``[fred] api_key`` /
``FRED_API_KEY``, or the ``FRED_API_KEY`` env var) every id is fetched from
``api.stlouisfed.org`` (one request per id, parallel, under 120 req/min), which works
from Streamlit Cloud and GitHub Actions. No key, or an API failure, falls through to
the keyless path below, and then to the committed CSV. The key is never logged.

``fredgraph.csv?id=A,B,C`` answers up to ``FRED_MAX_IDS`` (12) ids per request;
ids past the 12th are silently dropped. Mixed frequencies come back as a ZIP
with one CSV per frequency (monthly.csv, daily.csv, ...). ``fetch_fred_many``
splits ids into chunks of 12, sends the chunks in parallel, reads CSV or ZIP,
then retries only the ids a successful answer left out. If every chunk failed
outright (FRED unreachable, as often from Streamlit Cloud) it does not retry id
by id; the committed CSVs fill in.

CSV first, live top-up
----------------------
``topup(name, fn)`` runs ``fn`` (the page's live fetch) once in a background
thread and keeps the result for the TTL. Pages draw their committed CSVs of
real earlier values straight away, then ``autorefresh_when_ready(name)`` reruns
the page once the live data is in. ``wait=True`` (the Telegram chart run) runs
it in the foreground instead.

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
import ctypes
import gc
import io
import os
import re
import threading
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

try:   # the GitHub Actions refresh jobs install only requests / pandas
    import streamlit as st
except ImportError:  # pragma: no cover - exercised in the lean CI env
    class _NoStreamlit:
        """Stand-in so the plain fetchers import without Streamlit."""

        @staticmethod
        def cache_data(*_a, **_k):
            def wrap(fn):
                fn.clear = lambda *a, **k: None
                return fn
            return wrap

        def __getattr__(self, name):
            raise RuntimeError(f"streamlit is not installed (st.{name})")

    st = _NoStreamlit()

from lib.constants import TTL_DAILY_EXTERNAL, TTL_SLOW

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TTL = TTL_DAILY_EXTERNAL          # FRED, Yahoo daily closes, Treasury, Kalshi
DVOL_TTL = TTL_SLOW               # Deribit DVOL (today's bar moves)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}
FRED_TIMEOUT = 12
PROBE_TIMEOUT = 6                 # one short single-id probe when every batch timed out
FRED_MAX_IDS = 12                 # fredgraph.csv drops ids past the 12th
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_LIMIT = 100              # requests per 60 s window (FRED allows 120)
FRED_API_WINDOW = 60.0
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
YAHOO_UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
                "&field_tdr_date_value={year}&page&_format=csv")
KALSHI_URL = "https://api.elections.kalshi.com/trade-api/v2/events"
KALSHI_SERIES = "KXFED"
# BLS CES revisions table: 1st, 2nd and 3rd estimates of the monthly total nonfarm change since 1979.
# bls.gov answers 403 to browser-like or generic agents; it serves a User-Agent that carries contact details.
BLS_CES_REV_URL = "https://www.bls.gov/web/empsit/cesnaicsrev.htm"
BLS_UA = {"User-Agent": "mcm-analytics/1.0 (seanbmcnulty@gmail.com)"}
CES_REV_CSV = "bls_ces_revisions.csv"
CES_REV_COLS = ("first", "second", "third", "rev2_1", "rev3_2", "rev3_1")
MAX_WORKERS = 6
YAHOO_WORKERS = 8


# ------------------------------------------------- process-wide series store
# Module globals survive importlib.reload (pages reload lib modules after a
# deploy), so setdefault keeps the store and running jobs across reloads.
_STORE: dict = globals().setdefault("_STORE", {})
_STORE_LOCK: threading.Lock = globals().setdefault("_STORE_LOCK", threading.Lock())


def _store_get(key, ttl: float):
    with _STORE_LOCK:
        hit = _STORE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    return None


_STORE_MAX_ENTRIES = 80


def _store_put(key, value) -> None:
    now = time.time()
    with _STORE_LOCK:
        _STORE[key] = (now, value)
        if len(_STORE) > _STORE_MAX_ENTRIES:
            expired = [k for k, (ts, _) in _STORE.items() if now - ts >= TTL]
            for k in expired:
                _STORE.pop(k, None)
            if len(_STORE) > _STORE_MAX_ENTRIES:
                oldest = sorted(_STORE, key=lambda k: _STORE[k][0])
                for k in oldest[:len(_STORE) - int(_STORE_MAX_ENTRIES * 0.75)]:
                    _STORE.pop(k, None)


def store_clear() -> None:
    with _STORE_LOCK:
        _STORE.clear()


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


def parse_fred_response(content: bytes) -> pd.DataFrame:
    """fredgraph answer -> one wide DataFrame. Plain CSV, or a ZIP of one CSV per
    frequency (FRED's answer when a request mixes monthly / daily / ... ids)."""
    if content[:2] == b"PK":
        frames = []
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            for name in z.namelist():
                if name.lower().endswith(".csv"):
                    frames.append(parse_fred_csv(z.read(name).decode("utf-8", errors="replace")))
        if not frames:
            raise ValueError("FRED: ZIP without CSV")
        out = pd.concat(frames, axis=1).sort_index()
        out = out.loc[:, ~out.columns.duplicated()]
        out.index.name = "date"
        return out
    return parse_fred_csv(content.decode("utf-8", errors="replace"))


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

# --------------------------------------------------------- official FRED API
# api.stlouisfed.org answers from Streamlit Cloud and GitHub Actions, where the
# keyless fredgraph.csv usually times out. The key is read from st.secrets
# ([fred] api_key, or FRED_API_KEY) or the FRED_API_KEY env var; it is never
# logged, and every exception text that could carry the request URL is scrubbed.
_AUTO = object()          # api_key default: look the key up (unless a test passes ``get``)
_API_CALLS: list = globals().setdefault("_API_CALLS", [])
_API_LOCK: threading.Lock = globals().setdefault("_API_LOCK", threading.Lock())


_API_STATS: dict = globals().setdefault("_API_STATS", {"ok": 0, "failed": 0})


def fred_api_stats() -> dict:
    """{"ok": n, "failed": n} API requests this process made (for job logs)."""
    return dict(_API_STATS)


class FredApiError(RuntimeError):
    """A FRED API failure; the message never contains the key."""


def fred_api_key() -> str | None:
    """API key from st.secrets["fred"]["api_key"], st.secrets["FRED_API_KEY"], then the
    FRED_API_KEY env var. Never raises (no secrets file, no Streamlit, odd types)."""
    def clean(v):
        v = str(v).strip() if v is not None else ""
        return v or None

    def secret(*path):
        try:
            node = st.secrets
            for p in path:
                node = node[p]
            return clean(node)
        except Exception:
            return None

    return secret("fred", "api_key") or secret("FRED_API_KEY") or clean(os.environ.get("FRED_API_KEY"))


def _redact(text, key) -> str:
    out = str(text)
    if key:
        out = out.replace(key, "***")
    return re.sub(r"(api_key=)[^&\s'\")]+", r"\1***", out)


def _api_wait() -> None:
    """Block until a request fits the sliding-window limit (shared by all threads)."""
    while True:
        with _API_LOCK:
            now = time.monotonic()
            _API_CALLS[:] = [t for t in _API_CALLS if now - t < FRED_API_WINDOW]
            if len(_API_CALLS) < FRED_API_LIMIT:
                _API_CALLS.append(now)
                return
            wait = FRED_API_WINDOW - (now - _API_CALLS[0])
        time.sleep(max(wait, 0.05))


def parse_fred_api(payload: dict, sid: str) -> pd.Series:
    """series/observations JSON -> float Series indexed by date; "." is NaN, then dropped."""
    obs = payload.get("observations") if isinstance(payload, dict) else None
    if not isinstance(obs, list):
        raise ValueError(f"FRED {sid}: unexpected API answer")
    df = pd.DataFrame(obs, columns=["date", "value"]) if obs else pd.DataFrame(columns=["date", "value"])
    idx = pd.to_datetime(df["date"], errors="coerce")
    ser = pd.Series(pd.to_numeric(df["value"], errors="coerce").values, index=idx, name=sid, dtype=float)
    ser = ser[ser.index.notna()].sort_index()
    ser.index.name = "date"
    ser = ser.dropna()
    if ser.empty:
        raise ValueError(f"FRED {sid}: no rows")
    return ser


def fetch_fred_api_one(sid: str, key: str, get=None, timeout: float = FRED_TIMEOUT,
                       start: str | None = None) -> pd.Series:
    """One series from the official API. Raises ``FredApiError`` (key redacted)."""
    get = get or requests.get
    params = {"series_id": sid, "api_key": key, "file_type": "json"}
    if start:
        params["observation_start"] = str(pd.Timestamp(start).date())
    _api_wait()
    err = None
    try:
        r = get(FRED_API_URL, params=params, headers=FRED_UA, timeout=timeout)
        r.raise_for_status()
        ser = parse_fred_api(r.json(), sid)
        _API_STATS["ok"] += 1
        return ser
    except Exception as e:      # message may hold the URL (and so the key): scrub, re-raise below
        err = f"{type(e).__name__}: {_redact(e, key)}"
    _API_STATS["failed"] += 1
    raise FredApiError(f"FRED API {sid}: {err}") from None


def fetch_fred_api_many(ids, key: str, get=None, timeout: float = FRED_TIMEOUT,
                        workers: int = MAX_WORKERS, start: str | None = None):
    """({id: Series}, {id: error}) via the API, one request per id, in parallel.

    The first id goes alone as a probe: if the API is unreachable or refuses the key,
    the rest is skipped (the caller falls back to fredgraph.csv)."""
    ids = list(dict.fromkeys(ids))
    got: dict[str, pd.Series] = {}
    errs: dict[str, str] = {}
    if not ids:
        return got, errs
    try:
        got[ids[0]] = fetch_fred_api_one(ids[0], key, get, timeout, start)
    except FredApiError as e:
        errs[ids[0]] = str(e)
        if "no rows" not in str(e):
            return got, {i: errs[ids[0]] for i in ids}
    rest = ids[1:]
    if rest:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(rest)))) as ex:
            futs = {ex.submit(fetch_fred_api_one, i, key, get, timeout, start): i for i in rest}
            for f in cf.as_completed(futs):
                try:
                    got[futs[f]] = f.result()
                except FredApiError as e:
                    errs[futs[f]] = str(e)
    return {i: got[i] for i in ids if i in got}, errs


def _use_api(api_key, get):
    """The key to use, or None. A caller-supplied ``get`` (tests, offline fixtures)
    means the legacy keyless path unless a key is passed explicitly."""
    if api_key is _AUTO:
        return fred_api_key() if (get is None or get is requests.get) else None
    return api_key or None

def _fred_params(ids: str, start: str | None) -> dict:
    p = {"id": ids}
    if start:
        p["cosd"] = str(start)
    return p


def _content(r) -> bytes:
    c = getattr(r, "content", None)
    if isinstance(c, (bytes, bytearray)):
        return bytes(c)
    return str(getattr(r, "text", "")).encode()


def fetch_fred_one(sid: str, get=None, timeout: float = FRED_TIMEOUT, start: str | None = None,
                   api_key=_AUTO) -> pd.Series:
    key = _use_api(api_key, get)
    if key:
        try:
            return fetch_fred_api_one(sid, key, get, timeout, start)
        except FredApiError:
            pass                      # fall back to fredgraph.csv
    get = get or requests.get
    r = get(FRED_URL, params=_fred_params(sid, start), headers=FRED_UA, timeout=timeout)
    r.raise_for_status()
    df = parse_fred_response(_content(r))
    if sid not in df.columns or df[sid].dropna().empty:
        raise ValueError(f"FRED {sid}: no rows")
    return df[sid].dropna()


def _chunks(ids: list, n: int = FRED_MAX_IDS) -> list[list]:
    """Fewest chunks of at most ``n``, balanced (13 ids -> 7 + 6, not 12 + 1)."""
    if not ids:
        return []
    k = -(-len(ids) // n)
    size = -(-len(ids) // k)
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def fetch_fred_many(ids, get=None, timeout: float = FRED_TIMEOUT, workers: int = MAX_WORKERS,
                    start: str | None = None, api_key=_AUTO):
    """({id: Series}, [errors]) with as few requests as FRED allows.

    With an API key (``fred_api_key()``) every id goes through the official API first
    (one request each, parallel, rate-limited); ids it did not return, or all of them
    when the API is unreachable, continue through the keyless fredgraph.csv path below.

    Ids go in chunks of ``FRED_MAX_IDS``, chunks in parallel. A combined request
    merges series onto one date index, so each column is ``dropna``-ed back to
    that series' own observations. Ids a successful answer left out are retried
    one by one; if every chunk failed outright, nothing is retried (FRED is down).
    """
    key = _use_api(api_key, get)
    get = get or requests.get
    ids = list(dict.fromkeys(ids))
    got: dict[str, pd.Series] = {}
    if not ids:
        return got, []
    if key:
        got, _api_errs = fetch_fred_api_many(ids, key, get if get is not requests.get else None,
                                             timeout, workers, start)
        if len(got) == len(ids):
            return {i: got[i] for i in ids}, []
        ids_left = [i for i in ids if i not in got]
        rest, errors = fetch_fred_many(ids_left, get=get, timeout=timeout, workers=workers,
                                       start=start, api_key=None)
        got.update(rest)
        return {i: got[i] for i in ids if i in got}, errors
    chunks = _chunks(ids)
    answered = 0      # chunks FRED answered (even with an HTTP error or a bad body)

    def one_chunk(chunk):
        r = get(FRED_URL, params=_fred_params(",".join(chunk), start), headers=FRED_UA, timeout=timeout)
        r.raise_for_status()
        return parse_fred_response(_content(r))

    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(chunks)))) as ex:
        futs = {ex.submit(one_chunk, c): c for c in chunks}
        for f in cf.as_completed(futs):
            try:
                df = f.result()
            except (requests.HTTPError, ValueError, KeyError):
                answered += 1     # FRED is up; the batch itself was refused / unreadable
                continue
            except Exception:
                continue          # timeout / connection error: FRED unreachable
            answered += 1
            for sid in futs[f]:
                if sid in df.columns and df[sid].notna().any():
                    got[sid] = df[sid].dropna().rename(sid)
    todo = [i for i in ids if i not in got]
    errors: list[str] = []
    if todo and not answered:
        # Every batch timed out / could not connect (FRED often does from Streamlit
        # Cloud). One short probe decides whether per-id retries are worth their
        # timeouts; if it fails too, give up at once so the caller uses the CSV.
        try:
            got[todo[0]] = fetch_fred_one(todo[0], get, min(timeout, PROBE_TIMEOUT), start, None)
            todo = todo[1:]
        except Exception as e:
            return {i: got[i] for i in ids if i in got}, sorted(f"{i}: {type(e).__name__}" for i in todo)
    if todo:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
            futs = {ex.submit(fetch_fred_one, i, get, timeout, start, None): i for i in todo}
            for f in cf.as_completed(futs):
                try:
                    got[futs[f]] = f.result()
                except Exception as e:
                    errors.append(f"{futs[f]}: {type(e).__name__}")
    return {i: got[i] for i in ids if i in got}, sorted(errors)   # in the order asked


def fred_many(ids, get=None, timeout: float = FRED_TIMEOUT, ttl: float = TTL):
    """``fetch_fred_many`` through the process-wide store: ids fetched by any page in
    the last ``ttl`` seconds are not requested again. -> ({id: Series}, [errors])."""
    ids = list(dict.fromkeys(ids))
    if get is not None:
        return fetch_fred_many(ids, get=get, timeout=timeout)
    got = {}
    for sid in ids:
        hit = _store_get(("fred", sid), ttl)
        if hit is not None:
            got[sid] = hit
    todo = [i for i in ids if i not in got]
    errors: list[str] = []
    if todo:
        live, errors = fetch_fred_many(todo, timeout=timeout)
        for sid, ser in live.items():
            _store_put(("fred", sid), ser)
        got.update(live)
    return got, errors


def fetch_yahoo_close(symbol: str, get=None, range_: str = "5y", timeout: float = 8,
                      start: str | None = None) -> pd.Series:
    """Daily closes. ``range_`` ("5y", "10y", ...) unless ``start`` (YYYY-MM-DD) is given."""
    get = get or requests.get
    if start:
        params = {"period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
                  "period2": int(time.time()) + 86400, "interval": "1d"}
    else:
        params = {"range": range_, "interval": "1d"}
    r = get(YAHOO_URL.format(sym=symbol), params=params, headers=YAHOO_UA, timeout=timeout)
    r.raise_for_status()
    return parse_yahoo_chart(r.json(), symbol)


def yahoo_many(symbols, range_: str = "5y", get=None, timeout: float = 8, workers: int = YAHOO_WORKERS,
               ttl: float = TTL):
    """({symbol: Series}, [errors]) for many symbols, in parallel, through the store.

    Every page asks for the same ``range_`` ("5y") so a symbol is fetched once for
    the whole app (BTC-USD and GC=F are on Daily Shot and 10x)."""
    syms = list(dict.fromkeys(symbols))
    got, errors = {}, []
    use_store = get is None
    if use_store:
        for sym in syms:
            hit = _store_get(("yahoo", sym, range_), ttl)
            if hit is not None:
                got[sym] = hit
    todo = [x for x in syms if x not in got]
    if todo:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
            futs = {ex.submit(fetch_yahoo_close, x, get, range_, timeout): x for x in todo}
            for f in cf.as_completed(futs):
                x = futs[f]
                try:
                    got[x] = f.result()
                    if use_store:
                        _store_put(("yahoo", x, range_), got[x])
                except Exception as e:
                    errors.append(f"{x}: {type(e).__name__}")
    return got, sorted(errors)


def parse_treasury_raw(text: str) -> pd.DataFrame:
    """home.treasury.gov daily par yield curve CSV -> DataFrame indexed by date,
    one float column per Treasury tenor label ("1 Mo", "3 Mo", ... "30 Yr")."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip() for c in df.columns]
    if "Date" not in df.columns:
        raise ValueError("Treasury CSV has no Date column")
    idx = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    out = df.drop(columns=["Date"]).apply(pd.to_numeric, errors="coerce")
    out.index = idx
    out = out[out.index.notna()].sort_index()
    out.index.name = "date"
    return out


def fetch_treasury_year(year: int, get=None, timeout: float = 8) -> pd.DataFrame:
    get = get or requests.get
    r = get(TREASURY_URL.format(year=int(year)), headers=YAHOO_UA, timeout=timeout)
    r.raise_for_status()
    return parse_treasury_raw(r.text)


def treasury_years(years, get=None, timeout: float = 8, workers: int = MAX_WORKERS, ttl: float = TTL):
    """({year: raw DataFrame}, [errors]) through the store (Daily Shot and the
    Ecoinometrics yield-curve fallback share the same yearly files)."""
    years = [int(y) for y in dict.fromkeys(years)]
    got, errors = {}, []
    use_store = get is None
    if use_store:
        for y in years:
            hit = _store_get(("treasury", y), ttl)
            if hit is not None:
                got[y] = hit
    todo = [y for y in years if y not in got]
    if todo:
        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as ex:
            futs = {ex.submit(fetch_treasury_year, y, get, timeout): y for y in todo}
            for f in cf.as_completed(futs):
                y = futs[f]
                try:
                    got[y] = f.result()
                    if use_store:
                        _store_put(("treasury", y), got[y])
                except Exception as e:
                    errors.append(f"{y}: {type(e).__name__}")
    return got, sorted(errors)


def dvol_daily(currency: str, days: int = 800) -> pd.Series:
    """Deribit DVOL daily closes (index = UTC date of the candle open), through
    ``lib.deribit`` (shared cache, rate limiter, pooled session, read-only auth).

    If Deribit refuses the call (Streamlit Cloud IPs are sometimes blocked), the
    last ~30 days come from the GitHub Actions recorder's 15-minute rows
    (``lib.snapfallback.dvol_daily``: real Deribit values, today's included) and
    the caller's committed CSV supplies the older days. Raises ``RuntimeError``
    with Deribit's real reason when neither works."""
    from lib import deribit
    end = int(time.time() * 1000)
    err = None
    try:
        df = deribit.dvol_history(currency, "1D", end - int(days) * 86_400_000, end, ttl=DVOL_TTL)
        if df is None or df.empty:
            err = f"Deribit DVOL {currency}: no rows"
    except RuntimeError as ex:
        df, err = None, str(ex)
    if err:
        try:
            from lib import snapfallback
            snap = snapfallback.dvol_daily(currency)
            # Days the committed CSV already has came straight from Deribit's own daily
            # candles; a 15-minute sample would only be a slightly staler copy of them.
            try:
                col = read_csv("vl_dvol.csv").get(f"DVOL_{currency}_UTC")
                last = col.dropna().index.max() if col is not None else None
                if last is not None and pd.notna(last):
                    newer = snap[snap.index > last]
                    snap = newer if len(newer) else snap.iloc[-1:]
            except Exception:  # noqa: BLE001 - unreadable CSV: keep every snapshot day
                pass
            return snap
        except Exception as ex2:  # noqa: BLE001
            raise RuntimeError(f"{err}; snapshot fallback failed: {str(ex2)[:120]}") from None
    idx = pd.to_datetime(df["ts"], unit="ms").dt.normalize()
    s = pd.Series(df["close"].astype(float).values, index=idx.values, name=currency)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "date"
    return s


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


_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9,
           "oct": 10, "nov": 11, "dec": 12}


def _bls_num(v) -> float:
    """A BLS cell -> float. Footnote marks ("31(c)", "-105 (B)") are dropped; "-(A)", "NA***" and blanks are
    missing (NaN), never zero."""
    m = re.match(r"\s*(-?\d[\d,]*(?:\.\d+)?)", str(v))
    return float(m.group(1).replace(",", "")) if m else float("nan")


def parse_ces_revisions(html: str) -> pd.DataFrame:
    """BLS cesnaicsrev.htm -> monthly DataFrame (month-start index) with the seasonally adjusted total nonfarm
    over-the-month change at its 1st, 2nd and 3rd estimate and BLS's published revisions (thousands):
    columns ``CES_REV_COLS``. Mean rows and not-yet-published estimates are left out / NaN."""
    rows = {}
    for t in pd.read_html(io.StringIO(html)):
        if t.shape[1] < 8:
            continue
        for r in t.itertuples(index=False):
            mon = _MONTHS.get(str(r[0]).strip().lower()[:3]) if len(str(r[0]).strip()) <= 4 else None
            try:
                year = int(float(str(r[1])))
            except ValueError:
                continue
            if mon is None or not 1979 <= year <= 2100:
                continue
            d = pd.Timestamp(year, mon, 1)
            if d not in rows:              # the page nests tables, so a month can appear twice: keep the first
                rows[d] = [_bls_num(r[i]) for i in range(2, 8)]
    if not rows:
        raise ValueError("BLS CES revisions: no monthly rows")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=list(CES_REV_COLS)).sort_index()
    df = df.dropna(how="all")
    df.index.name = "date"
    return df


def fetch_ces_revisions(get=None, timeout: float = 20) -> pd.DataFrame:
    get = get or requests.get
    r = get(BLS_CES_REV_URL, headers=BLS_UA, timeout=timeout)
    r.raise_for_status()
    return parse_ces_revisions(_content(r).decode("utf-8", errors="replace"))


def ces_revisions_frame(live: bool = True, get=None, data_dir: Path | None = None):
    """(DataFrame, source, [errors]): BLS payroll revisions, live from bls.gov when ``live`` with the committed
    ``data/bls_ces_revisions.csv`` (real earlier BLS values) for any month live does not return.
    ``source`` is "live", "live+csv", "csv" or "none"."""
    csv = read_csv(CES_REV_CSV, data_dir)
    errors = []
    lv = None
    if live:
        key = ("ces_revisions",)
        lv = _store_get(key, TTL)
        if lv is None:
            try:
                lv = fetch_ces_revisions(get)
                _store_put(key, lv)
            except Exception as ex:
                errors.append(f"BLS payroll revisions table did not answer ({type(ex).__name__}); "
                              "using the committed CSV")
    if lv is not None and len(lv):
        extra = csv[~csv.index.isin(lv.index)] if len(csv) else csv
        df = pd.concat([lv, extra]).sort_index() if len(extra) else lv
        return df, ("live+csv" if len(extra) else "live"), errors
    if len(csv):
        return csv, "csv", errors
    return pd.DataFrame(columns=list(CES_REV_COLS)).rename_axis("date"), "none", errors


# ------------------------------------------- Census: US goods imports by country
# census.gov/foreign-trade/balance/country.xlsx: monthly US trade in goods with every
# partner and area since 1985, millions of dollars, Census basis, not seasonally
# adjusted (imports IJAN..IDEC, exports EJAN..EDEC). No key. The Census API needs a
# key, so this file is the keyless route. Codes 00xx are areas and special groups
# (EU, world SA/NSA, USMCA, ...), 0015 is the world total NSA.
CENSUS_COUNTRY_URL = "https://www.census.gov/foreign-trade/balance/country.xlsx"
CENSUS_COUNTRY_CSV = "census_country_goods_imports.csv"
CENSUS_COUNTRY_START = "2020-01-01"      # committed CSV keeps this much history (the chart needs 3 years)
CENSUS_WORLD_NSA = "0015"
_CENSUS_UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}
_XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_IMPORT_MONTH_COLS = ("IJAN", "IFEB", "IMAR", "IAPR", "IMAY", "IJUN", "IJUL", "IAUG", "ISEP", "IOCT", "INOV",
                      "IDEC")


def _xlsx_col(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_rows(content: bytes) -> list[dict]:
    """First worksheet of an .xlsx -> [{column index: cell text}], standard library only
    (no openpyxl: the daily data workflow installs requests, pandas and numpy only)."""
    import xml.etree.ElementTree as ET
    z = zipfile.ZipFile(io.BytesIO(content))
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{_XLSX_NS}si"):
            strings.append("".join(t.text or "" for t in si.iter(f"{_XLSX_NS}t")))
    sheets = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))
    if not sheets:
        raise ValueError("xlsx: no worksheet")
    rows = []
    for _, el in ET.iterparse(io.BytesIO(z.read(sheets[0]))):
        if el.tag != f"{_XLSX_NS}row":
            continue
        row = {}
        for c in el.findall(f"{_XLSX_NS}c"):
            v = c.find(f"{_XLSX_NS}v")
            t = c.get("t")
            if t == "s" and v is not None:
                val = strings[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{_XLSX_NS}t"))
            else:
                val = v.text if v is not None else None
            row[_xlsx_col(c.get("r"))] = val
        rows.append(row)
        el.clear()
    return rows


def parse_census_country_imports(content: bytes) -> pd.DataFrame:
    """Census country.xlsx -> monthly US goods imports by partner (millions of dollars, Census basis, NSA),
    month-start index, columns ``"<Census country code>|<name>"``. Months not yet published are 0 in the file
    and are dropped (the world total is never 0)."""
    rows = read_xlsx_rows(content)
    if not rows:
        raise ValueError("Census country.xlsx: empty sheet")
    header = [str(rows[0].get(i) or "").strip() for i in range(max(rows[0]) + 1)]
    idx = {h: i for i, h in enumerate(header)}
    missing = [h for h in ("year", "CTY_CODE", "CTYNAME", *_IMPORT_MONTH_COLS) if h not in idx]
    if missing:
        raise ValueError(f"Census country.xlsx: missing column(s) {missing}")
    recs: dict = {}
    names: dict = {}
    for r in rows[1:]:
        try:
            year = int(float(r.get(idx["year"])))
        except (TypeError, ValueError):
            continue
        code = str(r.get(idx["CTY_CODE"]) or "").strip()
        if code.isdigit():
            code = code.zfill(4)
        if not re.fullmatch(r"\d{4}", code):
            continue
        name = str(r.get(idx["CTYNAME"]) or "").strip()
        if name:
            names[(year, code)] = name
        for m, col in enumerate(_IMPORT_MONTH_COLS, 1):
            try:
                v = float(r.get(idx[col]))
            except (TypeError, ValueError):
                v = float("nan")
            recs.setdefault(pd.Timestamp(year, m, 1), {})[code] = v
    if CENSUS_WORLD_NSA not in {c for row in recs.values() for c in row}:
        raise ValueError("Census country.xlsx: no world total (0015)")
    df = pd.DataFrame.from_dict(recs, orient="index").sort_index()
    latest_name: dict = {}
    for (_y, code), n in sorted(names.items()):
        latest_name[code] = n
    world = df[CENSUS_WORLD_NSA]
    published = world[world > 0]
    if published.empty:
        raise ValueError("Census country.xlsx: world total is empty")
    df = df.loc[:published.index.max()]
    df = df[sorted(df.columns)]
    df.columns = [f"{c}|{latest_name.get(c, c)}" for c in df.columns]
    df.index.name = "date"
    return df


def fetch_census_country_imports(get=None, timeout: float = 40) -> pd.DataFrame:
    get = get or requests.get
    r = get(CENSUS_COUNTRY_URL, headers=_CENSUS_UA, timeout=timeout)
    r.raise_for_status()
    return parse_census_country_imports(_content(r))


# ------------------------------------- BEA international investment position (18 Dec 2026)
# BEA IIP table 1.1 "U.S. Net International Investment Position at the End of the Period", the CSV behind
# BEA's interactive-data download page (no key). Quarterly end-of-quarter positions from Q4 2005, millions
# of dollars, not seasonally adjusted. FRED carries the same series (IIPUSASSQ, IIPUSLIAQ, IIPUSNETIQ) but
# lagged this release, so the page reads BEA directly. Lines 4, 12 and 1 of the table.
BEA_IIP_URL = "https://apps.bea.gov/international/bp_web/tables/CSVNEW/Iip_T1.1.csv"
BEA_IIP_CSV = "bea_iip_positions.csv"
BEA_IIP_LINES = {"4": "IIP_ASSETS", "12": "IIP_LIABILITIES", "1": "IIP_NET"}
_BEA_UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}


def parse_bea_iip(content: bytes) -> pd.DataFrame:
    """BEA IIP table 1.1 CSV -> quarterly frame (quarter-start index) with IIP_ASSETS, IIP_LIABILITIES and
    IIP_NET, millions of dollars. The quarterly block is the set of columns whose header row reads Q1..Q4."""
    import csv as _csv
    rows = list(_csv.reader(io.StringIO(content.decode("utf-8-sig", errors="replace"))))
    qi = next((i for i, r in enumerate(rows[:12])
               if sum(1 for v in r if v.strip() in ("Q1", "Q2", "Q3", "Q4")) >= 2), None)
    if qi is None or qi == 0:
        raise ValueError("BEA IIP table 1.1: quarterly header not found")
    # BEA puts the "Not seasonally adjusted" row, then the year row, then the Q1..Q4 row.
    qrow, yrow = rows[qi], rows[qi - 1]
    cols = []
    for j, v in enumerate(qrow):
        if v.strip() in ("Q1", "Q2", "Q3", "Q4") and j < len(yrow) and yrow[j].strip().isdigit():
            cols.append((j, pd.Timestamp(int(yrow[j].strip()), 3 * int(v.strip()[1]) - 2, 1)))
    out = {}
    for r in rows[qi + 1:]:
        if len(r) < 3:
            continue
        line = r[0].replace("\xa0", "").strip()
        if line in BEA_IIP_LINES and BEA_IIP_LINES[line] not in out:
            vals = {}
            for j, d in cols:
                try:
                    vals[d] = float(str(r[j]).replace(",", "").strip())
                except (ValueError, IndexError):
                    continue          # n.a. or blank stays missing
            out[BEA_IIP_LINES[line]] = pd.Series(vals, dtype=float)
    if len(out) != len(BEA_IIP_LINES):
        raise ValueError(f"BEA IIP table 1.1: missing lines {sorted(set(BEA_IIP_LINES.values()) - set(out))}")
    df = pd.DataFrame(out).sort_index()
    df.index.name = "date"
    return df.dropna(how="all")


def fetch_bea_iip(get=None, timeout: float = 40) -> pd.DataFrame:
    get = get or requests.get
    r = get(BEA_IIP_URL, headers=_BEA_UA, timeout=timeout)
    r.raise_for_status()
    return parse_bea_iip(_content(r))


def bea_iip_frame(live: bool = True, get=None, data_dir: Path | None = None):
    """(DataFrame, source, [errors]): US IIP assets, liabilities and net position, live from BEA's IIP table
    1.1 CSV when ``live``, else the committed ``data/bea_iip_positions.csv`` (real earlier BEA values).
    ``source`` is "live", "csv" or "none"."""
    csv = read_csv(BEA_IIP_CSV, data_dir)
    errors = []
    lv = None
    if live:
        key = ("bea_iip",)
        lv = _store_get(key, TTL)
        if lv is None:
            try:
                lv = fetch_bea_iip(get)
                _store_put(key, lv)
            except Exception as ex:
                errors.append(f"BEA international investment position table did not answer ({type(ex).__name__}); "
                              "using the committed CSV")
    if lv is not None and len(lv):
        return lv, "live", errors
    if len(csv):
        return csv, "csv", errors
    return pd.DataFrame().rename_axis("date"), "none", errors


def census_country_imports_frame(live: bool = True, get=None, data_dir: Path | None = None):
    """(DataFrame, source, [errors]): monthly US goods imports by partner, live from the Census country.xlsx
    when ``live`` (whole history, which replaces the committed copy), else the committed
    ``data/census_country_goods_imports.csv`` (real earlier Census values).
    ``source`` is "live", "csv" or "none"."""
    csv = read_csv(CENSUS_COUNTRY_CSV, data_dir)
    errors = []
    lv = None
    if live:
        key = ("census_country_imports",)
        lv = _store_get(key, TTL)
        if lv is None:
            try:
                lv = fetch_census_country_imports(get)
                _store_put(key, lv)
            except Exception as ex:
                errors.append(f"Census country trade file did not answer ({type(ex).__name__}); "
                              "using the committed CSV")
    if lv is not None and len(lv):
        return lv, "live", errors
    if len(csv):
        return csv, "csv", errors
    return pd.DataFrame().rename_axis("date"), "none", errors


# ------------------------------------------------------------ cached (1 h)
@st.cache_data(ttl=TTL, max_entries=64, show_spinner=False)
def fred_series(sid: str) -> pd.Series:
    """One FRED series (live only; raises on failure)."""
    got, errors = fred_many([sid])
    if sid not in got:
        raise RuntimeError(f"FRED {sid}: {'; '.join(errors) or 'no rows'}")
    return got[sid]


@st.cache_data(ttl=TTL, max_entries=16, show_spinner=False)
def fred_frame(ids, fallback_csv: str | None = None, live: bool = True, extra_csv_cols: tuple = ()):
    """(DataFrame, {id: source}, [errors]) for ``ids``: live FRED (batched, shared
    store) when ``live``, with ``fallback_csv`` (a wide CSV under ``data/`` of real
    earlier FRED values) filling whatever live does not return. No Streamlit calls."""
    ids = tuple(ids)
    live_cols, errors = fred_many(ids) if live else ({}, [])
    csv = read_csv(fallback_csv) if fallback_csv else pd.DataFrame().rename_axis("date")
    df, source = merge_live_csv(live_cols, csv, ids)
    for col in extra_csv_cols:          # non-FRED columns kept in the same committed CSV (e.g. MAS SGS 10-year)
        if col in csv.columns and col not in df.columns:
            df = df.join(csv[[col]], how="outer").sort_index()
            source[col] = "csv"
    if not live_cols and errors:
        errors = ["FRED unreachable (charts use the committed CSV)"]
    elif errors:
        errors = [f"FRED: {len(errors)} of {len(ids)} series failed live"]
    return df, source, errors


def fred_series_many(ids: tuple, fallback_csv: str | None = None):
    """(DataFrame, {id: source}, [errors]) for ``ids`` (a tuple, so it hashes).

    ``fallback_csv`` names a wide CSV under ``data/`` (date + one column per id) of
    real earlier FRED values for whatever live does not return.
    """
    return fred_frame(ids, fallback_csv)


@st.cache_data(ttl=TTL, max_entries=64, show_spinner=False)
def yahoo_close(symbol: str) -> pd.Series:
    got, errors = yahoo_many([symbol])
    if symbol not in got:
        raise RuntimeError(f"Yahoo {symbol}: {'; '.join(errors) or 'no rows'}")
    return got[symbol]


@st.cache_data(ttl=TTL, max_entries=4, show_spinner=False)
def kalshi_fed_events() -> list[dict]:
    return fetch_kalshi_fed_events()


def clear_cache() -> None:
    """Drop every hub cache: the Streamlit wrappers, the series store and finished
    top-up jobs (a running job's result is discarded when it lands)."""
    for fn in (fred_series, fred_series_many, yahoo_close, kalshi_fed_events):
        try:
            fn.clear()
        except Exception:
            pass
    store_clear()
    clear_jobs()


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


# ------------------------------------------------ background live top-up jobs
FAIL_RETRY_S = 300.0      # after a failed job, wait before trying live again
_JOBS: dict = globals().setdefault("_JOBS", {})
_JOBS_LOCK: threading.Lock = globals().setdefault("_JOBS_LOCK", threading.Lock())
_JOB_GEN: list = globals().setdefault("_JOB_GEN", [0])
_JOBS_MAX_ENTRIES = 16
_JOBS_MAX_LIVE_PAYLOADS = 4
_LIBC_TRIM: list = globals().setdefault("_LIBC_TRIM", [])


def _release_page_data(page_globals: dict) -> None:
    """Remove large data objects from a finished page's namespace."""
    import sys
    import types

    # Don't load Plotly in lean refresh jobs just to clean up memory.
    data_types: tuple = (pd.DataFrame, pd.Series, pd.Index)
    np = sys.modules.get("numpy")
    if np is not None:
        data_types += (np.ndarray,)
    plotly_types = sys.modules.get("plotly.basedatatypes")
    if plotly_types is not None:
        data_types += (plotly_types.BaseFigure,)
    protected = (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType,
                 types.MethodType, types.BuiltinMethodType)

    if not isinstance(page_globals, dict):
        return

    namespaces = [page_globals]
    seen = {id(page_globals)}

    def consider(fn, file, name) -> None:
        for _ in range(8):
            if isinstance(fn, types.FunctionType):
                original = fn.__globals__
                if (id(original) not in seen and original.get("__file__") == file
                        and original.get("__name__") == name):
                    seen.add(id(original))
                    namespaces.append(original)
            attrs = getattr(fn, "__dict__", None)
            if not isinstance(attrs, dict) or "__wrapped__" not in attrs:
                break
            fn = attrs["__wrapped__"]

    # runpy.run_path returns a shallow copy. Functions defined by the script
    # still reference its original namespace, so clear that namespace too.
    try:
        file = page_globals.get("__file__")
        name = page_globals.get("__name__")
        if isinstance(file, str) and Path(file).parent.name == "page_sections":
            for value in list(dict.values(page_globals)):
                try:
                    if isinstance(value, types.ModuleType):
                        continue
                    if isinstance(value, type):
                        for member in list(vars(value).values()):
                            if isinstance(member, (staticmethod, classmethod)):
                                member = member.__func__
                            if isinstance(member, types.FunctionType):
                                consider(member, file, name)
                    elif isinstance(value, types.FunctionType):
                        consider(value, file, name)
                    else:
                        attrs = getattr(value, "__dict__", None)
                        if isinstance(attrs, dict) and "__wrapped__" in attrs:
                            consider(value, file, name)
                except Exception:
                    continue
    except Exception:
        pass

    for ns in namespaces:
        try:
            for key, value in list(dict.items(ns)):
                try:
                    if not isinstance(key, str) or key.startswith("__"):
                        continue
                    if isinstance(value, protected):
                        continue
                    drop = isinstance(value, data_types)
                    if not drop:
                        if isinstance(value, dict):
                            items = dict.values(value)
                        elif isinstance(value, (list, tuple)):
                            items = value
                        else:
                            items = ()
                        drop = any(isinstance(item, data_types) for item in items)
                    if drop:
                        del ns[key]
                except Exception:
                    continue
        except Exception:
            continue


def reclaim_memory(page_globals: dict | None = None) -> bool:
    """Collect cyclic garbage and return freed Linux glibc heap arenas to the OS.

    Multi-threaded background top-ups and Plotly chart renders leave fragmented
    glibc per-thread malloc arenas in RSS on Linux containers (~1 GB Streamlit
    Cloud limit). Best-effort and safe to call on any platform.
    """
    if page_globals is not None:
        try:
            _release_page_data(page_globals)
        except Exception:   # noqa: BLE001
            pass
    gc.collect()
    try:
        if not _LIBC_TRIM:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
            _LIBC_TRIM.append(libc.malloc_trim)
        return bool(_LIBC_TRIM[0](0))
    except Exception:
        return False


def _prune_stale_jobs_locked(now: float) -> None:
    """Drop expired and least-recently-used idle job payloads so pages don't pin DataFrames forever."""
    for jname in list(_JOBS):
        j = _JOBS.get(jname) or {}
        if j.get("running"):
            continue
        ok_at = j.get("ok_at", 0)
        if j.get("value") is not None and now - ok_at >= 2 * TTL:
            j["value"] = None
    # Keep at most _JOBS_MAX_LIVE_PAYLOADS idle jobs holding live DataFrame payloads (LRU).
    live_idle = sorted(
        (n for n, j in _JOBS.items() if not j.get("running") and j.get("value") is not None),
        key=lambda n: (_JOBS[n].get("last_used") or _JOBS[n].get("ok_at") or _JOBS[n].get("finished") or 0),
    )
    for n in live_idle[:max(0, len(live_idle) - _JOBS_MAX_LIVE_PAYLOADS)]:
        _JOBS[n]["value"] = None
    if len(_JOBS) > _JOBS_MAX_ENTRIES:
        idle = sorted(
            (n for n, j in _JOBS.items() if not j.get("running")),
            key=lambda n: (_JOBS[n].get("last_used") or _JOBS[n].get("ok_at") or _JOBS[n].get("finished") or 0),
        )
        for n in idle[:max(0, len(_JOBS) - _JOBS_MAX_ENTRIES)]:
            _JOBS.pop(n, None)


def clear_jobs(names=None) -> None:
    with _JOBS_LOCK:
        if names is None:
            _JOBS.clear()
            _JOB_GEN[0] += 1
        else:
            for n in names:
                _JOBS.pop(n, None)


def job_info(name: str) -> dict:
    with _JOBS_LOCK:
        return dict(_JOBS.get(name) or {})


def job_running(name: str) -> bool:
    return bool(job_info(name).get("running"))


def _run_job(name: str, fn, gen: int) -> None:
    t0 = time.time()
    try:
        value, error = fn(), None
    except Exception as e:   # noqa: BLE001 - recorded and shown, never raised into a page
        value, error = None, f"{type(e).__name__}: {e}"
    with _JOBS_LOCK:
        if _JOB_GEN[0] != gen:
            return            # caches were cleared while this ran; drop it
        job = _JOBS.setdefault(name, {})
        job.update(running=False, finished=time.time(), seconds=time.time() - t0, error=error)
        if error is None:
            now_done = time.time()
            job["value"], job["ok_at"], job["last_used"] = value, now_done, now_done
        _prune_stale_jobs_locked(time.time())
    reclaim_memory()


def topup(name: str, fn, ttl: float = TTL, wait: bool = False):
    """CSV-first live top-up. -> (value or None, state).

    state: "fresh" (live value younger than ``ttl``), "running" / "started"
    (a background fetch is in flight; ``value`` is the previous live value or
    None), "failed" (last attempt failed less than ``FAIL_RETRY_S`` ago).
    ``fn`` must not call Streamlit (it runs in a plain thread). ``wait=True``
    runs it in the foreground and returns its result ("fresh" or "failed").
    """
    now = time.time()
    with _JOBS_LOCK:
        job = _JOBS.get(name) or {}
        value = job.get("value")
        if value is not None and now - job.get("ok_at", 0) < ttl:
            job["last_used"] = now
            return value, "fresh"
        if job.get("running") and not wait:
            return value, "running"
        if (not wait and job.get("error") and job.get("finished")
                and now - job["finished"] < FAIL_RETRY_S):
            return value, "failed"
        gen = _JOB_GEN[0]
        if not job.get("running"):
            _JOBS[name] = {**job, "running": True, "started": now}
            start_thread = True
        else:
            start_thread = False
    if wait:
        if start_thread:
            _run_job(name, fn, gen)
        else:
            while job_running(name):
                time.sleep(0.2)
        job = job_info(name)
        return job.get("value"), ("fresh" if job.get("error") is None and job.get("value") is not None else "failed")
    if start_thread:
        threading.Thread(target=_run_job, args=(name, fn, gen), daemon=True, name=f"topup-{name}").start()
    return value, "started"


def autorefresh_when_ready(name: str, every: float = 2.0,
                           label: str = "Fetching live data in the background; the page updates by itself "
                                        "when it is in.") -> None:
    """Small fragment that reruns the whole page once job ``name`` finishes."""
    @st.fragment(run_every=every)
    def _watch():
        if job_running(name):
            st.caption(f"⏳ {label}")
        else:
            st.rerun()

    _watch()


def as_of_text(df_or_series, *, exclude_cols=(), max_date=None) -> str | None:
    """Latest date with data in a frame / series, as '28 Nov 2026', for captions.

    exclude_cols drops forward-carried schedule series (e.g. FRED IORB) and max_date
    avoids reporting future calendar dates.
    """
    try:
        obj = df_or_series
        if isinstance(obj, pd.DataFrame):
            if exclude_cols:
                obj = obj.drop(columns=list(exclude_cols), errors="ignore")
            idx = obj.dropna(how="all").index
        else:
            idx = obj.dropna().index
        if max_date is not None and len(idx):
            cap = pd.Timestamp(max_date)
            if cap.tzinfo is not None:
                cap = cap.tz_localize(None)
            idx = idx[pd.DatetimeIndex(idx) <= cap]
        return f"{pd.Timestamp(idx.max()):%d %b %Y}" if len(idx) else None
    except Exception:
        return None
