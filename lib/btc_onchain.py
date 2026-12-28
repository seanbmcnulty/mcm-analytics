"""Bitcoin on-chain: realized profit and loss as a share of realized cap (13 Dec 2026).

Sean asked for a "Realized Profit/Loss" chart on MCM Macro Charts and chose the
free 4-year live version. Data (nothing is committed to the repo):

* CoinMetrics Community API (free, full history from 2010): ``PriceUSD``,
  ``CapMVRVCur`` and ``CapMrktCurUSD``. Realized cap = market cap / MVRV and
  realized price = price / MVRV (realized cap per coin). Fetched in full so the
  all-time-high markers are right even though the chart only shows 4 years.
* BGeometrics (bitcoin-data.com/v1, free tier): ``realized-profit`` and
  ``realized-loss`` in USD per day. The free tier returns only the last 4 years
  and allows 10 requests an hour and 15 a day per IP, and its terms forbid
  redistributing the raw data, so it is fetched live (two calls), kept in
  memory only and never written to a file. ``realized-loss`` arrives negative;
  we plot its absolute value. Both are divided by realized cap.

The in-memory BGeometrics store (``_BG``) lives in module globals so it
survives importlib.reload and the app-wide "Refresh data" button: a refresh
click must not spend the daily quota. After a 429 the module also backs off
for an hour without calling out again.
"""
from __future__ import annotations

import threading
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_METRICS = ("PriceUSD", "CapMVRVCur", "CapMrktCurUSD")
CM_START = "2010-07-18"
BG_URL = "https://bitcoin-data.com/v1/{metric}"
BG_METRICS = {"profit": ("realized-profit", "realizedProfit"), "loss": ("realized-loss", "realizedLoss")}
BG_TTL = 6 * 3600.0          # BGeometrics: refetch at most every 6 hours
BG_BACKOFF = 3600.0          # after a 429, do not call out again for an hour
BG_WINDOW_DAYS = 1461        # the free tier's 4 years
HALVINGS = (("Halving 1", "2012-11-28"), ("Halving 2", "2016-07-09"),
            ("Halving 3", "2020-05-11"), ("Halving 4", "2024-04-20"))
REF_LEVEL = 0.003            # 0.3% of realized cap: where capitulation spikes have clustered
UA = {"User-Agent": "mcm-analytics/1.0 (seanbmcnulty@gmail.com)"}


class RateLimited(RuntimeError):
    """BGeometrics answered 429 (hourly or daily free-tier cap)."""


# ------------------------------------------------------------ in-memory store
_BG: dict = globals().setdefault("_BG", {})
_BG_LOCK: threading.Lock = globals().setdefault("_BG_LOCK", threading.Lock())


def bg_state() -> dict:
    with _BG_LOCK:
        return dict(_BG)


def bg_reset() -> None:
    """Forget the stored BGeometrics data and back-off (tests)."""
    with _BG_LOCK:
        _BG.clear()


# ------------------------------------------------------------------ CoinMetrics
def parse_coinmetrics(rows: list) -> pd.DataFrame:
    """CoinMetrics ``data`` rows -> DataFrame indexed by date: price, mvrv, mcap, realized_cap, realized_price."""
    if not rows:
        return pd.DataFrame(columns=["price", "mvrv", "mcap", "realized_cap", "realized_price"],
                            index=pd.DatetimeIndex([], name="date"))
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    out = pd.DataFrame({
        "price": pd.to_numeric(df.get("PriceUSD"), errors="coerce"),
        "mvrv": pd.to_numeric(df.get("CapMVRVCur"), errors="coerce"),
        "mcap": pd.to_numeric(df.get("CapMrktCurUSD"), errors="coerce"),
    })
    out.index = pd.DatetimeIndex(idx, name="date")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out.loc[out["mvrv"] <= 0, "mvrv"] = np.nan
    out["realized_cap"] = out["mcap"] / out["mvrv"]
    out["realized_price"] = out["price"] / out["mvrv"]
    return out


def fetch_coinmetrics(get=None, timeout: float = 30, start: str = CM_START) -> pd.DataFrame:
    get = get or requests.get
    params = {"assets": "btc", "metrics": ",".join(CM_METRICS), "frequency": "1d",
              "start_time": start, "page_size": 10000}
    rows, url, n = [], CM_URL, 0
    while url and n < 10:
        r = get(url, params=params if n == 0 else None, timeout=timeout, headers=UA)
        r.raise_for_status()
        body = r.json()
        rows += body.get("data") or []
        url, n = body.get("next_page_url"), n + 1
    df = parse_coinmetrics(rows)
    if df.empty:
        raise RuntimeError("CoinMetrics returned no Bitcoin rows")
    return df


# ------------------------------------------------------------------ BGeometrics
def parse_bgeometrics(rows, field: str) -> pd.Series:
    """BGeometrics rows ``[{"d": "2026-12-12", field: x}, ...]`` -> float Series by date (sign kept)."""
    if not isinstance(rows, list):
        raise ValueError(f"BGeometrics: expected a list of rows, got {str(rows)[:120]}")
    vals = {}
    for row in rows:
        if not isinstance(row, dict) or "d" not in row or row.get(field) is None:
            continue
        vals[pd.Timestamp(row["d"])] = float(row[field])
    if not vals:
        raise ValueError(f"BGeometrics: no {field} rows")
    return pd.Series(vals, name=field, dtype=float).sort_index().rename_axis("date")


def fetch_bgeometrics(kind: str, get=None, timeout: float = 30, today: date | None = None) -> pd.Series:
    """One BGeometrics metric ('profit' or 'loss') over the free 4-year window, USD per day."""
    get = get or requests.get
    slug, field = BG_METRICS[kind]
    today = today or date.today()
    params = {"startday": (today - timedelta(days=BG_WINDOW_DAYS)).isoformat(), "endday": today.isoformat()}
    r = get(BG_URL.format(metric=slug), params=params, timeout=timeout, headers=UA)
    if r.status_code == 429:
        raise RateLimited(f"BGeometrics {slug}: 429, free-tier limit (10 per hour, 15 per day) reached")
    r.raise_for_status()
    return parse_bgeometrics(r.json(), field)


def load_bgeometrics(get=None, now: float | None = None, ttl: float = BG_TTL, today: date | None = None) -> dict:
    """{"profit": Series, "loss": Series, "fetched": epoch} from the memory store, or fetched (2 calls).

    A fresh store answers without any request, whatever clears other caches. After a
    429 it backs off for ``BG_BACKOFF`` seconds; while backing off, or after any other
    failure, it returns the stale store if there is one and raises otherwise.
    """
    now = time.time() if now is None else now
    with _BG_LOCK:
        have = _BG.get("data")
        if have and now - have["fetched"] < ttl:
            return have
        wait = _BG.get("blocked_until", 0) - now
    if wait > 0:
        if have:
            return have
        raise RateLimited(f"BGeometrics limit reached; not retrying for another {int(wait // 60) + 1} min")
    try:
        profit = fetch_bgeometrics("profit", get=get, today=today)
        loss = fetch_bgeometrics("loss", get=get, today=today)
    except RateLimited:
        with _BG_LOCK:
            _BG["blocked_until"] = now + BG_BACKOFF
        if have:
            return have
        raise
    except Exception:
        if have:
            return have
        raise
    data = {"profit": profit, "loss": loss, "fetched": now}
    with _BG_LOCK:
        _BG["data"] = data
        _BG.pop("blocked_until", None)
    return data


# ------------------------------------------------------------------ the frame
def build_frame(cm: pd.DataFrame, profit: pd.Series | None, loss: pd.Series | None,
                window_days: int = BG_WINDOW_DAYS) -> pd.DataFrame:
    """Chart frame by date: price, realized_price, ath (bool), and when profit and loss are given
    profit_pct, loss_pct (both positive shares of realized cap) and loss_gt_profit.

    All-time-high flags come from the full CoinMetrics history before the window is cut.
    Without BGeometrics data the window is the last ``window_days`` of CoinMetrics.
    """
    if cm is None or cm.empty:
        raise ValueError("no CoinMetrics data")
    cm = cm.sort_index()
    price = cm["price"].dropna()
    ath = price.eq(price.cummax()) & (price > price.cummax().shift(1).fillna(0))
    df = pd.DataFrame({"price": cm["price"], "realized_price": cm["realized_price"],
                       "realized_cap": cm["realized_cap"]})
    df["ath"] = ath.reindex(df.index).fillna(False).astype(bool)
    if profit is not None and loss is not None:
        pl = pd.concat({"profit": profit.astype(float), "loss": loss.astype(float).abs()}, axis=1).dropna()   # both on the day
        df = df.join(pl, how="inner")
        df = df[df["realized_cap"] > 0]
        # A day with exactly zero profit and zero loss is a gap in the feed (BGeometrics
        # shows it for 16-17 Feb 2026), not a day nobody moved a coin: leave it blank.
        gap = (df["profit"] == 0) & (df["loss"] == 0)
        df.loc[gap, ["profit", "loss"]] = np.nan
        df["profit_pct"] = df["profit"] / df["realized_cap"]
        df["loss_pct"] = df["loss"] / df["realized_cap"]
        df["loss_gt_profit"] = df["loss"] > df["profit"]      # False where blank
        df = df.dropna(subset=["price"])
    else:
        df = df.dropna(subset=["price"])
        df = df[df.index > df.index[-1] - pd.Timedelta(days=window_days)]
    df.index.name = "date"
    return df


def frame_stats(df: pd.DataFrame) -> dict:
    last = df.iloc[-1]
    st = {"first": df.index[0], "last": df.index[-1], "n": len(df), "price": float(last["price"]),
          "realized_price": float(last["realized_price"]) if pd.notna(last["realized_price"]) else None,
          "ath_days": int(df["ath"].sum()), "has_pl": "loss_pct" in df}
    if st["has_pl"]:
        pl = df.dropna(subset=["loss_pct", "profit_pct"])
        lp = pl.iloc[-1]
        st.update(pl_date=pl.index[-1], loss_pct=float(lp["loss_pct"]), profit_pct=float(lp["profit_pct"]),
                  loss_gt_profit_days=int(df["loss_gt_profit"].sum()),
                  peak_loss_pct=float(pl["loss_pct"].max()), peak_loss_date=pl["loss_pct"].idxmax(),
                  above_ref_days=int((pl["loss_pct"] > REF_LEVEL).sum()),
                  gap_days=list(df.index[df["loss_pct"].isna()]))
    return st


# =========================================================== extended on-chain set (17 Dec 2026)
# Sean approved the Bitcoin On-Chain shortlist on 17 Dec 2026: MVRV & MVRV Z-score (with NUPL),
# Puell Multiple, exchange supply & 30-day net flow, hashrate / Hash Ribbons / difficulty, plus the
# optional BGeometrics holder-cohort charts. CoinMetrics Community data is committed as
# data/btc_onchain_coinmetrics.csv (free Community data, fine to keep in the repo) so a cold load draws
# every CoinMetrics chart at once; the live fetch tops it up in the background. BGeometrics stays
# live-only and in memory: nothing from it is ever written to disk or committed.
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CM_CSV = "btc_onchain_coinmetrics.csv"
CM_WIDE_METRICS = ("PriceUSD", "CapMVRVCur", "CapMrktCurUSD", "SplyCur", "HashRate", "IssTotUSD",
                   "SplyExNtv", "FlowInExNtv", "FlowOutExNtv",
                   # 28 Dec 2026: active addresses and fees / issuance in BTC (fee share of miner revenue)
                   "AdrActCnt", "FeeTotNtv", "IssTotNtv")
CM_WIDE_START = "2009-01-03"
CM_CORE = ("PriceUSD", "CapMVRVCur", "CapMrktCurUSD", "SplyCur")   # published a day later than the rest
MEMPOOL_ADJ_URL = "https://mempool.space/api/v1/mining/difficulty-adjustments/all"
MEMPOOL_NEXT_URL = "https://mempool.space/api/v1/difficulty-adjustment"


def parse_coinmetrics_wide(rows: list) -> pd.DataFrame:
    """CoinMetrics data rows -> DataFrame indexed by date with the CM_WIDE_METRICS columns (floats, NaN if absent)."""
    cols = list(CM_WIDE_METRICS)
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"), dtype=float)
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    out = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan for c in cols})
    out.index = pd.DatetimeIndex(idx, name="date")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.astype(float)


def drop_partial_days(df: pd.DataFrame, today=None) -> pd.DataFrame:
    """Drop trailing rows that are not a finished CoinMetrics day.

    CoinMetrics publishes PriceUSD, HashRate, issuance and the exchange series for the latest
    finished day about a day before MVRV, market cap and supply, so the newest row can carry a
    price but NaN CapMVRVCur / CapMrktCurUSD / SplyCur. Any row dated today (UTC, still running)
    or later is dropped too. Only trailing rows go: an old gap inside the history is kept.
    """
    if df is None or df.empty:
        return df
    out = df.sort_index()
    today = pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    while len(out) and out.index[-1] >= today:
        out = out.iloc[:-1]
    core = [c for c in CM_CORE if c in out.columns]
    while len(out) and out[core].iloc[-1].isna().any():
        out = out.iloc[:-1]
    return out


def fetch_coinmetrics_wide(get=None, timeout: float = 30, start: str = CM_WIDE_START, today=None) -> pd.DataFrame:
    """All free CoinMetrics series the page uses, finished days only."""
    get = get or requests.get
    params = {"assets": "btc", "metrics": ",".join(CM_WIDE_METRICS), "frequency": "1d",
              "start_time": start, "page_size": 10000}
    rows, url, n = [], CM_URL, 0
    while url and n < 10:
        r = get(url, params=params if n == 0 else None, timeout=timeout, headers=UA)
        r.raise_for_status()
        body = r.json()
        rows += body.get("data") or []
        url, n = body.get("next_page_url"), n + 1
    df = drop_partial_days(parse_coinmetrics_wide(rows), today=today)
    if df is None or df.empty or df["PriceUSD"].dropna().empty:
        raise RuntimeError("CoinMetrics returned no finished Bitcoin rows")
    return df


def read_coinmetrics_csv(data_dir: Path | None = None, today=None) -> pd.DataFrame | None:
    """The committed CoinMetrics CSV (partial days dropped again, in case), or None if missing/unreadable."""
    path = Path(data_dir or DATA_DIR) / CM_CSV
    try:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    except Exception:
        return None
    for c in CM_WIDE_METRICS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[list(CM_WIDE_METRICS)].apply(pd.to_numeric, errors="coerce").astype(float)
    df.index = pd.DatetimeIndex(df.index, name="date")
    df = drop_partial_days(df[~df.index.duplicated(keep="last")].sort_index(), today=today)
    return df if len(df) else None


def merge_coinmetrics(csv: pd.DataFrame | None, live: pd.DataFrame | None, today=None) -> pd.DataFrame | None:
    """Committed values topped up with live ones (live wins on a shared date and cell)."""
    parts = [p for p in (csv, live) if p is not None and len(p)]
    if not parts:
        return None
    if len(parts) == 1:
        return drop_partial_days(parts[0].copy(), today=today)
    out = live.combine_first(csv).sort_index()
    return drop_partial_days(out, today=today)


def write_coinmetrics_csv(data_dir: Path | None = None, get=None, today=None) -> dict:
    """Refresh data/btc_onchain_coinmetrics.csv from live CoinMetrics (finished days only). CoinMetrics data only."""
    df = fetch_coinmetrics_wide(get=get, today=today)
    path = Path(data_dir or DATA_DIR) / CM_CSV
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "date"
    out.to_csv(path, float_format="%.8g")
    return {"file": str(path), "rows": len(df), "first": df.index[0], "last": df.index[-1]}


def coinmetrics_for_realized_pl(wide: pd.DataFrame) -> pd.DataFrame:
    """Wide CoinMetrics frame -> the price / mvrv / mcap / realized_cap / realized_price frame the
    realized profit and loss chart uses (same shape as parse_coinmetrics)."""
    out = pd.DataFrame({"price": wide["PriceUSD"], "mvrv": wide["CapMVRVCur"], "mcap": wide["CapMrktCurUSD"]})
    out = out.dropna(subset=["price"])
    out.loc[out["mvrv"] <= 0, "mvrv"] = np.nan
    out["realized_cap"] = out["mcap"] / out["mvrv"]
    out["realized_price"] = out["price"] / out["mvrv"]
    out.index.name = "date"
    return out


# ------------------------------------------------------------------ derived metrics
def mvrv_frame(cm: pd.DataFrame) -> pd.DataFrame:
    """price, mvrv, realized_cap, realized_price, mvrv_z, nupl from 2010-07-18.

    realized cap = market cap / MVRV; MVRV Z-score = (market cap - realized cap) / expanding std of
    market cap (population std, as the original definition); NUPL = 1 - 1 / MVRV.
    """
    df = pd.DataFrame({"price": cm["PriceUSD"], "mvrv": cm["CapMVRVCur"], "mcap": cm["CapMrktCurUSD"]})
    df = df.dropna(subset=["price", "mvrv", "mcap"])
    df = df[df["mvrv"] > 0]
    df["realized_cap"] = df["mcap"] / df["mvrv"]
    df["realized_price"] = df["price"] / df["mvrv"]
    sd = df["mcap"].expanding(min_periods=30).std(ddof=0)
    df["mvrv_z"] = (df["mcap"] - df["realized_cap"]) / sd.where(sd > 0)
    df["nupl"] = 1.0 - 1.0 / df["mvrv"]
    return df


def puell_frame(cm: pd.DataFrame, window: int = 365) -> pd.DataFrame:
    """price, issuance_usd, puell = daily issuance in USD / its trailing window-day mean."""
    df = pd.DataFrame({"price": cm["PriceUSD"], "issuance_usd": cm["IssTotUSD"]}).dropna(subset=["issuance_usd"])
    ma = df["issuance_usd"].rolling(window, min_periods=window).mean()
    df["puell"] = df["issuance_usd"] / ma.where(ma > 0)
    return df.dropna(subset=["puell"])


def exchange_frame(cm: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """exchange_btc (SplyExNtv), exchange_share of circulating supply, net_flow (in - out), net_flow_30d (rolling sum)."""
    df = pd.DataFrame({"exchange_btc": cm["SplyExNtv"], "supply": cm["SplyCur"],
                       "flow_in": cm["FlowInExNtv"], "flow_out": cm["FlowOutExNtv"], "price": cm["PriceUSD"]})
    df = df.dropna(subset=["exchange_btc"])
    df["exchange_share"] = df["exchange_btc"] / df["supply"].where(df["supply"] > 0)
    net = df["flow_in"] - df["flow_out"]
    df["net_flow"] = net
    df["net_flow_30d"] = net.rolling(window, min_periods=window).sum()
    return df


def hashrate_frame(cm: pd.DataFrame) -> pd.DataFrame:
    """hashrate (EH/s; CoinMetrics reports TH/s), 30d and 60d means, ribbon = capitulation while 30d < 60d."""
    h = cm["HashRate"].dropna() / 1e6
    df = pd.DataFrame({"hashrate": h})
    df["ma30"] = h.rolling(30, min_periods=30).mean()
    df["ma60"] = h.rolling(60, min_periods=60).mean()
    df["capitulation"] = (df["ma30"] < df["ma60"]) & df["ma60"].notna()
    prev = df["capitulation"].shift(1, fill_value=False)
    df["recovery"] = prev & ~df["capitulation"] & df["ma60"].notna()   # 30d crosses back above 60d
    return df


# ------------------------------------------------------------------ mempool.space difficulty
def parse_difficulty_adjustments(rows) -> pd.DataFrame:
    """mempool.space /mining/difficulty-adjustments/all rows [time, height, difficulty, change]
    (newest first) -> DataFrame by date: height, difficulty, change (fraction, e.g. -0.0718)."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("mempool.space: no difficulty adjustments")
    recs = []
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) < 4:
            continue
        try:
            recs.append((pd.Timestamp(int(r[0]), unit="s").normalize(), int(r[1]), float(r[2]), float(r[3]) - 1.0))
        except (TypeError, ValueError):
            continue
    if not recs:
        raise ValueError("mempool.space: no usable difficulty rows")
    df = pd.DataFrame(recs, columns=["date", "height", "difficulty", "change"]).set_index("date").sort_index()
    return df[~df.index.duplicated(keep="last")]


def parse_next_adjustment(body) -> dict:
    """mempool.space /difficulty-adjustment -> estimated change (fraction), progress, ETA, blocks left."""
    if not isinstance(body, dict) or body.get("difficultyChange") is None:
        raise ValueError("mempool.space: no difficulty adjustment estimate")
    eta = body.get("estimatedRetargetDate")
    return {"change": float(body["difficultyChange"]) / 100.0,
            "progress": float(body.get("progressPercent") or 0.0) / 100.0,
            "eta": pd.Timestamp(int(eta), unit="ms") if eta else None,
            "remaining_blocks": int(body.get("remainingBlocks") or 0),
            "previous_change": (float(body["previousRetarget"]) / 100.0
                                if body.get("previousRetarget") is not None else None)}


def fetch_mempool_difficulty(get=None, timeout: float = 30) -> dict:
    """{"adjustments": DataFrame, "next": dict or None}. Raises only if the history itself fails."""
    get = get or requests.get
    r = get(MEMPOOL_ADJ_URL, timeout=timeout, headers=UA)
    r.raise_for_status()
    adj = parse_difficulty_adjustments(r.json())
    nxt = None
    try:
        r2 = get(MEMPOOL_NEXT_URL, timeout=timeout, headers=UA)
        r2.raise_for_status()
        nxt = parse_next_adjustment(r2.json())
    except Exception:
        nxt = None
    return {"adjustments": adj, "next": nxt}


# ------------------------------------------------------------------ BGeometrics: one shared daily job
# Free tier: 10 requests an hour, 15 a day per IP. The realized profit and loss chart needs 2
# (realized-profit, realized-loss); the holder-cohort charts add 7 (sth/lth realized price, SOPR,
# STH-SOPR, LTH-SOPR, supply in profit, supply in loss) = 9 per run, once every 24 hours.
BG_ALL_TTL = 24 * 3600.0
BG_SERIES = {
    "profit": ("realized-profit", "realizedProfit"),
    "loss": ("realized-loss", "realizedLoss"),
    "sth_rp": ("sth-realized-price", "sthRealizedPrice"),
    "lth_rp": ("lth-realized-price", "lthRealizedPrice"),
    "sopr": ("sopr", "sopr"),
    "sth_sopr": ("sth-sopr", "sthSopr"),
    "lth_sopr": ("lth-sopr", "lthSopr"),
    "supply_profit": ("supply-profit", "supplyProfitBtc"),
    "supply_loss": ("supply-loss", "supplyLossBtc"),
}
BG_COHORT_KEYS = ("sth_rp", "lth_rp", "sopr", "sth_sopr", "lth_sopr", "supply_profit", "supply_loss")


def _fetch_bg_series(key: str, get, timeout: float, today: date) -> pd.Series:
    slug, field = BG_SERIES[key]
    params = {"startday": (today - timedelta(days=BG_WINDOW_DAYS)).isoformat(), "endday": today.isoformat()}
    r = get(BG_URL.format(metric=slug), params=params, timeout=timeout, headers=UA)
    if r.status_code == 429:
        raise RateLimited(f"BGeometrics {slug}: 429, free-tier limit (10 per hour, 15 per day) reached")
    r.raise_for_status()
    return parse_bgeometrics(r.json(), field)


def load_bgeometrics_all(get=None, now: float | None = None, ttl: float = BG_ALL_TTL,
                         today: date | None = None, timeout: float = 30) -> dict:
    """Every BGeometrics series the page uses, from one shared in-memory store refreshed at most daily.

    Returns {"series": {key: Series}, "errors": {key: msg}, "fetched": epoch, "limited": bool}.
    Shares _BG (and its back-off) with load_bgeometrics: a fresh profit/loss pair fetched
    earlier is reused instead of requested again, and profit/loss fetched here are handed to
    load_bgeometrics. On a 429 the remaining calls are skipped and the back-off starts; any
    series that failed keeps its previous in-memory value if there is one. Raises only when no
    series at all is available. Never writes to disk.
    """
    get = get or requests.get
    now = time.time() if now is None else now
    today = today or date.today()
    with _BG_LOCK:
        store = dict(_BG.get("all") or {"series": {}, "errors": {}, "fetched": 0.0})
        legacy = _BG.get("data")
        wait = _BG.get("blocked_until", 0) - now
    series = dict(store.get("series") or {})
    if legacy:   # reuse a profit/loss pair the older loader fetched, if it is newer
        for k in ("profit", "loss"):
            if k not in series or legacy["fetched"] > store.get("fetched", 0):
                series[k] = legacy[k]
    fresh = store.get("fetched") and now - store["fetched"] < ttl and all(k in series for k in BG_SERIES)
    if fresh:
        return {"series": series, "errors": dict(store.get("errors") or {}), "fetched": store["fetched"],
                "limited": False}
    errors: dict = {}
    limited = False
    if wait > 0:
        limited = True
        errors["*"] = f"BGeometrics limit reached; not retrying for another {int(wait // 60) + 1} min"
    else:
        for key in BG_SERIES:
            if key in ("profit", "loss") and legacy and now - legacy["fetched"] < BG_TTL and key not in (store.get("series") or {}):
                continue   # fetched by the older loader within its 6 hours: do not spend the quota again
            try:
                series[key] = _fetch_bg_series(key, get, timeout, today)
            except RateLimited as ex:
                limited = True
                errors[key] = str(ex)
                with _BG_LOCK:
                    _BG["blocked_until"] = now + BG_BACKOFF
                break
            except Exception as ex:   # one bad endpoint must not stop the others
                errors[key] = f"{type(ex).__name__}: {ex}"
    if not series:
        raise RuntimeError(errors.get("*") or "; ".join(errors.values()) or "BGeometrics returned nothing")
    complete = all(k in series for k in BG_SERIES) and not errors
    fetched = now if complete else float(store.get("fetched") or 0.0)
    if not complete and not fetched:
        fetched = now - ttl + BG_BACKOFF   # partial: try again after the back-off, not in 24 h
    with _BG_LOCK:
        _BG["all"] = {"series": series, "errors": errors, "fetched": fetched}
        if "profit" in series and "loss" in series and "profit" not in errors and "loss" not in errors \
                and (not legacy or legacy["fetched"] <= now):
            _BG["data"] = {"profit": series["profit"], "loss": series["loss"], "fetched": now}
        if complete:
            _BG.pop("blocked_until", None)
    return {"series": series, "errors": errors, "fetched": fetched, "limited": limited}


def cohort_frames(series: dict, cm: pd.DataFrame) -> dict:
    """Holder-cohort frames from the shared BGeometrics store (whatever is available)."""
    out: dict = {}
    price = cm["PriceUSD"].dropna()
    rp = {k: series.get(k) for k in ("sth_rp", "lth_rp")}
    if any(v is not None for v in rp.values()):
        df = pd.DataFrame({k: v for k, v in rp.items() if v is not None}).sort_index()
        df["price"] = price.reindex(df.index)
        out["realized_price"] = df
    sp = {k: series.get(k) for k in ("sopr", "sth_sopr", "lth_sopr")}
    if any(v is not None for v in sp.values()):
        out["sopr"] = pd.DataFrame({k: v for k, v in sp.items() if v is not None}).sort_index()
    if series.get("supply_profit") is not None:
        p = series["supply_profit"].astype(float)
        if series.get("supply_loss") is not None:
            l = series["supply_loss"].astype(float)
            both = pd.concat({"profit": p, "loss": l}, axis=1).dropna()
            tot = (both["profit"] + both["loss"]).where(lambda s: s > 0)
            out["supply_pl"] = pd.DataFrame({"profit_share": both["profit"] / tot, "loss_share": both["loss"] / tot})
        else:
            sup = cm["SplyCur"].reindex(p.index)
            out["supply_pl"] = pd.DataFrame({"profit_share": p / sup.where(sup > 0)}).dropna()
            out["supply_pl"]["loss_share"] = 1.0 - out["supply_pl"]["profit_share"]
        out["supply_pl"]["price"] = price.reindex(out["supply_pl"].index)
    return out


# ------------------------------------------------------------------ network activity and fee share (28 Dec 2026)
def active_addresses_frame(cm: pd.DataFrame, window: int = 30, start: str = "2010-07-18") -> pd.DataFrame:
    """active (AdrActCnt), active_ma (window-day mean), price from ``start``. Zero counts (Jan 2009) are dropped."""
    if "AdrActCnt" not in cm.columns:
        raise ValueError("CoinMetrics data has no AdrActCnt column")
    a = cm["AdrActCnt"].astype(float)
    a = a.where(a > 0)
    df = pd.DataFrame({"active": a, "price": cm["PriceUSD"]})
    df["active_ma"] = df["active"].rolling(window, min_periods=window).mean()
    df = df[df.index >= pd.Timestamp(start)].dropna(subset=["active"])
    if df.empty:
        raise ValueError("no active-address data")
    return df


def fee_share_frame(cm: pd.DataFrame, window: int = 30, start: str = "2011-01-01") -> pd.DataFrame:
    """fees_btc, subsidy_btc, fee_share = fees / (fees + subsidy), fee_share_ma (window-day mean), price."""
    for c in ("FeeTotNtv", "IssTotNtv"):
        if c not in cm.columns:
            raise ValueError(f"CoinMetrics data has no {c} column")
    df = pd.DataFrame({"fees_btc": cm["FeeTotNtv"], "subsidy_btc": cm["IssTotNtv"], "price": cm["PriceUSD"]})
    df = df.dropna(subset=["fees_btc", "subsidy_btc"])
    tot = df["fees_btc"] + df["subsidy_btc"]
    df["fee_share"] = df["fees_btc"] / tot.where(tot > 0)
    df["fee_share_ma"] = df["fee_share"].rolling(window, min_periods=window).mean()
    df = df[df.index >= pd.Timestamp(start)].dropna(subset=["fee_share"])
    if df.empty:
        raise ValueError("no fee data")
    return df
