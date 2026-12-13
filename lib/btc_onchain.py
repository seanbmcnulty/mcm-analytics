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
