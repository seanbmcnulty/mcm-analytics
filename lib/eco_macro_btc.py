"""Data and maths for three Ecoinometrics-inspired charts added 2026-12-05 from the
4 Dec 2026 issue "Bitcoin's Price Is Back in Line With ETF Demand" (Sean asked for the
charts that free public data can rebuild). No Streamlit here.

1. ETF-flow price range: BTC's 30-session return regressed on the trailing
   30-session net spot-ETF flow (Farside US$ converted to BTC, lib.ecoinometrics),
   turned into an expected price and a one / two standard-deviation band. This is
   MCM's own one-variable model, not the unpublished Ecoinometrics one.
2. Nasdaq-100 rolling 12-month return against its trailing 10-year average
   (Yahoo ^NDX daily closes from 2005, committed as ``data/ndx_long.csv``).
3. Bitcoin's total return from the first rate-hike decision of each Fed hiking
   cycle (FRED DFEDTARU, the fed funds target upper bound, from 2022).

Everything is real data. A missing day is dropped, never filled, and a failed
live source falls back to the committed CSV and says so.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lib import ecoinometrics as eco

DATA_DIR = eco.DATA_DIR
NDX_CSV = "ndx_long.csv"
NDX_SYMBOL = "^NDX"
NDX_START = "2005-01-03"
NDX_MIN_ROWS = 5000            # a live pull shorter than this is a truncated answer, not the history


# ===================================================== 1. ETF-flow price range
FLOW_WINDOW = 30               # sessions, same window as the 30-day ETF flow chart
MIN_FIT_OBS = 60


@dataclass
class FlowPriceModel:
    window: int
    n_obs: int
    intercept: float           # log-return at zero flow
    slope: float               # log-return per 1,000 BTC of net flow
    r2: float
    sigma: float               # residual standard deviation of the log return
    flow_date: pd.Timestamp    # last ETF session used
    roll_flow: float           # trailing net flow on that session, BTC
    anchor_date: pd.Timestamp  # session `window` sessions earlier
    anchor_price: float
    expected: float
    lo1: float                 # expected * exp(-sigma)
    hi1: float
    lo2: float
    hi2: float
    actual: float
    actual_date: pd.Timestamp
    z: float                   # (ln(actual/expected)) / sigma
    fit_start: pd.Timestamp


def etf_flow_price_model(flows_btc: pd.DataFrame, closes: pd.Series, window: int = FLOW_WINDOW) -> FlowPriceModel:
    """``flows_btc`` is ``eco.flows_to_btc`` output [date, flow]; ``closes`` one close per UTC date.

    Observation per ETF session t: y = ln(P_t / P_{t-window sessions}), x = the
    sum of the last ``window`` sessions' net flow (BTC). Fit y = a + b*x by least
    squares (overlapping windows, so the standard errors are not used; only the
    point fit and the residual spread are). Today's expected price is the
    price ``window`` sessions ago times exp(a + b*x_now). The band is expected
    price times exp(+-sigma) (one residual standard deviation) and +-2 sigma.
    The 'actual' price is the newest close available, which can be a session
    or two after the last ETF flow print.
    """
    if flows_btc is None or closes is None or len(flows_btc) == 0 or len(closes) == 0:
        raise ValueError("needs ETF flows and BTC closes")
    f = flows_btc[["date", "flow"]].copy()
    f["date"] = pd.to_datetime(f["date"]).dt.normalize()
    f = f.dropna().sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    # Farside lists today's session with a 0.0 total before the day's prints are in; a real
    # all-ETF zero does not happen, so trailing zero sessions are dropped, not counted as flow.
    while len(f) and float(f["flow"].iloc[-1]) == 0.0:
        f = f.iloc[:-1]
    c = closes.copy()
    c.index = pd.to_datetime(c.index).normalize()
    c = c[~c.index.duplicated(keep="last")].sort_index()
    f["price"] = f["date"].map(c)
    f = f.dropna(subset=["price"]).reset_index(drop=True)
    if len(f) < window + MIN_FIT_OBS:
        raise ValueError(f"only {len(f)} aligned sessions; need {window + MIN_FIT_OBS}")
    f["roll"] = f["flow"].rolling(window).sum()
    f["price_then"] = f["price"].shift(window)
    f["date_then"] = f["date"].shift(window)
    f["y"] = np.log(f["price"] / f["price_then"])
    fit = f.dropna(subset=["roll", "y"]).reset_index(drop=True)
    x = fit["roll"].to_numpy(dtype=float) / 1000.0
    y = fit["y"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    sigma = float(np.std(resid, ddof=2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    last = f.iloc[-1]
    roll_now = float(last["roll"])
    anchor_price = float(last["price_then"])
    mu = intercept + slope * roll_now / 1000.0
    expected = anchor_price * float(np.exp(mu))
    actual_date = pd.Timestamp(c.index[-1])
    actual = float(c.iloc[-1])
    e = float(np.exp(sigma))
    return FlowPriceModel(
        window=window, n_obs=len(fit), intercept=float(intercept), slope=float(slope), r2=r2, sigma=sigma,
        flow_date=pd.Timestamp(last["date"]), roll_flow=roll_now, anchor_date=pd.Timestamp(last["date_then"]),
        anchor_price=anchor_price, expected=expected, lo1=expected / e, hi1=expected * e,
        lo2=expected / e ** 2, hi2=expected * e ** 2, actual=actual, actual_date=actual_date,
        z=float(np.log(actual / expected) / sigma), fit_start=pd.Timestamp(fit["date"].iloc[0]),
    )


def lognormal_pdf(model: FlowPriceModel, price) -> np.ndarray:
    """Density of the model's price distribution (lognormal: normal log-return) at ``price``."""
    p = np.asarray(price, dtype=float)
    s = model.sigma
    mu = float(np.log(model.expected))
    return np.exp(-((np.log(p) - mu) ** 2) / (2 * s * s)) / (p * s * np.sqrt(2 * np.pi))


def lognormal_density(model: FlowPriceModel, n: int = 400) -> pd.DataFrame:
    """[price, density] over 4 sigma either side of the expected price."""
    p = np.linspace(model.expected * float(np.exp(-4 * model.sigma)),
                    model.expected * float(np.exp(4 * model.sigma)), n)
    return pd.DataFrame({"price": p, "density": lognormal_pdf(model, p)})


# ================================================ 2. Nasdaq-100 12-month return
def parse_ndx_csv(path: Path | None = None) -> pd.DataFrame:
    path = path or (DATA_DIR / NDX_CSV)
    df = pd.read_csv(path, parse_dates=["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna().sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _drop_open_session(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Yahoo's newest row is the live print while the US cash session is open: drop it."""
    if df.empty:
        return df
    et = now.tz_convert("America/New_York")
    last = pd.Timestamp(df["date"].iloc[-1]).normalize()
    if last == pd.Timestamp(et.date()) and (et.hour, et.minute) < (16, 5) and et.weekday() < 5:
        return df.iloc[:-1].reset_index(drop=True)
    return df


def fetch_ndx_long_result(*, live: bool = True, get=None, now=None, timeout: float = 30,
                          csv_path: Path | None = None) -> eco.FetchResult:
    """Yahoo ^NDX daily closes from 2005 (one request), else the committed ``data/ndx_long.csv``."""
    fetched_at = eco._now(now)
    err = None if live else "live Yahoo was not requested"
    if live:
        try:
            from lib import data_hub
            s = data_hub.fetch_yahoo_close(NDX_SYMBOL, get=get, timeout=timeout, start=NDX_START).dropna()
            s = s[s > 0]
            df = pd.DataFrame({"date": pd.to_datetime(s.index).normalize(), "close": s.astype(float).values})
            df = _drop_open_session(df.drop_duplicates("date", keep="last").sort_values("date"), fetched_at)
            df = df.reset_index(drop=True)
            if len(df) < NDX_MIN_ROWS or df["date"].iloc[0] > pd.Timestamp("2005-03-01"):
                raise ValueError(f"Yahoo returned {len(df)} rows from {df['date'].iloc[0]:%Y-%m-%d}; need the full history")
            return eco.FetchResult(df, "live", "Yahoo Finance ^NDX daily closes", fetched_at,
                                   eco._as_of(df, "date"), True, f"Yahoo ^NDX: {len(df)} rows.")
        except Exception as ex:
            err = ex
    try:
        df = parse_ndx_csv(csv_path)
        if df.empty:
            raise ValueError("data/ndx_long.csv is empty")
        stamp = (pd.Timestamp((csv_path or DATA_DIR / NDX_CSV).stat().st_mtime, unit="s", tz="UTC"))
        why = f"Yahoo ^NDX live pull failed ({err}); " if err and live else ""
        return eco.FetchResult(df, "csv", f"data/{NDX_CSV}", stamp, eco._as_of(df, "date"), True,
                               f"{why}using data/{NDX_CSV} ({len(df)} rows).")
    except Exception as ex:
        return eco.FetchResult(pd.DataFrame(columns=["date", "close"]), "none", f"data/{NDX_CSV}", fetched_at,
                               None, False, f"Nasdaq-100 history unavailable ({err}; {ex}).")


ROLL_YEARS = 10


def rolling_12m_returns(close: pd.Series, avg_years: int = ROLL_YEARS) -> pd.DataFrame:
    """[date, ret, avg] in percent. ``close`` is a daily close indexed by date.

    ret(t) = close(t) / close(last trading day on or before t minus 12 months) - 1,
    only where history reaches back a full year. avg(t) is the arithmetic mean
    of every daily ret observation in the trailing ``avg_years`` calendar
    years, and is blank until that many years of observations exist.
    """
    s = pd.Series(close).dropna().astype(float).sort_index()
    s.index = pd.to_datetime(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    if s.empty:
        return pd.DataFrame(columns=["date", "ret", "avg"])
    back = s.index - pd.DateOffset(years=1)
    pos = s.index.searchsorted(back, side="right") - 1          # last date <= one year earlier
    ok = pos >= 0
    base = np.full(len(s), np.nan)
    base[ok] = s.to_numpy()[pos[ok]]
    ret = pd.Series((s.to_numpy() / base - 1.0) * 100.0, index=s.index).dropna()
    first = ret.index[0]
    avg = ret.rolling(f"{int(avg_years * 365.25)}D").mean()
    avg[avg.index < first + pd.DateOffset(years=avg_years)] = np.nan
    return pd.DataFrame({"date": ret.index, "ret": ret.values, "avg": avg.reindex(ret.index).values})


def split_by_average(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(above, below) line pieces for [date, ret, avg] rows with a blank avg dropped.

    Each piece is [date, y] with NaN rows between runs, and a crossing point is
    interpolated where the return crosses its average so the two colours meet.
    """
    d = df.dropna(subset=["ret", "avg"]).reset_index(drop=True)
    xs = {True: [], False: []}
    ys = {True: [], False: []}
    if d.empty:
        e = pd.DataFrame({"date": pd.to_datetime([]), "y": []})
        return e, e.copy()
    dates = d["date"].tolist()
    ret = d["ret"].to_numpy()
    avg = d["avg"].to_numpy()
    above = ret >= avg
    for i in range(len(d)):
        if i > 0 and above[i] != above[i - 1]:
            g0, g1 = ret[i - 1] - avg[i - 1], ret[i] - avg[i]
            t = g0 / (g0 - g1)
            xc = dates[i - 1] + (dates[i] - dates[i - 1]) * t
            yc = ret[i - 1] + (ret[i] - ret[i - 1]) * t
            for side in (above[i - 1], above[i]):
                xs[side].append(xc)
                ys[side].append(yc)
            xs[above[i - 1]].append(pd.NaT)
            ys[above[i - 1]].append(np.nan)
        xs[above[i]].append(dates[i])
        ys[above[i]].append(ret[i])
    mk = lambda side: pd.DataFrame({"date": pd.to_datetime(xs[side]), "y": ys[side]})  # noqa: E731
    return mk(True), mk(False)


# ==================================================== 3. BTC through Fed hikes
HIKE_SINCE = "2022-01-01"      # since Bitcoin became a mainstream asset (the newsletter's framing)


def hike_decisions(upper: pd.DataFrame, since: str = HIKE_SINCE) -> pd.DataFrame:
    """[decision, effective, new_upper, step, cycle] for each target-rate rise since ``since``.

    ``upper`` is FRED DFEDTARU [date, value]. FRED stamps a change on the day
    it takes effect, the day after the Wednesday decision since 2017, so the
    decision date is the business day before. A cycle is a run of hikes with
    no cut in between; cycles are numbered from 1.
    """
    u = upper[["date", "value"]].dropna().copy()
    u["date"] = pd.to_datetime(u["date"]).dt.normalize()
    u = u.sort_values("date").drop_duplicates("date", keep="last").set_index("date")["value"]
    step = u.diff()
    moves = step[(step != 0) & step.notna()]
    moves = moves[moves.index >= pd.Timestamp(since)]
    rows, cycle, prev_hike = [], 0, False
    for eff, d in moves.items():
        if d > 0:
            if not prev_hike:
                cycle += 1
            prev_hike = True
            rows.append({"decision": eff - pd.offsets.BDay(1), "effective": eff,
                         "new_upper": float(u.loc[eff]), "step": float(d), "cycle": cycle})
        else:
            prev_hike = False
    return pd.DataFrame(rows, columns=["decision", "effective", "new_upper", "step", "cycle"])


def btc_since_first_hike(closes: pd.Series, hikes: pd.DataFrame) -> dict[int, dict]:
    """{cycle: {path, dots, start, end, last_ret}}: BTC total return (%) from each cycle's first decision.

    ``path`` is [day, date, ret] with day = calendar days since the first hike
    decision. Closed cycles stop at their last hike decision; the open (latest)
    cycle runs to the newest close. ``dots`` marks each hike decision.
    Prices are the close stamped on the decision date (the last one on or
    before it if that date is missing).
    """
    c = pd.Series(closes).dropna().astype(float).sort_index()
    c.index = pd.to_datetime(c.index).normalize()
    c = c[~c.index.duplicated(keep="last")]
    out: dict[int, dict] = {}
    if hikes is None or hikes.empty or c.empty:
        return out
    latest_cycle = int(hikes["cycle"].max())
    for cyc, g in hikes.groupby("cycle"):
        start = pd.Timestamp(g["decision"].iloc[0])
        end = c.index[-1] if cyc == latest_cycle else pd.Timestamp(g["decision"].iloc[-1])
        before = c[c.index <= start]
        if before.empty:
            continue
        base_date, base = pd.Timestamp(before.index[-1]), float(before.iloc[-1])
        seg = c[(c.index >= base_date) & (c.index <= end)]
        path = pd.DataFrame({"date": seg.index, "ret": (seg.to_numpy() / base - 1) * 100})
        path["day"] = (path["date"] - start).dt.days
        dots = []
        for _, h in g.iterrows():
            b = c[c.index <= h["decision"]]
            if b.empty:
                continue
            dots.append({"date": pd.Timestamp(b.index[-1]), "day": int((h["decision"] - start).days),
                         "ret": (float(b.iloc[-1]) / base - 1) * 100, "upper": float(h["new_upper"])})
        out[int(cyc)] = {"path": path[["day", "date", "ret"]], "dots": pd.DataFrame(dots), "start": start,
                         "end": pd.Timestamp(end), "last_ret": float(path["ret"].iloc[-1]),
                         "n_hikes": int(len(g)), "open": cyc == latest_cycle}
    return out


# ============================ 4. BTC 12-month returns by Nasdaq regime
def btc_returns_by_nasdaq_regime(ndx_close: pd.Series, btc_close: pd.Series,
                                avg_years: int = ROLL_YEARS) -> tuple[pd.DataFrame, dict]:
    """Month-end observations of Bitcoin's 12-month return, split by whether the
    Nasdaq-100's 12-month return was at/above or below its trailing 10-year average.

    Both 12-month returns and the Nasdaq average come from rolling_12m_returns.
    One observation per calendar month: the last Nasdaq-100 session of that month
    (Bitcoin trades every day, so its close on that date, or the latest one before
    it, is used). Only months where the Nasdaq average exists are kept.

    Returns (frame [date, ndx_ret, ndx_avg, btc_ret, regime], stats). regime is
    "above" when ndx_ret >= ndx_avg, else "below". stats: per regime n, median,
    max, min, n_above_200; the latest observation; first/last dates; n.
    """
    cols = ["date", "ndx_ret", "ndx_avg", "btc_ret", "regime"]
    empty = pd.DataFrame(columns=cols)
    if ndx_close is None or btc_close is None or len(ndx_close) == 0 or len(btc_close) == 0:
        return empty, {}
    nd = rolling_12m_returns(ndx_close, avg_years).dropna(subset=["ret", "avg"])
    b = pd.Series(btc_close).dropna().astype(float)
    b.index = pd.to_datetime(b.index)
    if getattr(b.index, "tz", None) is not None:
        b.index = b.index.tz_convert("UTC").tz_localize(None)
    b.index = b.index.normalize()
    b = b[~b.index.duplicated(keep="last")].sort_index()
    b = b[b > 0]
    if nd.empty or b.empty:
        return empty, {}
    bser = rolling_12m_returns(b).set_index("date")["ret"].sort_index()
    if bser.empty:
        return empty, {}
    nd = nd.rename(columns={"ret": "ndx_ret", "avg": "ndx_avg"}).sort_values("date")
    nd = nd.groupby(nd["date"].dt.to_period("M"), sort=True).tail(1).reset_index(drop=True)
    dates = pd.DatetimeIndex(nd["date"])
    pos = bser.index.searchsorted(dates, side="right") - 1
    vals = np.full(len(nd), np.nan)
    ok = pos >= 0
    vals[ok] = bser.to_numpy()[pos[ok]]
    if ok.any():
        gap = dates[ok] - bser.index[pos[ok]]
        stale_ok = np.asarray(gap > pd.Timedelta(days=7))
        idx_ok = np.flatnonzero(ok)
        vals[idx_ok[stale_ok]] = np.nan
    nd["btc_ret"] = vals
    nd = nd.dropna(subset=["btc_ret"]).reset_index(drop=True)
    if nd.empty:
        return empty, {}
    nd["regime"] = np.where(nd["ndx_ret"] >= nd["ndx_avg"], "above", "below")
    out = nd[cols].copy()
    stats: dict = {"first_date": out["date"].iloc[0], "last_date": out["date"].iloc[-1], "n": int(len(out))}
    for side in ("above", "below"):
        g = out.loc[out["regime"] == side, "btc_ret"]
        stats[side] = {"n": int(len(g)),
                       "median": float(g.median()) if len(g) else float("nan"),
                       "max": float(g.max()) if len(g) else float("nan"),
                       "min": float(g.min()) if len(g) else float("nan"),
                       "n_above_200": int((g > 200).sum())}
    last = out.iloc[-1]
    stats["latest"] = {"date": last["date"], "ndx_ret": float(last["ndx_ret"]),
                       "ndx_avg": float(last["ndx_avg"]), "btc_ret": float(last["btc_ret"]),
                       "regime": str(last["regime"])}
    return out, stats
