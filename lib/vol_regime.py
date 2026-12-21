"""
Bimodal (Low / High) implied-vol regime model behind pages/07_Regime_Identifier.py.

Per asset, the input is the daily Deribit DVOL close (30-day ATM-equivalent
implied vol, in vol points). Over a trailing fit window (default 3 years) we fit:

* **Primary: a 2-state Markov regime-switching model** on log DVOL
  (statsmodels ``MarkovRegression``, switching mean and switching variance).
  Each day gets a smoothed probability of the high-vol state. The transition
  matrix gives the states persistence, so it whipsaws far less than a
  per-day cut-off.
* **Comparison: a 2-component Gaussian mixture** on log DVOL (EM, numpy), with
  the threshold where the posterior of the high component is 0.5.
* **Sanity check: Otsu / Jenks natural break** (the split that maximises the
  between-class variance; for two classes Jenks and Otsu are the same thing).

The Markov model's "threshold in vol points" is the level where the two
fitted state densities, weighted by the chain's long-run (ergodic) state
shares, are equal, i.e. where a day with no history would be 50/50.

Classification (``classify``) adds hysteresis to the high-state probability
(enter High at p >= 0.70, leave at p <= 0.30) and then a minimum spell length
(completed spells shorter than 5 days are merged into the surrounding regime;
the current, still-open spell is never rewritten, so the live call has no
look-ahead beyond the smoother itself).

Only BTC and ETH have a DVOL index on Deribit (SOL/XRP/HYPE return no rows),
so those are the supported assets. No synthetic data: history comes from the
committed real DVOL file ``data/vl_dvol.csv`` (refreshed by the weekly GitHub
workflow) topped up live from Deribit on every page load (15-minute cache,
CSV fallback). Unfinished daily candles are dropped; a separate live print
uses the latest in-progress candle.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REGIME_ASSETS = ["BTC", "ETH"]
PERP_INSTRUMENT = {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL"}
DVOL_CSV = Path(__file__).resolve().parent.parent / "data" / "vl_dvol.csv"

FIT_WINDOWS = {"3 years": 1095, "4 years": 1460, "Full history (since Mar 2021)": None}
DEFAULT_WINDOW = "3 years"
ENTER_HIGH = 0.70
EXIT_HIGH = 0.30
MIN_SPELL_DAYS = 5
FWD_DAYS = 30


# ============================================================================
# Pure model functions (no Streamlit, no network) — unit tested
# ============================================================================

def fit_gmm(x: np.ndarray, iters: int = 500, tol: float = 1e-10) -> dict:
    """2-component 1-D Gaussian mixture by EM, deterministic start (quartiles).
    Returns weights / means / sds sorted so index 1 is the higher-mean component."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        raise ValueError("need at least 10 points")
    mu = np.percentile(x, [25, 75]).astype(float)
    sd = np.array([x.std() / 2] * 2) + 1e-6
    w = np.array([0.5, 0.5])
    ll_old = -np.inf
    for _ in range(iters):
        dens = w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        tot = dens.sum(1, keepdims=True) + 1e-300
        r = dens / tot
        n = r.sum(0) + 1e-12
        w = n / len(x)
        mu = (r * x[:, None]).sum(0) / n
        sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / n) + 1e-6
        ll = float(np.log(tot).sum())
        if abs(ll - ll_old) < tol:
            break
        ll_old = ll
    o = np.argsort(mu)
    return {"w": w[o], "mu": mu[o], "sd": sd[o], "loglik": ll_old}


def gaussian_boundary(w, mu, sd) -> float:
    """Point between the two means where w1*N(mu1,sd1) == w0*N(mu0,sd0)
    (posterior of the high component = 0.5). Closed form (quadratic).
    Falls back to the midpoint of the means if no crossing lies between them."""
    w, mu, sd = (np.asarray(a, float) for a in (w, mu, sd))
    lo, hi = float(min(mu)), float(max(mu))
    a = 1 / (2 * sd[0] ** 2) - 1 / (2 * sd[1] ** 2)
    b = mu[1] / sd[1] ** 2 - mu[0] / sd[0] ** 2
    c = (mu[0] ** 2 / (2 * sd[0] ** 2) - mu[1] ** 2 / (2 * sd[1] ** 2)
         + np.log((w[1] * sd[0]) / (w[0] * sd[1])))
    # log(w1 N1) - log(w0 N0) = a x^2 + b x + c  (== 0 at the boundary)
    if abs(a) < 1e-12:
        roots = [-c / b] if abs(b) > 1e-12 else []
    else:
        disc = b * b - 4 * a * c
        roots = [] if disc < 0 else [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)]
    inside = [r for r in roots if lo <= r <= hi]
    if inside:
        mid = (lo + hi) / 2
        return float(min(inside, key=lambda r: abs(r - mid)))
    return (lo + hi) / 2


def gmm_posterior_high(x, fit: dict) -> np.ndarray:
    x = np.asarray(x, float)
    w, mu, sd = fit["w"], fit["mu"], fit["sd"]
    d = w * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / sd
    return d[:, 1] / d.sum(1)


def otsu_threshold(x) -> float:
    """Otsu / two-class Jenks natural break: the cut that maximises
    between-class variance (equivalently minimises within-class variance)."""
    xs = np.sort(np.asarray(x, float)[np.isfinite(x)])
    n = len(xs)
    if n < 4:
        raise ValueError("need at least 4 points")
    csum = np.cumsum(xs)
    k = np.arange(1, n)                       # split after index k-1
    m0 = csum[:-1] / k
    m1 = (csum[-1] - csum[:-1]) / (n - k)
    between = k * (n - k) * (m0 - m1) ** 2
    between[xs[1:] == xs[:-1]] = -1           # don't split equal values
    i = int(np.argmax(between))
    return float((xs[i] + xs[i + 1]) / 2)


def fit_markov(logx: np.ndarray) -> dict:
    """2-state MarkovRegression (switching const + variance) on log IV.
    Tries a GMM-seeded start first (the default start can fail to build the
    steady state on these persistent series), then statsmodels' defaults;
    keeps the best finite log-likelihood. Raises RuntimeError if all fail."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    x = np.asarray(logx, float)
    g = fit_gmm(x)
    mod = MarkovRegression(x, k_regimes=2, trend="c", switching_variance=True)
    starts = [np.r_[0.98, 0.02, g["mu"], g["sd"] ** 2], None]
    best, errors = None, []
    for sp in starts:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = mod.fit(start_params=sp, disp=False) if sp is not None else mod.fit(disp=False)
            if np.isfinite(res.llf) and (best is None or res.llf > best.llf):
                best = res
        except Exception as exc:  # statsmodels raises RuntimeError / LinAlgError
            errors.append(type(exc).__name__)
    if best is None:
        raise RuntimeError(f"Markov fit failed ({', '.join(errors)})")
    p = dict(zip(best.model.param_names, np.asarray(best.params, float)))
    mu = np.array([p["const[0]"], p["const[1]"]])
    sd = np.sqrt([p["sigma2[0]"], p["sigma2[1]"]])
    p00, p10 = p["p[0->0]"], p["p[1->0]"]          # P(0 at t | 0 at t-1), P(0 | 1)
    stay = np.array([p00, 1 - p10])                  # persistence of state 0 and 1
    pi0 = p10 / (1 - p00 + p10)
    erg = np.array([pi0, 1 - pi0])
    hi = int(np.argmax(mu))
    lo = 1 - hi
    smoothed = np.asarray(best.smoothed_marginal_probabilities)
    filtered = np.asarray(best.filtered_marginal_probabilities)
    o = [lo, hi]
    return {
        "mu": mu[o], "sd": sd[o], "ergodic": erg[o], "stay": stay[o],
        "expected_duration": 1 / (1 - stay[o]),
        "p_high_smoothed": smoothed[:, hi], "p_high_filtered": filtered[:, hi],
        "threshold_log": gaussian_boundary(erg[o], mu[o], sd[o]),
        "loglik": float(best.llf),
    }


def classify(p_high, enter: float = ENTER_HIGH, exit_: float = EXIT_HIGH,
             min_days: int = MIN_SPELL_DAYS) -> np.ndarray:
    """0 = Low, 1 = High. Hysteresis on the high-state probability, then
    completed spells shorter than ``min_days`` are merged into the previous
    regime. The last (open) spell is left as is."""
    p = np.asarray(p_high, float)
    n = len(p)
    out = np.zeros(n, int)
    if n == 0:
        return out
    cur = int(p[0] >= 0.5)
    for i, v in enumerate(p):
        if cur == 0 and v >= enter:
            cur = 1
        elif cur == 1 and v <= exit_:
            cur = 0
        out[i] = cur
    if min_days > 1:
        changed = True
        while changed:                          # repeat: merging can join runs
            changed = False
            runs = spells(out)
            for k, (a, b, _) in enumerate(runs[:-1]):
                if k > 0 and b - a + 1 < min_days:
                    out[a:b + 1] = out[a - 1]
                    changed = True
                    break
    return out


def spells(states) -> list[tuple[int, int, int]]:
    """[(start_idx, end_idx_inclusive, state), ...] runs of equal values."""
    s = np.asarray(states)
    if len(s) == 0:
        return []
    cuts = np.flatnonzero(np.diff(s) != 0) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts - 1, len(s) - 1]
    return [(int(a), int(b), int(s[a])) for a, b in zip(starts, ends)]


def forward_stats(close: pd.Series, horizon: int = FWD_DAYS) -> pd.DataFrame:
    """Per date: realized vol (annualised %, 365d) of daily log returns over the
    next ``horizon`` days and the simple % return over the same span."""
    c = close.astype(float).sort_index()
    r = np.log(c).diff()
    fwd_rv = r[::-1].rolling(horizon, min_periods=horizon).std()[::-1].shift(-1) * np.sqrt(365) * 100
    fwd_ret = (c.shift(-horizon) / c - 1) * 100
    return pd.DataFrame({"fwd_rv": fwd_rv, "fwd_ret": fwd_ret})


def regime_table(iv: pd.Series, states: np.ndarray, close: pd.Series | None = None,
                 horizon: int = FWD_DAYS) -> pd.DataFrame:
    """Historical stats by regime over the fit window."""
    lab = pd.Series(np.where(np.asarray(states) == 1, "High", "Low"), index=iv.index)
    runs = spells(states)
    fwd = forward_stats(close, horizon).reindex(iv.index) if close is not None and len(close) else None
    rows = []
    for name, code in (("Low", 0), ("High", 1)):
        mask = (lab == name).values
        durs = [b - a + 1 for a, b, s in runs if s == code]
        done = [b - a + 1 for a, b, s in runs[:-1] if s == code]
        row = {
            "Regime": name,
            "% of days": 100 * mask.mean() if len(mask) else np.nan,
            "Spells": len(durs),
            "Avg spell (d)": float(np.mean(done)) if done else (float(np.mean(durs)) if durs else np.nan),
            "Avg IV": float(iv[mask].mean()) if mask.any() else np.nan,
            "IV range": (f"{iv[mask].min():.1f}–{iv[mask].max():.1f}" if mask.any() else "—"),
        }
        if fwd is not None:
            f = fwd[mask]
            row[f"Fwd {horizon}d RV"] = float(f["fwd_rv"].mean()) if f["fwd_rv"].notna().any() else np.nan
            row[f"Fwd {horizon}d return (avg %)"] = float(f["fwd_ret"].mean()) if f["fwd_ret"].notna().any() else np.nan
            row[f"Fwd {horizon}d return (median %)"] = float(f["fwd_ret"].median()) if f["fwd_ret"].notna().any() else np.nan
            ok = f["fwd_ret"].dropna()
            row["% positive"] = float((ok > 0).mean() * 100) if len(ok) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def analyse(iv: pd.Series, close: pd.Series | None = None, window_days: int | None = 1095) -> dict:
    """Fit all three methods on the trailing window and classify."""
    s = iv.dropna().astype(float).sort_index()
    s = s[s > 0]
    if window_days:
        s = s[s.index > s.index[-1] - pd.Timedelta(days=int(window_days))]
    if len(s) < 120:
        raise ValueError(f"only {len(s)} days of IV history in the fit window")
    x = np.log(s.values)
    gmm = fit_gmm(x)
    gmm_thr = float(np.exp(gaussian_boundary(gmm["w"], gmm["mu"], gmm["sd"])))
    otsu_thr = float(np.exp(otsu_threshold(x)))
    try:
        mk = fit_markov(x)
        method = "markov"
        p_high = mk["p_high_smoothed"]
        thr = float(np.exp(mk["threshold_log"]))
    except RuntimeError as exc:                 # fall back to the mixture
        mk = {"error": str(exc)}
        method = "gmm"
        p_high = gmm_posterior_high(x, gmm)
        thr = gmm_thr
    states = classify(p_high)
    runs = spells(states)
    a, b, cur = runs[-1]
    table = regime_table(s, states, close)
    return {
        "iv": s, "p_high": pd.Series(p_high, index=s.index), "states": pd.Series(states, index=s.index),
        "method": method, "threshold": thr, "gmm_threshold": gmm_thr, "otsu_threshold": otsu_thr,
        "markov": mk, "gmm": gmm,
        "current_regime": "High" if cur == 1 else "Low",
        "current_p_high": float(p_high[-1]), "current_iv": float(s.iloc[-1]),
        "as_of": s.index[-1], "days_in_regime": b - a + 1, "regime_since": s.index[a],
        "table": table, "n_days": len(s), "start": s.index[0],
    }


def threshold_path(iv: pd.Series, window_days: int | None, n_refits: int = 6) -> pd.DataFrame:
    """Refit the Markov threshold at the last ``n_refits`` month-ends (same
    window length) — a stability check shown under the method note."""
    s = iv.dropna().astype(float).sort_index()
    ends = list(s.resample("ME").last().index[-n_refits - 1:-1]) + [s.index[-1]]
    rows = []
    for end in ends:
        ss = s[s.index <= end]
        if window_days:
            ss = ss[ss.index > ss.index[-1] - pd.Timedelta(days=int(window_days))]
        try:
            mk = fit_markov(np.log(ss.values))
            rows.append({"fit_end": ss.index[-1], "threshold": float(np.exp(mk["threshold_log"]))})
        except Exception:
            rows.append({"fit_end": ss.index[-1], "threshold": np.nan})
    return pd.DataFrame(rows)


# ============================================================================
# Data (real only): committed DVOL CSV + live Deribit top-up; perp closes
# ============================================================================

def dvol_from_csv(asset: str, path: Path = DVOL_CSV) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    col = f"DVOL_{asset}_UTC"
    if col not in df.columns:
        raise KeyError(f"{col} not in {path.name}")
    s = df[col].dropna().astype(float)
    s.index = pd.DatetimeIndex(s.index).normalize()
    s.name = asset
    return s.sort_index()


def merge_iv(csv: pd.Series, live: pd.Series | None) -> pd.Series:
    """CSV history with live closes overriding / extending it."""
    if live is None or live.empty:
        return csv
    live = live.copy()
    live.index = pd.DatetimeIndex(live.index).normalize()
    out = pd.concat([csv[~csv.index.isin(live.index)], live]).sort_index()
    return out[~out.index.duplicated(keep="last")]


# 15-minute cache for daily series and the regime fit (same as VIX vs DVOL).
# The live 1-minute/in-progress DVOL print is cached for 60 seconds.
DATA_CACHE_TTL = 900
LIVE_CACHE_TTL = 60


def _load_iv(asset: str) -> tuple[pd.Series, str]:
    """Committed ``data/vl_dvol.csv`` plus an incremental Deribit top-up.

    Unfinished UTC daily candles are dropped by ``fetch_dvol_daily``. On a
    failed live pull the committed file is the fallback.
    """
    csv = dvol_from_csv(asset)
    try:
        from lib import vol_lead_data as vld
        existing = pd.read_csv(DVOL_CSV, parse_dates=["date"])
        fresh = vld.extend_dvol_frame(existing)
        col = f"DVOL_{asset}_UTC"
        if col not in fresh.columns:
            raise KeyError(f"{col} missing from the live DVOL top-up")
        s = fresh.set_index(pd.to_datetime(fresh["date"]))[col].dropna().astype(float)
        s.index = pd.DatetimeIndex(s.index).normalize()
        s.name = asset
        s = s.sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s, "Deribit DVOL (committed history + live top-up)"
    except Exception as exc:
        return csv, f"committed DVOL history only (live Deribit failed: {type(exc).__name__})"


def _load_close(asset: str, days: int) -> pd.Series | None:
    """Daily perp closes: committed OHLCV + live Deribit top-up, unfinished dropped."""
    try:
        from lib import regime
        df, _source = regime.load_perp_ohlcv(asset, int(days))
        if df is None or df.empty:
            return None
        idx = pd.to_datetime(df.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        s = pd.Series(df["close"].astype(float).values, index=idx.normalize()).sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return None


def fetch_live_dvol(asset: str):
    """Latest in-progress DVOL print (not used in the daily fit)."""
    from lib import vol_lead_data as vld
    return vld.latest_dvol_print(asset)


try:
    import streamlit as st

    @st.cache_data(ttl=DATA_CACHE_TTL, show_spinner="Topping up DVOL…", max_entries=8)
    def load_iv(asset: str) -> tuple[pd.Series, str]:
        return _load_iv(asset)

    @st.cache_data(ttl=DATA_CACHE_TTL, show_spinner=False, max_entries=8)
    def load_close(asset: str, days: int) -> pd.Series | None:
        try:
            return _load_close(asset, days)
        except Exception:
            return None

    @st.cache_data(ttl=LIVE_CACHE_TTL, show_spinner=False, max_entries=8)
    def cached_live_dvol(asset: str, bump: int = 0):
        return fetch_live_dvol(asset)

    @st.cache_data(ttl=DATA_CACHE_TTL, show_spinner="Fitting regime models…", max_entries=8)
    def cached_analysis(asset: str, window_label: str) -> dict:
        """Fit on the topped-up daily DVOL (finished candles only). 15-min cache."""
        iv, source = load_iv(asset)
        window = FIT_WINDOWS.get(window_label, FIT_WINDOWS[DEFAULT_WINDOW])
        span = (window or len(iv) + 30) + FWD_DAYS + 40
        close = load_close(asset, int(span))
        res = analyse(iv, close, window)
        res["source"] = source
        res["has_prices"] = close is not None
        return res

    @st.cache_data(ttl=DATA_CACHE_TTL, show_spinner=False, max_entries=8)
    def cached_threshold_path(asset: str, window_label: str) -> pd.DataFrame:
        iv, _ = load_iv(asset)
        return threshold_path(iv, FIT_WINDOWS.get(window_label, FIT_WINDOWS[DEFAULT_WINDOW]))
except ImportError:  # pragma: no cover - streamlit is always installed in the app
    pass
