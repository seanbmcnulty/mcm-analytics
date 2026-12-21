"""
Base effect in crypto implied vol, behind pages/15_Base_Effect.py.

Method (from the AQC Research note "The Base Effect in Bitcoin Vol", 30 Nov 2026):

* **Dollar vol** = implied vol x spot (DVOL / 100 x perp close), in USD per
  root-year. If dollar swings stay the same size while spot falls, percentage
  vol has to rise purely from the smaller denominator: the "base effect".
* **Elasticity beta**: log(dollar vol) = a + beta x log(spot), so percentage vol
  scales as spot^(beta - 1). beta = 0 is constant dollar vol (pure base effect),
  beta = 1 is constant percentage vol (no base effect). The note estimates
  beta ~0.62 (SE 0.10) on ten annual realized-vol regimes and uses 0.65 as its
  central value.
* **Vol grid**: anchored at today's spot and DVOL,
  vol(S) = DVOL_now x (S / S_now)^(beta - 1).

What this module adds on top of the note, using real Deribit data only (daily
DVOL close + daily perp close, BTC and ETH since Mar 2021):

* beta fitted on the daily DVOL history (OLS on logs, Newey-West HAC SE),
  plus a trailing 1-year rolling beta to show how stable it is;
* a **walk-forward out-of-sample test**: at every origin date t, beta is
  estimated only on data up to t, and the forecast of DVOL h days later, given
  where spot actually went, is DVOL_t x (S_{t+h} / S_t)^(beta_t - 1). Compared
  against the note's beta 0.65, constant dollar vol (beta 0) and no base effect
  (beta 1, i.e. DVOL unchanged);
* empirical forecast bands from the out-of-sample log errors at that horizon;
* a split of the latest h-day DVOL change into the mechanical base-effect part
  and the residual ("new risk") part.

Pure functions (no Streamlit, no network) are unit tested in
tests/test_base_effect.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASSETS = ["BTC", "ETH"]
PAPER_BETA = 0.65
HORIZONS = (7, 30, 90)
DEFAULT_HORIZON = 30
MIN_FIT_DAYS = 365
ROLL_DAYS = 365
GRID_MOVES = tuple(range(-30, 31, 5))       # % spot moves from today
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
MODELS = {                                  # key -> label (beta None = fitted walk-forward)
    "fitted": "Fitted beta (walk-forward)",
    "paper": f"Note beta {PAPER_BETA:.2f}",
    "const_dollar": "Constant dollar vol (beta 0)",
    "no_effect": "No base effect (beta 1)",
}
FIXED_BETAS = {"paper": PAPER_BETA, "const_dollar": 0.0, "no_effect": 1.0}


# ============================================================================
# Pure functions
# ============================================================================

def build_frame(iv: pd.Series, spot: pd.Series) -> pd.DataFrame:
    """Align daily DVOL (vol points) and spot on common dates; add dollar vol."""
    df = pd.concat([pd.Series(iv, dtype=float).rename("iv"),
                    pd.Series(spot, dtype=float).rename("spot")], axis=1, sort=True).dropna()
    df = df[(df["iv"] > 0) & (df["spot"] > 0)].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df["dollar_vol"] = df["iv"] / 100.0 * df["spot"]
    return df


def _nw_se(x: np.ndarray, resid: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West (Bartlett) HAC standard errors for OLS with a constant."""
    X = np.column_stack([np.ones(len(x)), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    u = X * resid[:, None]
    S = u.T @ u
    for L in range(1, min(lags, len(x) - 1) + 1):
        w = 1.0 - L / (lags + 1.0)
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)
    cov = xtx_inv @ S @ xtx_inv
    return np.sqrt(np.clip(np.diag(cov), 0, None))


def fit_elasticity(spot, dollar_vol, hac_lags: int = 30) -> dict:
    """OLS of log dollar vol on log spot. Returns alpha, beta, HAC SE, R^2, n."""
    x = np.log(np.asarray(spot, float))
    y = np.log(np.asarray(dollar_vol, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.ptp(x) == 0:
        raise ValueError("need at least 10 points with varying spot")
    X = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    r2 = 1 - resid.var() / y.var() if y.var() > 0 else float("nan")
    se = _nw_se(x, resid, hac_lags)
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "beta_se": float(se[1]),
            "r2": float(r2), "n": int(len(x)), "resid_sd": float(resid.std())}


def expanding_beta(frame: pd.DataFrame, min_days: int = MIN_FIT_DAYS) -> pd.Series:
    """beta estimated on all data up to and including each date (NaN before min_days)."""
    x = np.log(frame["spot"].to_numpy(float))
    y = np.log(frame["dollar_vol"].to_numpy(float))
    n = np.arange(1, len(x) + 1)
    sx, sy = np.cumsum(x), np.cumsum(y)
    sxx, sxy = np.cumsum(x * x), np.cumsum(x * y)
    var = sxx - sx * sx / n
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (sxy - sx * sy / n) / var
    b[n < min_days] = np.nan
    return pd.Series(b, index=frame.index, name="beta")


def rolling_beta(frame: pd.DataFrame, window: int = ROLL_DAYS) -> pd.Series:
    """Trailing-window beta (cov / var of log dollar vol vs log spot)."""
    x = np.log(frame["spot"])
    y = np.log(frame["dollar_vol"])
    b = x.rolling(window).cov(y) / x.rolling(window).var()
    return b.rename("beta")


def base_effect_vol(iv0, spot0, spot1, beta):
    """Vol implied by the base effect: iv0 x (spot1 / spot0)^(beta - 1)."""
    return np.asarray(iv0, float) * (np.asarray(spot1, float) / np.asarray(spot0, float)) ** (np.asarray(beta, float) - 1.0)


def walk_forward(frame: pd.DataFrame, horizon: int, min_days: int = MIN_FIT_DAYS) -> pd.DataFrame:
    """Out-of-sample conditional forecasts of DVOL ``horizon`` days ahead.

    Each row is an origin date t: beta_t uses data up to t only; the forecast
    uses the realized spot at t+h (the question is "if spot goes there, where
    does vol go"). Columns: target date, iv0, spot0, spot1, actual, beta, and
    one forecast column per model in MODELS."""
    h = int(horizon)
    if len(frame) <= min_days + h:
        raise ValueError(f"need more than {min_days + h} days of history")
    beta = expanding_beta(frame, min_days).to_numpy()
    iv, spot = frame["iv"].to_numpy(float), frame["spot"].to_numpy(float)
    idx = np.arange(min_days - 1, len(frame) - h)
    out = pd.DataFrame({
        "target": frame.index[idx + h],
        "iv0": iv[idx], "spot0": spot[idx], "spot1": spot[idx + h],
        "actual": iv[idx + h], "beta": beta[idx],
    }, index=frame.index[idx])
    out["fitted"] = base_effect_vol(out["iv0"], out["spot0"], out["spot1"], out["beta"])
    for k, b in FIXED_BETAS.items():
        out[k] = base_effect_vol(out["iv0"], out["spot0"], out["spot1"], b)
    return out


def oos_stats(wf: pd.DataFrame) -> pd.DataFrame:
    """RMSE / MAE in vol points, bias, OOS R^2 vs no base effect (log MSE), and the
    hit rate on the direction of the DVOL change (moves predicted by beta != 1)."""
    act = wf["actual"].to_numpy(float)
    la = np.log(act)
    base_mse = np.mean((la - np.log(wf["no_effect"].to_numpy(float))) ** 2)
    rows = []
    for k, label in MODELS.items():
        f = wf[k].to_numpy(float)
        err = act - f
        mse_log = np.mean((la - np.log(f)) ** 2)
        d_act = np.sign(act - wf["iv0"].to_numpy(float))
        d_f = np.sign(f - wf["iv0"].to_numpy(float))
        moving = d_f != 0
        hit = float(np.mean(d_act[moving] == d_f[moving])) if moving.any() else float("nan")
        rows.append({"model": k, "Model": label, "RMSE (vol pts)": float(np.sqrt(np.mean(err ** 2))),
                     "MAE (vol pts)": float(np.mean(np.abs(err))), "Bias (vol pts)": float(np.mean(err)),
                     "OOS R2 vs no effect (%)": float((1 - mse_log / base_mse) * 100) if base_mse > 0 else float("nan"),
                     "Direction hit rate (%)": hit * 100 if np.isfinite(hit) else float("nan"),
                     "Forecasts": int(len(wf))})
    return pd.DataFrame(rows)


def residual_quantiles(wf: pd.DataFrame, model: str = "fitted", qs=QUANTILES) -> dict:
    """Quantiles of the out-of-sample log error log(actual / forecast)."""
    e = np.log(wf["actual"].to_numpy(float) / wf[model].to_numpy(float))
    e = e[np.isfinite(e)]
    return {float(q): float(np.quantile(e, q)) for q in qs}


def forecast_grid(spot_now: float, iv_now: float, beta: float, quantiles: dict,
                  moves=GRID_MOVES, paper_beta: float = PAPER_BETA) -> pd.DataFrame:
    """Expected settle vol at each spot level (% move from now), with empirical bands."""
    m = np.asarray(moves, float)
    spot = spot_now * (1 + m / 100.0)
    fitted = base_effect_vol(iv_now, spot_now, spot, beta)
    df = pd.DataFrame({"move_pct": m, "spot": spot, "fitted": fitted})
    for q, e in sorted(quantiles.items()):
        df[f"q{int(round(q * 100)):02d}"] = fitted * np.exp(e)
    df["paper"] = base_effect_vol(iv_now, spot_now, spot, paper_beta)
    df["const_dollar"] = base_effect_vol(iv_now, spot_now, spot, 0.0)
    df["no_effect"] = float(iv_now)
    df["dollar_vol"] = df["fitted"] / 100.0 * df["spot"]
    return df


def decompose_change(frame: pd.DataFrame, beta: float, horizon: int) -> dict:
    """Split the last ``horizon``-day DVOL change into base effect and residual."""
    h = int(horizon)
    if len(frame) <= h:
        raise ValueError("not enough history")
    now, then = frame.iloc[-1], frame.iloc[-1 - h]
    mech = float(base_effect_vol(then["iv"], then["spot"], now["spot"], beta))
    cd = float(base_effect_vol(then["iv"], then["spot"], now["spot"], 0.0))
    return {"start": frame.index[-1 - h], "end": frame.index[-1],
            "iv0": float(then["iv"]), "iv1": float(now["iv"]),
            "spot0": float(then["spot"]), "spot1": float(now["spot"]),
            "spot_move_pct": float((now["spot"] / then["spot"] - 1) * 100),
            "dv0": float(then["dollar_vol"]), "dv1": float(now["dollar_vol"]),
            "dv_move_pct": float((now["dollar_vol"] / then["dollar_vol"] - 1) * 100),
            "total": float(now["iv"] - then["iv"]),
            "mechanical": mech - float(then["iv"]), "residual": float(now["iv"]) - mech,
            "expected": mech, "const_dollar_expected": cd}


def verdict(log_err: float, quantiles: dict) -> str:
    """Read the latest residual against the historical error distribution."""
    if log_err > quantiles.get(0.90, np.inf):
        return "New risk: DVOL is well above what the base effect explains (above the 90th percentile of past errors)"
    if log_err < quantiles.get(0.10, -np.inf):
        return "Contraction: DVOL is well below what the base effect explains (below the 10th percentile)"
    if quantiles.get(0.25, -np.inf) <= log_err <= quantiles.get(0.75, np.inf):
        return "Base effect: the DVOL move is in line with the spot move (inside the middle 50% of past errors)"
    side = "above" if log_err > 0 else "below"
    return f"Mostly base effect: DVOL is a little {side} the base-effect path (between the 10th and 90th percentiles)"


def yearly_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per calendar year: averages, realized vol (365d) and daily spot-vol correlation."""
    r = np.log(frame["spot"]).diff()
    dv = np.log(frame["iv"]).diff()
    df = frame.assign(ret=r, dvol=dv)
    rows = []
    for yr, g in df.groupby(df.index.year):
        rows.append({"Year": str(yr), "Days": int(len(g)), "Avg spot": float(g["spot"].mean()),
                     "Avg DVOL": float(g["iv"].mean()), "Avg dollar vol": float(g["dollar_vol"].mean()),
                     "Realized vol (%)": float(g["ret"].std() * np.sqrt(365) * 100),
                     "Spot-vol corr": float(g["ret"].corr(g["dvol"]))})
    return pd.DataFrame(rows)


# ============================================================================
# Additions informed by the Gemini Deep Research report "The Base Effect and
# Lognormality in Bitcoin Volatility" (Sean's research). Every number below is
# computed from our own data; the report's figures are never used as data.
# ============================================================================

DECOMP_HORIZONS = (7, 30, 90, 180)
LOCAL_BETA_HORIZONS = (1, 7, 30, 90, 180)
SHOCKS = (0.25, 0.50)                    # liquidation dollar-vol shock scenarios (+25%, +50%)
PROJECTION_BETAS = (0.0, 0.5, PAPER_BETA, 1.0)
PROJECTION_LEVELS = {"BTC": (100_000, 60_000, 40_000, 20_000), "ETH": (4_000, 2_500, 1_500, 1_000)}
CORR_DAYS = 90
LONG_SPOT_SWITCH = pd.Timestamp("2019-01-01")   # Bitstamp for years before, Deribit perp from here


def decompose_window(frame: pd.DataFrame, h: int, end: int = -1) -> dict:
    """Exact log split of an h-day % vol move: ln(iv2/iv1) = ln(S1/S2) + ln(D2/D1).

    ln(S1/S2) is the pure base effect (what constant dollar vol would give);
    ln(D2/D1) is the genuine change in dollar vol. Vol-point version: the base
    effect alone takes iv1 to iv1 x S1/S2; the dollar-vol change does the rest."""
    i2 = len(frame) + end if end < 0 else end
    i1 = i2 - int(h)
    if i1 < 0:
        raise ValueError("not enough history")
    a, b = frame.iloc[i1], frame.iloc[i2]
    base = float(np.log(a["spot"] / b["spot"]))
    dvc = float(np.log(b["dollar_vol"] / a["dollar_vol"]))
    cd = float(a["iv"] * a["spot"] / b["spot"])
    return {"h": int(h), "start": frame.index[i1], "end": frame.index[i2],
            "spot1": float(a["spot"]), "spot2": float(b["spot"]), "iv1": float(a["iv"]), "iv2": float(b["iv"]),
            "dv1": float(a["dollar_vol"]), "dv2": float(b["dollar_vol"]),
            "total_log": base + dvc, "base_log": base, "dollar_log": dvc,
            "const_dollar_iv": cd, "base_pts": cd - float(a["iv"]), "dollar_pts": float(b["iv"]) - cd,
            "driver": "Base effect" if abs(base) >= abs(dvc) else "Dollar-vol change"}


def decomposition_table(frame: pd.DataFrame, horizons=DECOMP_HORIZONS) -> pd.DataFrame:
    return pd.DataFrame([decompose_window(frame, h) for h in horizons if h < len(frame)])


def rolling_decomposition(frame: pd.DataFrame, h: int) -> pd.DataFrame:
    """Daily series of the h-day split (log points x 100, i.e. roughly %)."""
    ls, ld = np.log(frame["spot"]), np.log(frame["dollar_vol"])
    out = pd.DataFrame({"base": -(ls.diff(h)) * 100, "dollar": ld.diff(h) * 100}, index=frame.index)
    out["total"] = out["base"] + out["dollar"]
    return out.dropna()


def local_beta(frame: pd.DataFrame, h: int, down_only: bool = False) -> dict:
    """beta from h-day changes: d ln(dollar vol) on d ln(spot), Newey-West SE
    (overlapping windows). Equals 1 + slope of d ln(DVOL) on d ln(spot)."""
    ls, ld = np.log(frame["spot"]), np.log(frame["dollar_vol"])
    d = pd.DataFrame({"x": ls.diff(h), "y": ld.diff(h)}).dropna()
    if down_only:
        d = d[d["x"] < 0]
    if len(d) < 30:
        return {"h": h, "beta": float("nan"), "se": float("nan"), "n": int(len(d)), "r2": float("nan")}
    fit = fit_elasticity(np.exp(d["x"]), np.exp(d["y"]), hac_lags=max(int(h), 5))
    return {"h": h, "beta": fit["beta"], "se": fit["beta_se"], "n": fit["n"], "r2": fit["r2"]}


def horizon_betas(frame: pd.DataFrame, annual: dict | None = None) -> pd.DataFrame:
    """beta by horizon: local (h-day changes, all and down-moves only), the
    multi-year daily level fit, and (optionally) the annual-regime fit."""
    rows = []
    for h in LOCAL_BETA_HORIZONS:
        a, dn = local_beta(frame, h), local_beta(frame, h, down_only=True)
        rows.append({"Horizon": f"{h}d changes", "beta": a["beta"], "SE": a["se"], "beta (spot down only)": dn["beta"],
                     "SE (down)": dn["se"], "Obs": a["n"]})
    lv = fit_elasticity(frame["spot"], frame["dollar_vol"])
    rows.append({"Horizon": "Multi-year levels (daily)", "beta": lv["beta"], "SE": lv["beta_se"],
                 "beta (spot down only)": float("nan"), "SE (down)": float("nan"), "Obs": lv["n"]})
    if annual is not None and np.isfinite(annual.get("beta", np.nan)):
        rows.append({"Horizon": f"Annual regimes ({annual['label']})", "beta": annual["beta"], "SE": annual["se"],
                     "beta (spot down only)": float("nan"), "SE (down)": float("nan"), "Obs": annual["n"]})
    return pd.DataFrame(rows)


def annual_regimes(spot: pd.Series, iv: pd.Series | None = None, min_days: int = 120) -> pd.DataFrame:
    """Per calendar year from consecutive daily closes: mean spot, realized dollar
    vol SD(dS) x sqrt(365), realized % vol SD(ln return) x sqrt(365), and (if iv
    given) average DVOL and implied dollar vol (mean of DVOL x spot)."""
    s = pd.Series(spot, dtype=float).dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    gap = s.index.to_series().diff().dt.days
    ds = s.diff().where(gap == 1)
    r = np.log(s).diff().where(gap == 1)
    rows = []
    for yr, g in s.groupby(s.index.year):
        dsy, ry = ds[g.index].dropna(), r[g.index].dropna()
        if len(ry) < min_days:
            continue
        row = {"Year": int(yr), "Days": int(len(ry)), "Mean spot": float(g.mean()), "Min spot": float(g.min()),
               "Max spot": float(g.max()), "Realized $ vol": float(dsy.std() * np.sqrt(365)),
               "Realized % vol": float(ry.std() * np.sqrt(365) * 100)}
        if iv is not None:
            j = pd.concat([pd.Series(iv, dtype=float).rename("iv"), g.rename("spot")], axis=1, sort=True).dropna()
            row["Avg DVOL"] = float(j["iv"].mean()) if len(j) else float("nan")
            row["Implied $ vol"] = float((j["iv"] / 100 * j["spot"]).mean()) if len(j) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def annual_cev_fit(table: pd.DataFrame, col: str = "Realized $ vol", years=None) -> dict:
    """Log-log CEV fit across annual regimes: ln($ vol) = a + beta ln(mean spot),
    classic OLS SE (df = n - 2), t-stats against beta 0 and beta 1."""
    t = table.dropna(subset=[col])
    if years is not None:
        t = t[t["Year"].between(*years)]
    n = len(t)
    if n < 4:
        return {"beta": float("nan"), "se": float("nan"), "n": n, "r2": float("nan"), "alpha": float("nan"),
                "label": ""}
    x, y = np.log(t["Mean spot"].to_numpy()), np.log(t[col].to_numpy())
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = res @ res / (n - 2)
    se = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
    r2 = float(1 - (res @ res) / ((y - y.mean()) @ (y - y.mean())))
    yrs = f"{int(t['Year'].min())}–{int(t['Year'].max())}"
    return {"alpha": float(coef[0]), "beta": float(coef[1]), "se": se, "n": n, "r2": r2,
            "t0": float(coef[1] / se), "t1": float((coef[1] - 1) / se), "label": f"{n} years {yrs}"}


def rolling_spot_vol_corr(frame: pd.DataFrame, window: int = CORR_DAYS) -> pd.Series:
    r = np.log(frame["spot"]).diff()
    dv = np.log(frame["iv"]).diff()
    return r.rolling(window).corr(dv).rename("corr")


def add_shock_scenarios(grid: pd.DataFrame, shocks=SHOCKS) -> pd.DataFrame:
    """Scenario only: a dollar-vol shock of +x on top of the settle path scales % vol by (1 + x)."""
    g = grid.copy()
    for x in shocks:
        g[f"shock_{int(round(x * 100))}"] = g["fitted"] * (1 + x)
    return g


def projections(spot_now: float, iv_now: float, beta_fit: float, levels, yearly: pd.DataFrame | None = None) -> pd.DataFrame:
    """Vol at fixed spot levels under beta 0 / 0.5 / note 0.65 / 1 / fitted, anchored
    at today's spot and DVOL, plus implied dollar vol at the fitted beta and the
    closest year in our own history (by average spot) for reference."""
    rows = []
    for lvl in levels:
        row = {"Spot": float(lvl)}
        for b in PROJECTION_BETAS:
            row[f"beta {b:g}"] = float(base_effect_vol(iv_now, spot_now, lvl, b))
        row["Fitted beta"] = float(base_effect_vol(iv_now, spot_now, lvl, beta_fit))
        row["$ vol at fitted"] = row["Fitted beta"] / 100 * lvl
        if yearly is not None and len(yearly):
            k = (np.log(yearly["Avg spot"]) - np.log(lvl)).abs().idxmin()
            y = yearly.loc[k]
            row["Closest year (our data)"] = (f"{y['Year']}: avg spot {y['Avg spot']:,.0f}, DVOL {y['Avg DVOL']:.2f}, "
                                              f"RV {y['Realized vol (%)']:.2f}")
        rows.append(row)
    return pd.DataFrame(rows)


def long_btc_spot(data_dir=None, recent: pd.Series | None = None) -> pd.Series:
    """BTC daily closes from the committed CSVs: Bitstamp before 2019, Deribit
    BTC-PERPETUAL from 2019 (one source per calendar year), topped up with
    ``recent`` closes."""
    from pathlib import Path
    d = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data"
    bs = pd.read_csv(d / "bitstamp_btc_daily.csv", parse_dates=["timestamp"])
    dr = pd.read_csv(d / "deribit_btc_daily.csv", parse_dates=["timestamp"])
    a = pd.Series(bs["close"].astype(float).values, index=bs["timestamp"].dt.normalize().values)
    b = pd.Series(dr["close"].astype(float).values, index=dr["timestamp"].dt.normalize().values)
    s = pd.concat([a[a.index < LONG_SPOT_SWITCH], b[b.index >= LONG_SPOT_SWITCH]])
    if recent is not None and len(recent):
        recent = pd.Series(recent, dtype=float)
        s = pd.concat([s[~s.index.isin(recent.index)], recent[recent.index >= LONG_SPOT_SWITCH]])
    s = s.sort_index()
    return s[~s.index.duplicated(keep="last")]


# ============================================================================
# Risk reversals vs the base-effect backbone
# ----------------------------------------------------------------------------
# If vol follows spot as sigma(S) = sigma_ATM x (S / S0)^(beta - 1), a smile that
# only reflected that backbone would price a 25-delta strike K at
# sigma_ATM x (K / S)^(beta - 1). The backbone RR (call minus put, vol points)
# is what the base effect alone "explains"; market RR minus backbone RR is the
# extra put premium (spot-vol correlation / crash premium in the SABR split).
# ============================================================================

RR_TENORS = (7, 30, 90)
RR_DELTA = 0.25
_Z25 = 0.6744897501960817            # N^-1(0.75)


def strike_from_delta(spot, sigma, t_years, is_call: bool, delta: float = RR_DELTA):
    """Strike with |BS delta| = delta (r = 0, spot delta, the convention in lib/surface.bs_delta)."""
    from scipy.stats import norm
    sigma, t = np.asarray(sigma, float), np.asarray(t_years, float)
    d1 = norm.ppf(delta) if is_call else norm.ppf(1 - delta)
    sq = sigma * np.sqrt(t)
    return np.asarray(spot, float) * np.exp(-d1 * sq + 0.5 * sq * sq)


def backbone_vol(sigma_atm, strike, spot, beta):
    return np.asarray(sigma_atm, float) * (np.asarray(strike, float) / np.asarray(spot, float)) ** (np.asarray(beta, float) - 1.0)


def backbone_rr(sigma_atm, t_years, beta, sigma_call=None, sigma_put=None):
    """Base-effect RR in vol points for 25-delta strikes. Strikes come from each
    wing's own market vol when given (else from sigma_atm). Spot cancels out."""
    sc = sigma_atm if sigma_call is None else sigma_call
    sp = sigma_atm if sigma_put is None else sigma_put
    kc = strike_from_delta(1.0, sc, t_years, True)
    kp = strike_from_delta(1.0, sp, t_years, False)
    return 100 * (backbone_vol(sigma_atm, kc, 1.0, beta) - backbone_vol(sigma_atm, kp, 1.0, beta))


def beta_for_tenor(hb: pd.DataFrame, dte: float, col: str = "beta") -> float:
    """Local beta interpolated in log-days between the h-day change estimates (clamped)."""
    rows = hb[hb["Horizon"].str.endswith("d changes")]
    h = rows["Horizon"].str.replace("d changes", "", regex=False).astype(float).to_numpy()
    b = rows[col].to_numpy(float)
    ok = np.isfinite(b)
    if not ok.any():
        return float("nan")
    return float(np.interp(np.log(max(float(dte), 1.0)), np.log(h[ok]), b[ok]))


def rr_betas(base: dict) -> dict:
    """name -> function(dte) giving the beta used for the backbone RR."""
    hb = base["horizon_betas"]
    return {
        f"Fitted beta {base['beta_now']:.2f}": lambda d: base["beta_now"],
        f"Note beta {PAPER_BETA:.2f}": lambda d: PAPER_BETA,
        "Horizon beta (all moves)": lambda d: beta_for_tenor(hb, d, "beta"),
        "Horizon beta (spot down)": lambda d: beta_for_tenor(hb, d, "beta (spot down only)"),
    }


def live_rr_table(vols: dict, betas: dict, min_dte: int = 2) -> pd.DataFrame:
    """Per listed expiry: market 25d RR vs backbone RR for each beta. ``vols`` is
    lib.surface.option_vols_by_dte output (decimal IVs keyed by DTE)."""
    rows = []
    for dte in sorted(vols.get("atm", {})):
        a, c, p = (vols.get(k, {}).get(dte) for k in ("atm", "call25", "put25"))
        if dte < min_dte or not all(v is not None and np.isfinite(v) and v > 0 for v in (a, c, p)):
            continue
        t = dte / 365.0
        row = {"DTE": int(dte), "ATM": a * 100, "25d call": c * 100, "25d put": p * 100,
               "Call strike / spot": float(strike_from_delta(1.0, c, t, True)),
               "Put strike / spot": float(strike_from_delta(1.0, p, t, False)),
               "Market RR": (c - p) * 100}
        for name, fn in betas.items():
            b = fn(dte)
            row[f"beta | {name}"] = b
            row[f"Backbone RR | {name}"] = float(backbone_rr(a, t, b, c, p))
            row[f"Residual | {name}"] = row["Market RR"] - row[f"Backbone RR | {name}"]
        rows.append(row)
    return pd.DataFrame(rows)


def rr_history(snaps: pd.DataFrame, betas: dict, tenors=RR_TENORS) -> pd.DataFrame:
    """Constant-tenor RR history from the recorded surface snapshots (atm_/call25_/put25_<dte>
    columns): market RR, backbone RR and residual per tenor and beta, one row per snapshot."""
    out = pd.DataFrame(index=snaps.index)
    for d in tenors:
        cols = [f"atm_{d}", f"call25_{d}", f"put25_{d}"]
        if not all(c in snaps.columns for c in cols):
            continue
        a, c, p = (pd.to_numeric(snaps[k], errors="coerce") for k in cols)
        ok = (a > 0) & (c > 0) & (p > 0)
        t = d / 365.0
        out[f"mkt_{d}"] = ((c - p) * 100).where(ok)
        for name, fn in betas.items():
            bb = pd.Series(backbone_rr(a.where(ok), t, fn(d), c.where(ok), p.where(ok)), index=snaps.index)
            out[f"bb_{d}|{name}"] = bb
            out[f"res_{d}|{name}"] = out[f"mkt_{d}"] - bb
    return out.dropna(how="all")


def daily_last(df: pd.DataFrame) -> pd.DataFrame:
    """Last snapshot per UTC day, index = naive date (matches the DVOL / spot frame)."""
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    d = df.set_axis(idx).sort_index()
    return d.groupby(d.index.normalize()).last()


def rr_driver_frame(hist_daily: pd.DataFrame, frame: pd.DataFrame, col: str, lookback: int = 7) -> pd.DataFrame:
    """Daily RR residual next to the trailing ``lookback``-day spot return (%) and DVOL change (pts)."""
    f = frame.assign(spot_ret=(frame["spot"] / frame["spot"].shift(lookback) - 1) * 100,
                     dvol_chg=frame["iv"] - frame["iv"].shift(lookback))
    j = pd.concat([hist_daily[col].rename("resid"), f[["spot_ret", "dvol_chg", "spot"]]], axis=1, sort=True)
    return j.dropna()


def rr_read(resid: float) -> str:
    if not np.isfinite(resid):
        return "n/a"
    if resid <= -2:
        return "Puts rich vs backbone"
    if resid >= 2:
        return "Puts cheap vs backbone"
    return "In line with backbone"


EVAL_WINDOWS = {"Full history": None, "Last 2 years": 730, "Last 12 months": 365}
DEFAULT_EVAL = "Full history"
ANCHOR_MODELS = ("fitted", "paper", "const_dollar")   # models the forecast grid can be built on


def analyse(iv: pd.Series, spot: pd.Series, asset: str = "BTC", long_spot: pd.Series | None = None) -> dict:
    """Everything that does not depend on the page's horizon / model / window choice.
    ``long_spot``: longer daily spot history for the annual-regime table (BTC)."""
    frame = build_frame(iv, spot)
    eb = expanding_beta(frame)
    out = {
        "frame": frame, "fit": fit_elasticity(frame["spot"], frame["dollar_vol"]),
        "beta_now": float(eb.iloc[-1]), "expanding_beta": eb, "rolling_beta": rolling_beta(frame),
        "wfs": {h: walk_forward(frame, h) for h in HORIZONS}, "yearly": yearly_table(frame),
        "as_of": frame.index[-1], "start": frame.index[0],
        "decomp_table": decomposition_table(frame), "rolling_corr": rolling_spot_vol_corr(frame),
    }
    long = long_spot if long_spot is not None else frame["spot"]
    ann = annual_regimes(long, frame["iv"])
    out["annual"] = ann
    out["annual_fit"] = annual_cev_fit(ann)
    out["annual_fit_2017"] = annual_cev_fit(ann, years=(2017, 2100))
    out["annual_fit_implied"] = annual_cev_fit(ann, col="Implied $ vol")
    out["horizon_betas"] = horizon_betas(frame, out["annual_fit"])
    out["projections"] = projections(float(frame["spot"].iloc[-1]), float(frame["iv"].iloc[-1]), out["beta_now"],
                                     PROJECTION_LEVELS.get(asset, ()), out["yearly"])
    return out


def model_beta(base: dict, model: str) -> float:
    return base["beta_now"] if model == "fitted" else FIXED_BETAS[model]


def eval_slice(wf: pd.DataFrame, eval_days: int | None) -> pd.DataFrame:
    """Forecasts whose target date falls inside the last ``eval_days`` days (all if None)."""
    if not eval_days:
        return wf
    return wf[wf["target"] > wf["target"].iloc[-1] - pd.Timedelta(days=int(eval_days))]


def view(base: dict, horizon: int = DEFAULT_HORIZON, model: str = "fitted", eval_days: int | None = None) -> dict:
    """Horizon / anchor-model / evaluation-window specific results on top of ``analyse``."""
    if model not in ANCHOR_MODELS:
        raise ValueError(f"model must be one of {ANCHOR_MODELS}")
    frame = base["frame"]
    wf = base["wfs"][horizon] if horizon in base["wfs"] else walk_forward(frame, horizon)
    wf_eval = eval_slice(wf, eval_days)
    q = residual_quantiles(wf_eval, model)
    beta = model_beta(base, model)
    dec = decompose_change(frame, beta, horizon)
    last_err = float(np.log(dec["iv1"] / dec["expected"]))
    stats = pd.concat([oos_stats(eval_slice(w, eval_days)).assign(Horizon=f"{h}d") for h, w in base["wfs"].items()],
                      ignore_index=True)
    return {**base, "horizon": int(horizon), "model": model, "beta": beta, "eval_days": eval_days,
            "wf": wf_eval, "quantiles": q, "stats": stats, "decomp": dec, "last_err": last_err,
            "verdict": verdict(last_err, q),
            "grid": add_shock_scenarios(forecast_grid(float(frame["spot"].iloc[-1]), float(frame["iv"].iloc[-1]), beta, q)),
            "rolling_decomp": rolling_decomposition(frame, horizon)}


# ============================================================================
# Data (real only): committed DVOL history + live Deribit top-up; Deribit perp closes
# ============================================================================

PERP_DAY_OFFSET = pd.Timedelta(hours=8)   # Deribit perp 1D candles open (and close) at 08:00 UTC


def closed_candles(spot: pd.Series, now: pd.Timestamp | None = None) -> pd.Series:
    """Drop the still-open daily perp candle. Index = candle open date (UTC); a
    candle labelled D closes at D+1 08:00 UTC."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
    closes_at = pd.DatetimeIndex(spot.index).normalize() + pd.Timedelta(days=1) + PERP_DAY_OFFSET
    return spot[closes_at <= now]


def _load_inputs(asset: str) -> tuple[pd.Series, pd.Series, str]:
    from lib import vol_regime as vr
    iv, source = vr._load_iv(asset)
    days = int((pd.Timestamp.now().normalize() - iv.index[0]).days) + 10
    spot = vr._load_close(asset, days)
    if spot is None or spot.empty:
        raise RuntimeError(f"no Deribit {asset} perpetual closes")
    spot = closed_candles(spot)
    return iv, spot, (f"{source}; spot = Deribit {vr.PERP_INSTRUMENT[asset]} daily close "
                      "(perp day runs 08:00–08:00 UTC, 8 h after the DVOL close; the unfinished day is dropped)")


try:
    import streamlit as st
    from lib.constants import TTL_DAILY_EXTERNAL

    # Daily closes only, so the once-a-day tier; the IV load underneath has its own TTL too.
    @st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner=False, max_entries=8)
    def cached_analysis(asset: str) -> dict:
        iv, spot, source = _load_inputs(asset)
        long = None
        if asset == "BTC":
            try:
                long = long_btc_spot(recent=spot)
            except Exception:
                long = None
        res = analyse(iv, spot, asset, long)
        res["annual_source"] = ("Bitstamp daily closes before 2019, Deribit BTC-PERPETUAL from 2019 (committed CSVs + live)"
                                if long is not None else f"Deribit {asset}-PERPETUAL daily closes")
        res["source"] = source
        return res

    @st.cache_data(ttl=120, show_spinner=False, max_entries=8)   # TTL_LONG tier: full option chain
    def cached_rr_inputs(asset: str) -> dict:
        """Live option vols by DTE, the raw chain for smiles, and recorded surface snapshots."""
        from lib import surface, history
        out = {"vols": {}, "chain": {}, "spot": None, "snaps": None, "error": None}
        try:
            out["vols"] = surface.option_vols_by_dte(asset)
            spot, by_dte = surface.parse_chain(asset)
            out["spot"], out["chain"] = spot, {int(k): v for k, v in (by_dte or {}).items()}
        except Exception as exc:
            out["error"] = f"live chain: {type(exc).__name__}"
        try:
            out["snaps"] = history.load_snapshots(asset, 400)
        except Exception:
            out["snaps"] = None
        return out
except ImportError:  # pragma: no cover
    pass
