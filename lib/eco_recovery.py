"""Maths for the three Ecoinometrics-inspired charts added 2026-12-13 (from their 11 Dec 2026 issue).

* ``day_streaks``: how many trading days in a row US spot BTC ETFs took in (or lost) money.
* ``recovery_episodes`` / ``recovery_fit`` / ``expected_recovery_days``: Bitcoin drawdowns of at
  least 5% since 2014, the time from each drawdown's low back to its previous peak against its
  depth, a log-linear fit, and the recovery time that fit implies for the open drawdown.
* The dot plot is in ``lib.fomc_dots``.
Drawn by ``lib.eco_recovery_charts``; titles are our own.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lib import ecoinometrics as eco

RECOVERY_MIN_DEPTH = 0.05
RECOVERY_FROM = "2014-01-01"


# ------------------------------------------------------------ ETF flow days in a row
def day_streaks(flows: pd.DataFrame) -> pd.DataFrame:
    """[date, flow, run] per trading day: ``run`` is +n on the n-th day in a row of net inflow and -n
    on the n-th day in a row of net outflow. Zero-flow days (Farside's placeholder before a session's
    prints are in) are dropped, as in ``eco.flow_streaks``; they neither extend nor break a run."""
    d = flows[["date", "flow"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["flow"].notna() & (d["flow"] != 0)].sort_values("date").reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=["date", "flow", "run"])
    sign = np.sign(d["flow"]).astype(int)
    grp = (sign != sign.shift()).cumsum()
    d["run"] = (d.groupby(grp).cumcount() + 1) * sign
    return d


# ------------------------------------------------------------ drawdown recovery time
def recovery_episodes(close: pd.Series, min_depth: float = RECOVERY_MIN_DEPTH,
                      active_from: str = RECOVERY_FROM) -> pd.DataFrame:
    """Drawdowns of a daily close series (see ``eco.drawdown_episodes``) with ``recovery_days``: calendar
    days from the low to the first close back at or above the peak (at least 1; NaN while open) and
    ``low_age`` for the open one (days from its low to the latest close)."""
    dd = eco.drawdown_episodes(close, min_depth, active_from)
    if dd.empty:
        return dd.assign(recovery_days=pd.Series(dtype=float), low_age=pd.Series(dtype=float))
    dd = dd.copy()
    rec = pd.to_datetime(dd["recovered"])
    low = pd.to_datetime(dd["trough_date"])
    dd["recovery_days"] = ((rec - low).dt.days).clip(lower=1).astype(float)
    last = pd.Timestamp(close.dropna().index.max())
    dd["low_age"] = np.where(dd["ongoing"].astype(bool), (last - low).dt.days, np.nan)
    return dd.reset_index(drop=True)


def recovery_fit(dd: pd.DataFrame) -> tuple[float, float] | None:
    """Least squares depth (%) = a + b * log10(recovery days) on finished drawdowns; None if under 5 points."""
    done = dd[~dd["ongoing"].astype(bool)].dropna(subset=["recovery_days"]) if len(dd) else dd
    if len(done) < 5:
        return None
    x = np.log10(done["recovery_days"].to_numpy(dtype=float))
    y = done["depth"].to_numpy(dtype=float) * 100
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def expected_recovery_days(depth: float, fit: tuple[float, float] | None) -> float | None:
    """Recovery time (days) the fit implies for a drawdown of ``depth`` (negative fraction, e.g. -0.68)."""
    if fit is None:
        return None
    a, b = fit
    if b >= 0:        # deeper drawdowns should take longer, so b < 0
        return None
    return float(10 ** ((depth * 100 - a) / b))


# ------------------------------------------------------------ fed funds target midpoints
PRE_COVID = "2020-02-28"


def target_midpoints(upper: pd.DataFrame, pre_covid: str = PRE_COVID) -> tuple[float | None, float | None]:
    """(latest, before COVID) midpoint of the fed funds target range from FRED DFEDTARU [date, value].
    The range has been 25 basis points wide since Dec 2008, so the midpoint is the upper bound less 0.125."""
    u = upper[["date", "value"]].dropna().copy()
    if u.empty:
        return None, None
    u["date"] = pd.to_datetime(u["date"])
    u = u.sort_values("date")
    cur = float(u["value"].iloc[-1]) - 0.125
    before = u[u["date"] <= pd.Timestamp(pre_covid)]
    return cur, (float(before["value"].iloc[-1]) - 0.125 if len(before) else None)
