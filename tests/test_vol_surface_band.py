"""The shaded High-Low band on the vol surface covers only the past week.

The lagged comparison curves (Yesterday / Week Ago / 1 Month Ago) still use
the full history; only the band and the ``ATM range`` stat are limited to
``SMILE_BAND_DAYS`` days, and the ``(Nd)`` labels report that window.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

from lib import cmd_vol, history, surface

_NOW = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
_DTES = [1, 3, 7, 14, 30, 60, 90, 180]
_CUR = {10: 120.0, 25: 63.0, 35: 55.0, 50: 51.8, 65: 50.0, 75: 52.0, 90: 66.0}


def _history(days_back: float, spike_days_ago: float | None = None,
             spike: float = 4.0, base: float = 0.50) -> pd.DataFrame:
    """Hourly decimal-IV history, flat at ``base`` except an optional spike."""
    idx = pd.date_range(end=pd.Timestamp(_NOW), periods=int(days_back * 24) + 1,
                        freq="h", tz="UTC")
    df = pd.DataFrame(base, index=idx, columns=_DTES, dtype=float)
    if spike_days_ago is not None:
        t = pd.Timestamp(_NOW) - pd.Timedelta(days=spike_days_ago)
        near = np.abs((idx - t).total_seconds()) <= 3 * 3600
        df.loc[near, :] = spike
    # Give the past week a modest, known range: 0.45 .. 0.60.
    week = idx >= pd.Timestamp(_NOW) - pd.Timedelta(days=7)
    wk_idx = idx[week]
    df.loc[wk_idx[: len(wk_idx) // 2], :] = 0.45
    df.loc[wk_idx[len(wk_idx) // 2:], :] = 0.60
    df.iloc[-1, :] = 0.518
    return df


def _build(hist: pd.DataFrame, dte: int = 1):
    def surface_history(asset, delta_key="delta50", days=45, **_k):
        return hist.copy(), False, "recorded snapshots"

    with patch.object(cmd_vol, "_now", lambda: _NOW), \
         patch.object(surface, "current_smile", lambda a, d: dict(_CUR)), \
         patch.object(history, "surface_history", surface_history):
        return cmd_vol.build_vol_surface_figure("BTC", dte)


def _band(fig):
    lo = next(t for t in fig.data if t.name == "_cloud_lo")
    hi = next(t for t in fig.data if t.name and t.name.startswith("High"))
    return dict(zip(hi.x, zip(lo.y, hi.y))), hi.name


def _atm_range_text(fig):
    for a in fig.layout.annotations:
        m = re.search(r"ATM range: <b>([\d.]+)</b> \((\d+)d\)", a.text or "")
        if m:
            return float(m.group(1)), int(m.group(2))
    return None


def test_band_ignores_spike_older_than_a_week():
    fig = _build(_history(44, spike_days_ago=35))
    band, name = _band(fig)
    assert name == "High–Low (7d)"
    for x, (lo, hi) in band.items():
        assert abs(lo - 45.0) < 1e-6, (x, lo)
        assert abs(hi - 60.0) < 1e-6, (x, hi)
    rng, days = _atm_range_text(fig)
    assert days == 7
    assert abs(rng - 15.0) < 1e-6


def test_band_keeps_extremes_inside_the_past_week():
    hist = _history(44, spike_days_ago=35)
    t = pd.Timestamp(_NOW) - pd.Timedelta(days=3)
    hist.loc[t, :] = 0.80
    fig = _build(hist)
    band, name = _band(fig)
    assert name == "High–Low (7d)"
    assert abs(band[50][1] - 80.0) < 1e-6
    rng, days = _atm_range_text(fig)
    assert days == 7 and abs(rng - 35.0) < 1e-6


def test_comparison_curves_still_use_full_history():
    fig = _build(_history(44, spike_days_ago=30))
    names = [t.name for t in fig.data if t.name and not t.name.startswith("_")]
    assert any(n.startswith("1 Month Ago") for n in names), names
    month = next(t for t in fig.data if t.name and t.name.startswith("1 Month Ago"))
    # The 30-day-old spike is still drawn as the 1 Month Ago curve ...
    assert max(month.y) > 300
    # ... but it no longer stretches the shaded band.
    band, _ = _band(fig)
    assert band[50][1] < 100


def test_short_history_labels_actual_span():
    fig = _build(_history(4))
    band, name = _band(fig)
    assert name == "High–Low (4d)"
    rng, days = _atm_range_text(fig)
    assert days == 4
    assert abs(rng - (band[50][1] - band[50][0])) < 1e-6
    assert len(band) >= 3


def test_history_just_under_a_week_labels_actual_span():
    fig = _build(_history(6.5))
    _, name = _band(fig)
    assert name == "High–Low (6d)"


def test_naive_index_is_handled():
    hist = _history(44, spike_days_ago=35)
    hist.index = hist.index.tz_localize(None)
    fig = _build(hist)
    band, name = _band(fig)
    assert name == "High–Low (7d)"
    assert band[50][1] < 100
