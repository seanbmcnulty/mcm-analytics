"""Bimodal Low/High implied-vol regime (lib/vol_regime.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lib import vol_regime as vr

FIX = Path(__file__).parent / "fixtures" / "dvol_utc_3y_to_20261128.csv"   # real Deribit DVOL closes


def _iv(asset):
    df = pd.read_csv(FIX, parse_dates=["date"]).set_index("date")
    return df[f"DVOL_{asset}_UTC"].astype(float)


def test_gaussian_boundary_equal_sd_is_weighted_midpoint():
    assert vr.gaussian_boundary([0.5, 0.5], [0.0, 2.0], [1.0, 1.0]) == pytest.approx(1.0)
    # more weight on the high component pulls the boundary towards the low mean
    b = vr.gaussian_boundary([0.25, 0.75], [0.0, 2.0], [1.0, 1.0])
    assert b == pytest.approx(1.0 - np.log(3) / 2)


def test_otsu_splits_two_clusters():
    x = np.r_[np.full(50, 10.0), np.full(30, 20.0)]
    assert vr.otsu_threshold(x) == pytest.approx(15.0)


def test_gmm_recovers_separated_components():
    x = np.r_[np.linspace(-0.5, 0.5, 300), np.linspace(4.5, 5.5, 100)]
    g = vr.fit_gmm(x)
    assert g["mu"] == pytest.approx([0.0, 5.0], abs=0.05)
    assert g["w"] == pytest.approx([0.75, 0.25], abs=0.01)
    assert 1.0 < vr.gaussian_boundary(g["w"], g["mu"], g["sd"]) < 4.0


def test_classify_hysteresis_and_min_spell():
    p = np.array([0.1, 0.6, 0.65, 0.8, 0.9, 0.5, 0.4, 0.35, 0.2, 0.1, 0.1, 0.1])
    s = vr.classify(p, enter=0.7, exit_=0.3, min_days=1)
    # 0.6/0.65 are not enough to enter; 0.5/0.4/0.35 are not enough to leave
    assert s.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    # a 2-day High blip inside a Low run is merged away by min_days=5
    blip = np.r_[np.zeros(10), [0.9, 0.9], np.zeros(10)]
    assert vr.classify(blip, min_days=5).tolist() == [0] * 22
    # ...but a still-open spell at the end is kept (no look-ahead rewrite)
    tail = np.r_[np.zeros(10), [0.9, 0.9]]
    assert vr.classify(tail, min_days=5).tolist()[-2:] == [1, 1]


def test_spells_and_forward_stats():
    assert vr.spells([0, 0, 1, 1, 1, 0]) == [(0, 1, 0), (2, 4, 1), (5, 5, 0)]
    close = pd.Series(np.exp(np.arange(40) * 0.01) * 100, index=pd.date_range("2026-01-01", periods=40))
    f = vr.forward_stats(close, horizon=5)
    assert f["fwd_ret"].iloc[0] == pytest.approx((np.exp(0.05) - 1) * 100)
    assert f["fwd_rv"].iloc[0] == pytest.approx(0.0, abs=1e-9)        # constant returns -> zero vol
    assert f["fwd_ret"].iloc[-1] != f["fwd_ret"].iloc[-1]             # NaN: no future data


@pytest.mark.parametrize("asset,lo,hi", [("BTC", 40.0, 47.0), ("ETH", 56.0, 64.0)])
def test_markov_threshold_on_real_3y_dvol(asset, lo, hi):
    iv = _iv(asset)
    res = vr.analyse(iv, close=None, window_days=1095)
    assert res["method"] == "markov"
    assert lo < res["threshold"] < hi
    # the cross-checks land in the same neighbourhood
    assert abs(res["gmm_threshold"] - res["threshold"]) < 6
    assert abs(res["otsu_threshold"] - res["threshold"]) < 6
    # 28 Nov 2026 close: BTC 54.45, ETH 66.32, both above threshold -> High
    assert res["as_of"] == pd.Timestamp("2026-11-28")
    assert res["current_regime"] == "High" and res["current_p_high"] > 0.9
    st = res["states"].values
    assert set(np.unique(st)) == {0, 1}
    # completed spells respect the minimum length
    assert all(b - a + 1 >= vr.MIN_SPELL_DAYS for a, b, _ in vr.spells(st)[1:-1])
    assert res["table"]["% of days"].sum() == pytest.approx(100.0)


def test_merge_iv_live_overrides_csv():
    csv = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2026-11-01", periods=3))
    live = pd.Series([30.0, 40.0], index=pd.date_range("2026-11-03", periods=2))
    m = vr.merge_iv(csv, live)
    assert m.tolist() == [1.0, 2.0, 30.0, 40.0]
    assert vr.merge_iv(csv, None).equals(csv)


def test_dvol_csv_columns_exist():
    for a in vr.REGIME_ASSETS:
        s = vr.dvol_from_csv(a)
        assert len(s) > 1000 and s.index.is_monotonic_increasing
