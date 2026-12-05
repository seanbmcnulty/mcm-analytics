"""Offline tests for Macro Event Impact calendar top-up, consensus anchors,
reference-month labels, and the stale-print guard."""
from __future__ import annotations

from datetime import date, datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd

from lib import macro_calendar as mc
from lib import macro

# Bundled CSV as of this change, plus a trimmed "stale" snapshot that mimics
# what the page had before the 6 Nov 2026 (October-reference) NFP was added.
REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "data" / "macro_events_calendar.csv"

STALE_TAIL = """date,event,actual,consensus,prior,currency
2026-09-04,NFP,162,55,21,USD
2026-09-11,CPI YoY,3.4,3.4,3.4,USD
2026-09-16,FOMC Rate Decision,4,4,3.75,USD
2026-10-02,NFP,29,90,162,USD
2026-10-28,FOMC Rate Decision,4,4,4,USD
2026-12-04,NFP,,,,USD
2026-12-09,FOMC Rate Decision,,,,USD
2026-12-10,CPI YoY,,,,USD
"""

# FRED current vintage around the missing prints. PAYEMS revisions: August
# 186 and September 60 are the *current* vintage; the CSV first prints are
# 162 (4 Sep / August) and 29 (2 Oct / September). October 165 is still the
# first print. CPIAUCNS has no October 2025 index, so Oct 2026 YoY cannot
# be formed.
PAYEMS = {
    "2026-07": 158882.0,
    "2026-08": 159068.0,  # current vintage; first print on 4 Sep was +162
    "2026-09": 159128.0,  # current vintage; first print on 2 Oct was +29
    "2026-10": 159293.0,  # first print +165, released 6 Nov 2026
}
CPI = {
    "2025-09": 324.800,
    "2025-10": None,  # not collected (2025 shutdown)
    "2025-11": 324.122,
    "2026-08": 334.980,
    "2026-09": 336.940,  # 3.7% YoY, released 14 Oct 2026
    "2026-10": 337.511,  # index exists; YoY officially unpublished
}

TODAY = date(2026, 12, 3)


def _stale_df() -> pd.DataFrame:
    return pd.read_csv(StringIO(STALE_TAIL))


def test_reference_month_is_the_month_before_the_release():
    assert mc.reference_month_label(date(2026, 11, 6), mc.EVENT_NFP) == "Oct 2026"
    assert mc.reference_month_label(date(2026, 10, 2), mc.EVENT_NFP) == "Sep 2026"
    assert mc.reference_month_label(date(2026, 12, 4), mc.EVENT_NFP) == "Nov 2026"
    assert mc.reference_month_label(date(2026, 10, 14), mc.EVENT_CPI) == "Sep 2026"
    assert mc.reference_month_label(date(2026, 11, 10), mc.EVENT_CPI) == "Oct 2026"
    assert mc.reference_month_label(date(2026, 10, 28), mc.EVENT_FOMC) is None


def test_parse_forecast_token():
    assert mc.parse_forecast_token("90K") == 90.0
    assert mc.parse_forecast_token("165K") == 165.0
    assert mc.parse_forecast_token("3.7%") == 3.7
    assert mc.parse_forecast_token("4.25%") == 4.25
    assert mc.parse_forecast_token("") is None
    assert mc.parse_forecast_token(None) is None


def test_fred_nfp_and_cpi_and_unpublished_october_yoy():
    nfp = mc.fred_actual_from_maps(date(2026, 11, 6), mc.EVENT_NFP, PAYEMS, CPI)
    assert nfp == 165.0
    cpi = mc.fred_actual_from_maps(date(2026, 10, 14), mc.EVENT_CPI, PAYEMS, CPI)
    assert cpi == 3.7
    # Year-ago October 2025 index is missing: do not invent a YoY.
    assert mc.fred_actual_from_maps(date(2026, 11, 10), mc.EVENT_CPI, PAYEMS, CPI) is None


def test_stale_guard_flags_missing_october_nfp_and_september_cpi():
    missing = mc.missing_released_actuals(_stale_df(), TODAY)
    keys = {(m["date"], m["event"]) for m in missing}
    assert ("2026-11-06", "NFP") in keys
    assert ("2026-10-14", "CPI YoY") in keys
    # Known official gap is excluded; November-reference NFP is still upcoming.
    assert ("2026-11-10", "CPI YoY") not in keys
    assert ("2026-12-04", "NFP") not in keys


def test_refresh_adds_missing_prints_without_overwriting_first_prints():
    df, meta = mc.refresh_calendar(
        _stale_df(),
        today=TODAY,
        now_utc=datetime(2026, 12, 3, 0, 20, tzinfo=timezone.utc),
        payems=PAYEMS,
        cpi={k: v for k, v in CPI.items() if v is not None},
        forecasts=[],
        fetch_live=False,
    )
    def row(iso, event):
        hit = df[(df["date"] == pd.Timestamp(iso)) & (df["event"] == event)]
        assert len(hit) == 1, (iso, event, df.tail())
        return hit.iloc[0]

    oct_nfp = row("2026-11-06", "NFP")
    assert float(oct_nfp["actual"]) == 165
    assert oct_nfp["reference_month"] == "Oct 2026"
    assert float(oct_nfp["prior"]) == 29  # first print of the September report

    sep_cpi = row("2026-10-14", "CPI YoY")
    assert float(sep_cpi["actual"]) == 3.7
    assert sep_cpi["reference_month"] == "Sep 2026"

    # First prints already in the CSV are not rewritten to the revised vintage
    # (August +186, September +60 in current FRED).
    assert float(row("2026-09-04", "NFP")["actual"]) == 162
    assert float(row("2026-10-02", "NFP")["actual"]) == 29

    # October CPI YoY stays blank and is noted, not fabricated.
    oct_cpi = row("2026-11-10", "CPI YoY")
    assert pd.isna(oct_cpi["actual"]) or str(oct_cpi["actual"]).strip() == ""
    assert "did not publish" in str(oct_cpi["note"]).lower()

    # November-reference NFP is scheduled, not fabricated.
    nov = row("2026-12-04", "NFP")
    assert pd.isna(nov["actual"]) or str(nov["actual"]).strip() == ""
    assert nov["reference_month"] == "Nov 2026"

    added = {(a["date"], a["event"]) for a in meta["added_actuals"]}
    assert ("2026-11-06", "NFP") in added
    assert ("2026-10-14", "CPI YoY") in added
    stale = {(s["date"], s["event"]) for s in meta["stale"]}
    assert ("2026-11-06", "NFP") not in stale
    assert ("2026-10-14", "CPI YoY") not in stale


def test_refresh_fills_blank_consensus_from_live_feed_only():
    forecasts = [
        {"date": "2026-12-04", "event": "NFP", "consensus": 90.0,
         "source": "ShowMyTrades", "as_of": "2026-12-03T00:10:03Z"},
        {"date": "2026-12-09", "event": "FOMC Rate Decision", "consensus": 4.25,
         "source": "ShowMyTrades", "as_of": "2026-12-03T00:10:03Z"},
    ]
    # Put a researched consensus on the October NFP row; live must not overwrite it.
    src = _stale_df()
    df, meta = mc.refresh_calendar(
        src, today=TODAY, payems=PAYEMS,
        cpi={k: v for k, v in CPI.items() if v is not None},
        forecasts=forecasts, fetch_live=False,
    )
    nov = df[(df["date"] == pd.Timestamp("2026-12-04")) & (df["event"] == "NFP")].iloc[0]
    assert float(nov["consensus"]) == 90
    fomc = df[(df["date"] == pd.Timestamp("2026-12-09")) & (df["event"] == "FOMC Rate Decision")].iloc[0]
    assert float(fomc["consensus"]) == 4.25
    filled = {(f["date"], f["event"]) for f in meta["filled_consensus"]}
    assert ("2026-12-04", "NFP") in filled
    assert meta["consensus_source"] == "ShowMyTrades"


def test_scenario_anchor_prefers_consensus_and_labels_last_print():
    upcoming = pd.Series({
        "date": pd.Timestamp("2026-12-04"),
        "event": "NFP",
        "consensus": 90,
        "consensus_num": 90.0,
        "consensus_source": "ShowMyTrades",
        "consensus_as_of": "2026-12-03T00:10:03Z",
    })
    hist = pd.DataFrame([{"date": pd.Timestamp("2026-11-06"), "actual": 165, "actual_num": 165.0}])
    anchor = mc.scenario_anchor(upcoming, hist)
    assert anchor["basis"] == "consensus" and anchor["value"] == 90
    assert anchor["source"] == "ShowMyTrades"

    blank = pd.Series({"date": pd.Timestamp("2026-12-10"), "event": "CPI YoY", "consensus": "", "consensus_num": float("nan")})
    fallback = mc.scenario_anchor(blank, pd.DataFrame([
        {"date": pd.Timestamp("2026-10-14"), "actual": 3.7, "actual_num": 3.7},
    ]))
    assert fallback["basis"] == "last print" and fallback["value"] == 3.7


def test_bundled_csv_has_october_reference_nfp_and_is_not_stale():
    raw = pd.read_csv(CSV)
    oct_nfp = raw[(raw["date"] == "2026-11-06") & (raw["event"] == "NFP")]
    assert len(oct_nfp) == 1
    assert float(oct_nfp.iloc[0]["actual"]) == 165
    assert float(oct_nfp.iloc[0]["consensus"]) == 65
    assert float(oct_nfp.iloc[0]["prior"]) == 29
    sep_cpi = raw[(raw["date"] == "2026-10-14") & (raw["event"] == "CPI YoY")]
    assert len(sep_cpi) == 1 and float(sep_cpi.iloc[0]["actual"]) == 3.7
    nov = raw[(raw["date"] == "2026-12-04") & (raw["event"] == "NFP")]
    assert len(nov) == 1
    assert float(nov.iloc[0]["actual"]) == -6
    assert float(nov.iloc[0]["consensus"]) == 90
    assert float(nov.iloc[0]["prior"]) == 165
    missing = mc.missing_released_actuals(raw, TODAY)
    keys = {(m["date"], m["event"]) for m in missing}
    assert ("2026-11-06", "NFP") not in keys
    assert ("2026-10-14", "CPI YoY") not in keys
    assert ("2026-12-04", "NFP") not in keys


def test_november_nfp_auto_fills_once_fred_has_the_print(tmp_path):
    """If the bundled row is still blank, PAYEMS for 2026-11 fills the actual
    without a hand edit. First prints already on file are left alone."""
    raw = pd.read_csv(CSV)
    blank = raw.copy()
    mask = (blank["date"].astype(str) == "2026-12-04") & (blank["event"] == "NFP")
    blank.loc[mask, "actual"] = float("nan")
    path = tmp_path / "calendar.csv"
    blank.to_csv(path, index=False)
    payems = dict(PAYEMS)
    payems["2026-11"] = 159293.0 + 80  # +80k invented only inside this test
    df, meta = mc.refresh_calendar(
        path, today=date(2026, 12, 4),
        payems=payems, cpi={k: v for k, v in CPI.items() if v is not None},
        forecasts=[], fetch_live=False,
    )
    nov = df[(df["date"] == pd.Timestamp("2026-12-04")) & (df["event"] == "NFP")].iloc[0]
    assert float(nov["actual"]) == 80
    assert nov["reference_month"] == "Nov 2026"
    assert any(a["date"] == "2026-12-04" and a["event"] == "NFP" for a in meta["added_actuals"])

    kept, _ = mc.refresh_calendar(
        CSV, today=date(2026, 12, 5),
        payems=payems, cpi={k: v for k, v in CPI.items() if v is not None},
        forecasts=[], fetch_live=False,
    )
    first = kept[(kept["date"] == pd.Timestamp("2026-12-04")) & (kept["event"] == "NFP")].iloc[0]
    assert float(first["actual"]) == -6


def test_load_macro_calendar_accepts_the_updated_csv():
    cal = macro.load_macro_calendar(CSV)
    assert cal is not None and not cal.empty
    assert "release_time_utc" in cal.columns
    oct_nfp = cal[(cal["date"] == pd.Timestamp("2026-11-06")) & (cal["event"] == "NFP")]
    assert len(oct_nfp) == 1
    assert float(oct_nfp.iloc[0]["actual"]) == 165


def test_calendar_builder_ensures_pandas_when_actions_env_omits_it():
    """The weekly job used to install only requests; ensure_pandas must exist
    and be a no-op here (pandas is already installed)."""
    import importlib.util
    from pathlib import Path
    import sys
    path = Path(__file__).resolve().parents[1] / "tools" / "build_macro_calendar.py"
    assert "def ensure_pandas" in path.read_text(encoding="utf-8")
    name = "mcm_build_macro_calendar_testmod"
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ensure_pandas()
    import pandas  # noqa: F401
