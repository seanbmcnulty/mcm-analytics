"""Chart Blasts fixes (17 Dec 2026).

1. Spot Vol RV-IV basis: the blast asks for 125 hourly days (90 display + 30 RV
   warm-up + 5 padding); with Deribit down the spot fallback used to refuse
   windows over 120 days, leaving near-blank placeholders. Now long intraday
   windows are fetched in <=120-day chunks, proxy spot data is labelled, and
   insufficient history becomes an explicit skip notice instead of a PNG.
2. MCM Bot: the selected-expiry /vol_smile and the per-expiry vol surfaces both
   sent the selected expiry (BTC/ETH 01-Jan-2027 twice).

No network and no Telegram sends."""
import ast
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lib import deribit, history, spot_fallback  # noqa: E402

H = 3_600_000
D = 86_400_000


class Resp:
    def __init__(self, payload, status=200):
        self._p, self.status_code = payload, status

    def json(self):
        return self._p


def _price(sec):
    return 50_000 + 800 * np.sin(sec / 86_400 / 3.0) + 150 * np.sin(sec / 3600 / 5.0)


def bitstamp_hourly(url, params=None, headers=None, timeout=None, oldest=None):
    """Bitstamp-like: newest ``limit`` hourly candles at or before ``end``."""
    assert "bitstamp.net" in url, url
    end = int(params["end"]) // 3600 * 3600
    start = int(params["start"]) // 3600 * 3600
    limit = int(params.get("limit", 1000))
    rows = []
    t = end
    while t >= start and len(rows) < limit:
        if oldest is None or t >= oldest:
            p = _price(t)
            rows.append({"timestamp": str(t), "open": str(p), "high": str(p * 1.001),
                         "low": str(p * 0.999), "close": str(p), "volume": "1"})
        t -= 3600
    return Resp({"data": {"ohlc": rows}})


@pytest.fixture(autouse=True)
def _fresh():
    spot_fallback.reset_cache()
    deribit.reset_breaker()
    yield
    spot_fallback.reset_cache()
    deribit.reset_breaker()


def _now_hour_ms():
    return int(time.time() // 3600 * 3600 * 1000)


# ------------------------------------------------------------- (a) >120 days
def test_125_day_hourly_fallback_is_fetched_in_chunks_and_merged():
    end = _now_hour_ms()
    start = end - 125 * D
    df = spot_fallback.ohlc("BTC-PERPETUAL", "60", start, end, get=bitstamp_hourly)
    assert df is not None and not df.empty
    ts = pd.to_datetime(df["timestamp"])
    assert ts.is_monotonic_increasing and not ts.duplicated().any()
    assert ts.iloc[0] <= pd.Timestamp(start // 1000, unit="s") + pd.Timedelta(hours=1)
    assert ts.iloc[-1] >= pd.Timestamp(end // 1000, unit="s") - pd.Timedelta(hours=1)
    assert len(df) >= 125 * 24 - 2
    assert "Bitstamp BTC-USD spot" in df.attrs["source"]


def test_chunk_failure_returns_none_not_a_short_history():
    end = _now_hour_ms()
    start = end - 125 * D
    older_cut = (end - 120 * D) // 1000  # older chunk starts before this

    def flaky(url, params=None, headers=None, timeout=None):
        if int(params["end"]) < older_cut + 3600 and int(params["start"]) < older_cut:
            raise ConnectionError("older chunk down")
        return bitstamp_hourly(url, params, headers, timeout)

    def dead_older(url, params=None, headers=None, timeout=None):
        # Every source fails for requests that reach into the older chunk.
        if int(params.get("end", 0) or 0) and int(params["end"]) <= older_cut + 7200 and "bitstamp" in url:
            raise ConnectionError("down")
        if "bitstamp" not in url:
            raise ConnectionError("down")
        return bitstamp_hourly(url, params, headers, timeout)

    assert spot_fallback.ohlc("BTC-PERPETUAL", "60", start, end, get=dead_older) is None


def test_windows_beyond_caps_are_still_refused():
    called = []
    end = _now_hour_ms()
    assert spot_fallback.ohlc("BTC-PERPETUAL", "60", end - 401 * D, end,
                              get=lambda *a, **k: called.append(1)) is None
    assert spot_fallback.ohlc("BTC-PERPETUAL", "1D", end - 401 * D, end,
                              get=lambda *a, **k: called.append(1)) is None
    assert not called


def _load_page_functions(path, names, extra=None):
    """Exec selected top-level defs/assigns from a Streamlit page without running the page."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    body = []
    # Pages wrap their body in try/finally (memory reclamation, 25 Dec 2026);
    # look inside that try for the page's top-level defs.
    top = []
    for node in tree.body:
        if isinstance(node, ast.Try):
            top.extend(node.body)
        else:
            top.append(node)
    for node in top:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = [d for d in node.decorator_list if "cache_data" not in ast.unparse(d)]
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            body.append(node)
    import html
    ns = {"html": html, "pd": pd, "np": np, "go": go, "datetime": datetime, "timedelta": timedelta,
          "timezone": timezone, "history": history}
    ns.update(extra or {})
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, missing
    return ns


SV_NAMES = {
    "RV_WINDOW_DAYS", "CHART_HEIGHT", "_normalize_dt_index", "_realized_vol_series",
    "_insufficient_data_fig", "RV_COVERAGE_SLACK", "_rv_coverage_gap", "_rv_iv_basis_result",
    "_rv_iv_basis_series", "_proxy_label", "_add_proxy_note", "_skipped_fig", "_skip_reason",
    "_rv_iv_basis_chart", "_rv_iv_basis_figure", "_rv_iv_basis_spread_chart",
    "send_asset_report_to_telegram",
}


def _cvol(days, start_days_ago=None):
    now = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    idx = pd.date_range(now - pd.Timedelta(days=days), now, freq="h")
    return pd.Series(45 + 2 * np.sin(np.arange(len(idx)) / 50.0), index=idx)


def _sv_ns(monkeypatch, candles_days=200, proxy=None, cvol_ok=True):
    end = pd.Timestamp(datetime.now(timezone.utc)).floor("h").tz_localize(None)
    idx = pd.date_range(end - pd.Timedelta(days=candles_days), end, freq="h")
    closes = [_price(int(t.timestamp())) for t in idx]

    def perp_ohlc(asset, days=120, resolution="1D"):
        cut = end - pd.Timedelta(days=days)
        df = pd.DataFrame({"open": closes, "high": closes, "low": closes, "close": closes,
                           "volume": 1.0}, index=idx)
        df.index.name = "timestamp"
        df = df[df.index >= cut].copy()
        df.index = df.index.tz_localize("UTC")   # history.perp_ohlc returns tz-aware UTC
        if proxy:
            df.attrs["source"] = proxy
        return df

    monkeypatch.setattr(history, "perp_ohlc", perp_ohlc)
    from lib.constants import PLOTLY_LAYOUT
    ns = _load_page_functions("pages/08_Spot_Vol_Correlation.py", SV_NAMES,
                              {"PLOTLY_LAYOUT": PLOTLY_LAYOUT})
    cvol = (lambda asset, days: (_cvol(days), False, "dvol")) if cvol_ok else \
        (lambda asset, days: (pd.Series(dtype=float), False, "none"))
    ns["_cvol_series"] = cvol
    return ns


def test_rv_iv_basis_keeps_full_30d_warmup_over_90d_display(monkeypatch):
    """End to end with Deribit down: history.perp_ohlc -> spot fallback (real chunking)."""
    monkeypatch.setattr(deribit, "_request", lambda *a, **k: None)
    monkeypatch.setattr(deribit, "cloudflare_blocked", lambda: True)
    monkeypatch.setattr(spot_fallback.requests, "get", bitstamp_hourly)
    ns = _sv_ns(monkeypatch)
    monkeypatch.undo  # keep fixture cleanup
    # route perp_ohlc through the real history function
    ns["history"] = history
    monkeypatch.setattr(history.deribit, "get_tradingview_ohlc",
                        lambda i, r, s, e, fallback=False: spot_fallback.ohlc(i, r, s, e, get=bitstamp_hourly))
    rv = ns["_realized_vol_series"]("BTC", 90)
    now = pd.Timestamp(datetime.now(timezone.utc))
    assert not rv.empty
    assert rv.index.min() <= now - pd.Timedelta(days=90) + pd.Timedelta(hours=2)
    basis, skip, proxy = ns["_rv_iv_basis_result"]("BTC", 90)
    assert skip is None and not basis.empty
    fig = ns["_rv_iv_basis_chart"]("BTC", 90)
    assert ns["_skip_reason"](fig) is None and len(fig.data) >= 1


def test_history_perp_ohlc_125_days_via_fallback(monkeypatch):
    monkeypatch.setattr(history.deribit, "get_tradingview_ohlc",
                        lambda i, r, s, e, fallback=False: spot_fallback.ohlc(i, r, s, e, get=bitstamp_hourly))
    df = history.perp_ohlc("ETH", days=90 + 30 + 5, resolution="60")
    assert df is not None
    span = df.index.max() - df.index.min()
    assert span >= pd.Timedelta(days=124, hours=20)
    assert "spot candles" in df.attrs["source"]


# ------------------------------------------------------------- (b) proxy label
def test_proxy_source_is_labelled_on_rv_iv_charts(monkeypatch):
    label = "Bitstamp BTC-USD spot candles (Deribit unreachable)"
    ns = _sv_ns(monkeypatch, proxy=label)
    fig = ns["_rv_iv_basis_chart"]("BTC", 90)
    assert "proxy spot prices" in fig.layout.title.text and "Bitstamp" in fig.layout.title.text
    spread = ns["_rv_iv_basis_spread_chart"](90)
    assert "proxy spot prices" in spread.layout.title.text


def test_no_proxy_label_when_deribit_candles_used(monkeypatch):
    ns = _sv_ns(monkeypatch, proxy=None)
    fig = ns["_rv_iv_basis_chart"]("BTC", 90)
    assert "proxy" not in (fig.layout.title.text or "")


# ------------------------------------------------------------- (c) skip notice
def _run_send(ns, monkeypatch, only):
    sent = {"photos": [], "msgs": []}
    ns.update({
        "_spot_series": lambda a, d: pd.Series([1.0, 2.0]),
        "_svol_series": lambda a, d: (pd.Series(dtype=float), False, ""),
        "_rr_series": lambda a, d: (pd.Series(dtype=float), False, ""),
        "_bf_series": lambda a, d: (pd.Series(dtype=float), False, ""),
        "_has_dvol": lambda a: True,
        "PAIR_ASSETS": ("BTC", "ETH"),
        "send_message": lambda text, *a, **k: sent["msgs"].append(text) or True,
        "_send_chart": lambda fig, name: sent["photos"].append(name) or True,
    })
    n, failed = ns["send_asset_report_to_telegram"]("BTC", 90, "1D", (7, 30), only=only)
    return n, failed, sent


def test_insufficient_history_posts_skip_notice_instead_of_blank_png(monkeypatch):
    ns = _sv_ns(monkeypatch, candles_days=60)   # 60d of candles: no 30d warm-up for a 90d window
    for build in (lambda: ns["_rv_iv_basis_chart"]("BTC", 90), lambda: ns["_rv_iv_basis_spread_chart"](90)):
        fig = build()
        assert ns["_skip_reason"](fig)
    n, failed, sent = _run_send(ns, monkeypatch, {"rv_iv_basis", "rv_iv_spread"})
    assert sent["photos"] == []
    assert len(sent["msgs"]) == 2 and all("Skipped" in m for m in sent["msgs"])
    assert n == 0 and len(failed) == 2 and all("skipped" in f for f in failed)


def test_no_candles_at_all_posts_skip_notice(monkeypatch):
    ns = _sv_ns(monkeypatch)
    monkeypatch.setattr(history, "perp_ohlc", lambda *a, **k: None)
    n, failed, sent = _run_send(ns, monkeypatch, {"rv_iv_basis"})
    assert sent["photos"] == [] and len(sent["msgs"]) == 1 and "Skipped" in sent["msgs"][0]


def test_sufficient_history_still_sends_the_chart(monkeypatch):
    ns = _sv_ns(monkeypatch)
    n, failed, sent = _run_send(ns, monkeypatch, {"rv_iv_basis", "rv_iv_spread"})
    assert sent["photos"] == ["BTC - RV-IV Basis", "ETH-BTC RV-IV Basis Spread"]
    assert not any("Skipped" in m for m in sent["msgs"])


# ------------------------------------------------------------- vol surface dedupe
def _fig(title):
    f = go.Figure()
    f.update_layout(title=title)
    return f


def _queue_fn():
    ns = _load_page_functions("pages/01_MCM_Bot.py", {"_telegram_queue", "_surface_key",
                                                     "_drop_duplicate_smiles", "VOL_SURFACES"})
    from lib import commands as cmdreg
    ns["cmdreg"] = cmdreg
    return ns["_telegram_queue"]


def _results(asset, selected="01-Jan-2027"):
    expiries = ["17-Dec-2026", "25-Dec-2026", "01-Jan-2027", "29-Jan-2027", "26-Feb-2027"]
    return {
        (asset, "vol_run"): ([_fig(f"{asset} {e} Vol Surface") for e in expiries], pd.DataFrame({"a": [1]}), "hdr"),
        (asset, "vol_smile"): (_fig(f"{asset} {selected} Vol Surface"), None, None),
        (asset, "moonphase"): (_fig(f"{asset} Moonphase"), None, None),
    }


def _titles(queue, asset):
    out = []
    for a, cn, fig, df, text in queue:
        if a == asset and fig is not None:
            out.append(fig.layout.title.text)
    return out


def test_selected_expiry_surface_is_sent_once_per_asset():
    q = _queue_fn()
    results = {}
    for a in ("BTC", "ETH"):
        results.update(_results(a))
    queue = q(["BTC", "ETH"], results, None)
    for a in ("BTC", "ETH"):
        titles = _titles(queue, a)
        assert titles.count(f"{a} 01-Jan-2027 Vol Surface") == 1
        for e in ("17-Dec-2026", "25-Dec-2026", "29-Jan-2027", "26-Feb-2027"):
            assert titles.count(f"{a} {e} Vol Surface") == 1
        assert (a, "vol_run") and any(cn == "vol_run" for aa, cn, *_ in queue if aa == a)


def test_smile_kept_when_surfaces_not_selected_or_missing_that_expiry():
    q = _queue_fn()
    res = _results("BTC")
    only_smile = q(["BTC"], res, {"vol_smile"})
    assert _titles(only_smile, "BTC").count("BTC 01-Jan-2027 Vol Surface") == 1
    res2 = _results("BTC", selected="05-Jan-2027")
    both = q(["BTC"], res2, {"vol_smile", "vol_surfaces", "vol_run"})
    assert _titles(both, "BTC").count("BTC 05-Jan-2027 Vol Surface") == 1
