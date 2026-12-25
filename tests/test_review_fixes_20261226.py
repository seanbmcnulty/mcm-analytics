"""Unit tests for the 26 Dec 2026 full-review fixes and optimizations."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go
import requests

from lib import binance, block_flow, bybit, data_hub, eco_style, fx_style

ROOT = Path(__file__).resolve().parent.parent


def test_block_flow_order_view_assets_puts_active_btc_eth_first():
    assets = ["BTC", "ETH", "SOL", "DOGE", "HYPE"]
    assert block_flow.order_view_assets(assets, ["HYPE", "ETH", "BTC"], ["BTC", "ETH"]) == ["BTC", "ETH", "HYPE"]
    assert block_flow.order_view_assets(assets, ["SOL"], ["BTC", "ETH"]) == ["SOL"]
    # Empty window falls back to core underlyings
    assert block_flow.order_view_assets(assets, [], ["BTC", "ETH"]) == ["BTC", "ETH"]


def test_add_watermark_shifts_above_plot_and_ensures_top_margin():
    fig = go.Figure()
    fig.update_layout(margin=dict(t=40, l=40, r=40, b=40))
    fx_style.add_watermark(fig)
    assert fig.layout.margin.t >= 48
    wm = [a for a in fig.layout.annotations if a.text == "MCM Analytics"]
    assert len(wm) == 1
    assert wm[0].yshift >= 20 and wm[0].x == 1.0 and wm[0].y == 1.0


def test_as_of_text_excludes_forward_carried_iorb_and_future_dates():
    idx = pd.to_datetime(["2026-12-23", "2026-12-24", "2026-12-28"])
    df = pd.DataFrame({"DGS10": [4.1, 4.2, float("nan")], "IORB": [4.4, 4.4, 4.4]}, index=idx)
    assert data_hub.as_of_text(df) == "28 Dec 2026"
    assert data_hub.as_of_text(df, exclude_cols=("IORB",)) == "24 Dec 2026"
    assert data_hub.as_of_text(df, max_date="2026-12-26") == "24 Dec 2026"


def test_hack_scatter_separates_binance_2019_and_bitfinex_2016_labels():
    res = pd.DataFrame([
        {"date": pd.Timestamp("2016-08-02"), "exchange": "Bitfinex", "loss_usd_m": 70.0, "ret": 0.08, "partial": 0.08, "complete": True, "elapsed": 30},
        {"date": pd.Timestamp("2019-05-07"), "exchange": "Binance", "loss_usd_m": 40.0, "ret": 0.11, "partial": 0.11, "complete": True, "elapsed": 30},
        {"date": pd.Timestamp("2026-10-29"), "exchange": "Binance", "loss_usd_m": 6340.0, "ret": -0.05, "partial": -0.05, "complete": True, "elapsed": 30},
    ])
    fig = eco_style.hack_scatter(res, 30)
    pos_by_label = {}
    for tr in fig.data:
        for txt, pos in zip(tr.text, tr.textposition):
            pos_by_label[txt] = pos
    assert pos_by_label["Binance (2019)"].endswith("left")
    assert pos_by_label["Bitfinex (2016)"].endswith("right")


def test_sgt_last_updated_labels_on_spot_vol_and_macro_event_impact():
    svc = (ROOT / "pages" / "08_Spot_Vol_Correlation.py").read_text(encoding="utf-8")
    mei = (ROOT / "pages" / "10_Macro_Event_Impact.py").read_text(encoding="utf-8")
    assert "fx_style.local_now()" in svc and "DISPLAY_TZ_LABEL" in svc
    assert "datetime.now():%Y-%m-%d" not in svc
    assert "fx_style.local_now()" in mei and "DISPLAY_TZ_LABEL" in mei
    assert "datetime.now():%Y-%m-%d" not in mei


def test_binance_and_bybit_crypto_relay_url_routing():
    with patch.dict(os.environ, {"CRYPTO_RELAY_URL": "https://sg-relay.example.com/", "CRYPTO_RELAY_TOKEN": "tok123"}, clear=False):
        os.environ.pop("BINANCE_EAPI_BASE", None)
        os.environ.pop("BINANCE_FAPI_BASE", None)
        os.environ.pop("BYBIT_API_BASE", None)
        e_url, e_hdrs = binance._base("eapi")
        f_url, f_hdrs = binance._base("fapi")
        b_url, b_hdrs, is_rel = bybit._api_base()
    assert e_url == "https://sg-relay.example.com/relay/binance_eapi" and e_hdrs == {"X-Relay-Token": "tok123"}
    assert f_url == "https://sg-relay.example.com/relay/binance_fapi" and f_hdrs == {"X-Relay-Token": "tok123"}
    assert b_url == "https://sg-relay.example.com/relay/bybit" and b_hdrs == {"X-Relay-Token": "tok123"} and is_rel is True


def test_relay_app_allows_binance_and_bybit_public_routes_only():
    import sys
    sys.path.insert(0, str(ROOT / "relay"))
    import app as relay_app

    class _FakeResp:
        def __init__(self, status=200, data=b'{"ok":true}'):
            self.status_code = status
            self.content = data

    calls = []
    def _fake_get(url, params=None, timeout=None):
        calls.append((url, params))
        return _FakeResp()

    relay_app._cache.clear()
    srv = relay_app.make_server("127.0.0.1", 0)
    relay_app.Handler.get_upstream = staticmethod(_fake_get)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with patch.dict(os.environ, {"RELAY_TOKEN": "secret-tok"}):
            hdr = {"X-Relay-Token": "secret-tok"}
            r1 = requests.get(f"http://127.0.0.1:{port}/relay/binance_eapi/blockTrades?limit=5", headers=hdr, timeout=5)
            r2 = requests.get(f"http://127.0.0.1:{port}/relay/bybit/recent-trade?category=option", headers=hdr, timeout=5)
            r3 = requests.get(f"http://127.0.0.1:{port}/relay/binance_eapi/account", headers=hdr, timeout=5)
            r4 = requests.get(f"http://127.0.0.1:{port}/relay/bybit/order", headers=hdr, timeout=5)
        assert r1.status_code == 200 and r2.status_code == 200
        assert r3.status_code == 403 and r4.status_code == 403
        assert calls[0][0] == "https://eapi.binance.com/eapi/v1/blockTrades"
        assert calls[1][0] == "https://api.bybit.com/v5/market/recent-trade"
    finally:
        relay_app.Handler.get_upstream = None
        srv.shutdown()
