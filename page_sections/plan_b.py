"""
Plan B: our own versions of the recurring Bitcoin charts PlanB (@100trillionUSD) posts on X.

Added 17 Dec 2026 at Sean's request ("a Plan B page with all of his charts"). Charts rebuilt from free
public data only: stock-to-flow model and multiple, 200-week moving average heatmap, 200-week arithmetic vs
geometric mean, 14-month RSI through the halving cycles, market cycle (realized price with 2-year / 5-month
cost-basis proxies), halving-cycle paths, return and risk against traditional assets, and Bitcoin vs the S&P
500. No PlanB images or text are kept, and no BGeometrics data is used.

Data: CoinMetrics Community from the committed data/btc_onchain_coinmetrics.csv (shared live top-up job with
the Bitcoin On-Chain page, partial days dropped) and Yahoo weekly closes from the committed
data/plan_b_cross_asset.csv, topped up live in the background. A cold load draws every chart at once.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from lib import freshness, module_guard
from lib import data_hub
from lib import btc_onchain as oc
from lib import plan_b as pb
from lib import plan_b_charts as pbc
from lib.constants import TTL_DAILY_EXTERNAL

module_guard.ensure(module_guard.hub_spec())   # shared fetch layer first (stale-module guard)
freshness.reload_if_changed(oc, pb, pbc)

st.caption("Our own versions of the Bitcoin charts PlanB (@100trillionUSD) posts on X, rebuilt from free public data: "
           "CoinMetrics Community (price, supply, market cap, realized price; saved in the app and topped up live) and "
           "Yahoo Finance (gold, silver, WTI crude oil, copper, S&P 500, Nasdaq 100, STI, Nikkei 225, Euro Stoxx 50, "
           "FTSE 100, Hang Seng, KOSPI, Shanghai Composite, TLT, VNQ). Titles, wording and fits are ours; models are "
           "in-sample descriptions, not forecasts.")

# Same CoinMetrics job as the Bitcoin On-Chain page, so one live fetch serves both pages.
_cm_csv = oc.read_coinmetrics_csv()
_cm_live, _cm_state = data_hub.topup("btc_onchain_cm_wide", oc.fetch_coinmetrics_wide, ttl=TTL_DAILY_EXTERNAL)
_cm = oc.merge_coinmetrics(_cm_csv, _cm_live)
_x_csv = pb.read_cross_csv()
_x_live, _x_state = data_hub.topup("plan_b_cross_asset", pb.fetch_cross_asset, ttl=TTL_DAILY_EXTERNAL)
_cross = pb.merge_cross(_x_csv, _x_live)

_CHART = dict(theme=None, width="stretch", config={"displaylogo": False})


def _draw(title, anchor, build, key):
    st.subheader(title, anchor=anchor)
    try:
        fig = build()
    except Exception as ex:   # one bad chart must not take the page down
        st.error(f"Could not draw the {title.lower()} chart ({type(ex).__name__}: {ex}).")
        return
    st.plotly_chart(fig, key=key, **_CHART)


if _cm is None:
    st.warning("CoinMetrics data is not available, so the Plan B charts are not drawn. "
               + (data_hub.job_info("btc_onchain_cm_wide").get("error") or ""))
else:
    _price = pb.btc_daily(_cm)["price"]
    _wma = pb.wma_frame(_price)

    _draw("Stock-to-flow model", "planb-s2f", lambda: pbc.figure_s2f(*pb.s2f_frame(_cm)), "planb_s2f")
    _draw("200-week moving average heatmap", "planb-200wma", lambda: pbc.figure_wma(_wma), "planb_200wma")
    _draw("200-week arithmetic vs geometric mean", "planb-am-gm", lambda: pbc.figure_am_gm(_wma), "planb_am_gm")
    _draw("Monthly RSI and the halving cycle", "planb-rsi", lambda: pbc.figure_rsi(pb.rsi_frame(_price)), "planb_rsi")
    _draw("Market cycle and realized prices", "planb-cycle", lambda: pbc.figure_cycle(pb.cycle_frame(_cm)), "planb_cycle")
    _draw("Halving cycles", "planb-halving", lambda: pbc.figure_halving_paths(pb.halving_paths(_price)), "planb_halving")

    st.subheader("Return and risk vs traditional assets", anchor="planb-return-risk")
    if _cross is None:
        st.info("Yahoo Finance cross-asset data is not available right now, so the return-and-risk and S&P 500 charts "
                "are missing. " + (data_hub.job_info("plan_b_cross_asset").get("error") or ""))
    else:
        _win = st.radio("Window", list(pb.RR_WINDOWS), index=2, horizontal=True, key="planb_rr_window")
        try:
            _panel = pb.weekly_panel(_cm, _cross)
            _rr = pb.risk_return(_panel, pb.RR_WINDOWS[_win])
            st.plotly_chart(pbc.figure_risk_return(_rr, _win), key="planb_return_risk", **_CHART)
            _tbl = _rr[["asset", "return", "vol", "ratio"]].rename(columns={
                "asset": "Asset", "return": "Annualized return", "vol": "Annualized volatility",
                "ratio": "Return / risk"}).sort_values("Return / risk", ascending=False)
            st.dataframe(_tbl.style.format({"Annualized return": "{:+.1%}", "Annualized volatility": "{:.1%}",
                                            "Return / risk": "{:.2f}"}), hide_index=True, width="stretch")
        except Exception as ex:
            st.error(f"Could not draw the return and risk chart ({type(ex).__name__}: {ex}).")
        _fit = pb.btc_spx_fit(_cm, _cross)
        if _fit is not None:
            _draw("Bitcoin vs the S&P 500", "planb-btc-spx", lambda: pbc.figure_btc_spx(*_fit), "planb_btc_spx")

    _src = "live CoinMetrics data" if _cm_live is not None else "the saved CoinMetrics data"
    _xsrc = ""
    if _cross is not None:
        _xsrc = (f" Cross-asset weekly closes run through {_cross.dropna(how='all').index[-1]:%d %b %Y} "
                 f"({'saved CSV topped up live' if _x_live is not None else 'saved CSV'}).")
    st.caption(f"Bitcoin charts use {_src} through {_cm.index[-1]:%d %b %Y}; unfinished latest days are left out.{_xsrc}")

if _cm_live is None and _cm_state in ("started", "running"):
    data_hub.autorefresh_when_ready("btc_onchain_cm_wide", label="Updating CoinMetrics data in the background; the page "
                                                                "updates by itself when it is in.")
