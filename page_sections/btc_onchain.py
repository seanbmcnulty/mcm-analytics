"""
Bitcoin On-Chain: realized profit and loss as a share of realized cap.

Added 13 Dec 2026 at Sean's request (from a chart he liked). He chose the free
version: the last 4 years, fetched live, no data file in the repo. BGeometrics'
free tier forbids redistributing its raw data and allows 15 requests a day per
IP, so its two series (realized profit, realized loss) are fetched live, kept
in memory for 6 hours (lib/btc_onchain.py; the app-wide Refresh button does not
reset that store) and never committed. CoinMetrics Community supplies price,
MVRV and market cap from 2010 (realized cap and realized price are derived).

Draws at once from nothing (there is no CSV): a "loading" note, then the chart
when the live fetch lands (the page reruns by itself). If BGeometrics is
rate-limited the chart still draws price, realized price and all-time highs and
says why the profit and loss part is missing.
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from lib import module_guard
from lib import data_hub
from lib import btc_onchain as oc
from lib import btc_onchain_charts as occ
from lib.constants import TTL_DAILY_EXTERNAL

module_guard.ensure(module_guard.hub_spec())   # shared fetch layer first (stale-module guard)
importlib.reload(oc)
importlib.reload(occ)

st.caption("Realized profit and loss on Bitcoin, our own chart from free public data: BGeometrics (realized profit and "
           "loss, free tier, last 4 years, fetched live) and CoinMetrics Community (price, MVRV, market cap).")

_cm, _cm_state = data_hub.topup("btc_onchain_cm", oc.fetch_coinmetrics, ttl=TTL_DAILY_EXTERNAL)
_bg, _bg_state = data_hub.topup("btc_onchain_bg", oc.load_bgeometrics, ttl=oc.BG_TTL)

st.subheader("Realized profit and loss", anchor="onchain-realized-pl")
if _cm is None:
    if _cm_state in ("started", "running"):
        data_hub.autorefresh_when_ready("btc_onchain_cm")
    else:
        st.warning("CoinMetrics did not answer, so the Bitcoin on-chain chart is not drawn. It retries in a few minutes. "
                   + (data_hub.job_info("btc_onchain_cm").get("error") or ""))
else:
    _note = ""
    _profit = _loss = None
    if _bg is not None:
        _profit, _loss = _bg["profit"], _bg["loss"]
        if _bg_state == "failed" or data_hub.job_info("btc_onchain_bg").get("error"):
            _note = "(BGeometrics is limiting requests; showing its last fetched data.)"
    elif _bg_state in ("started", "running"):
        st.caption("⏳ Fetching realized profit and loss from BGeometrics; the chart updates by itself when it is in.")
        data_hub.autorefresh_when_ready("btc_onchain_bg")
    else:
        st.info("BGeometrics is not answering (its free tier allows 10 requests an hour and 15 a day per IP), so "
                "realized profit and loss are missing for now. The chart shows price, realized price and all-time "
                "highs, and tries again within the hour. "
                + (data_hub.job_info("btc_onchain_bg").get("error") or ""))
    try:
        _df = oc.build_frame(_cm, _profit, _loss)
        _stats = oc.frame_stats(_df)
        _fig = occ.figure_realized_pl(_df, _stats, _note)
    except Exception as ex:   # one bad chart must not take the page down
        st.error(f"Could not draw the realized profit and loss chart ({type(ex).__name__}: {ex}).")
    else:
        st.plotly_chart(_fig, theme=None, width="stretch", config={"displaylogo": False}, key="btc_onchain_realized_pl")
        if _stats["has_pl"]:
            _gap = ""
            if _stats["gap_days"]:
                _d = _stats["gap_days"]
                _gap = (f" BGeometrics reports exactly zero profit and loss on {', '.join(f'{x:%d %b %Y}' for x in _d)}, "
                        "which is a gap in its feed, so those days are left blank.")
            st.caption(
                f"Latest ({_stats['pl_date']:%d %b %Y}): realized loss {_stats['loss_pct']:.2%} and realized profit "
                f"{_stats['profit_pct']:.2%} of realized cap. Realized loss exceeded realized profit on "
                f"{_stats['loss_gt_profit_days']:,} of {_stats['n']:,} days ({_stats['first']:%d %b %Y} to "
                f"{_stats['last']:%d %b %Y}) and went above 0.3% of realized cap on {_stats['above_ref_days']} days; the peak was "
                f"{_stats['peak_loss_pct']:.2%} on {_stats['peak_loss_date']:%d %b %Y}.{_gap} "
                "The free BGeometrics tier covers only the last 4 years (Dec 2022 onward) and its data is fetched live, "
                "never stored in this app's repository.")
