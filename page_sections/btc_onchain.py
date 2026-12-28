"""
Bitcoin On-Chain: realized profit and loss, MVRV / Z-score / NUPL, Puell Multiple, exchange supply and
flows, hashrate / Hash Ribbons / difficulty, and BGeometrics holder-cohort charts.

Added 13 Dec 2026 at Sean's request (from a chart he liked). He chose the free
version: the last 4 years, fetched live, no data file in the repo. BGeometrics'
free tier forbids redistributing its raw data and allows 15 requests a day per
IP, so its series are fetched live, kept in memory (lib/btc_onchain.py; the
app-wide Refresh button does not reset that store) and never committed.

17 Dec 2026: Sean approved four more charts from CoinMetrics Community and mempool.space (MVRV &
MVRV Z-score with NUPL, Puell Multiple, exchange supply & 30-day net flow, hashrate / Hash Ribbons /
difficulty) and the optional holder-cohort charts (STH/LTH realized price, SOPR, share of supply in
profit or loss). CoinMetrics data is committed as data/btc_onchain_coinmetrics.csv, so every
CoinMetrics chart draws at once on a cold load while the live top-up runs in the background;
incomplete trailing days are dropped. All BGeometrics series (realized profit and loss plus the seven
cohort series, 9 requests) come from ONE shared job refreshed at most once every 24 hours, well inside
the free tier's 10 requests an hour and 15 a day per IP. If BGeometrics is rate-limited the charts
still draw whatever is available and say what is missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from lib import freshness, module_guard
from lib import data_hub
from lib import btc_onchain as oc
from lib import btc_onchain_charts as occ
from lib.constants import TTL_DAILY_EXTERNAL

module_guard.ensure(module_guard.hub_spec())   # shared fetch layer first (stale-module guard)
freshness.reload_if_changed(oc, occ)

st.caption("Our own Bitcoin on-chain charts from free public data: CoinMetrics Community (price, MVRV, market cap, "
           "supply, issuance, exchange balances and flows, hashrate, active addresses and fees; saved in the app and topped up live), "
           "mempool.space (difficulty) and BGeometrics (realized profit and loss and holder cohorts, free tier, "
           "last 4 years, fetched live).")

# CoinMetrics: committed CSV first, live top-up in the background.
_cm_csv = oc.read_coinmetrics_csv()
_cm_live, _cm_state = data_hub.topup("btc_onchain_cm_wide", oc.fetch_coinmetrics_wide, ttl=TTL_DAILY_EXTERNAL)
_cm = oc.merge_coinmetrics(_cm_csv, _cm_live)
_diff, _diff_state = data_hub.topup("btc_onchain_mempool", oc.fetch_mempool_difficulty, ttl=TTL_DAILY_EXTERNAL)
# BGeometrics: one shared job for every series (profit, loss and the seven cohort series).
_bg, _bg_state = data_hub.topup("btc_onchain_bg_all", oc.load_bgeometrics_all, ttl=3600)
_bg_series = dict((_bg or {}).get("series") or {})
_bg_pending = _bg is None and _bg_state in ("started", "running")
if _cm_live is None and _cm_state in ("started", "running"):
    data_hub.autorefresh_when_ready("btc_onchain_cm_wide", label="Updating CoinMetrics data in the background; the page "
                                                                "updates by itself when it is in.")

_CHART = dict(theme=None, width="stretch", config={"displaylogo": False})


def _draw(title, anchor, build, key):
    st.subheader(title, anchor=anchor)
    try:
        fig = build()
    except Exception as ex:   # one bad chart must not take the page down
        st.error(f"Could not draw the {title.lower()} chart ({type(ex).__name__}: {ex}).")
        return
    st.plotly_chart(fig, key=key, **_CHART)


# ------------------------------------------------------------------ realized profit and loss
st.subheader("Realized profit and loss", anchor="onchain-realized-pl")
if _cm is None:
    st.warning("CoinMetrics data is not available, so the Bitcoin on-chain charts are not drawn. "
               + (data_hub.job_info("btc_onchain_cm_wide").get("error") or ""))
else:
    _note = ""
    _profit, _loss = _bg_series.get("profit"), _bg_series.get("loss")
    if _profit is None or _loss is None:
        _profit = _loss = None
    if _profit is not None and (_bg_state == "failed" or (_bg or {}).get("errors")):
        _note = "(BGeometrics is limiting requests; showing its last fetched data.)"
    if _profit is None:
        if _bg_pending:
            st.caption("⏳ Fetching realized profit and loss from BGeometrics; the chart updates by itself when it is in.")
        else:
            st.info("BGeometrics is not answering (its free tier allows 10 requests an hour and 15 a day per IP), so "
                    "realized profit and loss are missing for now. The chart shows price, realized price and all-time "
                    "highs, and tries again within the hour. "
                    + (data_hub.job_info("btc_onchain_bg_all").get("error") or ""))
    try:
        _df = oc.build_frame(oc.coinmetrics_for_realized_pl(_cm), _profit, _loss)
        _stats = oc.frame_stats(_df)
        _fig = occ.figure_realized_pl(_df, _stats, _note)
    except Exception as ex:   # one bad chart must not take the page down
        st.error(f"Could not draw the realized profit and loss chart ({type(ex).__name__}: {ex}).")
    else:
        st.plotly_chart(_fig, key="btc_onchain_realized_pl", **_CHART)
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

    # -------------------------------------------------------------- CoinMetrics charts
    _draw("MVRV and MVRV Z-score", "onchain-mvrv", lambda: occ.figure_mvrv(oc.mvrv_frame(_cm)), "btc_onchain_mvrv")
    _draw("Puell Multiple", "onchain-puell", lambda: occ.figure_puell(oc.puell_frame(_cm)), "btc_onchain_puell")
    _draw("Exchange supply and 30-day net flow", "onchain-exchange",
          lambda: occ.figure_exchange(oc.exchange_frame(_cm)), "btc_onchain_exchange")
    _draw("Active addresses", "onchain-active-addresses",
          lambda: occ.figure_active_addresses(oc.active_addresses_frame(_cm)), "btc_onchain_active")
    _draw("Fees as a share of miner revenue", "onchain-fee-share",
          lambda: occ.figure_fee_share(oc.fee_share_frame(_cm)), "btc_onchain_fee_share")
    if _diff is None and _diff_state in ("started", "running"):
        data_hub.autorefresh_when_ready("btc_onchain_mempool", label="Fetching difficulty from mempool.space; the page "
                                                                    "updates by itself when it is in.")
    _draw("Hashrate, Hash Ribbons and difficulty", "onchain-hashrate",
          lambda: occ.figure_hashrate(oc.hashrate_frame(_cm), _diff), "btc_onchain_hashrate")
    _nxt = (_diff or {}).get("next")
    if _nxt:
        _c1, _c2, _c3 = st.columns(3)
        _c1.metric("Next difficulty adjustment (estimate)", f"{_nxt['change']:+.1%}")
        _c2.metric("Progress through current period", f"{_nxt['progress']:.0%}",
                   help=f"{_nxt['remaining_blocks']:,} blocks left")
        _c3.metric("Expected retarget", f"{_nxt['eta']:%d %b %Y}" if _nxt.get("eta") is not None else "n/a")
    elif _diff is None and _diff_state not in ("started", "running"):
        st.caption("mempool.space is not answering, so difficulty and the next adjustment estimate are missing for now.")
    _src = "live CoinMetrics data" if _cm_live is not None else "the saved CoinMetrics data"
    st.caption(f"CoinMetrics charts use {_src} through {_cm.index[-1]:%d %b %Y}; unfinished latest days (price published "
               "before MVRV, market cap and supply) are left out.")

    # -------------------------------------------------------------- holder cohorts (BGeometrics)
    st.subheader("Holder cohorts", anchor="onchain-cohorts")
    _coh = oc.cohort_frames(_bg_series, _cm)
    if not _coh:
        if _bg_pending:
            st.caption("⏳ Fetching holder-cohort data from BGeometrics; the charts appear by themselves when it is in.")
        else:
            st.info("BGeometrics holder-cohort data is not available right now (free tier: 10 requests an hour, 15 a "
                    "day per IP). The page tries again later. "
                    + (data_hub.job_info("btc_onchain_bg_all").get("error") or ""))
    else:
        _missing = [k for k in oc.BG_COHORT_KEYS if k not in _bg_series]
        if _missing:
            st.caption("Some BGeometrics series are missing right now (" + ", ".join(_missing) + "); the charts show "
                       "what is available and fill in later.")
        if "realized_price" in _coh:
            _draw("Short- and long-term holder realized price", "onchain-sth-lth-realized-price",
                  lambda: occ.figure_cohort_realized_price(_coh["realized_price"]), "btc_onchain_cohort_rp")
        if "sopr" in _coh:
            _draw("SOPR", "onchain-sopr", lambda: occ.figure_sopr(_coh["sopr"]), "btc_onchain_sopr")
        if "supply_pl" in _coh:
            _draw("Share of supply in profit and loss", "onchain-supply-profit",
                  lambda: occ.figure_supply_pl(_coh["supply_pl"]), "btc_onchain_supply_pl")

if _bg_pending:
    data_hub.autorefresh_when_ready("btc_onchain_bg_all", label="Fetching BGeometrics data; the page updates by itself "
                                                               "when it is in.")
