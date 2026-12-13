"""
MCM Macro Charts: every macro chart on one big scrolling page: Macro Vitals,
our Daily Shot-style global markets book, Ecoinometrics-style Bitcoin charts and
10x Research rebuilds.

Sean (30 Nov 2026) asked to fold the three pages (Ecoinometrics Charts, 10x Research
and Macro Vitals, formerly pages 13, 15 and 17) into one, then the same day to roll
the Daily Shot page (formerly page 16) in too and "remove the duplicates and then just
have one big page of all the mcm macro charts". Each part is its own script in
page_sections/ (run in a fresh namespace every rerun, exactly as a page would
be), drawn in order: Macro Vitals first (it draws at once from the committed
FRED CSV, so the first chart appears fast), then Daily Shot (global markets),
then Ecoinometrics (Bitcoin), then Bitcoin On-Chain (13 Dec 2026), then 10x. Every part reads the committed CSVs
first and tops up live data in the background through lib/data_hub.topup, so
the live fetches run in parallel threads while the page is drawing. One part
failing does not stop the others.

Duplicates removed: the Ecoinometrics "Inflation & yields" chart (headline CPI
y/y and the 10-year yield) repeated Macro Vitals' CPI and Treasury-yield charts;
16 Daily Shot charts repeated Macro Vitals or Ecoinometrics charts (listed with
the copy kept in lib/dailyshot.DUPLICATES). Macro Vitals' breakeven chart gained
the 10-year breakeven from the Daily Shot copy.

Home chart blast: the "eco" step (lib/blast.py) points at this page; while it
runs, only the Ecoinometrics part is drawn, sent, and the blast moves on.
"""
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from lib import blast

st.set_page_config(page_title="MCM Macro Charts", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# (key, heading, anchor, script, one-line description)
PARTS = (
    ("mv", "🩺 Macro Vitals", "part-macro-vitals", "macro_vitals.py",
     "US inflation, labour, growth, rates and the Fed, Fed path odds, the dollar and financial conditions "
     "(FRED, Kalshi)."),
    ("ds", "🌍 Daily Shot", "part-daily-shot", "daily_shot.py",
     "Global markets in the style of The Daily Shot: US consumer and housing, the regions, equities, "
     "credit, commodities, energy, alternatives and crypto cross-asset (Yahoo Finance, FRED, Deribit)."),
    ("eco", "📰 Ecoinometrics", "part-ecoinometrics", "ecoinometrics.py",
     "Bitcoin ETF flows, BTC price structure and BTC against macro, inspired by the Ecoinometrics newsletter "
     "(Farside, Deribit, FRED, Treasury, SPDR, SEC EDGAR, federalreserve.gov)."),
    ("onchain", "⛓️ Bitcoin On-Chain", "part-bitcoin-on-chain", "btc_onchain.py",
     "Bitcoin realized profit and loss as a share of realized cap over the last 4 years, with price, realized price, "
     "all-time highs and the halving (BGeometrics, CoinMetrics)."),
    ("tenx", "🔟 10x Research", "part-10x-research", "tenx.py",
     "Our own rebuilds of the charts in 10x Research's emails, newest post first (Yahoo Finance, Deribit)."),
)


def _run(key: str, script: str) -> None:
    """Run one part's script like a page: a fresh namespace every rerun."""
    t0 = time.perf_counter()
    try:
        runpy.run_path(str(ROOT / "page_sections" / script), run_name=f"mcm_macro_charts_{key}")
    except Exception as ex:   # one part must not take the page down (st.rerun/stop are BaseException)
        st.error(f"This section could not be drawn: {type(ex).__name__}: {ex}")
    st.session_state.setdefault("mcm_macro_part_seconds", {})[key] = round(time.perf_counter() - t0, 2)


if blast.active_step("eco") is not None:
    # Home chart blast: draw and send only the Ecoinometrics charts, then hand on.
    st.title("📈 MCM Macro Charts")
    _eco = next(p for p in PARTS if p[0] == "eco")
    st.title(_eco[1], anchor=_eco[2])
    _run("eco", _eco[3])
    st.stop()

st.title("📈 MCM Macro Charts")
st.caption("All the MCM macro charts on one scrolling page: Macro Vitals, our Daily Shot-style global markets "
           "book, our Ecoinometrics-style Bitcoin charts, Bitcoin on-chain and our 10x Research rebuilds, with no chart repeated. "
           "Each part draws from committed data at once and swaps in live data in the background; every chart "
           "names its source. Use the links below (or the sidebar) to jump to a part.")
st.markdown("  \n".join(f"**[{h}](#{a})**: {d}" for _k, h, a, _s, d in PARTS))
with st.sidebar:
    st.header("MCM Macro Charts")
    st.markdown("\n".join(f"- [{h}](#{a})" for _k, h, a, _s, _d in PARTS))

for _key, _head, _anchor, _script, _desc in PARTS:
    st.divider()
    st.title(_head, anchor=_anchor)
    _run(_key, _script)
