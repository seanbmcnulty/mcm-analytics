"""
Plan B: our own versions of the recurring Bitcoin charts PlanB (@100trillionUSD) posts on X (added 17 Dec 2026).

Stock-to-flow model and multiple, 200-week moving average heatmap, 200-week arithmetic vs geometric mean,
14-month RSI through the halving cycles, market cycle with realized price and cost-basis proxies, halving-cycle
paths, return and risk vs traditional assets, and Bitcoin vs the S&P 500, from CoinMetrics Community and
Yahoo Finance (committed CSVs first, live top-up in the background).

This page sets the page config and the heading, then runs page_sections/plan_b.py in a fresh namespace
every rerun, like the macro chart pages.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from lib import data_hub

st.set_page_config(page_title="Plan B", page_icon="🅱️", layout="wide",
                   initial_sidebar_state="expanded")

st.title("🅱️ Plan B")
_g = None
try:
    _g = runpy.run_path(str(ROOT / "page_sections" / "plan_b.py"), run_name="mcm_plan_b")
except Exception as ex:   # st.rerun / st.stop are BaseException and pass through
    st.error(f"This page could not be drawn: {type(ex).__name__}: {ex}")
finally:
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(data_hub)
    data_hub.reclaim_memory(_g if _g is not None else globals())
