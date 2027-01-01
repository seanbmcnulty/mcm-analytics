"""
Daily Shot: one of the five MCM Macro Charts pages (split 17 Dec 2026).

Sean (16 Dec 2026) chose to split the combined MCM Macro Charts page (formerly
the old page 13, all 152 charts on one scrolling page) into five
separate sidebar pages, one per section, to cut the memory each page load uses:
13 Macro Vitals, 16 Daily Shot, 17 Ecoinometrics, 18 Bitcoin On-Chain and
19 10x Research. The other pages keep their file names and URLs.

Global markets in the style of The Daily Shot: US consumer and housing, the regions, equities, credit, commodities, energy, alternatives and crypto cross-asset (Yahoo Finance, FRED, Deribit).

This page sets the page config and the heading, then runs
page_sections/daily_shot.py in a fresh namespace every rerun, exactly as the
combined page did, so every chart, refresh control and behaviour is unchanged.
The section draws from the committed CSVs first and tops up live data in the
background through lib/data_hub.topup.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from lib import data_hub

st.set_page_config(page_title="Daily Shot", page_icon="🌍", layout="wide",
                   initial_sidebar_state="expanded")

st.title("🌍 Daily Shot")
_g = None
try:
    _g = runpy.run_path(str(ROOT / "page_sections" / "daily_shot.py"), run_name="mcm_macro_charts_ds")
except Exception as ex:   # st.rerun / st.stop are BaseException and pass through
    st.error(f"This page could not be drawn: {type(ex).__name__}: {ex}")
finally:
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(data_hub)
    data_hub.reclaim_memory(_g if _g is not None else globals())
