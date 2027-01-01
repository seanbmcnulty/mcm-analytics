"""
Ecoinometrics: one of the five MCM Macro Charts pages (split 17 Dec 2026).

Sean (16 Dec 2026) chose to split the combined MCM Macro Charts page (formerly
the old page 13, all 152 charts on one scrolling page) into five
separate sidebar pages, one per section, to cut the memory each page load uses:
13 Macro Vitals, 16 Daily Shot, 17 Ecoinometrics, 18 Bitcoin On-Chain and
19 10x Research. The other pages keep their file names and URLs.

Bitcoin ETF flows, BTC price structure and BTC against macro, inspired by the Ecoinometrics newsletter (Farside, Deribit, FRED, Treasury, SPDR, SEC EDGAR, federalreserve.gov).

This page sets the page config and the heading, then runs
page_sections/ecoinometrics.py in a fresh namespace every rerun, exactly as the
combined page did, so every chart, refresh control and behaviour is unchanged.
The section draws from the committed CSVs first and tops up live data in the
background through lib/data_hub.topup.

Home chart blast: the "eco" step (lib/blast.py) points at this page; the
blast hook lives in page_sections/ecoinometrics.py, as before.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import streamlit as st

from lib import data_hub

st.set_page_config(page_title="Ecoinometrics", page_icon="📰", layout="wide",
                   initial_sidebar_state="expanded")

st.title("📰 Ecoinometrics")
_g = None
try:
    _g = runpy.run_path(str(ROOT / "page_sections" / "ecoinometrics.py"), run_name="mcm_macro_charts_eco")
except Exception as ex:   # st.rerun / st.stop are BaseException and pass through
    st.error(f"This page could not be drawn: {type(ex).__name__}: {ex}")
finally:
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(data_hub)
    data_hub.reclaim_memory(_g if _g is not None else globals())
