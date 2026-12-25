"""
Macro Vitals — a standing US macro dashboard on one scrolling page.

Sean (29 Nov 2026), inspired by econvitals.org: the macro series that matter for
crypto, in our own words and charts: inflation, labor, growth, rates and the Fed,
market odds for the Fed's path, the dollar and global yields, and financial
conditions. Everything is drawn from free public source data (FRED, Kalshi's
public FOMC markets), through the shared client in lib/data_hub.py, with the
committed data/macrovitals_fred.csv (real FRED values) for when FRED is not
reachable. Chart list and maths: lib/macro_vitals.py; figures: lib/macro_vitals_charts.py.
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from lib import data_hub
from lib import fx_style
from lib import macro_vitals as mv
from lib import macro_vitals_charts as mvc

# Streamlit Cloud keeps lib modules in sys.modules across commits; reload so a
# chart-list change shows up without a reboot (chart list first). lib.data_hub
# is not reloaded here: it holds the app-wide fetch store and top-up jobs.
from lib import freshness, module_guard
module_guard.ensure(module_guard.hub_spec())   # data_hub reloads only when stale (keeps its store)
freshness.reload_if_changed(mv, mvc)

# Section script run by its own sidebar page (17 Dec 2026 split; before that a part of
# the combined MCM Macro Charts page). The page sets the page config and draws the heading.
st.caption("A standing US macro dashboard from free public data "
           "(FRED, the BLS payroll revisions table, Census trade by country, BEA's international investment position table and Kalshi's public FOMC markets). Each chart names its source and latest reading. "
           "The committed data draws at once and live data replaces it in the background; "
           "live data is cached for up to an hour.")

with st.sidebar:
    st.header("Macro Vitals")

with st.expander("Refresh data", expanded=False):
    st.caption("Drops the cached FRED and Kalshi fetches and pulls them again.")
    if st.button("🔄 Refresh data", width="stretch", key="mv_refresh"):
        data_hub.clear_cache()
        st.rerun()

@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _fred_csv(ids: tuple):
    """Committed data/macrovitals_fred.csv (real FRED values): drawn at once."""
    return data_hub.fred_frame(ids, mv.FRED_CSV, live=False, extra_csv_cols=mv.EXTRA_CSV_COLS)


def _live(ids: tuple):
    """Live FRED (3 batched requests) and Kalshi, in a background thread."""
    got = {}

    def kalshi():
        try:
            got["kalshi"] = data_hub.fetch_kalshi_fed_events()
        except Exception as ex:
            got["kalshi"] = ex
    def bls():
        try:
            got["bls"] = data_hub.ces_revisions_frame()
        except Exception as ex:
            got["bls"] = ex
    def census():
        try:
            got["census"] = data_hub.census_country_imports_frame()
        except Exception as ex:
            got["census"] = ex
    def iip():
        try:
            got["iip"] = data_hub.bea_iip_frame()
        except Exception as ex:
            got["iip"] = ex
    t = threading.Thread(target=kalshi, daemon=True)
    t.start()
    tb = threading.Thread(target=bls, daemon=True)
    tb.start()
    tc = threading.Thread(target=census, daemon=True)
    tc.start()
    ti = threading.Thread(target=iip, daemon=True)
    ti.start()
    fred = data_hub.fred_frame(ids, mv.FRED_CSV, extra_csv_cols=mv.EXTRA_CSV_COLS)
    t.join(30)
    tb.join(30)
    tc.join(30)
    ti.join(30)
    return (fred, got.get("kalshi", TimeoutError("Kalshi did not answer")), fx_style.local_now(), got.get("bls"),
            got.get("census"), got.get("iip"))


_ids = tuple(mv.fred_ids())
_val, _state = data_hub.topup("macrovitals", lambda: _live(_ids), ttl=data_hub.TTL)
_now = fx_style.local_now()
@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _bls_csv():
    """Committed data/bls_ces_revisions.csv (real BLS values): drawn at once."""
    return data_hub.ces_revisions_frame(live=False)


_bls = None
_census = None
if _val is not None:
    _fred_csv.clear()
    (df, source, fred_errors), kalshi_got, _fetched, *_rest = _val
    _bls = _rest[0] if _rest else None
    _census = _rest[1] if len(_rest) > 1 else None
else:
    (df, source, fred_errors), kalshi_got, _fetched = _fred_csv(_ids), None, None
if not isinstance(_bls, tuple):        # still loading, or the live thread failed: the committed CSV
    _bls = _bls_csv()
rev_df, rev_source, rev_errors = _bls


@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _census_csv():
    """Committed data/census_country_goods_imports.csv (real Census values): drawn at once."""
    return data_hub.census_country_imports_frame(live=False)


if not isinstance(_census, tuple):     # still loading, or the live thread failed: the committed CSV
    _census = _census_csv()
census_df, census_source, census_errors = _census


@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _iip_csv():
    """Committed data/bea_iip_positions.csv (real BEA values): drawn at once."""
    return data_hub.bea_iip_frame(live=False)


_iip = None
if _val is not None and len(_val) > 5:
    _iip = _val[5]
if not isinstance(_iip, tuple):         # still loading, or the live thread failed: the committed CSV
    _iip = _iip_csv()
iip_df, iip_source, iip_errors = _iip
fred_errors = list(fred_errors) + list(rev_errors) + list(census_errors) + list(iip_errors)
meetings, kalshi_error = [], ""
if kalshi_got is None:
    kalshi_error = "Kalshi's FOMC markets are loading; the Fed path charts appear when they are in."
elif isinstance(kalshi_got, Exception):
    kalshi_error = f"Kalshi's public markets did not answer ({type(kalshi_got).__name__}); Fed path charts skipped."
else:
    try:
        center = float(df["DFEDTARU"].dropna().iloc[-1]) if "DFEDTARU" in df else None
        meetings = mv.parse_meetings(kalshi_got, center=center)
    except Exception as ex:
        kalshi_error = f"Kalshi's FOMC markets could not be read ({type(ex).__name__}); Fed path charts skipped."
ctx = mvc.Ctx(df, source, meetings, kalshi_error, pd.Timestamp(_now).tz_localize(None) if pd.Timestamp(_now).tzinfo else pd.Timestamp(_now),
              revisions=rev_df, revisions_source=rev_source,
              census_country=census_df, census_country_source=census_source,
              bea_iip=iip_df, bea_iip_source=iip_source)

groups = mv.sections()
st.sidebar.caption(f"{len(mv.CHARTS)} charts in {len(groups)} sections.")
if _fetched is not None:
    st.caption(f"Live data as of **{_fetched:%d %b %Y %H:%M} SGT**.")
else:
    st.caption(f"Showing the committed FRED data (to **{data_hub.as_of_text(df, exclude_cols=('IORB',), max_date=_now.date()) or 'n/a'}**) while live data loads.")
if _state in ("started", "running"):
    data_hub.autorefresh_when_ready("macrovitals")
if fred_errors:
    st.info("Some live FRED requests did not answer, so those charts use the committed CSV of earlier real "
            "values (see each chart's source line): " + "; ".join(fred_errors))

# One section per render (25 Dec 2026, memory): building all 86 charts on every
# load pushed Streamlit Cloud toward its ~1 GB limit. A horizontal selector
# draws only the chosen section (~2-26 charts). st.tabs is not used on purpose:
# Streamlit runs every tab body on every rerun, so tabs would still build all 86.
# Links: ?section=<section anchor, e.g. mv-growth> opens that section.
_SEC_KEY, _SEC_QP, _SEC_SEEN = "mv_section", "section", "mv_section_qp_seen"
_names = [sec for sec, _ in groups]
_by_anchor = {mv.anchor(sec): sec for sec in _names}
_qp = st.query_params.get(_SEC_QP)
if isinstance(_qp, list):
    _qp = _qp[0] if _qp else None
_qp_sec = _by_anchor.get(str(_qp).strip().lower()) if _qp else None
if _qp_sec and st.session_state.get(_SEC_SEEN) != _qp:
    st.session_state[_SEC_KEY] = _qp_sec          # a link to another section wins once
    st.session_state[_SEC_SEEN] = _qp
if st.session_state.get(_SEC_KEY) not in _names:
    st.session_state[_SEC_KEY] = _names[0]


def _mv_section_links(current: str) -> str:
    return " · ".join(f"**{sec}**" if sec == current else f"[{sec}](?{_SEC_QP}={mv.anchor(sec)})"
                      for sec in _names)


_picked = st.segmented_control("Section", _names, key=_SEC_KEY, label_visibility="collapsed")
_current = _picked if _picked in _names else st.session_state.get(_SEC_KEY, _names[0])
if _current not in _names:
    _current = _names[0]
if _qp and _by_anchor.get(str(_qp).strip().lower()) != _current:
    st.query_params[_SEC_QP] = mv.anchor(_current)   # keep the address bar in step with the selector
_charts_now = dict(groups)[_current]

st.markdown("#### Sections\n" + _mv_section_links(_current))
_bits = " · ".join(f"[{c.title.split(':')[0] if ':' in c.title else c.title}](#{mv.anchor(_current, c.key)})"
                   for c in _charts_now)
st.caption(f"**{_current}** — {len(_charts_now)} charts: {_bits}")

for sec, charts in [(s, c) for s, c in groups if s == _current]:
    st.divider()
    st.header(sec, anchor=mv.anchor(sec))
    for chart in charts:
        st.subheader(chart.title, anchor=mv.anchor(sec, chart.key))
        try:
            fig, info = mvc.build(chart, ctx)
        except Exception as ex:   # one bad chart must not take the page down
            st.caption(f":red[Not drawn: {type(ex).__name__}: {ex}]")
            continue
        fig.update_layout(title_text="")   # the subheader above is the title (and the anchor)
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False}, key=f"mv_{chart.key}")
        st.caption(f"{chart.caption} **Latest:** {info['latest']}. Source: {info['source']}. "
                   f"Data to {info['as_of']:%d %b %Y}.")
