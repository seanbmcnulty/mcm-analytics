"""
Daily Shot — a Daily Shot-style chart book, as a part of the MCM Macro Charts page.

Sean (27 Nov 2026): charts laid out like The Daily Shot newsletter, with its
sections in order and a bunch of charts under each, refreshed on demand, not
tied to any issue. Every chart is our own, from free public data on a rolling
window ending at the latest data point (Yahoo Finance, FRED, Deribit), with
committed CSVs of real values as fallbacks. Holds none of The Daily Shot's text
or images.

Sean (30 Nov 2026) folded it into the combined MCM Macro Charts page ("one big page")
and asked for duplicates to be removed (on 16 Dec 2026 he split that page into
five, and this is now pages/16_Daily_Shot.py): charts that repeat a Macro Vitals or
Ecoinometrics chart are gone (lib/dailyshot.DUPLICATES names each and the copy
kept). Chart list, loaders and maths: lib/dailyshot.py; figures:
lib/dailyshot_charts.py.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from lib import fx_style
from lib import dailyshot
from lib import data_hub
from lib import dailyshot_charts

# Streamlit Cloud keeps lib modules in sys.modules across commits; reload so
# chart-list changes in lib/ show up without a reboot (dailyshot first).
from lib import freshness, module_guard
module_guard.ensure(module_guard.hub_spec())   # shared fetch layer first (stale-module guard)
freshness.reload_if_changed(dailyshot, dailyshot_charts)

KEYS = ("prices", "fred", "yields", "dvol")


# Plain tuples, not dailyshot.Dataset: the module is reloaded every run and
# pickling an instance of a just-replaced class fails.
def _tuples(datasets: dict) -> dict:
    return {k: (v.df, dict(v.source), list(v.errors)) for k, v in datasets.items()}


@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _load_csv():
    """The committed CSVs of real earlier values: drawn at once, no network."""
    return _tuples(dailyshot.load_all(live=False))


def _load_live():
    """Live top-up (background thread, no Streamlit calls)."""
    t0 = time.time()
    return _tuples(dailyshot.load_all(live=True)), fx_style.local_now(), time.time() - t0


# Section script run by pages/16_Daily_Shot.py (17 Dec 2026 split; before that a part of
# the combined MCM Macro Charts page). The page sets the page config and draws the heading.
st.caption("Global markets in the style of The Daily Shot, region by region and asset by asset, from public data "
           "(Yahoo Finance, FRED, Deribit). Each chart runs to the latest data point. US macro, rates and "
           "Bitcoin charts that the Macro Vitals and Ecoinometrics parts already cover are not repeated here.")

with st.sidebar:
    st.header("Daily Shot")

with st.expander("Refresh data", expanded=False):
    st.caption("Re-fetches the Yahoo Finance, FRED and Deribit data for this part and redraws.")
    if st.button("🔄 Refresh data", width="stretch", key="ds_refresh"):
        data_hub.clear_jobs(["dailyshot"])
        data_hub.store_clear()
        _load_csv.clear()
        st.rerun()

live, state = data_hub.topup("dailyshot", _load_live, ttl=data_hub.TTL)
if live is not None:
    _load_csv.clear()
    data, loaded_at, secs = live
    st.caption(f"Live data as of **{loaded_at:%d %b %Y %H:%M} SGT** (fetch {secs:.1f}s).")
else:
    data = _load_csv()
    as_of = data_hub.as_of_text(data["prices"][0])
    st.caption(f"Showing the committed data (to **{as_of or 'n/a'}**) while live data loads.")
if state in ("started", "running"):
    data_hub.autorefresh_when_ready("dailyshot")
elif state == "failed" and live is None:
    st.info("Live sources did not answer; every chart uses the committed CSV of earlier real values. "
            "Use Refresh data to try again.")

ctx = dailyshot_charts.Ctx(*(dailyshot.Dataset(*data[k]) for k in KEYS))
groups = dailyshot.sections()
st.sidebar.caption(f"{len(dailyshot.CHARTS)} charts in {len(groups)} sections.")
notes = [e for k in KEYS for e in data[k][2]]
if notes:
    st.info("Some live sources did not answer, so those charts use the committed CSV of earlier real values "
            "(see each chart's source line): " + "; ".join(notes[:6]) + (" …" if len(notes) > 6 else ""))

_contents = []
for section, charts in groups:
    bits = " · ".join(f"[{c.title}](#{dailyshot.anchor(section, c.key)})" for c in charts)
    _contents.append(f"**[{section}](#{dailyshot.anchor(section)})** — {bits}")
st.markdown("#### Contents\n" + "\n\n".join(_contents))

for section, charts in groups:
    st.divider()
    st.header(section, anchor=dailyshot.anchor(section))
    for chart in charts:
        st.subheader(chart.title, anchor=dailyshot.anchor(section, chart.key))
        try:
            fig, info = dailyshot_charts.build(chart, ctx)
        except Exception as ex:   # one bad chart must not take the page down
            st.caption(f":red[Not drawn: {type(ex).__name__}: {ex}]")
            continue
        fig.update_layout(title_text="")   # the subheader above is the title (and the anchor)
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False}, key=f"ds_{chart.key}")
        st.caption(f"{chart.caption} Source: {info['source']}. Data to {info['as_of']:%d %b %Y}.")
