"""
10x Research — our own versions of the charts in 10x Research's emails
(reports@update.10xresearch.com, Gmail label "Markets").

Started 2026-11-27 at Sean's request: every time a 10x email comes in, the
reproducible charts are rebuilt here from free public data, newest first.
The registry, data and maths are in lib/tenx.py; figures in lib/tenx_charts.py.
10x's images and text are licensed to the recipient, so none of them is
stored here: each chart cites the post (title, date, link) and our data source.

One scrolling page (28 Nov 2026), like Daily Shot and Ecoinometrics: charts
grouped by post, a contents list with anchors, a collapsed Refresh data
control, white chart cards.

Data: Yahoo Finance daily closes (BTC-USD, GC=F, COIN), live, with the
committed data/tenx_prices.csv (real Yahoo closes) for anything live misses;
Yahoo BTC-USD daily candles and our 1-week implied vol estimate from
Deribit's public option trade history (extra columns of the same CSV).
Posts checked with nothing to rebuild (tenx.SKIPPED) are listed in a
collapsed note at the end.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from lib.constants import TTL_DAILY_EXTERNAL
from lib import cache as cache_lib
from lib import data_hub
from lib import fx_style
from lib import tenx
from lib import tenx_charts

# Streamlit Cloud pulls a new commit into the running process and keeps lib
# modules in sys.modules, and lib.freshness's mtime check did not fire here on
# 27 Nov 2026 (the RSI tick fix in #29 stayed invisible). Both modules are small
# and new charts land in them every time a 10x email comes in, so reload them on
# every run. tenx first: tenx_charts imports it.
from lib import freshness, module_guard
module_guard.ensure(module_guard.hub_spec())   # shared fetch layer first (stale-module guard)
freshness.reload_if_changed(tenx, tenx_charts)

# Section script run by its own sidebar page (17 Dec 2026 split; before that a part of
# the combined MCM Macro Charts page). The page sets the page config and draws the heading.
st.caption("Our own rebuilds of the charts in 10x Research's emails, "
           "newest post first, drawn from public data (Yahoo Finance, Deribit public trade history, CoinMarketCap global metrics). "
           "Signals and channel lines are MCM's reading of each chart, not 10x's model. "
           "Each section links the original post.")

with st.sidebar:
    st.header("10x Research")


# Plain tuples, not tenx.Prices: the module is reloaded every run, and pickling an
# instance of a class that was just replaced would fail.
@st.cache_data(ttl=300, show_spinner=False, max_entries=1)
def _prices_csv():
    """Committed data/tenx_prices.csv (real Yahoo closes): drawn at once."""
    pr = tenx.load_prices(live=False)
    return pr.df, dict(pr.source), list(pr.errors), dict(pr.extra)


def _prices_live():
    """Live top-up (background thread, no Streamlit calls)."""
    pr = tenx.load_prices()
    return (pr.df, dict(pr.source), list(pr.errors), dict(pr.extra)), fx_style.local_now()


with st.expander("Refresh data", expanded=False):
    st.caption("Clears cached Yahoo fetches across the app and redraws every chart on this page.")
    cache_lib.render_refresh_button(help="Clears cached fetches across the app and reloads this page.",
                                    key="tenx_clear_all")

_live, _state = data_hub.topup("tenx", _prices_live, ttl=TTL_DAILY_EXTERNAL)
groups = tenx.charts_by_post()
st.sidebar.caption(f"{len(tenx.REGISTRY)} charts in {len(groups)} posts.")
if _live is not None:
    _prices_csv.clear()
    prices = tenx.Prices(*_live[0])
    st.caption(f"Live data as of **{_live[1]:%d %b %Y %H:%M} SGT**.")
else:
    prices = tenx.Prices(*_prices_csv())
    st.caption(f"Showing the committed closes (to **{data_hub.as_of_text(prices.df) or 'n/a'}**) "
               "while live data loads.")
if _state in ("started", "running"):
    data_hub.autorefresh_when_ready("tenx")
if prices.errors:
    st.info("Some live Yahoo fetches failed, so those series use the committed CSV of earlier Yahoo "
            "closes: " + "; ".join(prices.errors))

_contents = []
for pid, charts in groups.items():
    sec = charts[0].post_title
    bits = " · ".join(f"[{c.tab}](#{tenx.anchor(pid, c.tab)})" for c in charts)
    _contents.append(f"**[{sec}](#{tenx.anchor(pid)})** — {bits}")
st.markdown("#### Contents\n" + "\n\n".join(_contents))

for pid, charts in groups.items():
    st.divider()
    st.header(charts[0].post_title, anchor=tenx.anchor(pid))
    st.caption(f"Original post: [{charts[0].post_title}]({charts[0].post_url})")
    for chart in charts:
        st.subheader(chart.tab, anchor=tenx.anchor(pid, chart.tab))
        missing = [c for c in chart.series if prices.source.get(c) == "none"]
        if missing:
            st.error(f"No data for {', '.join(missing)}; chart skipped.")
            continue
        try:
            fig, _stats = tenx_charts.BUILDERS[chart.key](prices)
        except Exception as ex:   # one bad chart must not take the page down
            st.error(f"{chart.tab}: could not draw the chart ({type(ex).__name__}: {ex}).")
            continue
        st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False},
                        key=f"tenx_{chart.key}")
        st.caption(f"Rebuilt from 10x Research {chart.exhibit} in [{chart.post_title}]({chart.post_url}). "
                   f"{chart.summary}")

_skipped = tenx.skipped_by_post()
if _skipped:
    st.divider()
    _labels = {"no_free_chart": "no chart in the free part", "not_reproducible": "not reproducible from free data",
               "already_had": "already on this page"}
    with st.expander(f"Posts checked with nothing rebuilt ({len(_skipped)})", expanded=False):
        for pid, recs in _skipped.items():
            r0 = recs[0]
            st.markdown(f"**[{r0.post_title}]({r0.post_url})** ({r0.post_date})")
            for r in recs:
                what = f"{r.exhibit}: " if r.exhibit else ""
                st.caption(f"{what}{_labels.get(r.outcome, r.outcome)}. {r.reason}")
