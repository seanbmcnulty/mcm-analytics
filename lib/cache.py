"""
MCM Analytics — shared cache-invalidation controls.

Every page reads through some combination of:

  * this app's own ``st.cache_data``-wrapped fetch functions (page-local
    TTLs — see ``lib.constants``' ``TTL_*`` tiers),
  * ``lib.deribit``'s process-wide request cache (raw Deribit HTTP
    responses, already shared across every page and user, since Streamlit
    Community Cloud runs one process for the whole multi-page app),
  * ``lib.surface``'s computed-vol-surface cache, and
  * ``lib.history``'s historical-IV reconstruction caches, and
  * ``lib.ibit``'s remote daily-chain cache (IBIT open-interest history).

``clear_all_caches()`` is the one place that knows about every layer, so
"refresh" means the same thing wherever a page offers it. Before this,
``pages/01_MCM_Bot.py`` hand-rolled the full clear (correctly), while
``pages/06_Time_Based_Realized_Vol.py`` only cleared ``st.cache_data`` plus
``lib.deribit``'s cache — incomplete by luck rather than by design, since
that page happens not to read through ``lib.surface``/``lib.history``. The
other five analytics pages had no refresh control at all and simply waited
out whatever TTL their own fetchers used (up to an hour, for the daily
external Fear & Greed feed).

``render_refresh_button()`` gives every page the same control without each
one hand-rolling the wiring.
"""

from __future__ import annotations

from datetime import datetime, timezone

import streamlit as st

# history / surface / ibit (and the scipy they pull in) are imported only when a refresh is
# clicked, so pages that merely show the refresh button (MCM Macro Charts, Home, ...) do not
# pay for them on a cold start.
from lib import deribit

# Whole Home→MCM Bot→Block Trades→TBRV Telegram pipeline should finish well
# under this; if a step dies mid-switch_page the flag would otherwise stick
# and keep the Home button disabled.
AUTO_PIPELINE_TIMEOUT_SEC = 15 * 60


def clear_all_caches() -> None:
    """Clear every cache layer in the app. Safe to call from any page,
    regardless of which of the four layers that page actually reads."""
    try:
        st.cache_data.clear()
    except Exception:
        pass
    from lib import history, ibit, surface

    deribit.clear_cache()
    surface.clear_cache()
    history.clear_cache()
    ibit.clear_cache()
    # Ecoinometrics keeps refreshed frames in st.session_state (eco_good /
    # eco_attempt / eco_shown) plus the page's st.cache_data loaders, which
    # the clear above already drops. The session keys have to go too, or the
    # next rerun would keep showing the refresh and ignore the cache clear.
    # The in-process refresh lock is not a cache and is not touched. The
    # ratio and the flow regime are still recomputed from those frames.
    try:
        from lib import eco_refresh
        eco_refresh.clear_cache()
    except Exception:
        pass
    # Shared Yahoo / FRED / Treasury / DVOL store and the background top-up jobs.
    try:
        from lib import data_hub
        data_hub.clear_cache()
    except Exception:
        pass
    try:
        from lib import fx_style
        fx_style.trim_process_memory()
    except Exception:
        pass



def expire_stale_auto_pipeline(
    max_age_sec: float = AUTO_PIPELINE_TIMEOUT_SEC,
) -> bool:
    """Clear ``auto_pipeline`` if it has been running longer than
    ``max_age_sec`` (UTC wall clock from ``auto_pipeline_started_at``).

    Returns True when the flag was cleared so callers can show a short
    caption. Missing timestamp with a set flag is treated as stale (covers
    sessions started before this timestamp existed).
    """
    flag = st.session_state.get("auto_pipeline")
    if flag is None:
        return False
    started = st.session_state.get("auto_pipeline_started_at")
    now = datetime.now(timezone.utc)
    stale = False
    if started is None:
        stale = True
    else:
        try:
            age = (now - started).total_seconds()
            stale = age > max_age_sec
        except Exception:
            stale = True
    if not stale:
        return False
    st.session_state["auto_pipeline"] = None
    st.session_state["auto_pipeline_started_at"] = None
    return True


def render_refresh_button(
    label: str = "🔄 Refresh data (clear cache)",
    help: str | None = (
        "Clears every cached fetch/computation across the app and reloads "
        "this page with fresh data from Deribit."
    ),
    **button_kwargs,
) -> None:
    """Render a standard refresh button.

    On click, clears every cache layer (see ``clear_all_caches``) and
    reruns the page. Callers just place this once — typically in the
    sidebar, alongside a page's other controls — and don't need an
    ``if clicked:`` branch of their own.
    """
    button_kwargs.setdefault("width", "stretch")
    if st.button(label, help=help, **button_kwargs):
        clear_all_caches()
        st.rerun()
