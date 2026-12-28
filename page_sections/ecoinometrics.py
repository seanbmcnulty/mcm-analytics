"""
Ecoinometrics-style charts — our own versions (and extensions) of charts from the
Ecoinometrics newsletter, restyled with the MCM Eco look (lib/eco_style.py:
white card, serif headline, dark type).

Exceptions to "Deribit-only" (user-approved 2026-11-01): Farside ETF flows, Bitstamp daily
closes (hack events before Aug 2018 only), FRED (fed funds, Nasdaq, CPI, 10Y), and
federalreserve.gov transcripts. Fed tone is a lexicon proxy, NOT their Fed Communication Index.

The "BTC / 200DMA ratio" and "ETF flow regime" charts (2026-11-09) are extra views
inspired by the 6 Nov 2026 Ecoinometrics issue. The ratio is the Deribit daily
close over a 200-calendar-day average. The flow colours are MCM's own regime,
not the unpublished Ecoinometrics model. Both are drawn with fx_style.

Added 2026-11-16 from the 9/11/13 Nov 2026 issues (Sean approved all five):
a Nasdaq panel under BTC vs 200DMA, the 30-session ETF flow line coloured by
price, BTC returns on Nasdaq-100 down days, BTC drawdown duration vs depth,
and Strategy's weekly funding breakdown parsed from its SEC 8-K
(lib/strategy_8k.py; SEC EDGAR is one more approved external source).

Added 2026-11-23 from the 15-23 Nov 2026 issues (Sean approved all five):
the Treasury curve now vs a year ago (FRED, falling back to home.treasury.gov),
daily ETF flow dots with the month-to-date total, year-to-date price returns
for BTC / gold (GLD) / Nasdaq-100, cumulative BTC ETF vs GLD flows, and ARIMA
flow scenarios. Data and maths in lib/eco_more.py, figures in
lib/eco_more_charts.py. SPDR Gold Shares (GLD archive) and home.treasury.gov
are new approved external sources.

Added 2026-12-13 from the 11 Dec 2026 issue: ETF inflow / outflow days in a row, Bitcoin
recovery time against drawdown depth (lib/eco_recovery.py, lib/eco_recovery_charts.py) and the
FOMC dot plot (lib/fomc_dots.py, federalreserve.gov projection materials, data/fomc_dots.csv).

Added 2026-12-18 at Sean's request: short interest in IBIT and the other US spot Bitcoin ETFs
(lib/etf_short_interest.py, lib/etf_short_interest_charts.py). FINRA's consolidated short interest
(semi-monthly) and Yahoo Finance closes, committed as data/btc_etf_short_interest.csv and topped up live.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib.deribit import get_tradingview_ohlc
from lib.constants import TTL_SLOW, TTL_DAILY_EXTERNAL
from lib import cache as cache_lib
from lib import ecoinometrics as eco
from lib import eco_charts
from lib import eco_refresh
from lib import eco_style as es
from lib import eco_more
from lib import eco_more_charts
from lib import eco_macro_btc
from lib import eco_macro_btc_charts
from lib import eco_recovery
from lib import eco_recovery_charts
from lib import fomc_dots
from lib import etf_short_interest as etf_si
from lib import etf_short_interest_charts as etf_si_charts

# A deploy that adds functions to these two lib modules reaches a running Streamlit Cloud process whose
# sys.modules still holds the old copies (the page file reloads, imported lib modules may not). Reload them once
# if the new IBIT short-interest API is missing, so the chart appears without a manual app reboot.
if not hasattr(etf_si, "read_float_inputs") or not hasattr(etf_si_charts, "ibit_summary_fields"):
    import importlib
    importlib.reload(etf_si)
    importlib.reload(etf_si_charts)
from lib import fx_style
from lib import strategy_8k
from lib import blast, freshness
from lib import data_hub


def _fresh_lib_modules():
    """Reload lib modules that are older than the code on disk.

    Streamlit Cloud pulls a new commit into the running process. The page
    script reruns with the new source, but ``lib.*`` modules already in
    ``sys.modules`` keep their old code, so a new helper is an
    AttributeError (16 Nov 2026: ``eco_charts.figure_nasdaq_sma``). Reload
    when a helper this page needs is missing, or when a module's file changed
    since this page last saw it. ``importlib.reload`` updates each module in
    place, so the names imported above stay valid. Order matters: a module is
    reloaded after the ones it imports.
    """
    import importlib
    import os
    need = {
        fx_style: (),
        eco: ("anchor", "sma_rows", "rolling_flow_with_price", "daily_closes", "btc_on_nasdaq_down_days",
              "bucket_stats", "drawdown_episodes", "drawdown_trend", "NASDAQ_BUCKET_LABELS",
              "price_sma_ratio", "etf_flow_regime", "display_from"),
        es: ("hack_scatter",),
        eco_charts: ("figure_nasdaq_sma", "figure_rolling_flow_price", "figure_nasdaq_down_days",
                     "figure_drawdowns", "figure_strategy_funding", "figure_price_sma_ratio",
                     "figure_etf_flow_regime"),
        eco_refresh: ("build_strategy_funding", "build_fred_cache", "build_deribit_btc", "summary_caption"),
        strategy_8k: ("load_result", "from_frame"),
        eco_more: ("fetch_yield_curve_result", "curve_compare", "flow_dots", "flow_swarm", "swarm_offsets",
                   "fetch_gld_result",
                   "gld_flows_usd", "cumulative_flows", "ytd_returns", "simulate_flow_scenarios",
                   "flow_scenario_backtest"),
        eco_more_charts: ("figure_yield_curve", "figure_flow_dots", "figure_flow_swarm", "figure_ytd_returns",
                          "figure_btc_gold_flows", "figure_flow_scenarios",
                          "figure_flow_scenario_backtest"),
        eco_macro_btc: ("fetch_ndx_long_result", "etf_flow_price_model", "rolling_12m_returns",
                        "btc_returns_by_nasdaq_regime",
                        "hike_decisions", "btc_since_first_hike"),
        eco_macro_btc_charts: ("figure_etf_flow_price_range", "figure_ndx_12m", "figure_hike_cycles",
                               "figure_btc_by_nasdaq_regime"),
        fomc_dots: ("load_dots", "median_rate", "participants"),
        eco_recovery: ("day_streaks", "recovery_episodes", "recovery_fit", "expected_recovery_days", "target_midpoints"),
        eco_recovery_charts: ("figure_day_streaks", "figure_recovery_time", "figure_fomc_dots"),
    }
    reloaded = []
    stale = False
    for mod, attrs in need.items():
        path = getattr(mod, "__file__", None)
        try:
            mtime = os.path.getmtime(path) if path else None
        except OSError:
            mtime = None
        seen = getattr(mod, "_mcm_seen_mtime", None)
        # Once one module reloads, reload everything after it too, so a
        # dependent picks up the new names (e.g. eco_charts after eco).
        if stale or any(not hasattr(mod, a) for a in attrs) or (seen is not None and mtime is not None and mtime != seen):
            stale = True
            try:
                importlib.reload(mod)
                reloaded.append(mod.__name__)
            except Exception:
                pass
        mod._mcm_seen_mtime = mtime
    return reloaded


from lib import module_guard
# Shared fetch layer and the Eco modules that call it (stale-module guard; 29 Nov 2026).
module_guard.ensure(module_guard.hub_spec() + [
    (eco, ("fred_results_many", "load_bitstamp_daily_result", "fetch_deribit_btc_daily_topup", "BITSTAMP_CSV")),
    (eco_more, ("fetch_yield_curve_result",)),
    (eco_refresh, ("build_deribit_btc", "DISPATCH_DATASETS")),
])
_RELOADED = (_fresh_lib_modules() + freshness.reload_if_changed(etf_si, etf_si_charts)
             + freshness.reload_if_changed(blast))

# Section script run by its own sidebar page (17 Dec 2026 split; before that a part of
# the combined MCM Macro Charts page). The page sets the page config and draws the heading.
st.caption("Our own versions of recurring Ecoinometrics charts, plus extras, on one scrolling page. Sources: Farside, "
           "Deribit BTC-PERP (live, or a committed CSV of real daily closes if Deribit is blocked), "
           "Bitstamp (pre-2018), FRED, home.treasury.gov, SPDR Gold Shares (GLD), "
           "federalreserve.gov, SEC EDGAR. "
           "The flow-regime colours are an MCM approximation, not the Ecoinometrics model. "
           "Use Refresh data (collapsed below) to re-fetch a source.")

with st.sidebar:
    st.header("Ecoinometrics settings")
    lookback = st.selectbox("ETF / 200DMA / correlation window", ["6 months", "1 year", "2 years", "All"], index=1)
    min_streak = st.number_input("Min streak length (days)", 1, 10, 1)
    horizon = st.selectbox("Hack study horizon (days)", [1, 3, 5, 7, 14, 30], index=2)
    corr_win = st.number_input("Correlation window (trading days)", 20, 250, 90)
    dd_min = st.slider("Drawdown study: minimum depth (%)", 10, 50, 20, step=5) / 100
    st.divider()
    cache_lib.render_refresh_button(
        key="eco_clear_all",
        help=(
            "Clears cached fetches across the app, including an in-session "
            "Ecoinometrics refresh, and reloads this page. "
            "To re-scrape Farside, FRED, or Fed transcripts, use Refresh data."
        ),
    )

LB_DAYS = {"6 months": 183, "1 year": 365, "2 years": 730, "All": 10_000}[lookback]
# Display window is anchored on the SGT calendar date. The ratio and the
# flow regime are still computed on the full history, then sliced — see
# eco.display_from.
_now_sgt = fx_style.local_now()
as_of_date = pd.Timestamp(_now_sgt.year, _now_sgt.month, _now_sgt.day)
cutoff = as_of_date - pd.Timedelta(days=LB_DAYS)
st.sidebar.caption(
    f"Display window from {cutoff:%d %b %Y}. "
    f"As of {_now_sgt:%d %b %Y %H:%M} SGT. "
    "The 200-day average and the flow-regime scale use the full history, then this window is applied."
)


# Home chart blast (lib/blast.py "eco.*"): while a step runs, each chart shown
# is remembered under its chart key and the selected charts are sent at the bottom.
ECO_TAB_KEYS = ("etf_streaks", "hacks", "fed_tone", "btc_200dma", "nasdaq_corr",
                "ratio_200dma", "etf_regime", "etf_30d", "nasdaq_down", "drawdowns", "strategy",
                "yield_curve", "etf_dots", "ytd_returns", "btc_gold_flows", "etf_scenarios",
                "etf_backtest", "etf_fair_price", "ndx_12m", "hike_cycles",
                "etf_day_streaks", "recovery_time", "fomc_dots", "btc_usd_corr",
                "etf_swarm", "btc_nasdaq_regime")
_blast_step = blast.active_step("eco")   # clears the flag if Telegram isn't configured
_cur_tab = None
_SHOWN: list = []


if _blast_step is not None:
    blast.banner(_blast_step, "drawing the charts and sending the selected charts to Telegram…")


def _tab(key: str) -> None:
    global _cur_tab
    _cur_tab = key


def show(fig):
    if _blast_step is not None:
        _SHOWN.append((_cur_tab, fig))
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


# CSV first, live in the background (lib.data_hub.topup): the _xxx_cached
# loaders below read only the committed CSVs (no network), so the page draws at
# once; _eco_live_all fetches every live source in parallel in a plain thread and
# the page reruns itself when it lands. Live results win over the CSVs.
_ECO_JOB = "eco_live"


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _etf_cached():
    return eco.fetch_etf_flows_result(live=False)


def _ohlc_with_spot_fallback(instrument, resolution, start_ms, end_ms):
    """Deribit candles; if Deribit refuses (Streamlit Cloud IPs), free hourly spot
    candles folded into the same bars, labelled as such (lib/spot_fallback.py)."""
    return get_tradingview_ohlc(instrument, resolution, start_ms, end_ms, fallback=True)


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _btc_cached():
    return eco.fetch_deribit_btc_daily(get_tradingview_ohlc, live=False)


@st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner="Reading pre-2018 BTC closes…", max_entries=4)
def _bitstamp_cached(start: str = "2013-01-01"):
    # Committed data/bitstamp_btc_daily.csv (closed 2013-2018 history), else live Bitstamp.
    return eco.load_bitstamp_daily_result()


@st.cache_data(ttl=600, show_spinner=False, max_entries=8)
def _fred_cached(sid):
    return eco.fred_series_result(sid, live=False)


@st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner=False, max_entries=4)
def _fed_cached():
    return eco.load_fed_tone_result()


@st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner=False, max_entries=4)
def _hacks_cached():
    return eco.load_hacks_result()


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _strategy_cached():
    return strategy_8k.load_result(live=False)


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _ndx_long_cached():
    return eco_macro_btc.fetch_ndx_long_result(live=False)


@st.cache_data(ttl=600, show_spinner=False, max_entries=4)
def _yield_cached():
    return eco_more.fetch_yield_curve_result(live=False)


def _gld_cached():
    # Live only (the archive says redistribution is not allowed, so no copy is committed).
    return eco.FetchResult(pd.DataFrame(), "none", "SPDR GLD archive", pd.Timestamp.now(tz="UTC"), None, False,
                           "Loading the SPDR GLD archive live; this chart appears when it is in.")


def _fail_result(ex) -> "eco.FetchResult":
    return eco.FetchResult(pd.DataFrame(), "none", "", pd.Timestamp.now(tz="UTC"), None, False,
                           f"{type(ex).__name__}: {ex}")


def _fetch_cm_btc():
    """CoinMetrics BTC price (finished UTC days) for the BTC vs US dollar correlation."""
    from lib import btc_onchain as oc
    return oc.fetch_coinmetrics_wide()


def _eco_live_all() -> dict:
    """Every live source at once (6 workers). Plain functions: no Streamlit here."""
    import concurrent.futures as _cf
    jobs = {
        "etf_flows": eco.fetch_etf_flows_result,
        "deribit_btc": lambda: eco.fetch_deribit_btc_daily_topup(_ohlc_with_spot_fallback),
        "fred": lambda: eco.fred_results_many(eco.FRED_SERIES),
        "strategy": strategy_8k.load_result,
        "yield_curve": eco_more.fetch_yield_curve_result,
        "gld": eco_more.fetch_gld_result,
        "ndx_long": eco_macro_btc.fetch_ndx_long_result,
        "dxy": eco.fetch_dxy_live,
        "cm_btc": _fetch_cm_btc,
    }
    out = {}
    with _cf.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {k: ex.submit(fn) for k, fn in jobs.items()}
        for k, f in futs.items():
            try:
                out[k] = f.result()
            except Exception as e:   # noqa: BLE001 - shown in the status panel
                out[k] = _fail_result(e)
    fred = out.pop("fred")
    if isinstance(fred, dict):
        out.update({f"fred:{sid}": r for sid, r in fred.items()})
    return out


_LIVE, _LIVE_STATE = data_hub.topup(_ECO_JOB, _eco_live_all, ttl=TTL_DAILY_EXTERNAL,
                                    wait=_blast_step is not None)
_LIVE = _LIVE or {}


def _pick(key, csv_loader):
    """The live result when it is in and good, else the committed-CSV loader's."""
    live = _LIVE.get(key)
    if live is not None and getattr(live, "ok", False):
        return live
    if key == "gld" and live is not None:
        return live          # live-only source that failed: show why
    return csv_loader()


@st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner="Re-running the month-start ETF flow scenarios…", max_entries=4)
def _backtest_cached(flows_btc: pd.DataFrame, n_paths: int):
    # Fitted on the sessions up to the month start only (eco_more.backtest_as_of).
    return eco_more.flow_scenario_backtest(flows_btc, n_paths=n_paths)


@st.cache_data(ttl=TTL_DAILY_EXTERNAL, show_spinner="Simulating ETF flow scenarios…", max_entries=4)
def _scenarios_cached(flows_btc: pd.DataFrame, n_paths: int):
    # Keyed on the flow table itself, so a new Farside session reruns the fit.
    return eco_more.simulate_flow_scenarios(flows_btc, n_paths=n_paths)


def _paint_status():
    """Write the source / SGT line. Safe to call before the script finishes."""
    try:
        shown = st.session_state.get("eco_shown", {})
        attempts = st.session_state.get("eco_attempt", {})
        _summary_slot.caption(eco_refresh.summary_caption(shown, attempts))
        _detail_slot.markdown(
            "\n".join(f"- {line}" for line in eco_refresh.detail_lines(shown, attempts))
        )
    except Exception as ex:
        try:
            _summary_slot.caption(f"Data status unavailable: {ex}")
        except Exception:
            pass


def _remember_shown(key, result):
    st.session_state.setdefault("eco_shown", {})[key] = result
    _paint_status()


def _use(key, loader, required=True):
    """Session refresh wins. Otherwise the TTL cache. Builders are not called."""
    good = st.session_state.get("eco_good", {}).get(key)
    if good is not None and getattr(good, "ok", False):
        _remember_shown(key, good)
        return good.df
    try:
        result = loader()
    except Exception as ex:
        result = eco.FetchResult(
            pd.DataFrame(), "none", "", pd.Timestamp.now(tz="UTC"), None, False, str(ex),
        )
    _remember_shown(key, result)
    if result is None or not getattr(result, "ok", False):
        if required:
            message = getattr(result, "message", None) or "Data unavailable."
            raise RuntimeError(message)
        return None
    return result.df


def _load_etf():
    return _use("etf_flows", lambda: _pick("etf_flows", _etf_cached))


def _load_fred(sid):
    return _use(f"fred:{sid}", lambda: _pick(f"fred:{sid}", lambda: _fred_cached(sid)))


def _load_btc():
    return _use("deribit_btc", lambda: _pick("deribit_btc", _btc_cached), required=False)


def _load_bitstamp():
    return _use("bitstamp", _bitstamp_cached)


def _load_fed():
    return _use("fed_tone", _fed_cached)


def _load_hacks():
    return _use("hacks", _hacks_cached)


def _load_strategy():
    return _use("strategy", lambda: _pick("strategy", _strategy_cached))


def _load_yield_curve():
    return _use("yield_curve", lambda: _pick("yield_curve", _yield_cached))


def _load_ndx_long():
    return _use("ndx_long", lambda: _pick("ndx_long", _ndx_long_cached))


def _load_gld():
    return _use("gld", lambda: _pick("gld", _gld_cached))


def _clear_loader(key):
    try:
        if key == "etf_flows":
            _etf_cached.clear()
        elif key.startswith("fred:"):
            _fred_cached.clear()
        elif key == "deribit_btc":
            _btc_cached.clear()
        elif key == "bitstamp":
            _bitstamp_cached.clear()
        elif key == "fed_tone":
            _fed_cached.clear()
        elif key == "hacks":
            _hacks_cached.clear()
        elif key == "strategy":
            _strategy_cached.clear()
        elif key == "yield_curve":
            _yield_cached.clear()
        elif key == "gld":
            pass   # live only, not cached here
    except Exception:
        pass


def _store(key, result):
    st.session_state.setdefault("eco_attempt", {})[key] = result
    if result is not None and getattr(result, "ok", False):
        st.session_state.setdefault("eco_good", {})[key] = result
        _clear_loader(key)
    _paint_status()


def _flash(level, text):
    try:
        st.toast(text)
    except Exception:
        pass
    {"success": st.success, "warning": st.warning, "error": st.error}.get(level, st.info)(text)


def _on_refresh(which: str) -> None:
    """Live rebuild for one dataset, every dataset, or the GitHub Action.

    Called only from a button. ``run_guarded`` ignores a second refresh while
    one is still inside this process.
    """
    progress = None

    def on_progress(index, total, label):
        nonlocal progress
        try:
            if progress is None:
                progress = st.progress(0.0, text=label)
            frac = 0.0 if not total else min(1.0, float(index) / float(total))
            progress.progress(frac, text=label)
        except Exception:
            pass

    def work():
        if which == "dispatch":
            return eco_refresh.dispatch_data_refresh()
        if which == "etf_flows":
            result = eco_refresh.build_etf_flows()
            _store("etf_flows", result)
            return result
        if which == "fred":
            results = eco_refresh.build_fred_cache(on_progress=on_progress)
            for sid, result in results.items():
                _store(f"fred:{sid}", result)
            return results
        if which == "fed_tone":
            result = eco_refresh.build_fed_tone(on_progress=on_progress)
            _store("fed_tone", result)
            return result
        if which == "bitstamp":
            result = eco.fetch_bitstamp_daily_result()
            _store("bitstamp", result)
            return result
        if which == "deribit_btc":
            result = eco_refresh.build_deribit_btc()
            _store("deribit_btc", result)
            return result
        if which == "hacks":
            result = eco.load_hacks_result()
            _store("hacks", result)
            return result
        if which == "strategy":
            result = eco_refresh.build_strategy_funding()
            _store("strategy", result)
            return result
        if which == "all":
            on_progress(0, 7, "ETF flows")
            etf = eco_refresh.build_etf_flows()
            _store("etf_flows", etf)

            def fred_progress(index, total, label):
                frac = 0.0 if not total else index / total
                on_progress(1 + frac, 7, label)

            fred = eco_refresh.build_fred_cache(on_progress=fred_progress)
            for sid, result in fred.items():
                _store(f"fred:{sid}", result)

            def fed_progress(index, total, label):
                frac = 0.0 if not total else index / total
                on_progress(2 + frac, 7, label)

            fed = eco_refresh.build_fed_tone(on_progress=fed_progress)
            _store("fed_tone", fed)
            on_progress(3, 7, "Bitstamp")
            bitstamp = eco.fetch_bitstamp_daily_result()
            _store("bitstamp", bitstamp)
            on_progress(4, 7, "Deribit BTC-PERP")
            deribit = eco_refresh.build_deribit_btc()
            _store("deribit_btc", deribit)
            on_progress(5, 7, "Exchange hacks")
            hacks_result = eco.load_hacks_result()
            _store("hacks", hacks_result)
            on_progress(6, 7, "Strategy 8-K (SEC EDGAR)")
            strategy = eco_refresh.build_strategy_funding()
            _store("strategy", strategy)
            on_progress(7, 7, "Refresh finished")
            return {
                "etf": etf, "fred": fred, "fed": fed,
                "bitstamp": bitstamp, "deribit": deribit, "hacks": hacks_result,
                "strategy": strategy,
            }
        raise RuntimeError(f"Unknown refresh {which}")

    lock_name = "dispatch" if which == "dispatch" else which
    try:
        guarded = eco_refresh.run_guarded(lock_name, work)
    except Exception as ex:
        guarded = None
        _flash("error", f"Refresh failed: {ex}")
    if progress is not None:
        try:
            progress.empty()
        except Exception:
            pass
    if guarded is None:
        return
    if guarded.busy:
        _flash("warning", eco_refresh.BUSY_MESSAGE)
        return
    value = guarded.value
    if which == "dispatch":
        _flash("success" if value.ok else "error", value.message)
        return
    if which == "fred":
        _flash(*eco_refresh.fred_banner(value))
        return
    if which == "all":
        _flash(*eco_refresh.banner("ETF flows", value["etf"]))
        _flash(*eco_refresh.fred_banner(value["fred"]))
        _flash(*eco_refresh.banner("Fed tone", value["fed"]))
        _flash(*eco_refresh.banner("Bitstamp", value["bitstamp"]))
        _flash(*eco_refresh.banner("Deribit BTC-PERP", value["deribit"]))
        _flash(*eco_refresh.banner("Exchange hacks", value["hacks"]))
        _flash(*eco_refresh.banner("Strategy 8-K", value["strategy"]))
        return
    labels = {
        "etf_flows": "ETF flows",
        "fed_tone": "Fed tone",
        "bitstamp": "Bitstamp",
        "deribit_btc": "Deribit BTC-PERP",
        "hacks": "Exchange hacks",
        "strategy": "Strategy 8-K",
    }
    _flash(*eco_refresh.banner(labels.get(which, which), value))


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as ex:
        st.error(f"Data unavailable: {ex}")
        return None


def _btc_closes_since_2013():
    """Bitstamp (2013 to Jul 2018) spliced with Deribit BTC-PERP; Deribit wins on overlap."""
    early = None
    try:
        early = _load_bitstamp()
    except Exception as ex:
        st.warning(f"Bitstamp unavailable ({ex}); using Deribit only, from Aug 2018.")
    if early is not None and len(early):
        first = pd.to_datetime(early["timestamp"]).min()
        if first > pd.Timestamp("2014-01-01"):
            st.warning(
                f"Bitstamp history in this session starts {first:%d %b %Y}, after 1 Jan 2014. "
                "Use Refresh data → Bitstamp to load from 2013."
            )
    return eco.daily_closes(early, px)

if _LIVE_STATE in ("started", "running"):
    st.caption("Charts are drawn from the committed CSVs of real earlier data; live sources (Farside, "
               "Deribit, FRED, Treasury, SEC, GLD) are loading in the background and the page updates by itself.")
    data_hub.autorefresh_when_ready(_ECO_JOB, label="Fetching live data…")
elif _LIVE:
    _ok_at = data_hub.job_info(_ECO_JOB).get("ok_at")
    if _ok_at:
        st.caption(f"Live data fetched {pd.Timestamp(_ok_at, unit='s', tz='UTC').tz_convert('Asia/Singapore'):%d %b %Y %H:%M} SGT.")
_summary_slot = st.empty()
with st.expander("Refresh data", expanded=False):
    _detail_slot = st.empty()
    st.caption(
        "Buttons re-fetch that dataset and redraw the charts for this session. "
        "A click while a refresh is already running is ignored. "
        "The page itself draws the committed CSVs first and tops them up live in the background. "
        "Streamlit Cloud's disk is wiped on redeploy, and this app cannot commit to git, "
        "so a CSV written here lasts only until the next deploy. "
        "Rebuild committed CSVs queues `.github/workflows/update_ecoinometrics_data.yml` "
        "when `[github] dispatch_token` (or env `GITHUB_DISPATCH_TOKEN`) is set: a fine-grained "
        "PAT for seanbmcnulty/mcm-analytics with Actions: Read and write. Contents can stay "
        "at No access. Without the token the button says so and does not call GitHub. "
        "That action commits `data/etf_flows.csv`, `data/fred_*.csv`, and `data/fed_tone.csv` to main, "
        "which redeploys the app. It does not itself redraw this session."
    )
    _token_state = "configured" if eco_refresh.load_dispatch_token() else "not configured"
    st.caption(f"GitHub dispatch token: {_token_state}.")
    row1 = st.columns(4)
    row2 = st.columns(4)
    row3 = st.columns(4)
    if row1[0].button(
        "ETF flows", key="eco_refresh_etf", width="stretch",
        help="Re-scrape Farside. A failed scrape does not pretend the old CSV is a fresh pull.",
    ):
        _on_refresh("etf_flows")
    if row1[1].button(
        "FRED", key="eco_refresh_fred", width="stretch",
        help="Re-fetch DFF, NASDAQCOM, NASDAQ100 and DFEDTARU from FRED.",
    ):
        _on_refresh("fred")
    if row1[2].button(
        "Fed tone", key="eco_refresh_fed", width="stretch",
        help="Download FOMC press-conference PDFs and rescore them. Often a few minutes. "
             "Meetings that fail to download keep their previous scores.",
    ):
        _on_refresh("fed_tone")
    if row1[3].button(
        "Bitstamp", key="eco_refresh_bitstamp", width="stretch",
        help="Re-fetch 2013 to mid-2018 daily BTC closes (hack study, drawdowns, Nasdaq down days). No CSV fallback.",
    ):
        _on_refresh("bitstamp")
    if row2[0].button(
        "Deribit BTC", key="eco_refresh_deribit", width="stretch",
        help="Re-fetch BTC-PERPETUAL daily closes and rewrite data/deribit_btc_daily.csv when the live pull works. If Deribit is blocked, charts use the committed CSV.",
    ):
        _on_refresh("deribit_btc")
    if row2[1].button(
        "Hacks CSV", key="eco_refresh_hacks", width="stretch",
        help="Re-read data/exchange_hacks.csv. Hand-curated; there is no live feed.",
    ):
        _on_refresh("hacks")
    if row2[2].button(
        "Refresh all", key="eco_refresh_all", width="stretch",
        help="Re-fetch every dataset here, including Fed transcripts and the Strategy 8-K. Fed tone can take a few minutes.",
    ):
        _on_refresh("all")
    if row2[3].button(
        "Rebuild committed CSVs", key="eco_refresh_dispatch", width="stretch",
        help="Queue the GitHub Action that commits Farside, FRED, and Fed tone CSVs to main. "
             "Needs [github] dispatch_token. Does not redraw these charts by itself.",
    ):
        _on_refresh("dispatch")
    if row3[0].button(
        "Strategy 8-K", key="eco_refresh_strategy", width="stretch",
        help="Parse Strategy's latest weekly 8-K from SEC EDGAR. No token needed. "
             "A failed parse leaves the previous table on screen.",
    ):
        _on_refresh("strategy")


ECO_SECTIONS = [
    ("Bitcoin ETF flows", ("etf_streaks", "etf_day_streaks", "etf_regime", "etf_30d", "etf_dots", "etf_swarm",
                           "btc_gold_flows", "etf_scenarios", "etf_backtest",
                           "etf_fair_price", "ibit_short_interest", "etf_short_interest")),
    ("Bitcoin price", ("btc_200dma", "ratio_200dma", "drawdowns", "recovery_time", "hacks", "strategy")),
    ("Bitcoin and macro", ("fed_tone", "nasdaq_corr", "btc_usd_corr", "nasdaq_down", "yield_curve", "ytd_returns", "ndx_12m",
                           "btc_nasdaq_regime",
                           "hike_cycles", "fomc_dots")),
]


def _chart_etf_streaks():
    _tab("etf_streaks")
    try:
        st.caption(
            "Cumulative US spot BTC ETF flows over consecutive same-sign trading days, "
            "converted to BTC at each day's Deribit close."
        )
        flows = _safe(_load_etf)
        if flows is None or px is None:
            st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
        else:
            fb = eco.flows_to_btc(flows, px)
            fb = fb[fb["date"] >= cutoff]
            sp = eco.streak_paths(fb)
            sp = sp[sp.groupby("streak")["date"].transform("size") >= min_streak]
            r30 = eco.rolling_flow(fb, 30)
            streaks = eco.flow_streaks(fb)
            if fb.empty or streaks.empty or r30.dropna().empty:
                st.warning("Not enough aligned ETF flow and BTC close sessions in this window.")
            else:
                cur = streaks.iloc[-1]
                c = st.columns(3)
                c[0].metric("30d net (BTC)", f"{r30.dropna().iloc[-1]:,.0f}")
                c[1].metric("Current streak", f"{int(cur['days'])}d {'in' if cur['total'] > 0 else 'out'}", f"{cur['total']:,.0f} BTC")
                c[2].metric("Last day (BTC)", f"{fb.iloc[-1]['flow']:,.0f}")
                fig = go.Figure()
                for sign, col in ((1, es.RED), (-1, es.TEAL)):
                    xs, ys = [], []
                    for _, g in sp[sp["sign"] == sign].groupby("streak"):
                        xs += [g["date"].iloc[0], *g["date"], None]
                        ys += [0, *g["cum"], None]
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=2.5),
                                             hovertemplate="%{x|%d %b %Y}: %{y:,.0f} BTC<extra></extra>"))
                tot = sp.groupby("streak").agg(end=("date", "last"), cum=("cum", "last"))
                if len(tot):
                    hi, lo = tot["cum"].idxmax(), tot["cum"].idxmin()
                    es.note(fig, tot.loc[hi, "end"], tot.loc[hi, "cum"], "Strongest inflow streak<br>in window", color=es.RED, ay=-40, ax=-60)
                    es.note(fig, tot.loc[lo, "end"], tot.loc[lo, "cum"], "Worst outflow streak<br>in window", color=es.TEAL, ay=40, ax=-60)
                es.style(fig, "Bitcoin ETF Flows by Streak", "Bitcoin",
                         f"Cumulative inflows/outflows over consecutive trading-day streaks. 30-day net flow: {r30.dropna().iloc[-1]:,.0f} BTC.",
                         "Notes: daily Farside US$ totals converted to BTC at that day's close. Source: Farside, Deribit. Not Ecoinometrics' data.",
                         yfmt=",.0f")
                fig.update_yaxes(title_text="Cumulative inflows/outflows by streak (BTC)", title_font=dict(size=14))
                show(fig)
    except Exception as ex:
        st.error(f"The ETF flow streaks chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_hacks():
        _tab("hacks")
        try:
            hacks = _load_hacks()
        except Exception as ex:
            st.error(f"Exchange hacks CSV unavailable: {ex}")
            hacks = pd.DataFrame(columns=["date"])
        early = _safe(_load_bitstamp) if len(hacks) and (hacks["date"] < "2018-08-02").any() else None
        parts = [d for d in (early, px) if d is not None and len(d)]
        if not parts:
            st.error("No BTC price history available.")
        else:
            allpx = pd.concat(parts).assign(d=lambda x: pd.to_datetime(x["timestamp"]).dt.normalize()) \
                      .drop_duplicates("d", keep="last").drop(columns="d")
            res = eco.hack_event_returns(allpx, hacks, int(horizon))
            if res.empty:
                st.warning("No events overlap the price history.")
            else:
                show(es.hack_scatter(res, int(horizon)))

    # --------------------------------------------------------------------- Fed tone


def _chart_fed_tone():
        _tab("fed_tone")
        try:
            ft = _load_fed()
        except Exception as ex:
            ft = pd.DataFrame()
            _fed_load_error = ex
        else:
            _fed_load_error = None
        if ft.empty:
            detail = f" ({_fed_load_error})" if _fed_load_error else ""
            st.info(
                "No data/fed_tone.csv yet. Use Refresh data → Fed tone "
                "(downloads federalreserve.gov transcripts; needs pypdf), "
                "or run `python tools/build_fed_tone.py 2019` locally and push."
                + detail
            )
        else:
            dff = _safe(_load_fred, "DFF")
            if dff is not None:
                ft = eco.add_fed_funds(ft, dff)
            fig = go.Figure()
            have = "ffr" in ft
            # colour driver: fed funds when FRED is available, else the tone level itself
            drv = ft["ffr"] if have else ft["avg6"]
            lo, hi = (0.0, max(5.5, float(drv.max()))) if have else (-50.0, 100.0)
            ramp = [[0, "#1B4F72"], [0.2, es.TEAL], [0.4, "#8CC7A1"], [0.55, es.YELLOW],
                    [0.78, "#F08A0A"], [1, "#B3123F"]]
            def _col(v):
                t = min(1.0, max(0.0, (v - lo) / (hi - lo)))
                for (t0, c0), (t1, c1) in zip(ramp, ramp[1:]):
                    if t <= t1:
                        f = (t - t0) / (t1 - t0) if t1 > t0 else 0
                        a_, b_ = [int(c0[i:i + 2], 16) for i in (1, 3, 5)], [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
                        return "#%02X%02X%02X" % tuple(round(x + (y - x) * f) for x, y in zip(a_, b_))
                return ramp[-1][1]
            ymax = float(max(100, ft["idx"].max() + 5)); ymin = float(min(-50, ft["idx"].min() - 5))
            fig.add_hrect(y0=0, y1=ymax, fillcolor="#F51E0A", opacity=0.06, line_width=0,
                          annotation_text="HAWKISH", annotation_position="top right",
                          annotation_font=dict(color="#B3123F", size=11))
            fig.add_hrect(y0=ymin, y1=0, fillcolor="#4A9AB5", opacity=0.12, line_width=0,
                          annotation_text="DOVISH", annotation_position="bottom right",
                          annotation_font=dict(color="#1B4F72", size=11))
            # lollipop stems from zero to each meeting's score
            for d, v, c in zip(ft["date"], ft["idx"], drv):
                fig.add_shape(type="line", x0=d, x1=d, y0=0, y1=v, line=dict(color=_col(c), width=1.5), opacity=0.45)
            # smoothed line: one glowing segment per meeting pair
            for i in range(1, len(ft)):
                seg = dict(x=ft["date"].iloc[i - 1:i + 1], y=ft["avg6"].iloc[i - 1:i + 1], mode="lines",
                           hoverinfo="skip", showlegend=False)
                fig.add_trace(go.Scatter(**seg, line=dict(color=_col(drv.iloc[i]), width=11), opacity=0.18))
                fig.add_trace(go.Scatter(**seg, line=dict(color=_col(drv.iloc[i]), width=4)))
            fig.add_trace(go.Scatter(
                x=ft["date"], y=ft["idx"], mode="markers", showlegend=False,
                marker=dict(size=11, symbol=["triangle-up" if v > 0 else "triangle-down" for v in ft["idx"]],
                            color=drv, colorscale=ramp, cmin=lo, cmax=hi,
                            line=dict(color="white", width=1.2),
                            showscale=True, colorbar=dict(title="Fed funds %" if have else "Tone", orientation="h",
                                                          y=1.02, len=0.4, thickness=10, x=0.35)),
                hovertemplate="%{x|%d %b %Y}: %{y:.1f}<extra></extra>"))
            es.style(fig, "Fed Press-Conference Tone", "Tone",
                     "Hawkish minus dovish language in the Chair's FOMC press-conference remarks; line is the six-meeting average.",
                     "Notes: lexicon proxy (phrase lists in lib/ecoinometrics.py), not the Ecoinometrics Fed Communication Index. "
                     "Source: federalreserve.gov, FRED.")
            fig.update_yaxes(title_text="Tone index (hawkish +, dovish −)")
            show(fig)

    # ------------------------------------------------------------------ 200DMA


def _chart_btc_200dma():
        _tab("btc_200dma")
        if px is not None:
            g = eco.sma_gap(px, 200)
            gw = g[g["date"] >= cutoff]
            last = g.dropna().iloc[-1]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=gw["date"], y=gw["sma"], line=dict(color=es.ORANGE, width=3), name="200DMA"))
            fig.add_trace(go.Scatter(x=gw["date"], y=gw["close"], line=dict(color=es.INK, width=2), name="BTC"))
            es.style(fig, "Bitcoin vs Its 200-Day Average", "Bitcoin",
                     f"Bitcoin trades {last['gap']:+.1%} versus its 200-day moving average ({last['close']:,.0f} vs {last['sma']:,.0f}).",
                     "Notes: Deribit BTC-PERPETUAL daily closes. Source: Deribit.", yfmt=",.0f")
            fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.04, x=0.6))
            if len(gw):
                fig.update_xaxes(range=[gw["date"].min(), gw["date"].max()])
            show(fig)
        try:
            nq_panel = _safe(_load_fred, "NASDAQCOM")
            if nq_panel is not None:
                x0 = gw["date"].min() if px is not None and len(gw) else cutoff
                x1 = gw["date"].max() if px is not None and len(gw) else as_of_date
                show(eco_charts.figure_nasdaq_sma(eco.sma_rows(nq_panel, 200), x0, x1))
                st.caption(
                    "Same date range as the Bitcoin panel. FRED's Nasdaq only prints on trading days, so its 200-day "
                    "average spans 200 trading days (about 40 weeks); the Bitcoin average spans 200 daily bars "
                    "including weekends (about 29 weeks)."
                )
        except Exception as ex:
            st.error(f"The Nasdaq panel could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------------------ Nasdaq correlation


def _chart_nasdaq_corr():
        _tab("nasdaq_corr")
        nq = _safe(_load_fred, "NASDAQCOM")
        if nq is not None and px is not None:
            c = eco.rolling_corr(px, nq, int(corr_win))
            cw = c[c["date"] >= cutoff]
            avg = c["corr"].mean()
            fig = go.Figure(go.Scatter(x=cw["date"], y=cw["corr"], line=dict(color=es.ORANGE, width=3)))
            fig.add_hline(y=avg, line_dash="dash", line_color=es.TEAL)
            es.note(fig, cw["date"].iloc[len(cw) // 8], avg, f"Long-run average {avg:.2f}", color=es.TEAL, ay=-35)
            es.style(fig, "Bitcoin and the Nasdaq", "Bitcoin",
                     f"{corr_win}-day correlation of daily returns is {c['corr'].iloc[-1]:.2f} versus an average of {avg:.2f} since 2018.",
                     "Notes: rolling correlation of daily log returns on Nasdaq trading days. Source: Deribit, FRED (NASDAQCOM).",
                     yfmt=".1f")
            show(fig)

    # ------------------------------------------------------------- Inflation / yields


def _chart_ratio_200dma():
        _tab("ratio_200dma")
        st.caption(
            "Bitcoin close divided by its 200-calendar-day average, coloured by the close. "
            "Inspired by the 6 Nov 2026 Ecoinometrics chart "
            "\"Bitcoin On Its Way To Retest The Long Term Trend\". "
            f"As of {_now_sgt:%d %b %Y %H:%M} SGT."
        )
        if px is None:
            st.error("No Deribit BTC-PERP daily history, so the ratio cannot be computed.")
        else:
            ratio_full = eco.price_sma_ratio(px, eco.SMA_CALENDAR_DAYS)
            ratio_view = eco.display_from(ratio_full, cutoff)
            valid = ratio_view.dropna(subset=["ratio"])
            if valid.empty:
                st.info(
                    f"No complete {eco.SMA_CALENDAR_DAYS}-calendar-day window inside this display range. "
                    "The average is left blank until every day in it has a real close."
                )
            else:
                last = valid.iloc[-1]
                c = st.columns(3)
                c[0].metric("Close / 200-day average", f"{last['ratio']:.3f}")
                c[1].metric("BTC close", f"{last['close']:,.0f} USD")
                c[2].metric("200-day average", f"{last['sma']:,.0f} USD")
                st.caption(
                    f"Latest valid session {pd.Timestamp(last['date']):%d %b %Y} "
                    f"(UTC date of the daily bar; Deribit stamps it at 08:00 UTC, "
                    f"16:00 SGT the same calendar date). "
                    f"The close is {last['ratio'] - 1:+.1%} versus the average."
                )
            show(eco_charts.figure_price_sma_ratio(ratio_view))
        with st.expander("How the 200-day ratio is calculated"):
            st.markdown(eco.sma_ratio_methodology())

    # ------------------------------------------------------- ETF flow regime


def _chart_etf_regime():
        _tab("etf_regime")
        st.caption(
            "Daily US spot BTC ETF net flow in BTC, coloured by MCM's trailing-flow regime. "
            "Inspired by the 6 Nov 2026 Ecoinometrics chart "
            "\"Bitcoin ETFs Regime Has Switched To Strong Outflows\". "
            "The regime is our approximation, not their unpublished model. "
            f"As of {_now_sgt:%d %b %Y %H:%M} SGT."
        )
        flows = _safe(_load_etf)
        if flows is None or px is None:
            st.error("The flow regime needs the Farside total and Deribit BTC-PERP daily closes.")
        else:
            btc_flow = eco.flows_to_btc(flows, px)
            if btc_flow.empty:
                st.warning(
                    "No Farside session shared a UTC date with a positive Deribit close, "
                    "so no bar was converted. Missing prices were not filled with zero or with an earlier close."
                )
            else:
                regime_full = eco.etf_flow_regime(btc_flow)
                regime_view = eco.display_from(regime_full, cutoff)
                if regime_view.empty:
                    st.info("No aligned sessions inside this display window.")
                else:
                    last = regime_view.iloc[-1]
                    label = eco_charts.REGIME_LABELS.get(str(last["regime"]), str(last["regime"]))
                    c = st.columns(3)
                    c[0].metric("Latest daily flow", f"{last['flow']:,.0f} BTC")
                    c[1].metric("MCM regime", label)
                    sum_txt = "warmup" if pd.isna(last["sum_window"]) else f"{last['sum_window']:,.0f} BTC"
                    c[2].metric(f"{eco.FLOW_REGIME_WINDOW}-session sum", sum_txt)
                    if pd.notna(last["scale_median"]):
                        st.caption(
                            f"Session {pd.Timestamp(last['date']):%d %b %Y}. "
                            f"Scale median {last['scale_median']:,.0f} BTC. "
                            f"Mild cutoff ±{last['mild_cutoff']:,.0f} BTC. "
                            f"Strong cutoff ±{last['strong_cutoff']:,.0f} BTC. "
                            f"{len(regime_full)} aligned sessions in the full tape; "
                            f"the first {eco.FLOW_REGIME_SCALE - 1} stay unclassified."
                        )
                    else:
                        st.caption(
                            f"Session {pd.Timestamp(last['date']):%d %b %Y} is unclassified. "
                            f"The scale median needs {eco.FLOW_REGIME_SCALE} aligned sessions; "
                            f"the tape has {len(regime_full)}."
                        )
                    audit = regime_view.tail(12).copy()
                    audit["date"] = pd.to_datetime(audit["date"]).dt.strftime("%d %b %Y")
                    audit["regime"] = audit["regime"].map(lambda r: eco_charts.REGIME_LABELS.get(str(r), str(r)))
                    show_cols = ["date", "flow", "sum_window", "scale_median", "mild_cutoff", "strong_cutoff", "regime"]
                    st.dataframe(
                        audit[show_cols].rename(columns={
                            "date": "Session",
                            "flow": "Daily flow (BTC)",
                            "sum_window": f"{eco.FLOW_REGIME_WINDOW}-session sum (BTC)",
                            "scale_median": f"{eco.FLOW_REGIME_SCALE}-session median |flow| (BTC)",
                            "mild_cutoff": "Mild cutoff (BTC)",
                            "strong_cutoff": "Strong cutoff (BTC)",
                            "regime": "Regime",
                        }),
                        width="stretch", hide_index=True,
                    )
                show(eco_charts.figure_etf_flow_regime(regime_view))
        with st.expander("How the flow regime is calculated"):
            st.markdown(eco.flow_regime_methodology())




    # --------------------------------------------------- 30-session ETF flow line


def _chart_etf_30d():
        _tab("etf_30d")
        try:
            st.caption(
                "Rolling 30-session net flow into US spot BTC ETFs, in BTC, with the line coloured by the BTC price. "
                "Inspired by the 13 Nov 2026 Ecoinometrics chart in \"Bitcoin's Recovery Has Failed\". "
                "Ours converts each day's Farside US$ flow at that day's Deribit close; theirs is the change in BTC "
                "held by the ETFs, so the levels will not match exactly."
            )
            flows = _safe(_load_etf)
            if flows is None or px is None:
                st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
            else:
                rf = eco.rolling_flow_with_price(eco.flows_to_btc(flows, px), px, 30)
                view = eco.display_from(rf, cutoff)
                valid = view.dropna(subset=["roll"])
                if len(valid):
                    last = valid.iloc[-1]
                    c = st.columns(3)
                    c[0].metric("30-session net flow", f"{last['roll']:,.0f} BTC")
                    c[1].metric("Window low", f"{valid['roll'].min():,.0f} BTC")
                    c[2].metric("Window high", f"{valid['roll'].max():,.0f} BTC")
                show(eco_charts.figure_rolling_flow_price(view, 30))
        except Exception as ex:
            st.error(f"The 30-day ETF flow chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------------ Nasdaq down days


def _chart_nasdaq_down():
        _tab("nasdaq_down")
        try:
            st.caption(
                "Bitcoin's same-day return on every Nasdaq-100 down day since 2014, grouped by how far the Nasdaq-100 fell. "
                "Inspired by the 9 Nov 2026 Ecoinometrics chart in \"Bitcoin's Recovery Is at Risk as the Nasdaq Weakens\". "
                "Matching rule: for Nasdaq trading date D (close-to-close, so Monday covers the weekend), the BTC return is "
                "the UTC daily bar stamped D over the bar stamped D−1. Bitstamp bars (to Jul 2018) run 00:00-24:00 UTC and "
                "Deribit BTC-PERP bars run 08:00 UTC to 08:00 UTC the next day, so the 13:30-20:00 UTC Nasdaq session falls "
                "inside the BTC bar either way. Buckets include their lower bound (−4% sits in −4% to −2%). "
                "This ignores the window lookback; it always uses 2014 onward."
            )
            ndx = _safe(_load_fred, "NASDAQ100")
            if ndx is not None and px is not None:
                closes = _btc_closes_since_2013()
                dd_days = eco.btc_on_nasdaq_down_days(ndx, closes, "2014-01-01")
                stats = eco.bucket_stats(dd_days)
                show(eco_charts.figure_nasdaq_down_days(dd_days, stats))
                if not stats.empty:
                    t = stats.copy()
                    t["share_down"] = (t["share_down"] * 100).round(0)
                    st.dataframe(
                        t.rename(columns={"bucket": "Nasdaq-100 day", "n": "Days", "median": "Median BTC %",
                                          "mean": "Mean BTC %", "share_down": "% of days BTC fell"})
                         .style.format({"Median BTC %": "{:+.2f}", "Mean BTC %": "{:+.2f}", "% of days BTC fell": "{:.0f}"}),
                        width="stretch", hide_index=True,
                    )
        except Exception as ex:
            st.error(f"The Nasdaq down-day chart could not be drawn: {type(ex).__name__}: {ex}")

    # --------------------------------------------------------- Drawdowns


def _chart_drawdowns():
        _tab("drawdowns")
        try:
            st.caption(
                "Every Bitcoin drawdown since 2014, duration against depth. Inspired by the 13 Nov 2026 Ecoinometrics chart. "
                "Rules: daily closes (Bitstamp to Jul 2018, Deribit BTC-PERP after). A drawdown starts at an all-time-high "
                "close and ends on the first close back at or above that peak; depth is the lowest close in between. "
                f"Only drawdowns of {dd_min:.0%} or more (sidebar slider) that were still open on or after 1 Jan 2014, so the "
                "Dec 2013 peak counts. Smaller dips inside a bigger drawdown are part of it. The open drawdown is measured "
                "to the latest close, including today's unfinished Deribit bar. Ecoinometrics does not publish its rules, so "
                "our dots will not sit exactly on theirs."
            )
            if px is not None:
                closes = _btc_closes_since_2013()
                dd = eco.drawdown_episodes(closes, dd_min)
                show(eco_charts.figure_drawdowns(dd, eco.drawdown_trend(dd), dd_min))
                if len(dd):
                    t = dd.copy()
                    for col in ("peak_date", "trough_date", "recovered"):
                        t[col] = pd.to_datetime(t[col]).dt.strftime("%d %b %Y").fillna("ongoing")
                    t["depth"] = (t["depth"] * 100).round(1)
                    st.dataframe(
                        t.rename(columns={"peak_date": "Peak", "peak": "Peak close", "trough_date": "Low",
                                          "trough": "Low close", "recovered": "Recovered", "days": "Days",
                                          "depth": "Max drawdown %", "ongoing": "Ongoing"}),
                        width="stretch", hide_index=True,
                    )
            else:
                st.error("No Deribit BTC-PERP daily history.")
        except Exception as ex:
            st.error(f"The drawdown chart could not be drawn: {type(ex).__name__}: {ex}")

    # --------------------------------------------------- Strategy funding


def _chart_strategy():
        _tab("strategy")
        try:
            st.caption(
                "Where Strategy (MSTR) raised money and what it spent it on in the week covered by its latest Monday 8-K. "
                "Inspired by the 11 Nov 2026 Ecoinometrics chart in \"Bitcoin's Corporate Buyers Are Pulling Back\". "
                "Parsed live from SEC EDGAR (CIK 0001050446); if EDGAR is unreachable or the format changes, the page falls "
                "back to the last good parse in data/strategy_funding.csv and says so in Refresh data."
            )
            try:
                sf = _load_strategy()
                funding = strategy_8k.from_frame(sf)
            except Exception as ex:
                st.error(f"Could not read Strategy's weekly 8-K: {str(ex).rstrip('.')}. Try Refresh data → Strategy 8-K.")
                funding = None
            if funding is not None:
                c = st.columns(4)
                c[0].metric("Raised (net, US$)", f"{funding.total_raised:,.1f}M")
                c[1].metric("BTC bought", f"{funding.btc_bought:,.0f}" if funding.btc_bought is not None else "—")
                c[2].metric("BTC held", f"{funding.btc_holdings:,.0f}" if funding.btc_holdings is not None else "—")
                c[3].metric("USD Cash / USD Reserve",
                            (f"{funding.usd_cash_m:,.0f}M / {funding.usd_reserve_b:,.2f}B"
                             if funding.usd_cash_m is not None and funding.usd_reserve_b is not None else "—"))
                show(eco_charts.figure_strategy_funding(funding))
                st.caption(f"Filing: [{funding.accession}]({funding.url}), filed {funding.filed} (US Eastern date).")
        except Exception as ex:
            st.error(f"The Strategy funding chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------- Treasury curve now vs a year ago


def _chart_yield_curve():
        _tab("yield_curve")
        try:
            st.caption(
                "US Treasury constant-maturity yields, 3-month to 30-year, on the latest date with a full curve "
                "against the last full curve on or before the same date a year earlier. Inspired by the 20 Nov 2026 "
                "Ecoinometrics chart \"One Year In The Bear Market, Rates Are The Big Difference\". "
                "Source: FRED (DGS3MO to DGS30). If FRED does not answer, the US Treasury par yield curve CSV from "
                "home.treasury.gov is used (the same yields, published a little earlier), then the committed "
                "data/yield_curve.csv. The average change is the plain mean of the ten tenor changes."
            )
            try:
                ycr = _pick("yield_curve", _yield_cached)
            except Exception as ex:
                ycr = None
                st.error(f"Treasury yields unavailable: {ex}")
            if ycr is not None and not ycr.ok:
                st.error(ycr.message)
            elif ycr is not None:
                _remember_shown("yield_curve", ycr)
                cc = eco_more.curve_compare(ycr.df)
                if cc is None:
                    st.warning("No full curve a year before the latest date in this data, so nothing is compared.")
                else:
                    c = st.columns(3)
                    c[0].metric("Average change (pp)", f"{cc.avg_change:+.2f}")
                    c[1].metric("10-year now", f"{cc.table.set_index('tenor').loc['10Y', 'now']:.2f}%",
                                f"{cc.table.set_index('tenor').loc['10Y', 'change']:+.2f} pp")
                    c[2].metric("2-year now", f"{cc.table.set_index('tenor').loc['2Y', 'now']:.2f}%",
                                f"{cc.table.set_index('tenor').loc['2Y', 'change']:+.2f} pp")
                    src = ycr.origin or ""
                    src_label = ("FRED (DGS3MO-DGS30)" if "fred" in src.lower()
                                 else "US Treasury par yield curve" if "treasury" in src.lower()
                                 else f"{src} (committed copy)")
                    st.caption(f"Data: {ycr.message} Curves dated {cc.now_date:%d %b %Y} and {cc.ago_date:%d %b %Y} "
                               "(US dates).")
                    show(eco_more_charts.figure_yield_curve(cc, src_label))
        except Exception as ex:
            st.error(f"The yield-curve chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------- daily ETF flow dots


def _chart_etf_dots():
        _tab("etf_dots")
        try:
            st.caption(
                "Every session's net flow into US spot Bitcoin ETFs, in BTC, inside the sidebar window; the current "
                "month is circled and totalled. Inspired by the 20 Nov 2026 Ecoinometrics chart \"Only Two Days Of "
                "Inflows For The Bitcoin ETFs In November\". Caveat: ours converts each day's Farside US$ total to BTC "
                "at that UTC day's Deribit close. Ecoinometrics uses the change in BTC held by the ETFs, so the dots "
                "are close to theirs but not the same."
            )
            flows = _safe(_load_etf)
            if flows is None or px is None:
                st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
            else:
                fb_all = eco.flows_to_btc(flows, px)
                dots, mstats = eco_more.flow_dots(fb_all[fb_all["date"] >= cutoff].reset_index(drop=True))
                if mstats:
                    c = st.columns(3)
                    c[0].metric(f"{mstats['month']:%B} to date", f"{mstats['total']:+,.0f} BTC")
                    c[1].metric("Inflow / outflow days", f"{mstats['inflow_days']} / {mstats['outflow_days']}")
                    c[2].metric("Latest session", f"{mstats['last_date']:%d %b %Y}")
                show(eco_more_charts.figure_flow_dots(dots, mstats))
        except Exception as ex:
            st.error(f"The daily ETF flow chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------- YTD returns


def _chart_ytd_returns():
        _tab("ytd_returns")
        try:
            st.caption(
                "Year-to-date price returns from the last close of the previous year. Inspired by the 18 Nov 2026 "
                "Ecoinometrics chart \"Bitcoin Isn't Alone In A Downtrend\". These are price returns, not total "
                "returns (no dividends). Bitcoin: Deribit BTC-PERP daily close (UTC bar; the latest bar is still open until 16:00 SGT). Gold: the GLD share price "
                "from the SPDR Gold Shares historical archive, which also carries GLD's 0.40% yearly fee. "
                "Nasdaq-100: FRED NASDAQ100 (price index). Each line ends on its own latest print."
            )
            series = {}
            if px is not None:
                series["Bitcoin"] = eco.daily_closes(px)
            gld = None
            try:
                gld = _load_gld()
            except Exception as ex:
                st.warning(f"Gold left out: {ex}")
            if gld is not None:
                series["Gold (GLD)"] = gld.dropna(subset=["close"]).set_index("date")["close"]
            ndx = _safe(_load_fred, "NASDAQ100")
            if ndx is not None:
                series["Nasdaq-100"] = ndx.set_index("date")["value"]
            ytd_year = int(as_of_date.year)
            ytd, ytd_info = eco_more.ytd_returns(series, ytd_year)
            if ytd_info:
                c = st.columns(len(ytd_info))
                for i, (name, v) in enumerate(ytd_info.items()):
                    c[i].metric(name, f"{v['ret']:+.1f}%", help=f"{v['base_date']:%d %b %Y} close {v['base']:,.2f} → "
                                                                  f"{v['last_date']:%d %b %Y} close {v['last']:,.2f}")
            show(eco_more_charts.figure_ytd_returns(ytd, ytd_info, ytd_year))
        except Exception as ex:
            st.error(f"The YTD returns chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------- BTC vs gold ETF flows


def _chart_btc_gold_flows():
        _tab("btc_gold_flows")
        try:
            st.caption(
                "Cumulative net flows in US$ since the spot Bitcoin ETF approval on 10 Jan 2024 (first session "
                "11 Jan). Inspired by the 20 Nov 2026 Ecoinometrics chart \"Bitcoin And Gold On The Decline\". "
                "Bitcoin: the Farside daily total for all US spot BTC ETFs. Gold: an estimate for GLD only, the daily "
                "change in GLD shares outstanding (total NAV ÷ NAV per share, from the SPDR Gold Shares archive) times "
                "that day's NAV per share. Caveat: IAU and every other gold ETF are left out, because iShares does not "
                "serve a free daily shares-outstanding history we can reach, so this gold line is well below the "
                "all-gold-ETF total Ecoinometrics shows."
            )
            flows = _safe(_load_etf)
            gld_flow, gold_note = None, None
            try:
                gld_flow = eco_more.gld_flows_usd(_load_gld())
            except Exception as ex:
                gold_note = "Gold side missing this session: SPDR archive unavailable."
                st.warning(f"Gold side left out: {ex}")
            cum = eco_more.cumulative_flows(flows, gld_flow)
            if len(cum):
                lasts = cum.groupby("series").tail(1).set_index("series")
                c = st.columns(2)
                if "btc" in lasts.index:
                    c[0].metric("Spot BTC ETFs, cumulative", f"${lasts.loc['btc', 'cum_bn']:,.1f}B",
                                help=f"Through {lasts.loc['btc', 'date']:%d %b %Y}")
                if "gold" in lasts.index:
                    c[1].metric("GLD, cumulative (estimate)", f"${lasts.loc['gold', 'cum_bn']:,.1f}B",
                                help=f"Through {lasts.loc['gold', 'date']:%d %b %Y}")
            show(eco_more_charts.figure_btc_gold_flows(cum, gold_note))
        except Exception as ex:
            st.error(f"The BTC vs gold flow chart could not be drawn: {type(ex).__name__}: {ex}")

    # ------------------------------------------------- ETF flow scenarios


def _chart_etf_scenarios():
    _tab("etf_scenarios")
    try:
        st.caption(
            "The actual rolling 30-session net flow into US spot Bitcoin ETFs (BTC), plus simulated paths for the "
            "next 30 weekdays. Inspired by the 16 Nov 2026 Ecoinometrics chart \"Bitcoin ETF Flows On The Bearish "
            "Trajectory\". Method: an ARIMA model with a constant is fitted to the last 252 daily flows (the lowest "
            "AIC of four small orders), 10,000 paths are simulated with normal shocks and a fixed seed, and the paths "
            "are split into thirds by their 30-session total: upside, continuation and downside. Each line is that "
            "third's median and the band its 5th to 95th percentile. Caveats: Ecoinometrics runs 1M paths and does "
            "not publish how it buckets them, so these numbers will not match theirs. The axis counts weekdays and "
            "does not skip US market holidays. Daily flows are Farside US$ converted at the Deribit close."
        )
        flows = _safe(_load_etf)
        if flows is None or px is None:
            st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
        else:
            fb_all = eco.flows_to_btc(flows, px)
            sc = _scenarios_cached(fb_all, 10_000)
            act = sc.actual.dropna(subset=["roll"])
            c = st.columns(4)
            c[0].metric("Actual 30-session flow", f"{act['roll'].iloc[-1]:+,.0f} BTC",
                        help=f"Through {act['date'].iloc[-1]:%d %b %Y}")
            for i, name in enumerate(("upside", "continuation", "downside"), start=1):
                c[i].metric(f"{eco_more_charts.SCENARIO_LABELS[name]} (median)", f"{sc.finals[name]:+,.0f} BTC",
                            help=f"30-session flow on {pd.Timestamp(sc.future_dates[-1]):%d %b %Y}")
            st.caption(f"Model ARIMA{sc.order}, AIC {sc.aic:,.0f}, fitted {sc.fit_from:%d %b %Y} to "
                       f"{sc.fit_to:%d %b %Y}. Tercile cut-offs on the 30-session outcome: "
                       f"{sc.cutoffs[0]:+,.0f} and {sc.cutoffs[1]:+,.0f} BTC.")
            show(eco_more_charts.figure_flow_scenarios(sc, cutoff))
    except Exception as ex:
        st.error(f"The ETF flow scenario chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_etf_backtest():
    _tab("etf_backtest")
    try:
        st.caption(
            "The same ETF flow scenarios as above, but fitted only on the daily flows up to the last session "
            "before this month began, with the actual rolling 30-session flow since laid over them. It shows "
            "which path the month has followed, without hindsight in the fit. Inspired by the 27 Nov 2026 "
            "Ecoinometrics chart in \"Bitcoin ETF Flows Are Following the Bearish Path\". Our scenarios come "
            "from the method described in the chart above (10,000 paths, not their model), so the levels will "
            "not match theirs. Daily flows are Farside US$ converted at the Deribit close."
        )
        flows = _safe(_load_etf)
        if flows is None or px is None:
            st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
        else:
            bt = _backtest_cached(eco.flows_to_btc(flows, px), 10_000)
            c = st.columns(4)
            if len(bt.after):
                c[0].metric("Actual 30-session flow", f"{bt.after['roll'].iloc[-1]:+,.0f} BTC",
                            help=f"Through {bt.compare_date:%d %b %Y}")
            for i, name in enumerate(("upside", "continuation", "downside"), start=1):
                if name in bt.gaps:
                    c[i].metric(f"vs {eco_more_charts.SCENARIO_LABELS[name].lower()} median",
                                f"{bt.gaps[name]:+,.0f} BTC",
                                help="Actual minus the scenario median on the same session count")
            st.caption(f"Fitted {bt.scenarios.fit_from:%d %b %Y} to {bt.as_of:%d %b %Y}, "
                       f"ARIMA{bt.scenarios.order}; {len(bt.after)} sessions since.")
            show(eco_more_charts.figure_flow_scenario_backtest(bt))
    except Exception as ex:
        st.error(f"The scenario backtest chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_etf_fair_price():
        _tab("etf_fair_price")
        try:
            st.caption(
                "Where the trailing 30 sessions of net US spot BTC ETF flow say Bitcoin should trade, against where it does. "
                "Inspired by the 4 Dec 2026 Ecoinometrics chart in \"Bitcoin's Price Is Back in Line With ETF Demand\". "
                "Our model is our own and much simpler than theirs: BTC's 30-session log return is regressed on the "
                "trailing 30-session net flow in BTC (Farside US$ converted at each day's Deribit close), fitted on "
                "overlapping windows since the Jan 2024 ETF launch. Expected price = the price 30 sessions earlier × "
                "exp(fit); the shaded bands are one (orange) and two (red) residual standard deviations. A trailing "
                "0.0 total that Farside shows before a day's prints are in is dropped. In-sample: it is a gauge, not a forecast."
            )
            flows = _safe(_load_etf)
            if flows is None or px is None:
                st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
            else:
                model = eco_macro_btc.etf_flow_price_model(eco.flows_to_btc(flows, px), eco.daily_closes(px))
                c = st.columns([1.0, 1.35, 1.15, 1.15])
                c[0].metric("Expected price", f"${model.expected:,.0f}")
                c[1].metric("1σ range", f"${model.lo1 / 1000:.1f}k – ${model.hi1 / 1000:.1f}k",
                            help=f"Exact 1σ band: ${model.lo1:,.0f} – ${model.hi1:,.0f}")
                c[2].metric(f"Latest close ({model.actual_date:%d %b})", f"${model.actual:,.0f}", f"{model.z:+.1f}σ vs model")
                c[3].metric("30-session net flow", f"{model.roll_flow:,.0f} BTC",
                            help=f"To the {model.flow_date:%d %b %Y} session. Anchor: close on {model.anchor_date:%d %b %Y}, ${model.anchor_price:,.0f}.")
                show(eco_macro_btc_charts.figure_etf_flow_price_range(model))
        except Exception as ex:
            st.error(f"The ETF-flow price range chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_ndx_12m():
        _tab("ndx_12m")
        try:
            st.caption(
                "The Nasdaq-100's rolling 12-month return against its trailing 10-year average, red above and teal below. "
                "Inspired by the 4 Dec 2026 Ecoinometrics chart \"The Nasdaq 100 Has Plunged Far Below Its 10-Year Average "
                "Performance\". Price index (^NDX) from Yahoo Finance back to 2005, so the first 10-year average is "
                "available from Jan 2016; the chart shows the last 10 years. Weak Nasdaq stretches have tended to go with "
                "weak Bitcoin (see the correlation and Nasdaq down-day charts above)."
            )
            hist = _safe(_load_ndx_long)
            if hist is None:
                st.error("No Nasdaq-100 history.")
            else:
                rets = eco_macro_btc.rolling_12m_returns(hist.set_index("date")["close"])
                valid = rets.dropna(subset=["avg"])
                if len(valid):
                    last = valid.iloc[-1]
                    c = st.columns(3)
                    c[0].metric(f"12-month return ({last['date']:%d %b %Y})", f"{last['ret']:.1f}%")
                    c[1].metric("10-year average", f"{last['avg']:.1f}%")
                    c[2].metric("Gap", f"{last['ret'] - last['avg']:+.1f} pts")
                show(eco_macro_btc_charts.figure_ndx_12m(rets))
        except Exception as ex:
            st.error(f"The Nasdaq-100 12-month chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_hike_cycles():
        _tab("hike_cycles")
        try:
            st.caption(
                "Bitcoin's total return from the first rate-hike decision of each Fed hiking cycle since 2022, one dot per "
                "hike decision. Inspired by the 4 Dec 2026 Ecoinometrics chart (it reused their 21 Sep 2026 \"Rate Hikes Are "
                "Not Always A Negative\"). Ours adds the cycle that began with the Sep 2026 hike, lined up by days since "
                "its first hike. Hikes come from FRED DFEDTARU (the fed funds target's upper bound); a decision is dated the "
                "business day before the target rises. Only decisions already in FRED are marked."
            )
            upper = _safe(_load_fred, "DFEDTARU")
            if upper is None or px is None:
                st.error("Needs FRED DFEDTARU and Deribit BTC-PERP daily closes.")
            else:
                hikes = eco_macro_btc.hike_decisions(upper)
                cycles = eco_macro_btc.btc_since_first_hike(eco.daily_closes(px), hikes)
                if cycles:
                    c = st.columns(len(cycles))
                    for i, (cyc, v) in enumerate(sorted(cycles.items())):
                        c[i].metric(f"{v['start']:%b %Y} cycle, {v['n_hikes']} hike{'s' if v['n_hikes'] != 1 else ''}",
                                    f"{v['last_ret']:+.1f}%", f"to {v['end']:%d %b %Y}", delta_color="off")
                show(eco_macro_btc_charts.figure_hike_cycles(cycles))
                if len(hikes):
                    t = hikes.copy()
                    for col in ("decision", "effective"):
                        t[col] = pd.to_datetime(t[col]).dt.strftime("%d %b %Y")
                    st.dataframe(
                        t.rename(columns={"decision": "Decision", "effective": "Target rose", "new_upper": "New upper bound %",
                                          "step": "Step (pts)", "cycle": "Cycle"}),
                        width="stretch", hide_index=True,
                    )
        except Exception as ex:
            st.error(f"The hiking-cycles chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_etf_day_streaks():
    _tab("etf_day_streaks")
    try:
        st.caption(
            "How many trading days in a row the US spot Bitcoin ETFs took in net money (up) or lost it (down), one bar "
            "per day over the last 12 months. Inspired by the 11 Dec 2026 Ecoinometrics chart. Built from Farside's "
            "daily flow table; a day with exactly zero flow is Farside's placeholder before the prints are in and is skipped. "
            "The run counter uses the full history, so a run that began before the window starts at its true length."
        )
        flows = _safe(_load_etf)
        if flows is None:
            st.error("Needs the Farside flow table.")
        else:
            streaks = eco_recovery.day_streaks(flows)
            if len(streaks):
                last = streaks.iloc[-1]
                st.metric(f"Current run ({last['date']:%d %b %Y})",
                          f"{int(abs(last['run']))} day{'s' if abs(last['run']) != 1 else ''} of "
                          f"{'inflows' if last['run'] > 0 else 'outflows'}")
            show(eco_recovery_charts.figure_day_streaks(streaks))
    except Exception as ex:
        st.error(f"The ETF days-in-a-row chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_recovery_time():
    _tab("recovery_time")
    try:
        st.caption(
            "Time from the low of each Bitcoin drawdown to its recovery of the previous peak, against how deep the "
            "drawdown went (5% or more, since 2014). Inspired by the 11 Dec 2026 Ecoinometrics chart. Rules: daily closes "
            "(Bitstamp to Jul 2018, Deribit BTC-PERP after); a drawdown starts at an all-time-high close and ends on the "
            "first close back at or above it, as on the Drawdowns chart above, which plots peak-to-recovery duration "
            "instead. Ecoinometrics does not publish its rules, so our dots and fit will not match theirs; the open "
            "drawdown's implied recovery time is a rough guide from a straight line through a small sample."
        )
        if px is None:
            st.error("No Deribit BTC-PERP daily history.")
        else:
            dd = eco_recovery.recovery_episodes(_btc_closes_since_2013())
            fit = eco_recovery.recovery_fit(dd)
            show(eco_recovery_charts.figure_recovery_time(dd, fit))
            if len(dd):
                t = dd.copy()
                for col in ("peak_date", "trough_date", "recovered"):
                    t[col] = pd.to_datetime(t[col]).dt.strftime("%d %b %Y").fillna("open")
                t["depth"] = (t["depth"] * 100).round(1)
                t["recovery_days"] = t["recovery_days"].round(0)
                st.dataframe(
                    t[["peak_date", "trough_date", "recovered", "depth", "recovery_days"]].rename(columns={
                        "peak_date": "Peak", "trough_date": "Low", "recovered": "Recovered",
                        "depth": "Max drawdown %", "recovery_days": "Days from low to recovery"}),
                    width="stretch", hide_index=True)
    except Exception as ex:
        st.error(f"The recovery-time chart could not be drawn: {type(ex).__name__}: {ex}")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=4)
def _fomc_dots_cached():
    """Live from federalreserve.gov, else the committed data/fomc_dots.csv: (dots, meeting, source, error)."""
    return fomc_dots.load_dots()


def _chart_fomc_dots():
    _tab("fomc_dots")
    try:
        dots, meeting, source, err = _fomc_dots_cached()
        st.caption(
            "Where each FOMC participant sees the federal funds rate at the end of each year, from the Fed's Summary of "
            f"Economic Projections of the {pd.Timestamp(meeting):%d %b %Y} meeting (federalreserve.gov, Figure 2). "
            "Inspired by the 11 Dec 2026 Ecoinometrics chart. Medians are computed from the participants' dots "
            "(the mean of the two middle ones when the count is even). The current target comes from FRED DFEDTARU. "
            + ("Live from the Fed." if source == "live" else
               f"The live fetch failed ({err}), so this is the committed copy of that meeting's table."))
        upper = _safe(_load_fred, "DFEDTARU")
        cur, pre = eco_recovery.target_midpoints(upper) if upper is not None else (None, None)
        show(eco_recovery_charts.figure_fomc_dots(dots, meeting, cur, pre))
        t = dots.pivot(index="rate", columns="horizon", values="count").sort_index(ascending=False)
        t = t[[h for h in dict.fromkeys(dots["horizon"]) if h in t.columns]].fillna(0).astype(int)
        t.index = [f"{r:.3f}" for r in t.index]
        t = t.astype(str).replace("0", "")          # blank cells, as on the Fed's table
        st.dataframe(t.rename_axis("Midpoint (%)").reset_index(), width="stretch", hide_index=True)
    except Exception as ex:
        st.error(f"The FOMC dot plot could not be drawn: {type(ex).__name__}: {ex}")


    # ------------------------------------------- Bitcoin vs US dollar correlation


def _chart_btc_usd_corr():
        _tab("btc_usd_corr")
        try:
            from lib import btc_onchain as oc
            live_cm = _LIVE.get("cm_btc")
            cm = oc.merge_coinmetrics(oc.read_coinmetrics_csv(),
                                      live_cm if isinstance(live_cm, pd.DataFrame) else None)
            btc = cm["PriceUSD"].dropna() if cm is not None and "PriceUSD" in cm else None
            live_dxy = _LIVE.get("dxy")
            dxy = eco.merge_dxy(eco.read_dxy_csv(), live_dxy if isinstance(live_dxy, pd.Series) else None)
            if btc is None or btc.empty or dxy.empty:
                st.error("Needs the CoinMetrics Bitcoin price and the DXY history (committed CSVs).")
                return
            c = eco.btc_usd_rolling_corr(btc, dxy)
            if c.empty:
                st.error("Not enough overlapping Bitcoin and DXY history for a 90-day correlation.")
                return
            st.caption(
                "Rolling 90-trading-day correlation of daily returns between Bitcoin and the US dollar, "
                "2016 to present. Below zero, Bitcoin and the dollar have tended to move in opposite directions."
            )
            show(eco.figure_btc_usd_corr(c))
        except Exception as ex:
            st.error(f"The Bitcoin vs US dollar correlation could not be drawn: {type(ex).__name__}: {ex}")

# ------------------------------------------------- spot Bitcoin ETF short interest (18 Dec 2026)
# Committed data/btc_etf_short_interest.csv first; FINRA + Yahoo topped up live in the background.
_SI_CSV = etf_si.read_csv()
_SI_LIVE, _SI_STATE = data_hub.topup("btc_etf_short_interest", etf_si.fetch_all, ttl=TTL_DAILY_EXTERNAL,
                                    wait=_blast_step is not None)
_SI = etf_si.merge(_SI_CSV, _SI_LIVE if isinstance(_SI_LIVE, pd.DataFrame) else None)


def _chart_ibit_short_interest():
    _tab("ibit_short_interest")
    try:
        fig, summary = etf_si_charts.figure_ibit_short_interest(_SI, etf_si.read_float_inputs())
        st.caption(
            summary + " Short interest is the number of IBIT shares sold short and not yet covered, as reported to "
            "FINRA for each semi-monthly settlement date, published about 7 business days later. It is not daily "
            "short-sale volume. Float and average-volume inputs, with their sources and dates, are listed under the chart."
        )
        if _SI is None:
            st.error("No short-interest data (FINRA unavailable and no saved copy).")
        else:
            show(fig)
    except Exception as ex:
        st.error(f"The IBIT short-interest chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_etf_short_interest():
    _tab("etf_short_interest")
    try:
        fig, summary = etf_si_charts.figure_all_etf_short_interest(_SI)
        st.caption(
            summary + " All 11 US spot Bitcoin ETFs: IBIT, FBTC, GBTC, BTC (Grayscale Mini), BITB, ARKB, HODL, BRRR, "
            "BTCO, EZBC and BTCW. Each ETF's shares short are valued at its own close on the settlement date, put back "
            "on the as-traded basis where a fund later split (BTC 1-for-5 reverse split in Nov 2024, HODL 4-for-1 in "
            "Feb 2025, ARKB 3-for-1 in Jun 2025). GBTC counts from its spot-ETF conversion in Jan 2024. The lower panel "
            "is IBIT days to cover: IBIT shares sold short divided by the average daily volume FINRA reports for that "
            "settlement, so a higher reading means the IBIT short is large relative to trading volume. Source: FINRA "
            "Equity Short Interest (consolidated), Yahoo Finance closes."
        )
        if _SI is None:
            st.error("No short-interest data (FINRA unavailable and no saved copy).")
        else:
            show(fig)
    except Exception as ex:
        st.error(f"The spot Bitcoin ETF short-interest chart could not be drawn: {type(ex).__name__}: {ex}")





def _chart_etf_swarm():
        _tab("etf_swarm")
        try:
            st.caption(
                "Every session's net flow into US spot Bitcoin ETFs since 11 Jan 2024, in BTC, drawn as a beeswarm: "
                "outflows to the left of zero, inflows to the right, and the latest month's sessions ringed. "
                "Inspired by the 18 Dec 2026 Ecoinometrics issue on December ETF demand. Ours converts each day's "
                "Farside US$ total to BTC at that UTC day's Deribit close; a holdings-based series differs a little. "
                "Uses the full flow history, not the sidebar window."
            )
            flows = _safe(_load_etf)
            if flows is None or px is None:
                st.error("Needs the Farside flow table and Deribit BTC-PERP daily closes.")
            else:
                swarm, swstats = eco_more.flow_swarm(eco.flows_to_btc(flows, px))
                if swstats:
                    c = st.columns(4)
                    c[0].metric(f"{swstats['month']:%B} to date", f"{swstats['total']:+,.0f} BTC")
                    c[1].metric("Outflow / inflow days", f"{swstats['outflow_days']} / {swstats['inflow_days']}")
                    c[2].metric("Two largest outflow days", f"{swstats['two_largest_outflows']:+,.0f} BTC")
                    c[3].metric("All inflow days", f"{swstats['inflow_sum']:+,.0f} BTC")
                show(eco_more_charts.figure_flow_swarm(swarm, swstats))
        except Exception as ex:
            st.error(f"The ETF flow distribution chart could not be drawn: {type(ex).__name__}: {ex}")


def _chart_btc_nasdaq_regime():
        _tab("btc_nasdaq_regime")
        try:
            from lib import btc_onchain as oc
            st.caption(
                "Bitcoin's 12-month return at each month-end, split by whether the Nasdaq-100's 12-month return was "
                "below or at/above its own trailing 10-year average on that date. Inspired by the 18 Dec 2026 "
                "Ecoinometrics issue on the Nasdaq rebound. Nasdaq-100: ^NDX daily closes (Yahoo Finance). "
                "Bitcoin: CoinMetrics daily price (UTC). One observation per month keeps overlapping 12-month "
                "windows from dominating the picture. Starts when the Nasdaq-100's 10-year average is available (2016)."
            )
            hist = _safe(_load_ndx_long)
            live_cm = _LIVE.get("cm_btc")
            cm = oc.merge_coinmetrics(oc.read_coinmetrics_csv(),
                                      live_cm if isinstance(live_cm, pd.DataFrame) else None)
            btc = cm["PriceUSD"].dropna() if cm is not None and "PriceUSD" in cm else None
            if hist is None or btc is None or btc.empty:
                st.error("Needs the Nasdaq-100 history and the CoinMetrics Bitcoin price.")
            else:
                df, rstats = eco_macro_btc.btc_returns_by_nasdaq_regime(hist.set_index("date")["close"], btc)
                if rstats:
                    c = st.columns(3)
                    c[0].metric("Median BTC 12m, Nasdaq below average", f"{rstats['below']['median']:+.0f}%",
                                help=f"{rstats['below']['n']} month-ends")
                    c[1].metric("Median BTC 12m, Nasdaq above average", f"{rstats['above']['median']:+.0f}%",
                                help=f"{rstats['above']['n']} month-ends")
                    lt = rstats["latest"]
                    c[2].metric(f"Nasdaq-100 12m ({lt['date']:%d %b %Y})", f"{lt['ndx_ret']:+.1f}%",
                                delta=f"{lt['ndx_ret'] - lt['ndx_avg']:+.1f} pts vs 10y avg {lt['ndx_avg']:.1f}%",
                                delta_color="off")
                show(eco_macro_btc_charts.figure_btc_by_nasdaq_regime(df, rstats))
        except Exception as ex:
            st.error(f"The Bitcoin-by-Nasdaq-regime chart could not be drawn: {type(ex).__name__}: {ex}")

_CHARTS = {
    "etf_streaks": (_chart_etf_streaks, "ETF flow streaks"),
    "hacks": (_chart_hacks, "Exchange hacks"),
    "fed_tone": (_chart_fed_tone, "Fed tone"),
    "btc_200dma": (_chart_btc_200dma, "BTC vs 200DMA"),
    "nasdaq_corr": (_chart_nasdaq_corr, "BTC–Nasdaq correlation"),
    "btc_usd_corr": (_chart_btc_usd_corr, "BTC–US dollar correlation"),
    "ratio_200dma": (_chart_ratio_200dma, "BTC / 200DMA ratio"),
    "etf_regime": (_chart_etf_regime, "ETF flow regime"),
    "etf_30d": (_chart_etf_30d, "30-day ETF flow"),
    "nasdaq_down": (_chart_nasdaq_down, "Nasdaq down days"),
    "drawdowns": (_chart_drawdowns, "Drawdowns"),
    "strategy": (_chart_strategy, "Strategy funding"),
    "yield_curve": (_chart_yield_curve, "Yield curve"),
    "etf_dots": (_chart_etf_dots, "Daily ETF flows"),
    "ytd_returns": (_chart_ytd_returns, "YTD returns"),
    "btc_gold_flows": (_chart_btc_gold_flows, "BTC vs gold ETF flows"),
    "etf_scenarios": (_chart_etf_scenarios, "ETF flow scenarios"),
    "etf_backtest": (_chart_etf_backtest, "ETF flows vs month-start scenarios"),
    "etf_fair_price": (_chart_etf_fair_price, "ETF-flow price range"),
    "ndx_12m": (_chart_ndx_12m, "Nasdaq-100 vs its 10-year average"),
    "hike_cycles": (_chart_hike_cycles, "Bitcoin through Fed hiking cycles"),
    "etf_day_streaks": (_chart_etf_day_streaks, "ETF inflow and outflow days in a row"),
    "recovery_time": (_chart_recovery_time, "Bitcoin recovery time vs drawdown"),
    "fomc_dots": (_chart_fomc_dots, "FOMC rate projections (dot plot)"),
    "ibit_short_interest": (_chart_ibit_short_interest, "IBIT short interest"),
    "etf_short_interest": (_chart_etf_short_interest, "Spot Bitcoin ETF short interest"),
    "etf_swarm": (_chart_etf_swarm, "ETF flow distribution"),
    "btc_nasdaq_regime": (_chart_btc_nasdaq_regime, "BTC 12-month returns by Nasdaq regime"),
}


# ------------------------------------------------------------------ page body
px = _load_btc()

# One section per render (26 Dec 2026, memory): draw only the chosen section instead of all 29 charts
# on every rerun (except during a Home chart blast, which needs all selected charts).
# Links: ?section=<section anchor> opens that section.
_ECO_SEC_KEY, _ECO_SEC_QP, _ECO_SEC_SEEN = "eco_section", "section", "eco_section_qp_seen"
_eco_names = [sec for sec, _ in ECO_SECTIONS]
_eco_by_anchor = {eco.anchor(sec): sec for sec in _eco_names}
_eco_qp = st.query_params.get(_ECO_SEC_QP)
if isinstance(_eco_qp, list):
    _eco_qp = _eco_qp[0] if _eco_qp else None
_eco_qp_sec = _eco_by_anchor.get(str(_eco_qp).strip().lower()) if _eco_qp else None
if _eco_qp_sec and st.session_state.get(_ECO_SEC_SEEN) != _eco_qp:
    st.session_state[_ECO_SEC_KEY] = _eco_qp_sec
    st.session_state[_ECO_SEC_SEEN] = _eco_qp
if st.session_state.get(_ECO_SEC_KEY) not in _eco_names:
    st.session_state[_ECO_SEC_KEY] = _eco_names[0]


def _eco_section_links(current: str) -> str:
    return " · ".join(f"**{sec}**" if sec == current else f"[{sec}](?{_ECO_SEC_QP}={eco.anchor(sec)})"
                      for sec in _eco_names)


_eco_picked = st.segmented_control("Section", _eco_names, key=_ECO_SEC_KEY, label_visibility="collapsed")
_eco_current = _eco_picked if _eco_picked in _eco_names else st.session_state.get(_ECO_SEC_KEY, _eco_names[0])
if _eco_current not in _eco_names:
    _eco_current = _eco_names[0]
if _eco_qp and _eco_by_anchor.get(str(_eco_qp).strip().lower()) != _eco_current:
    st.query_params[_ECO_SEC_QP] = eco.anchor(_eco_current)
_eco_keys_now = dict(ECO_SECTIONS)[_eco_current]

st.markdown("#### Sections\n" + _eco_section_links(_eco_current))
_eco_bits = " · ".join(f"[{_CHARTS[k][1]}](#{eco.anchor(_eco_current, _CHARTS[k][1])})" for k in _eco_keys_now)
st.caption(f"**{_eco_current}** — {len(_eco_keys_now)} charts: {_eco_bits}")

_eco_render_groups = ECO_SECTIONS if _blast_step is not None else [(s, ks) for s, ks in ECO_SECTIONS if s == _eco_current]
for _sec, _keys in _eco_render_groups:
    st.divider()
    st.header(_sec, anchor=eco.anchor(_sec))
    for _k in _keys:
        _fn, _title = _CHARTS[_k]
        st.subheader(_title, anchor=eco.anchor(_sec, _title))
        _fn()

st.divider()
st.caption(
    "Our own charts inspired by the Ecoinometrics newsletter, built from public data. "
    "The ETF regime colours are an MCM approximation, not their model or their data. No trading advice."
)
_paint_status()

# ---------------------------------------------------------------------------
# Home chart blast: send the selected tabs' charts (as drawn), then move on.
# ---------------------------------------------------------------------------
if _blast_step is not None:
    _want = blast.selected(_blast_step)
    _titles = {k: t for k, (_f, t) in _CHARTS.items()}
    _pairs = [(f, f"Ecoinometrics — {_titles[k]}") for k, f in _SHOWN if k in _want]
    with st.spinner("Sending Ecoinometrics charts to Telegram…"):
        # light_theme=False keeps the Eco typography (serif, orange highlight)
        # on the already-white card from lib.eco_style.style.
        _sent, _failed = blast.send_figs(_pairs, light_theme=False)
    _empty = sorted(_titles[k] for k in _want if k in _titles and not any(t == k for t, _ in _SHOWN))
    blast.finish(_blast_step, _sent, _failed,
                 note=(f"no chart drawn for {', '.join(_empty)}" if _empty else None))
