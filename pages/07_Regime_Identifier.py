"""
Regime Identifier — bimodal Low / High implied-vol regime per asset.

Each asset's daily Deribit DVOL (30-day implied vol) is split into two
regimes by a 2-state Markov regime-switching model fitted on that asset's own
history (lib/vol_regime.py), so BTC and ETH each get their own threshold in
vol points. A Gaussian mixture and an Otsu/Jenks natural break are shown
alongside as cross-checks. Only BTC and ETH have DVOL on Deribit.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lib import vol_regime as vr
from lib.constants import PLOTLY_LAYOUT, ASSET_COLORS
from lib import fx_style
from lib import cache as cache_lib
from lib.telegram import send_message, send_photo, is_configured
from lib import blast, freshness

freshness.reload_if_changed(blast)
freshness.reload_if_changed(vr)

st.set_page_config(
    page_title="Regime Identifier",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

REGIME_ASSETS = vr.REGIME_ASSETS  # ["BTC", "ETH"]
REGIME_COLORS = {"Low": "#4CAF50", "High": "#F44336"}
ASSET_NAMES = {"BTC": "₿ Bitcoin (BTC)", "ETH": "⟠ Ethereum (ETH)"}
METHOD_NAMES = {"markov": "Markov regime-switching", "gmm": "Gaussian mixture (fallback)"}


def _show(fig: go.Figure | None, key: str) -> None:
    if fig is None:
        return
    fx_style.add_watermark(fig)
    st.plotly_chart(fx_style.apply_theme(fig), width="stretch", key=key)


def _analysis(asset: str, window: str) -> dict:
    return vr.cached_analysis(asset, window)


# ============================================================================
# CHART BUILDERS
# ============================================================================

def create_regime_gauge(res: dict, asset: str) -> go.Figure:
    """Current DVOL against the fitted High threshold."""
    thr, iv, reg = res["threshold"], res["current_iv"], res["current_regime"]
    axis_max = float(np.ceil(max(thr * 2, iv * 1.25) / 10) * 10)
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=iv,
        number={"suffix": "", "valueformat": ".2f"},
        delta={"reference": thr, "valueformat": ".2f", "position": "top"},
        title={"text": f"{asset} DVOL vs High threshold ({thr:.2f})<br>"
                       f"<span style='font-size:13px'>{reg} vol · P(high) {res['current_p_high'] * 100:.0f}%</span>",
               "font": {"size": 17}},
        gauge={
            "axis": {"range": [0, axis_max], "tickwidth": 1},
            "bar": {"color": REGIME_COLORS[reg]},
            "borderwidth": 1,
            "steps": [
                {"range": [0, thr], "color": "rgba(76,175,80,0.30)"},
                {"range": [thr, axis_max], "color": "rgba(244,67,54,0.30)"},
            ],
            "threshold": {"line": {"color": "#fafafa", "width": 4}, "thickness": 0.8, "value": thr},
        },
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=300)
    fig.update_layout(margin=dict(l=20, r=20, t=80, b=20))
    return fig


def _shade_regimes(fig: go.Figure, res: dict) -> None:
    idx = res["iv"].index
    for a, b, s in vr.spells(res["states"].values):
        if s == 1:
            x1 = idx[b + 1] if b + 1 < len(idx) else idx[b]
            fig.add_vrect(x0=idx[a], x1=x1, fillcolor="rgba(244,67,54,0.16)", layer="below", line_width=0)


def create_iv_regime_chart(res: dict, asset: str) -> go.Figure:
    """DVOL shaded by regime (red = High) with the fitted threshold line."""
    iv = res["iv"]
    fig = go.Figure()
    _shade_regimes(fig, res)
    fig.add_trace(go.Scatter(x=iv.index, y=iv.values, mode="lines", name=f"{asset} DVOL",
                             line=dict(color=ASSET_COLORS.get(asset, "#3790C7"), width=2),
                             customdata=np.where(res["states"].values == 1, "High", "Low"),
                             hovertemplate="<b>%{x|%d %b %Y}</b><br>DVOL: %{y:.2f}<br>Regime: %{customdata}<extra></extra>"))
    fig.add_hline(y=res["threshold"], line_dash="dash", line_color="#F44336",
                  annotation_text=f"High threshold {res['threshold']:.2f}", annotation_position="top left")
    for key, label, color in (("gmm_threshold", "GMM", "#FFC107"), ("otsu_threshold", "Otsu", "#9aa4b2")):
        fig.add_hline(y=res[key], line_dash="dot", line_width=1, line_color=color,
                      annotation_text=f"{label} {res[key]:.2f}", annotation_position="bottom right")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{asset} implied vol (DVOL) by regime — red shading = High vol",
                      xaxis_title="Date", yaxis_title="DVOL (vol points)", height=420, hovermode="x unified",
                      showlegend=False)
    return fig


def create_prob_chart(res: dict, asset: str) -> go.Figure:
    p = res["p_high"] * 100
    fig = go.Figure()
    _shade_regimes(fig, res)
    fig.add_trace(go.Scatter(x=p.index, y=p.values, mode="lines", name="P(high)",
                             line=dict(color="#F44336", width=1.6),
                             hovertemplate="<b>%{x|%d %b %Y}</b><br>P(high): %{y:.0f}%<extra></extra>"))
    fig.add_hline(y=vr.ENTER_HIGH * 100, line_dash="dot", line_color="#F44336",
                  annotation_text=f"enter High {vr.ENTER_HIGH:.0%}", annotation_position="top left")
    fig.add_hline(y=vr.EXIT_HIGH * 100, line_dash="dot", line_color="#4CAF50",
                  annotation_text=f"back to Low {vr.EXIT_HIGH:.0%}", annotation_position="bottom left")
    fig.update_layout(**PLOTLY_LAYOUT, title=f"{asset} probability of the High-vol state (smoothed)",
                      xaxis_title="Date", yaxis_title="P(high) %", yaxis_range=[-2, 102], height=300,
                      hovermode="x unified", showlegend=False)
    return fig


def format_stats(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    fmt = {"% of days": "{:.1f}", "Avg spell (d)": "{:.0f}", "Avg IV": "{:.2f}"}
    for c in t.columns:
        if c.startswith("Fwd") and "RV" in c:
            fmt[c] = "{:.2f}"
        elif c.startswith("Fwd") or c == "% positive":
            fmt[c] = "{:.1f}"
    for c, f in fmt.items():
        if c in t.columns:
            t[c] = t[c].map(lambda v, f=f: "—" if pd.isna(v) else f.format(v))
    return t


def create_stats_figure(res: dict, asset: str) -> go.Figure:
    t = format_stats(res["table"])
    fig = go.Figure(go.Table(
        header=dict(values=[f"<b>{c}</b>" for c in t.columns], fill_color="#1f2937", font=dict(color="white", size=12),
                    align="center"),
        cells=dict(values=[t[c] for c in t.columns], align="center", height=28,
                   fill_color=[["rgba(76,175,80,0.25)", "rgba(244,67,54,0.25)"]]),
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=230,
                      title=f"{asset} regime statistics ({res['start']:%d %b %Y} – {res['as_of']:%d %b %Y})")
    return fig


def create_cross_asset_chart(results: dict) -> go.Figure | None:
    """Each asset's DVOL divided by its own High threshold (1.0 = threshold)."""
    if not results:
        return None
    fig = go.Figure()
    for asset, res in results.items():
        r = res["iv"] / res["threshold"]
        r = r[r.index >= r.index[-1] - pd.Timedelta(days=365)]
        fig.add_trace(go.Scatter(x=r.index, y=r.values, mode="lines", name=asset,
                                 line=dict(color=ASSET_COLORS.get(asset, None), width=2),
                                 hovertemplate=f"<b>%{{x|%d %b %Y}}</b><br>{asset} DVOL / threshold: %{{y:.2f}}<extra></extra>"))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#F44336", annotation_text="High threshold",
                  annotation_position="top left")
    fig.update_layout(**PLOTLY_LAYOUT, title="BTC vs ETH: DVOL relative to each asset's High threshold (last 12 months)",
                      xaxis_title="Date", yaxis_title="DVOL ÷ threshold", height=360, hovermode="x unified")
    return fig


def summary_text(asset: str, res: dict) -> str:
    return (f"🧭 <b>Regime Identifier – {asset}</b>\n\n"
            f"Regime: <b>{res['current_regime']} vol</b> since {res['regime_since']:%d %b %Y} "
            f"({res['days_in_regime']}d)\n"
            f"P(high): {res['current_p_high'] * 100:.0f}%\n"
            f"DVOL {res['current_iv']:.2f} vs High threshold {res['threshold']:.2f} "
            f"(as of {res['as_of']:%d %b %Y} close)")


# ============================================================================
# TELEGRAM
# ============================================================================

def _send_chart(fig: go.Figure | None, caption: str) -> bool:
    if fig is None:
        return False
    img = fx_style.fig_to_png(fig)
    if img is None:
        img = fx_style.fig_to_png(fig)  # one retry — kaleido occasionally misfires cold
    if img is None:
        return False
    return send_photo(img, caption=caption[:1024])


def send_asset_report_to_telegram(asset: str, res: dict, only: set | None = None) -> tuple[int, list[str]]:
    def _on(key: str) -> bool:
        return only is None or key in only

    sent, failed = 0, []
    if _on("summary"):
        if send_message(summary_text(asset, res)):
            sent += 1
        else:
            failed.append(f"{asset} - summary message")
    charts = [
        ("gauge", lambda: create_regime_gauge(res, asset), f"{asset} - Regime gauge"),
        ("vol_ts", lambda: create_iv_regime_chart(res, asset), f"{asset} - DVOL by regime"),
        ("prob_ts", lambda: create_prob_chart(res, asset), f"{asset} - P(high vol)"),
        ("statistics", lambda: create_stats_figure(res, asset), f"{asset} - Regime statistics"),
    ]
    for key, build, name in charts:
        if not _on(key):
            continue
        try:
            fig = build()
        except Exception:
            failed.append(f"{name} (build)")
            continue
        if fig is not None and _send_chart(fig, name):
            sent += 1
        elif fig is not None:
            failed.append(name)
    return sent, failed


def send_all_reports_to_telegram(window: str = vr.DEFAULT_WINDOW, assets: list | None = None,
                                 only: set | None = None) -> tuple[int, list[str]]:
    total_sent, total_failed, results = 0, [], {}
    for asset in assets or REGIME_ASSETS:
        try:
            results[asset] = _analysis(asset, window)
        except Exception as exc:
            total_failed.append(f"{asset} (data unavailable: {exc})")
    if only is None or "cross_asset" in only:
        fig = create_cross_asset_chart(results)
        if fig is not None:
            if _send_chart(fig, "BTC vs ETH — DVOL relative to High threshold"):
                total_sent += 1
            else:
                total_failed.append("Cross-asset DVOL / threshold")
    if only is None or bool(set(only) - {"cross_asset"}):
        for asset, res in results.items():
            sent, failed = send_asset_report_to_telegram(asset, res, only=only)
            total_sent += sent
            total_failed.extend(failed)
    return total_sent, total_failed


# ============================================================================
# PAGE
# ============================================================================

def render_method_note(results: dict, window: str) -> None:
    with st.expander("📖 Method (how the High threshold is found)", expanded=False):
        st.markdown(f"""
**What is classified.** Each asset's daily Deribit **DVOL** close (the 30-day implied-vol index, in vol points),
over the last **{window.lower()}** of history. Each asset is fitted on its own history, so BTC and ETH get their own threshold.

**Primary model: 2-state Markov regime-switching.** Log DVOL is modelled as coming from one of two states,
each with its own mean and variance, and the state persists from day to day according to a fitted transition
matrix. That gives a probability of being in the **High** state each day (smoothed, i.e. using the whole window).
The persistence is why this was chosen over a plain cut-off: it needs a sustained move to switch, so it flickers far less.
The **threshold in vol points** is the DVOL level where the two fitted states, weighted by how often each occurs
in the long run, are equally likely.

**Anti-flicker rule.** The regime turns High when P(high) reaches **{vr.ENTER_HIGH:.0%}** and only goes back to Low
when it falls to **{vr.EXIT_HIGH:.0%}** (hysteresis). Completed spells shorter than **{vr.MIN_SPELL_DAYS} days**
are merged into the surrounding regime. The current spell is never rewritten.

**Cross-checks.** A 2-component **Gaussian mixture** (threshold where the posterior is 50%) and the
**Otsu / Jenks natural break** (the split with the most separation between the two groups) are drawn as dotted lines.
If they agree with the Markov threshold, the split is a real feature of the data rather than a model artefact.

**Why a trailing window.** Crypto implied vol has drifted down structurally (BTC DVOL averaged ~92 in 2021 but ~43 in 2026).
On the full history the "High" state is just 2021–22, and nothing since then would count. A 3-year window keeps the
threshold relevant to the current market. Switch the window above to compare.

**Forward stats.** For each day, realised vol of the next {vr.FWD_DAYS} daily log returns (annualised, 365d) and the
{vr.FWD_DAYS}-day % change of the Deribit perpetual, averaged by the regime that day was in.
Only BTC and ETH have a DVOL index on Deribit, so SOL and HYPE are not supported here.
""")
        rows = []
        for asset, res in results.items():
            rows.append({"Asset": asset, "Markov threshold": f"{res['threshold']:.2f}" if res["method"] == "markov" else "fit failed",
                         "Gaussian mixture": f"{res['gmm_threshold']:.2f}", "Otsu / Jenks": f"{res['otsu_threshold']:.2f}",
                         "Current DVOL": f"{res['current_iv']:.2f}",
                         "Calls High under": ", ".join(n for n, t in (("Markov", res["threshold"]), ("GMM", res["gmm_threshold"]),
                                                                      ("Otsu", res["otsu_threshold"])) if res["current_iv"] >= t) or "none"})
        if rows:
            st.markdown("**Threshold by method (vol points)**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        for asset in results:
            try:
                path = vr.cached_threshold_path(asset, window)
            except Exception:
                continue
            ok = path["threshold"].dropna()
            if len(ok):
                st.caption(f"**{asset} stability:** Markov threshold refitted at each of the last month-ends "
                           f"ranged {ok.min():.2f}–{ok.max():.2f} "
                           f"({', '.join(f'{d:%b}: {t:.2f}' for d, t in zip(path['fit_end'], path['threshold']) if pd.notna(t))}).")


def render_asset(asset: str, res: dict) -> None:
    st.header(ASSET_NAMES.get(asset, asset))
    reg = res["current_regime"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Regime", f"{'🔴' if reg == 'High' else '🟢'} {reg} vol",
              help=f"Since {res['regime_since']:%d %b %Y}")
    c2.metric("P(high state)", f"{res['current_p_high'] * 100:.0f}%")
    c3.metric("DVOL", f"{res['current_iv']:.2f}", delta=f"{res['current_iv'] - res['threshold']:+.2f} vs threshold",
              delta_color="inverse")
    c4.metric("High threshold", f"{res['threshold']:.2f}",
              help=f"{METHOD_NAMES.get(res['method'], res['method'])}, fitted on {res['n_days']} daily closes")
    st.caption(f"In **{reg}** vol for **{res['days_in_regime']} days** (since {res['regime_since']:%d %b %Y}). "
               f"Data through the **{res['as_of']:%d %b %Y}** UTC daily close · source: {res['source']}.")
    if res["method"] != "markov":
        st.warning(f"Markov fit failed ({res['markov'].get('error', '')}); using the Gaussian mixture instead.")
    left, right = st.columns([1, 2])
    with left:
        _show(create_regime_gauge(res, asset), f"regime_gauge_{asset}")
    with right:
        _show(create_prob_chart(res, asset), f"regime_prob_{asset}")
    _show(create_iv_regime_chart(res, asset), f"regime_iv_{asset}")
    st.markdown(f"**Regime history ({res['start']:%d %b %Y} – {res['as_of']:%d %b %Y})**")
    st.dataframe(format_stats(res["table"]), hide_index=True, width="stretch")
    mk = res.get("markov") or {}
    if "expected_duration" in mk:
        lo_d, hi_d = mk["expected_duration"]
        st.caption(f"Model view: Low state centred on {np.exp(mk['mu'][0]):.2f}, High on {np.exp(mk['mu'][1]):.2f} vol points; "
                   f"expected spell length {lo_d:.0f}d (Low) / {hi_d:.0f}d (High). "
                   + ("" if res.get("has_prices") else "Perp prices unavailable, so forward stats are hidden."))
    st.markdown("---")


def main() -> None:
    st.title("🎯 Volatility Regime: Low vs High")
    st.caption("Each asset's implied vol (Deribit DVOL) is split into two regimes, with the High threshold fitted "
               "on that asset's own history by a Markov regime-switching model.")
    c1, c2 = st.columns([1, 3])
    with c1:
        window = st.selectbox("Fit window", list(vr.FIT_WINDOWS), index=list(vr.FIT_WINDOWS).index(vr.DEFAULT_WINDOW),
                              help="History each model is fitted on. 3 years is the default (see Method).")
    with c2:
        st.caption(f"📅 Page loaded {datetime.now():%Y-%m-%d %H:%M} (server time). Fits are cached for up to 6 hours.")

    results, errors = {}, {}
    with st.spinner("Fitting regime models…"):
        for asset in REGIME_ASSETS:
            try:
                results[asset] = _analysis(asset, window)
            except Exception as exc:
                errors[asset] = str(exc)
    for asset, err in errors.items():
        st.error(f"❌ {asset}: could not build the regime model ({err}).")

    if results:
        st.dataframe(pd.DataFrame([{
            "Asset": a, "Regime": f"{'🔴' if r['current_regime'] == 'High' else '🟢'} {r['current_regime']}",
            "P(high)": f"{r['current_p_high'] * 100:.0f}%", "DVOL": f"{r['current_iv']:.2f}",
            "High threshold": f"{r['threshold']:.2f}", "Since": f"{r['regime_since']:%d %b %Y}",
            "Days": r["days_in_regime"], "As of": f"{r['as_of']:%d %b %Y}",
        } for a, r in results.items()]), hide_index=True, width="stretch")
        render_method_note(results, window)
        st.markdown("---")
        for asset, res in results.items():
            render_asset(asset, res)
        st.subheader("Cross-asset")
        _show(create_cross_asset_chart(results), "regime_cross_asset")

    with st.sidebar:
        cache_lib.render_refresh_button(help="Clear cache and refetch DVOL / prices and refit the models.")
        st.markdown("---")
        st.subheader("📱 Telegram Reports")
        if not is_configured():
            st.warning("Telegram not configured — set bot_token and chat_id (see lib/telegram.py).")
        else:
            if st.button("📤 Send All Reports to Telegram", width="stretch", type="primary", key="regime_telegram_all"):
                with st.spinner("Sending regime reports to Telegram…"):
                    sent, failed = send_all_reports_to_telegram(window)
                (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent} to Telegram."))
            cols = st.columns(len(REGIME_ASSETS))
            for col, asset in zip(cols, REGIME_ASSETS):
                with col:
                    if st.button(asset, width="stretch", key=f"regime_telegram_{asset}") and asset in results:
                        sent, failed = send_asset_report_to_telegram(asset, results[asset])
                        (st.warning(f"Sent {sent}. Failed: {', '.join(failed)}") if failed else st.success(f"Sent {sent}."))


# ---------------------------------------------------------------------------
# Home chart blast (lib/blast.py): keys "summary", "gauge", "vol_ts",
# "prob_ts", "statistics", "cross_asset", sent with the default 3-year window.
# ---------------------------------------------------------------------------
_blast_step = blast.active_step("regime")   # clears the flag if Telegram isn't configured
if _blast_step is not None:
    _r_assets = blast.assets_for(_blast_step)
    blast.banner(_blast_step, f"refreshing Regime Identifier for {', '.join(_r_assets)} "
                              "and sending to Telegram…")
    cache_lib.clear_all_caches()
    try:
        with st.spinner("Sending Regime Identifier reports…"):
            _sent, _failed = send_all_reports_to_telegram(vr.DEFAULT_WINDOW, assets=_r_assets,
                                                          only=blast.selected(_blast_step))
    except Exception as _exc:  # never leave the flag stuck on a build error
        _sent, _failed = 0, [f"Regime Identifier failed: {_exc}"]
    blast.finish(_blast_step, _sent, _failed)

try:
    main()
except Exception as e:
    st.error(f"❌ **Error loading dashboard:** {str(e)}")
    st.exception(e)
