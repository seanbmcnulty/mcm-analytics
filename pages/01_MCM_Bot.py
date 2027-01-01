"""
MCM Bot — the full markets bot, Deribit public data only.

Layout: a compact toolbar (expiry + load/refresh/core/send), then one tab
per asset for the report grid plus a final "Run single command" tab — so
switching between assets (or to the ad-hoc single-command tool) is a tab
click instead of a long scroll. "What each report shows" lives in a
main-area expander under the title.
"""

try:
    import sys
    import html
    import logging
    import re
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    from datetime import datetime, timedelta, timezone

    import numpy as np
    import pandas as pd
    import streamlit as st

    from lib import cache as cache_lib
    from lib import commands as cmdreg
    from lib import blast, freshness, fx_style, surface, telegram
    from lib.constants import ASSETS, ASSET_COLORS
    from lib.telegram_caption import caption_from_title


    def _process_start() -> float | None:
        """Epoch seconds this process started (Linux /proc), else None."""
        try:
            import os
            with open("/proc/stat") as fh:
                btime = next(float(ln.split()[1]) for ln in fh if ln.startswith("btime"))
            with open("/proc/self/stat") as fh:
                ticks = float(fh.read().rsplit(")", 1)[1].split()[19])
            return btime + ticks / os.sysconf("SC_CLK_TCK")
        except Exception:
            return None


    def _fresh_lib_modules() -> list[str]:
        """Reload the command modules when their code on disk is newer.

        Streamlit Cloud pulls a new commit into the running process: this page
        reruns with the new source, but ``lib.*`` modules already imported keep
        their old code (18 Nov 2026: the Vol Term Structure note removed in #9
        still showed, in the app and in the Telegram blast). Same fix as the
        Ecoinometrics page. A module is stale when its file changed since this
        page last saw it, or (first look) was written after the process started.
        ``importlib.reload`` updates modules in place, so the names imported
        above stay valid; once one reloads, the ones that import it reload too.
        """
        import importlib
        import os
        from lib import cmd_market, cmd_relay, cmd_vol, history, snapfallback, spot_fallback, telegram_caption
        started = _process_start()
        reloaded, stale = [], False
        for mod in (fx_style, telegram_caption, snapfallback, spot_fallback, surface, history, cmd_vol,
                    cmd_market, cmd_relay, cmdreg):
            path = getattr(mod, "__file__", None)
            try:
                mtime = os.path.getmtime(path) if path else None
            except OSError:
                mtime = None
            seen = getattr(mod, "_mcm_seen_mtime", None)
            changed = mtime is not None and (
                (seen is not None and mtime != seen)
                or (seen is None and started is not None and mtime > started + 5))
            if stale or changed:
                stale = True
                try:
                    importlib.reload(mod)
                    reloaded.append(mod.__name__)
                except Exception:
                    logging.getLogger("mcm_bot").exception("reload %s failed", mod.__name__)
            mod._mcm_seen_mtime = mtime
        return reloaded


    _RELOADED = _fresh_lib_modules() + freshness.reload_if_changed(blast)

    st.set_page_config(page_title="MCM Bot", page_icon="🤖", layout="wide",
                       initial_sidebar_state="expanded")

    _log = logging.getLogger("mcm_bot")

    # Theme-neutral polish (works in light and dark): rounded cards around tables
    # and charts, softer buttons, bolder tabs, asset-coloured tile labels and the
    # summary "pills" used for the SPOT / DVOL / RV header lines.
    # No inner padding on the plotly card: plotly sizes itself to the container's
    # width, so a 6px padding pushed the chart 6px right and clipped its right edge
    # (secondary-axis titles, heatmap colorbar ticks read "4 3 3 2", modebar).
    _PAGE_CSS = """
    <style>
    .block-container{padding-top:2.2rem;max-width:1500px}
    h1{letter-spacing:-0.02em;font-weight:800}
    div[data-testid="stTabs"] button[role="tab"]{font-weight:600;padding:.55rem 1.05rem}
    div[data-testid="stButton"]>button{border-radius:10px;font-weight:600;transition:all .15s ease}
    div[data-testid="stButton"]>button:hover{transform:translateY(-1px);
      box-shadow:0 3px 10px rgba(55,144,199,.28);border-color:#3790C7}
    div[data-testid="stDataFrame"]{border:1px solid rgba(128,128,128,.25);border-radius:12px;overflow:hidden}
    div[data-testid="stPlotlyChart"]{border:1px solid rgba(128,128,128,.2);border-radius:12px}
    div[data-testid="stExpander"]{border-radius:12px}
    .mcm-tile{display:flex;align-items:center;gap:.55rem;margin:1.1rem 0 .4rem}
    .mcm-tile .a{font-size:.68rem;font-weight:800;letter-spacing:.09em;padding:.14rem .5rem;
      border-radius:6px;color:#fff}
    .mcm-tile .c{font-size:1rem;font-weight:700;letter-spacing:-0.01em}
    .mcm-pills{display:flex;flex-wrap:wrap;gap:.45rem;margin:.15rem 0 .75rem}
    .mcm-pill{border:1px solid rgba(128,128,128,.3);border-radius:999px;padding:.24rem .75rem;
      font-size:.88rem;background:rgba(128,128,128,.08);white-space:nowrap}
    .mcm-pill b{opacity:.6;font-weight:700;margin-right:.4rem;font-size:.72rem;letter-spacing:.06em}
    .mcm-pill.lead{font-weight:700}
    .mcm-pill .pos{color:#22a35a;font-weight:700}
    .mcm-pill .neg{color:#e5574a;font-weight:700}
    </style>
    """
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)

    DASHBOARD_CACHE_TTL = 300        # seconds before results are called stale
    DASHBOARD_CACHE_MAX_AGE = 1800   # seconds before results are dropped entirely

    _TODAY = datetime.now(timezone.utc).date()

    # Fixed display order: every asset, each command in COMMANDS order.
    MCM_ORDER = [(a, cn) for a in ASSETS for cn in cmdreg.COMMAND_NAMES]

    # These render wide tables (not charts) that get cut off when squeezed into a
    # half-width grid column, so each gets a dedicated full-width row instead of
    # sharing a row of GRID_COLS with neighboring commands — same treatment vol_run's
    # table already gets (see the dashboard grid loop below).
    FULL_ROW_COMMANDS = {"basis_run", "block_trades_summary"}

    # Desk-speed subset: the five reports desks ask for most often on BTC/ETH.
    CORE_COMMANDS = (
        "vol_run",
        "vol_term_structure",
        "skew_term_structure",
        "skew_term_structure_10d",
        "basis_run",
        "block_trades_summary",
    )
    CORE_ASSETS = ("BTC", "ETH")

    # Charts per row in the main dashboard grid (the "Vol surface by expiry"
    # section at the bottom of each tab keeps its own 3-wide layout).
    GRID_COLS = 2

    # Wide-table heuristic: known full-row commands OR any result whose dataframe
    # has more than this many columns (too many to read in a half-width cell).
    FULL_ROW_MIN_COLS = 6

    for _k, _v in (("mcm_all_results", None), ("mcm_all_results_ts", None),
                   ("mcm_fig", None), ("mcm_df", None), ("mcm_text", None),
                   ("mcm_single_meta", None), ("mcm_results_dte", {})):
        st.session_state.setdefault(_k, _v)

    # Widgets on the "Run single command" view aren't rendered while an asset is
    # selected, and Streamlit drops an unrendered widget's state; re-assigning
    # keeps the user's choices across view switches.
    for _k in ("mcm_asset", "mcm_cmd", "mcm_help"):
        if _k in st.session_state:
            st.session_state[_k] = st.session_state[_k]


    def _chart_theme() -> str:
        """Current sidebar chart theme: 'auto' | 'light' | 'dark'."""
        t = str(st.session_state.get("mcm_chart_theme") or "Auto").lower()
        return t if t in fx_style.CHART_THEMES else "auto"


    def _themed(fig, theme: str):
        """Theme a stored figure (or list) once per theme. The theme applied is
        remembered on the figure, so reruns don't re-run plotly's expensive
        update_layout on ~100 charts; switching theme re-themes each chart once,
        lazily, when it is next shown."""
        figs = fig if isinstance(fig, list) else [fig]
        for f in figs:
            if f is not None and getattr(f, "_mcm_theme", None) != theme:
                fx_style.apply_chart_theme(f, theme)
                f._mcm_theme = theme
        return fig


    # ---------------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------------

    def _stretch(**kw):
        """use_container_width was deprecated in favour of width='stretch'."""
        return dict(width="stretch", **kw)


    def _finite(v) -> bool:
        return surface.finite(v)


    def _expiry_options() -> tuple[list[int], bool]:
        try:
            dtes = surface.listed_expiries(ASSETS[0])
        except Exception:
            dtes = []
        if not dtes:
            return [7, 30, 90], True
        return dtes, False


    def _expiry_label(dte: int) -> str:
        try:
            return f"{dte} DTE → {(_TODAY + timedelta(days=int(dte))):%d-%b-%Y}"
        except Exception:
            return f"{dte} days"


    def _usd(x, dp: int = 0) -> str:
        """$1,234 / -$1,234 (not "$-1,234"); "-" for missing."""
        if not _finite(x):
            return "-"
        x = float(x)
        return f"{'-' if x < 0 else ''}${abs(x):,.{dp}f}"


    def _tint(v, scale: float, max_a: float = 0.34) -> str:
        """Soft green/red cell tint whose strength scales with |v|/scale."""
        try:
            v = float(v)
        except (TypeError, ValueError):
            return ""
        if not _finite(v) or v == 0 or not scale:
            return ""
        a = min(abs(v) / float(scale), 1.0) * max_a + 0.05
        rgb, fg = ("34,163,90", "#1f9d55") if v > 0 else ("229,87,74", "#e0483b")
        return f"background-color: rgba({rgb},{a:.2f}); color: {fg}; font-weight: 600"


    _TILE_WORDS = {"atm": "ATM", "iv": "IV", "rv": "RV", "25d": "25Δ", "10d": "10Δ"}


    def _tile_label(asset: str, cn: str) -> None:
        """Asset-coloured badge + readable report name above each tile."""
        col = ASSET_COLORS.get(asset, "#3790C7")
        name = " ".join(_TILE_WORDS.get(w, w.capitalize()) for w in cn.split("_"))
        st.markdown(f'<div class="mcm-tile"><span class="a" style="background:{col}">'
                    f'{html.escape(asset)}</span><span class="c">{html.escape(name)}</span></div>',
                    unsafe_allow_html=True)


    def _render_header(text: str) -> None:
        """Render a '**LABEL** value   |   **LABEL** value' header as pills."""
        if not text or "**" not in text:
            st.markdown(text or "")
            return
        pills = []
        for group in re.split(r"\s{6,}", text.strip()):
            for seg in group.split("|"):
                seg = seg.strip()
                if not seg:
                    continue
                m = re.match(r"\*\*(.+?)\*\*\s*(.*)$", seg)
                if not m:
                    pills.append(f'<span class="mcm-pill">{html.escape(seg)}</span>')
                    continue
                label, val = m.group(1), m.group(2).strip()
                if not val:
                    pills.append(f'<span class="mcm-pill lead">{html.escape(label)}</span>')
                    continue
                cls = "pos" if val.startswith("+") else ("neg" if val[:1] in "-−" else "")
                v = html.escape(val)
                v = f'<span class="{cls}">{v}</span>' if cls else v
                pills.append(f'<span class="mcm-pill"><b>{html.escape(label)}</b>{v}</span>')
        st.markdown(f'<div class="mcm-pills">{"".join(pills)}</div>', unsafe_allow_html=True)


    def _table_height(n_rows: int) -> int:
        return 40 + 35 * max(0, n_rows)


    def _style_table(df: pd.DataFrame):
        """Number formatting and colouring, matching the FalconX tables."""
        disp = df.copy()
        cols = set(disp.columns)

        basis_col = ("Basis % (1Y APR)" if "Basis % (1Y APR)" in cols
                     else ("Basis %" if "Basis %" in cols else None))
        if basis_col and "Expiry" in cols:
            disp = disp.drop(columns=["Token"], errors="ignore")
            cols = set(disp.columns)
            fmt = {basis_col: "{:+.3f}%", "Basis Low %": "{:+.3f}%",
                   "Basis High %": "{:+.3f}%",
                   "P": lambda x: f"P{int(x)}" if _finite(x) else "-",
                   "Basis $": _usd,
                   "Mid Price": lambda x: f"${float(x):,.2f}" if _finite(x) else "",
                   "DTE": "{:.0f}"}
            style = disp.style.format({k: v for k, v in fmt.items() if k in cols},
                                      na_rep="-")
            style = style.apply(lambda s: [_tint(v, 12.0) for v in s],
                                subset=[basis_col])
            return style

        if "ATM σ%" in cols and "RV%" in cols:
            disp = disp.drop(columns=["Token"], errors="ignore")  # asset is in the tab/tile label
            cols = set(disp.columns)
            fmt = {"DTE": "{:.0f}", "ATM σ%": "{:.1f}", "Daily Move %": "{:.2f}%",
                   "BE Move %": "{:.2f}%", "ATM 3h": "{:+.1f}", "ATM Open": "{:+.1f}",
                   "RV%": "{:.1f}", "IV−RV": "{:+.1f}", "25d σ Call": "{:.1f}",
                   "25d σ Put": "{:.1f}", "Fwd IV": "{:.1f}"}
            style = disp.style.format({k: v for k, v in fmt.items() if k in cols},
                                      na_rep="-")
            # The (n, 1) row mask must be broadcast to the frame's full shape:
            # np.where on it alone returns (n, 1), pandas raised "Shape of passed
            # values is (11, 1), indices imply (11, 12)", and render_output fell
            # back to the raw unstyled table (Token column, "None" cells, no tints).
            style = style.apply(
                lambda d: pd.DataFrame(
                    np.where(np.broadcast_to((np.arange(len(d)) % 2 == 1)[:, None], d.shape),
                             "background-color: rgba(0,0,0,0.04);", ""),
                    index=d.index, columns=d.columns),
                axis=None)
            for c, sc in (("ATM 3h", 3.0), ("ATM Open", 4.0), ("IV−RV", 10.0)):
                if c in cols:
                    style = style.apply(lambda s, sc=sc: [_tint(v, sc) for v in s],
                                        subset=[c])
            if "ATM σ%" in cols:
                style = style.set_properties(subset=["ATM σ%"], **{"font-weight": "700"})
            return style

        _g = [c for c in ("Delta", "Vega", "Gamma (1%)")
              if c in cols and pd.api.types.is_numeric_dtype(disp[c])]
        if _g:
            body = disp[disp["Expiry"] != "Total"] if "Expiry" in cols else disp
            fmt = {c: _usd for c in _g}
            for c in ("Net Puts", "Net Calls", "Gross Notional"):
                if c in cols and pd.api.types.is_numeric_dtype(disp[c]):
                    fmt[c] = lambda x: f"{int(x):,}" if pd.notna(x) else "-"
            style = disp.style.format(fmt, na_rep="-")
            for c in _g:
                sc = float(body[c].abs().max() or 1.0)
                style = style.apply(lambda s, sc=sc: [_tint(v, sc) for v in s], subset=[c])
            if "Expiry" in cols:
                style = style.apply(
                    lambda r: ["font-weight: 700; border-top: 2px solid rgba(128,128,128,.5)"
                               if r["Expiry"] == "Total" else ""] * len(r), axis=1)
            return style
        for c in ("Delta", "Vega", "Gamma (1%)"):
            if c in cols and pd.api.types.is_numeric_dtype(disp[c]):
                disp[c] = disp[c].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "-")
        for c in ("Net Puts", "Net Calls", "Gross Notional"):
            if c in cols and pd.api.types.is_numeric_dtype(disp[c]):
                disp[c] = disp[c].apply(lambda x: f"{int(x):,}" if pd.notna(x) else "-")
        return disp


    def render_output(fig, df, text, key_prefix: str = "out",
                      full_width_charts: bool = False, skip_figures: bool = False):
        """Render one command result: header text, table, then chart(s)."""
        figs = [] if skip_figures else (
            fig if isinstance(fig, list) else ([fig] if fig is not None else []))
        has_table = df is not None and not getattr(df, "empty", True)

        if text and has_table:
            _render_header(text)

        if has_table:
            try:
                st.dataframe(_style_table(df), hide_index=True,
                             height=_table_height(len(df)), **_stretch())
            except Exception:
                # Don't hide this silently: a styler bug otherwise just looks
                # like an unformatted table on the live app.
                _log.exception("MCM Bot table styling failed (%s)", key_prefix)
                st.dataframe(df, hide_index=True, **_stretch())

        valid = [(i, f) for i, f in enumerate(figs) if f is not None]
        theme = _chart_theme()
        st_theme = fx_style.streamlit_chart_theme(theme)
        _themed([f for _, f in valid], theme)
        if full_width_charts and valid:
            for start in range(0, len(valid), 3):
                chunk = valid[start:start + 3]
                cols = st.columns(3)
                for j, (i, f) in enumerate(chunk):
                    with cols[j]:
                        st.plotly_chart(f, theme=st_theme,
                                        key=f"plotly_{key_prefix}_{i}", **_stretch())
        else:
            for i, f in valid:
                st.plotly_chart(f, theme=st_theme,
                                key=f"plotly_{key_prefix}_{i}", **_stretch())

        if text and not figs and not has_table:
            st.markdown(text)
        elif not text and not has_table and not valid and not skip_figures:
            # e.g. /block_trades_summary with no trade above the block threshold
            # returns an empty table and no text -- say so instead of a blank tile.
            st.caption("Nothing to show — no qualifying data in the window.")


    def _send_photo(png: bytes | None, caption: str) -> bool:
        """Send one PNG to Telegram. telegram.send_photo already retries a
        429 (rate limit) with Telegram's own retry_after, and separately
        downgrades to a plain-text caption if HTML parsing is ever still
        rejected — this wrapper just guards against a missing image."""
        if not png:
            return False
        return telegram.send_photo(png, caption)


    def send_result_to_telegram(asset: str, cmd_name: str, fig, df, text) -> tuple[bool, list[str]]:
        """Send one command's result to Telegram as image(s) only: a table
        image for the dataframe (if any), one photo per chart (if any).

        This never dumps a table or chart as raw text — if image rendering
        fails, that piece just isn't sent. The only text message ever sent is
        the command's own status text, and only when there's no table or
        chart to render in the first place (e.g. "No basis data available.").

        Returns (ok, reasons): ok is True if at least one piece went out;
        reasons lists exactly which piece(s) failed and at which stage
        (render vs. send) — the render/send distinction matters because
        they point at different root causes (kaleido vs. Telegram itself),
        and a flat "failed" count doesn't tell you which one to chase.
        """
        ok = False
        reasons: list[str] = []
        has_table = df is not None and not getattr(df, "empty", True)
        figs = fig if isinstance(fig, list) else ([fig] if fig is not None else [])
        figs = [f for f in figs if f is not None]
        caption_base = f"{asset} /{cmd_name}"

        if has_table:
            png = fx_style.dataframe_to_table_image(df, header_text=text or caption_base)
            if png is None:
                reasons.append(f"{caption_base}: table image failed to **render**")
            elif _send_photo(png, f"<b>{caption_base}</b>"):
                ok = True
            else:
                reasons.append(f"{caption_base}: table image failed to **send**")

        for idx, f in enumerate(figs, start=1):
            title_obj = getattr(getattr(f, "layout", None), "title", None)
            title_text = getattr(title_obj, "text", None) if title_obj else None
            caption = caption_from_title(title_text, caption_base)
            label = f"{caption_base} chart {idx}/{len(figs)}"

            # fig_to_png themes a *copy* light; the on-screen figure is untouched.
            png = fx_style.fig_to_png(f, width=1200, height=800)
            if png is None:
                reasons.append(f"{label}: failed to **render**")
            elif _send_photo(png, caption):
                ok = True
            else:
                reasons.append(f"{label}: failed to **send**")

        if not has_table and not figs and text:
            # text here is a command's own status/error string (can carry an
            # exception message verbatim, e.g. cmd_block_trades_summary's
            # "Failed to fetch trades: {exc}") — escape it too, same reason
            # as chart captions above.
            if telegram.send_message(f"<b>{caption_base}</b>\n\n{html.escape(str(text))}"):
                ok = True
            else:
                reasons.append(f"{caption_base}: status text failed to **send**")

        return ok, reasons


    VOL_SURFACES = "vol_surfaces"  # Home selector item: vol_run's per-expiry surface charts


    def _telegram_queue(assets: list[str], results: dict,
                        only: set[str] | None = None) -> list[tuple]:
        """Ordered (asset, cmd_name, fig, df, text) tuples to send for `assets`,
        in dashboard order. vol_run's table is queued under its own command
        name; its per-expiry vol-surface charts are queued right after
        moonphase, matching where they render in the dashboard. ``only`` (the
        Home blast selection) limits it to those commands, plus the surfaces
        when it holds ``VOL_SURFACES``; None = everything."""
        want = (lambda cn: True) if only is None else (lambda cn: cn in only)
        order = [(a, cn) for a in assets for cn in cmdreg.COMMAND_NAMES]
        to_send = []
        for (a, cn) in order:
            if (a, cn) in results and want(cn):
                fig, df, text = results[(a, cn)]
                to_send.append((a, cn, None, df, text) if cn == "vol_run"
                               else (a, cn, fig, df, text))
            if cn == "moonphase" and (a, "vol_run") in results and want(VOL_SURFACES):
                f_list, _, _ = results[(a, "vol_run")]
                if isinstance(f_list, list):
                    seen_surfaces: set[str] = set()
                    for i, f in enumerate(f_list):
                        if f is None:
                            continue
                        key = _surface_key(f)
                        if key is not None and key in seen_surfaces:
                            continue  # same (asset, expiry) surface already queued
                        if key is not None:
                            seen_surfaces.add(key)
                        to_send.append((a, f"vol_surface_{i}", f, None, None))
        return _drop_duplicate_smiles(to_send)


    def _surface_key(fig) -> str | None:
        """Chart title of a vol surface ('BTC 01-Jan-2027 Vol Surface'), the
        (asset, expiry) identity used to dedupe the Telegram queue."""
        title_obj = getattr(getattr(fig, "layout", None), "title", None)
        text = getattr(title_obj, "text", None) if title_obj is not None else None
        text = str(text).strip() if text else ""
        return text or None


    def _drop_duplicate_smiles(to_send: list[tuple]) -> list[tuple]:
        """/vol_smile draws the selected expiry's surface (same
        build_vol_surface_figure as /vol_run), and the 'Vol surface by expiry'
        charts include every listed expiry, so when both are sent the selected
        expiry went out twice per asset (e.g. BTC and ETH 01-Jan-2027 on
        17 Dec 2026). Keep the copy in the per-expiry set and drop the standalone
        /vol_smile repeat; if that expiry is not among the surfaces, keep it."""
        surfaces: dict[str, set[str]] = {}
        for a, cn, fig, _df, _text in to_send:
            if str(cn).startswith("vol_surface_") and fig is not None:
                key = _surface_key(fig)
                if key is not None:
                    surfaces.setdefault(a, set()).add(key)
        out = []
        for item in to_send:
            a, cn, fig, _df, _text = item
            if cn == "vol_smile" and fig is not None and _surface_key(fig) in surfaces.get(a, set()):
                continue
            out.append(item)
        return out


    def _commands_needed(only: set[str] | None) -> list[str]:
        """Commands to run for a selection (vol surfaces come from vol_run)."""
        if only is None:
            return list(cmdreg.COMMAND_NAMES)
        return [cn for cn in cmdreg.COMMAND_NAMES
                if cn in only or (cn == "vol_run" and VOL_SURFACES in only)]


    def _stale_expiry_commands(asset: str, results: dict) -> list[str]:
        """Loaded expiry-driven tiles for ``asset`` that were built for a different
        Default expiry than the one now selected (in dashboard order)."""
        cur = int(st.session_state.get("mcm_dte_days", 30))
        built = st.session_state.get("mcm_results_dte") or {}
        return [cn for cn in cmdreg.COMMAND_NAMES
                if cn in cmdreg.EXPIRY_COMMANDS and (asset, cn) in results
                and built.get((asset, cn)) != cur]


    def _send_to_telegram(assets: list[str], only: set[str] | None = None) -> tuple[int, list[str]]:
        """Ensure every command is loaded for `assets` (running only what's
        missing — a single-asset button doesn't force-load the other 3), then
        send them all to Telegram as images. Shared by the per-asset buttons,
        the "All" button and the Home blast (``only`` = its selected commands).
        Returns (reports sent, failure reasons)."""
        needed = _commands_needed(only)
        results = st.session_state.mcm_all_results or {}
        missing = [a for a in assets
                  if any((a, cn) not in results for cn in needed)]
        if missing:
            with st.spinner(f"Running commands for {', '.join(missing)}…"):
                results = dict(results)
                run_reports(missing, needed,
                            st.session_state.get("mcm_dte_days", 30),
                            merge_into=results)
                st.session_state.mcm_all_results = results
                st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
        # Don't send expiry charts built for a previously selected Default expiry.
        for a in assets:
            stale = [cn for cn in _stale_expiry_commands(a, results) if cn in needed]
            if stale:
                with st.spinner(f"Updating {a} expiry charts for the selected expiry…"):
                    run_reports([a], stale, st.session_state.get("mcm_dte_days", 30),
                                merge_into=results)
                    st.session_state.mcm_all_results = results

        to_send = _telegram_queue(assets, results, only)
        sent = failed = 0
        all_reasons: list[str] = []
        n_total = max(1, len(to_send))
        bar = st.progress(0.0, text=f"Sending 0/{len(to_send)}…")
        try:
            for i, (a, cn, fig, df, text) in enumerate(to_send, start=1):
                bar.progress(i / n_total, text=f"Sending {i}/{len(to_send)}…")
                _has_tbl = df is not None and not getattr(df, "empty", True)
                if fig is None and not _has_tbl and not text:
                    continue  # nothing to send (e.g. no block trades for this asset) — not a failure
                ok, reasons = send_result_to_telegram(a, cn, fig, df, text)
                if ok:
                    sent += 1
                else:
                    failed += 1
                all_reasons.extend(reasons)
        finally:
            blast.release_image_engine()
            bar.empty()
        if sent:
            st.success(f"Sent {sent} report(s) to Telegram."
                       + (f" ({failed} failed to render/send — see detail below.)"
                          if failed else ""))
        else:
            st.error("Failed to send reports to Telegram.")

        if all_reasons:
            n_render_fail = sum(1 for r in all_reasons if "render" in r)
            n_send_fail = sum(1 for r in all_reasons if "send" in r)
            with st.expander(f"⚠️ {len(all_reasons)} image(s)/message(s) had "
                             f"trouble — {n_render_fail} failed to render, {n_send_fail} "
                             "failed to send. Click for detail."):
                st.caption(
                    "**Render** failures happen before Telegram is ever "
                    "contacted (the chart/table image itself couldn't be "
                    "built — usually kaleido). **Send** failures mean the "
                    "image rendered fine but Telegram rejected or didn't "
                    "receive it (rate limiting, network, timeout) even after "
                    "the built-in retries.")
                for r in all_reasons:
                    st.markdown(f"- {r}")
        if failed and not all_reasons:
            all_reasons.append(f"{failed} report(s) failed")
        return sent, all_reasons


    # Commands per asset run concurrently. Safe because lib.deribit serialises
    # requests through its own rate limiter (10 req/s) and lock-protected TTL
    # cache, and no command touches Streamlit -- every st.* call (progress bar,
    # session_state, captions) stays on this script thread. 4 workers overlaps
    # network latency without bursting past the limiter.
    RUN_WORKERS = 4


    def _run_one(asset: str, cn: str, target_days: int, theme: str):
        """Run one command and theme its figure(s) once, at completion. Runs in a
        worker thread: no Streamlit calls here."""
        fig, df, text = cmdreg.run_command(
            asset, "/" + cn,
            expiry_target_days=target_days if cn in cmdreg.EXPIRY_COMMANDS else None)
        return _themed(fig, theme), df, text


    def run_reports(assets: list[str], cmd_names: list[str], target_days: int,
                    merge_into: dict | None = None) -> dict:
        """Run commands for one or more assets with a progress bar.

        Phase 1 runs each asset's first command (vol_run: it warms that asset's
        option chain / index / vol-surface caches) -- one per asset, in parallel.
        Phase 2 runs every remaining (asset, command) on one shared pool. The old
        loop ran assets one after another and drained the pool after each, so
        Load all sat behind each asset's slowest tile (block trades / funding)
        four times over. When ``merge_into`` is provided (typically
        ``st.session_state.mcm_all_results``), each finished command is written
        back immediately so a mid-run failure still leaves partial results in
        session_state. Errors from ``run_command`` are returned as text on the
        tile (not swallowed); any that look like hard failures are listed after
        the sweep.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = merge_into if merge_into is not None else {}
        cmd_names = list(cmd_names)
        total = max(1, len(assets) * len(cmd_names))
        bar = st.progress(0.0, text="Starting…")
        status = st.empty()
        done = 0
        hard_errors: list[str] = []
        theme = _chart_theme()
        dte_map = st.session_state.setdefault("mcm_results_dte", {})

        def _record(a, cn, out):
            nonlocal done
            fig, df, text = out
            results[(a, cn)] = (fig, df, text)
            if cn in cmdreg.EXPIRY_COMMANDS:
                dte_map[(a, cn)] = int(target_days)
            if merge_into is not None:
                st.session_state.mcm_all_results = results
                st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
            has_table = df is not None and not getattr(df, "empty", True)
            nfigs = len(fig) if isinstance(fig, list) else (1 if fig is not None else 0)
            if text and nfigs == 0 and not has_table:
                hard_errors.append(f"{a} /{cn}: {text}")
            done += 1
            status.caption(f"**{a}** /{cn} — {done}/{total}")
            bar.progress(done / total, text=f"{done}/{total}")

        def _drain(jobs):
            if not jobs:
                return
            with ThreadPoolExecutor(max_workers=RUN_WORKERS) as pool:
                futs = {pool.submit(_run_one, a, cn, target_days, theme): (a, cn)
                        for a, cn in jobs}
                for fut in as_completed(futs):
                    a, cn = futs[fut]
                    try:
                        out = fut.result()
                    except Exception as exc:  # run_command already catches; belt and braces
                        out = (None, None, f"/{cn} failed: {cmdreg.short_error(exc)}")
                    _record(a, cn, out)

        if cmd_names:
            status.caption(f"Warming caches: /{cmd_names[0]} for {', '.join(assets)}…")
            _drain([(a, cmd_names[0]) for a in assets])
            _drain([(a, cn) for a in assets for cn in cmd_names[1:]])
        bar.empty()
        status.empty()
        if hard_errors:
            with st.expander(f"⚠️ {len(hard_errors)} command(s) returned no chart/table"):
                for err in hard_errors:
                    st.markdown(f"- {err}")
        return results


    # ---------------------------------------------------------------------------
    # Sidebar
    # ---------------------------------------------------------------------------

    with st.sidebar:
        st.title("🤖 MCM Bot")
        st.caption("Deribit public API · no authentication required")
        st.radio("Chart theme", ["Auto", "Light", "Dark"], index=0,
                 key="mcm_chart_theme", horizontal=True,
                 help="Auto follows the app theme (☰ → Settings → Appearance). "
                      "Charts sent to Telegram are always exported light.")
        st.divider()
        if telegram.is_configured():
            st.success("Telegram ready")
        else:
            st.warning("Telegram not configured")
            st.caption(telegram.config_status())
        st.divider()
        if st.button("Clear data cache", **_stretch()):
            cache_lib.clear_all_caches()
            st.rerun()

    # Snapshot recording is done by the GitHub Actions recorder every 15 min
    # (.github/workflows/record_snapshots.yml), validated before publishing; the
    # page no longer records on every rerun (it cost ~3 s on cold loads and wrote
    # unvalidated local rows).

    st.title("🤖 MCM Bot")
    st.caption("Crypto derivatives analytics · Deribit public API · "
               f"{fx_style.local_now():%d-%b-%Y %H:%M} "
               f"{fx_style.DISPLAY_TZ_LABEL} time")

    # Live-Deribit check (memoised 60 s per session). When Streamlit Cloud can't
    # reach Deribit, the vol-surface reports fall back to the 15-minute snapshot
    # store. One page-level "Snapshot data" note; chart titles are left alone.
    def _deribit_probe():
        import time as _time
        from lib import deribit as _deribit
        memo = st.session_state.get("_deribit_probe")
        if memo is None or _time.time() - memo[0] > 60:
            ok, reason, _ = _deribit.probe()
            memo = (_time.time(), ok, reason)
            st.session_state["_deribit_probe"] = memo
        return memo[1], memo[2]


    _dbt_ok, _dbt_reason = _deribit_probe()
    if not _dbt_ok:
        from lib import snapfallback as _snapfb
        _sv, _sts = _snapfb.latest_expiry_vols("BTC")
        if _sts is not None:
            st.caption(f"{_snapfb.caption(_sts)} · live Deribit unreachable from this server "
                       f"({_dbt_reason}). Option reports use the 15-minute recorder snapshots; "
                       "basis, funding, RV and block-trade reports use the recorder's relay "
                       "of the same reports, computed on live Deribit.")
        else:
            st.warning(f"Live Deribit unreachable from this server: {_dbt_reason}. "
                       "No recent snapshot is available — vol-surface reports stay blank. "
                       "Basis, funding, RV and block-trade reports use the recorder relay "
                       "when it is recent; otherwise each tile says why it is empty.")

    with st.expander("What each report shows"):
        st.markdown("""
    | Command | What it shows |
    |--------|----------------|
    | **Vol run** | Implied volatility by expiry (ATM σ, 3h/open change, RV, IV−RV, 25Δ wings, forward IV). Green/red = up/down. |
    | **Vol term structure** | ATM vol across expiries; current vs 24h / 1w / 1m ago. |
    | **Skew term structure** | 25Δ call minus put skew by expiry (call–put vol spread). |
    | **Skew term structure 10Δ** | 10Δ call minus put skew by expiry, shown beside the 25Δ chart. |
    | **Butterfly term structure** | 10Δ butterfly by expiry: average of 10Δ call/put vol minus ATM vol. |
    | **Basis run** | Perp and dated futures basis vs index. Basis % (1Y APR) = annualized; green/red = contango/backwardation. |
    | **Forward vols** | Combined ATM, 25d call, 25d put vols and their forward vols by expiry date. |
    | **Forward vol steepness** | ATM-only $100k vega daily carry waterfall by adjacent tenor pair (excludes <=3DTE; weighted to 30D vega). |
    | **Forward vol steepness 25d call / put** | Same waterfall for the 25d call or 25d put wing. |
    | **Forward vol steepness multidelta** | Grouped bar chart of carry (pts/30d) for ATM vs 25d call vs 25d put by tenor pair. |
    | **ATM IV box plot** | 90-day ATM IV distribution per tenor with today's curve overlaid; P-number = current percentile. |
    | **Forward vol matrix** | Forward vol between every pair of expiries, as a heatmap. |
    | **Intraday basis / vol / skew** | Last 24 hours for the selected expiry; perp price on the secondary axis. |
    | **Vol time series** | Last month of ATM and 25Δ/10Δ vol for the selected expiry (Singapore time). |
    | **Skew time series** | 25Δ and 10Δ skew (call − put) over the last month. |
    | **Vol smile** | Implied vol across deltas for current, 1d ago, 1w ago, 1m ago. |
    | **Funding rates** | Annualized Deribit perpetual funding APR (last 30 days). |
    | **RV plot** | Realized volatility (Parkinson) over 3d, 7d, 30d, 90d. |
    | **Block trades summary** | Last 24h large option trades by expiry: **Delta, Vega, Gamma** = net $ exposure (green = net long, red = net short). Net Puts/Calls = contract flow (+ buy, − sell). |
    | **Moonphase** | Perp price with lunar phases; bands show full/new moon windows. |
    """)

    if cache_lib.expire_stale_auto_pipeline():
        st.caption("Auto pipeline timed out after 15 minutes and was cleared.")

    # ---------------------------------------------------------------------------
    # Auto pipeline (the Home page's "Refresh BTC/ETH & send to Telegram" chart
    # blast, see lib/blast.py): refresh the selected assets' selected commands
    # here and send them, then hand off to the next page with something
    # selected. Single-shot: blast.finish advances (or clears) the flag before
    # this block could run twice.
    # ---------------------------------------------------------------------------
    _blast_step = blast.active_step("mcm")
    if _blast_step is not None:
        _auto_assets = blast.assets_for(_blast_step)
        _only = blast.selected(_blast_step)
        blast.banner(_blast_step, f"refreshing MCM Bot data for {', '.join(_auto_assets)} "
                                  "and sending to Telegram…")
        with st.spinner(f"Refreshing MCM Bot commands for {', '.join(_auto_assets)}…"):
            st.session_state.mcm_all_results = None
            st.session_state.mcm_all_results_ts = None
            cache_lib.clear_all_caches()
            _merged = {}
            run_reports(_auto_assets, _commands_needed(_only),
                        st.session_state.get("mcm_dte_days", 30),
                        merge_into=_merged)
            st.session_state.mcm_all_results = _merged
            st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
        _sent, _reasons = _send_to_telegram(_auto_assets, _only)
        # Release all 68+ blast figures before switching to Stage 2 (Block Trades)
        st.session_state.mcm_all_results = None
        st.session_state.mcm_all_results_ts = None
        _merged.clear()
        blast.finish(_blast_step, _sent, _reasons)

    # ---------------------------------------------------------------------------
    # Toolbar — expiry + load/refresh/core/send, one compact row instead of three
    # stacked sections. Everything here used to take ~40 lines of subheaders and
    # always-visible captions before a single chart appeared; the explanatory
    # text now lives in tooltips (hover ⓘ). The old "Load selected…" popover
    # (pick assets + commands from two multiselects, then click through) was
    # replaced by a "Run <asset>" button inside each asset's own tab — one click
    # for whichever asset you're already looking at, instead of a menu.
    # ---------------------------------------------------------------------------

    _expiries, _using_fallback = _expiry_options()
    _default_idx = _expiries.index(min(_expiries, key=lambda d: abs(d - 30)))
    # Listed DTEs shift daily; a remembered value that is no longer listed makes
    # the selectbox raise, so fall back to the nearest listed expiry.
    if st.session_state.get("mcm_dte_days") not in _expiries:
        st.session_state["mcm_dte_days"] = _expiries[_default_idx]

    _core_help = ("Run desk-speed subset for BTC+ETH only: "
                  + ", ".join(CORE_COMMANDS)
                  + ". Merges into the dashboard without clearing other assets/commands.")
    _tb1, _tb2, _tb3, _tb4 = st.columns([2.2, 1.0, 1.0, 1.5])
    with _tb1:
        st.selectbox(
            "Default expiry", options=_expiries, index=_default_idx,
            format_func=_expiry_label, key="mcm_dte_days",
            help="DTE = days to expiry. Used for: Vol Time Series, Skew Time Series, "
                 "Intraday Basis/Vol/Skew, and Vol Smile. Only Deribit-listed option "
                 "expiries are shown." + (
                     " Deribit's expiry list is unavailable right now, so 7/30/90d "
                     "are shown instead." if _using_fallback else ""))
    with _tb2:
        st.write("")
        load_all_btn = st.button("Load all", key="mcm_load_all", **_stretch(),
                                 help=f"Run all {len(cmdreg.COMMAND_NAMES)} commands for "
                                      f"{', '.join(ASSETS)}. May take several minutes. "
                                      "To load just one asset, use that asset's own "
                                      "tab below instead.")
    with _tb3:
        st.write("")
        refresh_all_btn = st.button("Refresh all", key="mcm_refresh_all", **_stretch(),
                                    help="Re-run all commands for every asset and "
                                         "replace the dashboard with the latest data.")
    with _tb4:
        st.write("")
        core_btn = st.button("Run core BTC+ETH", key="mcm_run_core", type="primary", **_stretch(),
                             help=_core_help)

    # Send to Telegram — one button per asset, a BTC+ETH combo, plus "All",
    # instead of a single all-or-nothing send. A per-asset (or combo) button
    # only loads whatever's missing rather than forcing a full 4-asset run.
    _sb_label, *_sb_asset_cols, _sb_pair, _sb_all = st.columns(
        [1.5] + [0.8] * len(ASSETS) + [1.0, 0.9])
    with _sb_label:
        st.write("")
        st.caption("Send to Telegram (as images):")
    send_asset_clicked = {}
    for _a, _col in zip(ASSETS, _sb_asset_cols):
        with _col:
            send_asset_clicked[_a] = st.button(
                _a, key=f"mcm_send_{_a}", **_stretch(),
                disabled=not telegram.is_configured(),
                help=f"Send {_a}'s reports to Telegram as images. Loads {_a}'s "
                     "commands first if they aren't cached yet.")
    _BTC_ETH = [a for a in ASSETS if a in ("BTC", "ETH")]
    with _sb_pair:
        send_btc_eth_btn = st.button(
            "BTC+ETH", key="mcm_send_btc_eth", **_stretch(),
            disabled=not telegram.is_configured() or not _BTC_ETH,
            help="Send BTC and ETH's reports to Telegram as images. Loads "
                 "whichever of the two aren't cached yet first.")
    with _sb_all:
        send_all_btn = st.button(
            "All", key="mcm_send_all", **_stretch(),
            disabled=not telegram.is_configured(),
            help="Send every asset's reports to Telegram as images, in "
                 "dashboard order. Loads anything not already cached first.")

    if load_all_btn or refresh_all_btn:
        with st.spinner(f"Running all commands for {', '.join(ASSETS)}…"):
            st.session_state.mcm_all_results = run_reports(
                list(ASSETS), list(cmdreg.COMMAND_NAMES),
                st.session_state.get("mcm_dte_days", 30),
                merge_into={} if refresh_all_btn else dict(st.session_state.mcm_all_results or {}))
            st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
        st.rerun()

    if core_btn:
        _core_assets = [a for a in ASSETS if a in CORE_ASSETS]
        with st.spinner(f"Running core commands for {', '.join(_core_assets)}…"):
            _merged = dict(st.session_state.mcm_all_results or {})
            run_reports(
                _core_assets, list(CORE_COMMANDS),
                st.session_state.get("mcm_dte_days", 30),
                merge_into=_merged)
            st.session_state.mcm_all_results = _merged
            st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
        st.rerun()

    for _a in ASSETS:
        if send_asset_clicked.get(_a):
            _send_to_telegram([_a])

    if send_btc_eth_btn and _BTC_ETH:
        _send_to_telegram(_BTC_ETH)

    if send_all_btn:
        _send_to_telegram(list(ASSETS))

    # Drop very old results rather than showing stale data indefinitely.
    _ts = st.session_state.get("mcm_all_results_ts")
    if _ts is not None and st.session_state.mcm_all_results is not None:
        if (datetime.now(timezone.utc) - _ts).total_seconds() > DASHBOARD_CACHE_MAX_AGE:
            st.session_state.mcm_all_results = None
            st.session_state.mcm_all_results_ts = None

    if st.session_state.mcm_all_results is None:
        st.session_state.mcm_all_results = {}

    results = st.session_state.mcm_all_results or {}
    _ts = st.session_state.get("mcm_all_results_ts")


    def _needs_full_row(asset: str, cn: str) -> bool:
        """Full-width row if the command is in FULL_ROW_COMMANDS, or its loaded
        dataframe has more than FULL_ROW_MIN_COLS columns (wide tables are
        unreadable in a half-width grid cell).

        vol_run is exempt from the wide-table heuristic even though its table
        is wide (10+ columns): it's handled specially via the multi_idx path
        below (table rendered inline with skip_figures=True; its figure list
        is rendered once, separately, in the "Vol surface by expiry" section
        at the bottom of the tab). Letting the heuristic catch it here would
        push it into the plain full-row branch instead, which renders its
        figures too — duplicating every vol surface chart at the top of the
        page as well as at the bottom.
        """
        if cn in FULL_ROW_COMMANDS:
            return True
        if cn == "vol_run":
            return False
        entry = results.get((asset, cn))
        if not entry:
            return False
        _fig, _df, _text = entry
        try:
            return _df is not None and len(getattr(_df, "columns", [])) > FULL_ROW_MIN_COLS
        except Exception:
            return False


    # ---------------------------------------------------------------------------
    # Dashboard — one tab per asset, plus a tab for the single-command tool.
    # Replaces the old layout of "every asset's full grid, stacked vertically,
    # then the single-command panel below all of them" — which meant scrolling
    # past BTC's ~21 charts to see ETH's, then SOL's, then HYPE's, then the
    # single-command tool at the very bottom. Now switching between them is a
    # tab click, not a scroll. ("What each report shows" is a main-area expander.)
    # ---------------------------------------------------------------------------

    st.divider()

    if _ts is not None and results:
        age_sec = (datetime.now(timezone.utc) - _ts).total_seconds()
        age_min = int(age_sec // 60)
        if age_sec < DASHBOARD_CACHE_TTL:
            st.caption(f"Last updated {age_min} min ago. Data is cached for "
                       f"{DASHBOARD_CACHE_TTL // 60} min — use **Refresh all** for "
                       "latest. Cache persists across page navigations.")
        else:
            st.info(f"Data is {age_min} min old. Click **Refresh all** above for "
                    "the latest.")
    elif not results:
        st.info("No reports loaded yet. Use **Load all** above, or pick an "
                "asset below and click its **Run <asset>** button to "
                "load just that one.")

    # Only the selected view is rendered. st.tabs builds every tab's content on
    # every rerun (~115 charts, ~1.8 MB of specs, for 4 loaded assets); a
    # selector renders one asset's ~29 charts.
    _VIEW_SINGLE = "🔎 Run single command"
    _view_opts = [f"📊 {a}" for a in ASSETS] + [_VIEW_SINGLE]
    _view = st.radio("View", _view_opts, key="mcm_view", horizontal=True,
                     label_visibility="collapsed")

    for ia, a in enumerate(ASSETS):
        if _view != _view_opts[ia]:
            continue
        with st.container():
            _run_a_col, _ = st.columns([1, 4])
            with _run_a_col:
                run_asset_btn = st.button(
                    f"Run {a}", key=f"mcm_run_{a}", **_stretch(),
                    help=f"Run all {len(cmdreg.COMMAND_NAMES)} commands for {a} "
                         "only, and replace just this tab's data with the "
                         "latest — quicker than Load all/Refresh all when you "
                         "only need this asset.")
            if run_asset_btn:
                with st.spinner(f"Running all commands for {a}…"):
                    _base = dict(st.session_state.mcm_all_results or {})
                    run_reports([a], list(cmdreg.COMMAND_NAMES),
                                st.session_state.get("mcm_dte_days", 30),
                                merge_into=_base)
                    st.session_state.mcm_all_results = _base
                    st.session_state.mcm_all_results_ts = datetime.now(timezone.utc)
                st.rerun()

            # Default expiry changed since these tiles were built: rebuild just the
            # 6 expiry-driven ones for the asset on screen (previously they kept
            # showing the old expiry until a full re-run).
            _stale = _stale_expiry_commands(a, results)
            if _stale:
                with st.spinner(f"Updating {a} expiry charts for "
                                f"{st.session_state.get('mcm_dte_days', 30)} DTE…"):
                    run_reports([a], _stale, st.session_state.get("mcm_dte_days", 30),
                                merge_into=results)
                    st.session_state.mcm_all_results = results

            order_a = [(x, cn) for x, cn in MCM_ORDER if x == a]
            n_a = len(order_a)
            i = 0
            while i < n_a:
                cn0 = order_a[i][1]
                if _needs_full_row(a, cn0):
                    _tile_label(a, cn0)
                    if (a, cn0) in results:
                        f2, d2, t2 = results[(a, cn0)]
                        render_output(f2, d2, t2, key_prefix=f"{a}_{cn0}")
                    else:
                        st.caption(f"Not loaded. Use **Load all** above, or "
                                   f"**Run {a}** at the top of this tab.")
                    i += 1
                    if i < n_a:
                        st.write("")
                    continue

                # Next row: up to GRID_COLS items, stopping before a full-row command so
                # that command starts its own row instead of being pulled in.
                row_items = []
                j = i
                while j < n_a and len(row_items) < GRID_COLS and not _needs_full_row(a, order_a[j][1]):
                    row_items.append(order_a[j])
                    j += 1
                i = j

                multi_idx = None
                for k, (_, cn) in enumerate(row_items):
                    entry = results.get((a, cn))
                    if entry and isinstance(entry[0], list) and entry[0]:
                        multi_idx = k
                        break

                if multi_idx is not None:
                    _, cn = row_items[multi_idx]
                    fig, df, text = results[(a, cn)]
                    _tile_label(a, cn)
                    render_output(fig, df, text, key_prefix=f"{a}_{cn}", skip_figures=True)
                    others = [row_items[k] for k in range(len(row_items)) if k != multi_idx]
                    if others:
                        cols = st.columns(len(others))
                        for k, (_, cn2) in enumerate(others):
                            with cols[k]:
                                _tile_label(a, cn2)
                                if (a, cn2) in results:
                                    f2, d2, t2 = results[(a, cn2)]
                                    render_output(f2, d2, t2, key_prefix=f"{a}_{cn2}")
                                else:
                                    st.caption(
                                        f"Not loaded. Use **Load all** above, or "
                                        f"**Run {a}** at the top of this tab.")
                else:
                    cols = st.columns(len(row_items))
                    for k, (_, cn) in enumerate(row_items):
                        with cols[k]:
                            _tile_label(a, cn)
                            if (a, cn) in results:
                                f2, d2, t2 = results[(a, cn)]
                                render_output(f2, d2, t2, key_prefix=f"{a}_{cn}",
                                              skip_figures=(cn == "vol_run"
                                                            and isinstance(f2, list)))
                            else:
                                st.caption(
                                    f"Not loaded. Use **Load all** above, or "
                                    f"**Run {a}** at the top of this tab.")
                if i < n_a:
                    st.write("")

            if (a, "vol_run") in results:
                f_list, _, _ = results[(a, "vol_run")]
                if isinstance(f_list, list) and f_list:
                    _tile_label(a, "vol_surface_by_expiry")
                    render_output(f_list, None, None,
                                  key_prefix=f"{a}_vol_surface", full_width_charts=True)

    # ---------------------------------------------------------------------------
    # Run single command
    # ---------------------------------------------------------------------------

    if _view == _VIEW_SINGLE:
        st.caption("Run one command for one asset and view or send the result. Useful "
                   "for quick checks or sending a single chart/table to Telegram.")

        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            asset = st.selectbox("Asset", ASSETS, key="mcm_asset",
                                 help=", ".join(ASSETS) + ".")
        with col2:
            command_input = st.selectbox("Command", cmdreg.COMMANDS, key="mcm_cmd",
                                         help="Choose which report to run.")
        with col3:
            show_help = st.checkbox("Show help", key="mcm_help",
                                    help="Show a short description of the selected command.")

        cmd_name = command_input.strip().lstrip("/").split()[0] if command_input else ""
        if cmd_name in cmdreg.EXPIRY_COMMANDS:
            st.caption("This command uses the **default expiry** selected in the "
                       "toolbar above.")
        if show_help:
            st.info(f"**/{cmd_name}** — "
                    f"{cmdreg.COMMAND_HELP.get(cmd_name, 'No help for this command.')}")

        run_btn = st.button("Run", type="primary", key="mcm_run")

        if run_btn and command_input:
            with st.spinner("Running..."):
                target = (st.session_state.get("mcm_dte_days", 30)
                          if cmd_name in cmdreg.EXPIRY_COMMANDS else None)
                fig, df, text = cmdreg.run_command(asset, command_input,
                                                   expiry_target_days=target)
            st.session_state.mcm_fig = fig
            st.session_state.mcm_df = df
            st.session_state.mcm_text = text
            st.session_state.mcm_single_meta = (asset, cmd_name)
            if text and fig is None and (df is None or getattr(df, "empty", True)):
                st.warning(text)

        _fig = st.session_state.mcm_fig
        _df = st.session_state.mcm_df
        _text = st.session_state.mcm_text
        _has_output = _fig is not None or (_df is not None and not getattr(_df, "empty", True))

        if _has_output or _text:
            render_output(_fig, _df, _text, key_prefix="single_cmd",
                          full_width_charts=isinstance(_fig, list) and bool(_fig))

        send_tg_btn = st.button("Send to Telegram", key="mcm_send_tg",
                                disabled=not (_has_output and telegram.is_configured()))
        if send_tg_btn and _has_output:
            # Caption with the asset/command that produced the result, not
            # whatever the selectboxes were changed to after clicking Run.
            _sa, _sc = st.session_state.mcm_single_meta or (asset, cmd_name)
            try:
                _ok, _reasons = send_result_to_telegram(_sa, _sc, _fig, _df, _text)
            finally:
                blast.release_image_engine()
            if _ok:
                st.success("Sent to Telegram."
                           + (f" ({len(_reasons)} piece(s) had trouble — see below.)"
                              if _reasons else ""))
            else:
                st.error("Failed to send to Telegram.")
            for _r in _reasons:
                st.caption(_r)

    st.caption("Data provided by the Deribit public API.")
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(_mem_hub)
    _mem_hub.reclaim_memory(globals())
