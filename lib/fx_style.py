"""
Plotly styling, color palettes, timezone utilities, and table image generation for MCM Analytics.
"""

import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Color Palette & Constants
# ---------------------------------------------------------------------------

NAVY = "#13314F"
BLUE = "#3790C7"
GREEN = "#0E7A38"
RED = "#C0392B"
GREY = "#888888"
ORANGE = "#E65100"
AMBER = "#EF8A00"

TEMPLATE = "plotly_white"
TIME_TICKFORMAT = "%d-%b %H:%M"
# All timestamps are displayed in this zone.
DISPLAY_TZ = "Asia/Singapore"
DISPLAY_TZ_LABEL = "SGT"
XAXIS_TIME = "Time (SGT)"

# ---------------------------------------------------------------------------
# Chart Styling Dictionaries
# ---------------------------------------------------------------------------

TERM_STRUCTURE_SERIES_STYLE = {
    "Current": {"color": "#1F3A93", "dash": "solid", "marker_symbol": "circle", "width": 2.4},
    "24h Ago": {"color": "#C2185B", "dash": "dash", "marker_symbol": "diamond", "width": 1.8},
    "1 Week Ago": {"color": "#00897B", "dash": "dot", "marker_symbol": "square", "width": 1.8},
    "1 Month Ago": {"color": "#F57C00", "dash": "dashdot", "marker_symbol": "triangle-up", "width": 1.8},
}

SMILE_SNAPSHOT_STYLE = {
    "Current": {"color": "#1F3A93", "dash": "solid", "width": 2},
    "Yesterday": {"color": "#C2185B", "dash": "dash", "width": 1.5},
    "Week Ago": {"color": "#00897B", "dash": "dot", "width": 1.5},
    "1 Month Ago": {"color": "#F57C00", "dash": "dashdot", "width": 1.5},
}

# Table image styling
_TBL_HEADER_FILL = "#13314F"
_TBL_HEADER_FONT = "#FFFFFF"
_TBL_ROW_EVEN = "#FFFFFF"
_TBL_ROW_ODD = "#F4F7FB"
_TBL_GRID = "#E7ECF3"
_TBL_TEXT = "#1F2A37"
_TBL_TEXT_MUTED = "#AEB7C2"
_TBL_POS = "#0E7A38"
_TBL_NEG = "#C0392B"
_TBL_POS_BG = "rgba(14,122,56,0.10)"
_TBL_NEG_BG = "rgba(192,57,43,0.10)"
_TBL_ACCENT = "#2E6CB5"
_TBL_BANNER_BG = "rgba(19,49,79,0.05)"
_TBL_BANNER_SUB = "#5A6675"
_TBL_FONT_FAMILY = "DejaVu Sans, Arial, Helvetica, sans-serif"
_TBL_BLANK = "–"


# ---------------------------------------------------------------------------
# Timezone Helpers
# ---------------------------------------------------------------------------

def local_now() -> "pd.Timestamp":
    """Current wall-clock time in the display zone (Asia/Singapore)."""
    return pd.Timestamp.now(tz="UTC").tz_convert(DISPLAY_TZ)


def to_local(index) -> pd.Index:
    """Convert a UTC datetime index to the display zone, tz-naive for plotting."""
    if index is None:
        return index
    try:
        idx = pd.DatetimeIndex(index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        return idx.tz_convert(DISPLAY_TZ).tz_localize(None)
    except Exception:
        return index


def to_local_ts(ts):
    """Convert a single timestamp to the display zone (tz-naive)."""
    if ts is None:
        return ts
    try:
        t = pd.Timestamp(ts)
        if t.tz is None:
            t = t.tz_localize("UTC")
        return t.tz_convert(DISPLAY_TZ).tz_localize(None)
    except Exception:
        return pd.Timestamp(ts)


# ---------------------------------------------------------------------------
# Chart Theming & Watermarking
# ---------------------------------------------------------------------------

def add_watermark(fig: go.Figure, text: str = "MCM Analytics") -> None:
    """Faint branding mark, pinned above the top-right edge so it clears right-hand axes & colorbars."""
    if fig is None:
        return
    try:
        # Ensure enough top margin for the shifted watermark without crowding titles/legends.
        cur_m = fig.layout.margin
        cur_t = getattr(cur_m, "t", None)
        if cur_t is not None and cur_t < 48:
            fig.update_layout(margin=dict(t=48))
        fig.add_annotation(
            x=1.0, y=1.0, xref="paper", yref="paper",
            xanchor="right", yanchor="bottom", yshift=22,
            text=text, showarrow=False,
            font=dict(size=10, color="rgba(138,138,138,0.65)"),
        )
    except Exception:
        pass


# Dark-mode chart palette (matches Streamlit's dark background).
_DARK_BG = "#0E1117"
_DARK_TEXT = "#E6EAF0"
CHART_THEMES = ("auto", "light", "dark")


def _is_light_box(color) -> bool:
    c = str(color or "").replace(" ", "").lower()
    return c in ("white", "#fff", "#ffffff") or c.startswith("rgba(255,255,255")


def apply_theme(fig: go.Figure, theme: str = "auto") -> go.Figure:
    """Apply standard clean styling and template to a Plotly figure.

    theme="light" is required for Telegram/kaleido PNG exports: Spot Vol and
    other pages set PLOTLY_LAYOUT with near-white font (#fafafa) and transparent
    backgrounds for the Streamlit dark UI. Kaleido paints that as white-on-white,
    so axis tick numbers and titles vanish unless we force dark text + white bg.
    """
    if fig is None:
        return None

    light = theme.lower() == "light"
    fig.update_layout(
        template=TEMPLATE,
        font=dict(family=_TBL_FONT_FAMILY, color=_TBL_TEXT),
        paper_bgcolor="white" if light else None,
        plot_bgcolor="white" if light else None,
    )
    if light:
        # Cover primary + secondary axes (Spot Vol dual-y charts, subplots).
        axis_font = dict(color=_TBL_TEXT)
        fig.update_xaxes(tickfont=axis_font, title_font=axis_font, color=_TBL_TEXT)
        fig.update_yaxes(tickfont=axis_font, title_font=axis_font, color=_TBL_TEXT)
    return fig


def apply_chart_theme(fig: go.Figure, theme: str = "auto") -> go.Figure:
    """Apply a selectable chart theme to a Plotly figure **in place** and return it.

    Used by the MCM Bot page's Auto/Light/Dark selector. (``apply_theme``
    above keeps its original behaviour for the other pages.)

    Every theme sets (or clears) the same properties, so a figure can be
    switched between themes repeatedly without one theme's colours leaking
    into the next:

    - ``light``: dark text on white. Required for Telegram/kaleido PNG
      exports (``fig_to_png`` applies it to a copy).
    - ``dark``: light text on Streamlit's dark background.
    - ``auto``: text/background colours cleared so ``st.plotly_chart``
      (``theme="streamlit"``) takes them from the app's current theme.

    Annotations drawn on a white box keep dark text in every theme so they
    stay readable on a dark page.
    """
    if fig is None:
        return None
    t = (theme or "auto").lower()
    if t == "light":
        template, text, bg = TEMPLATE, _TBL_TEXT, "white"
    elif t == "dark":
        template, text, bg = "plotly_dark", _DARK_TEXT, _DARK_BG
    else:
        template, text, bg = TEMPLATE, None, None
    fig.update_layout(
        template=template,
        font=dict(family=_TBL_FONT_FAMILY, color=text),
        paper_bgcolor=bg,
        plot_bgcolor=bg,
    )
    # Cover primary + secondary axes (dual-y charts, subplots).
    axis_font = dict(color=text)
    fig.update_xaxes(tickfont=axis_font, title_font=axis_font, color=text)
    fig.update_yaxes(tickfont=axis_font, title_font=axis_font, color=text)
    for ann in fig.layout.annotations or ():
        if _is_light_box(getattr(ann, "bgcolor", None)) and not (ann.font and ann.font.color):
            ann.font.color = _TBL_TEXT
    return fig


def streamlit_chart_theme(theme: str):
    """``theme=`` argument for ``st.plotly_chart``: let Streamlit style
    'auto' charts, and leave explicit light/dark colours untouched."""
    return "streamlit" if (theme or "auto").lower() == "auto" else None


def _title_text(fig) -> str:
    """Read a figure's current title text across plotly/stub layout shapes."""
    try:
        t = fig.layout.title
        if t is None:
            return ""
        text = getattr(t, "text", None)
        if text is None and isinstance(t, dict):
            text = t.get("text")
        return text or ""
    except Exception:
        return ""


_HEADER_EST_WIDTH = 560   # px assumed when a figure has no explicit width


def finalize(fig: go.Figure, note: str = None, legend_rows: int = 1,
             extra_top: int = 0, keep_margin: bool = False, **kwargs) -> go.Figure:
    """
    Lay out the header block so the title, note and legend never collide.
    Folds an optional reconstruction note into the title (as a smaller
    second line) instead of a floating annotation, and grows the top
    margin to fit the legend when it wraps to multiple rows.
    """
    if fig is None:
        return None
    try:
        import math
        import textwrap
        width = getattr(fig.layout, "width", None) or _HEADER_EST_WIDTH
        usable = max(width - 90, 200)          # minus side margins

        base = _title_text(fig)
        if note:
            marker = "<span style='font-size:11px"
            if marker not in base:
                # SVG titles never wrap on their own -- break the note by hand.
                note_html = "<br>".join(textwrap.wrap(
                    str(note), width=max(int(usable / 5.6), 24)))
                base = (f"{base}<br><span style='font-size:11px;"
                        f"color:#8a8a8a'>{note_html}</span>")
        # Title is pinned to the top of the *container* (not the plot area),
        # so it can never drift into the legend as the margin grows.
        # pad.l: the page's chart card has no inner padding (padding there
        # shifted the plot right and clipped its right edge), so inset the
        # title slightly from the card border instead.
        fig.update_layout(title=dict(
            text=base, x=0.0, xanchor="left", yref="container", pad=dict(l=8),
            y=1.0 - 14.0 / float(getattr(fig.layout, "height", None) or 450),
            yanchor="top"))

        plain = [ln for ln in re.sub(r"<[^>]+>", "\n", base).split("\n") if ln.strip()]
        title_lines = 0
        for k, ln in enumerate(plain):
            per_line = usable / (5.6 if k > 0 else 9.5)
            title_lines += max(1, math.ceil(len(ln) / per_line))
        title_h = 18 + 24 + 15 * max(0, title_lines - 1)

        # Legend rows: wrap estimate from entry text widths (plotly wraps a
        # horizontal legend by chart width, so a fixed row count overlaps
        # the title as soon as the chart gets narrow).
        names = [t.name for t in fig.data
                 if getattr(t, "showlegend", None) is not False and getattr(t, "name", None)]
        est_rows, line_w = 1, 0.0
        for nm in names:
            w = 6.6 * len(str(nm)) + 46
            if line_w and line_w + w > usable:
                est_rows, line_w = est_rows + 1, 0.0
            line_w += w
        rows = max(1, int(legend_rows), est_rows if names else 1)
        if not keep_margin:
            top = title_h + 22 * rows + 14 + int(extra_top)
            fig.update_layout(margin=dict(t=top))
        fig.update_layout(legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0,
            font=dict(size=11)))
        add_watermark(fig)
    except Exception:
        pass
    return fig


# ---------------------------------------------------------------------------
# Kaleido image-engine memory hygiene
# ---------------------------------------------------------------------------
# Kaleido 0.2.x spawns a headless Chromium tree (~300 MB cold) whose RSS
# grows monotonically across consecutive to_image() calls (~420-450 MB over
# a 68-chart MCM Bot blast). Recycling the engine every KALEIDO_RECYCLE_EVERY
# renders caps Chromium peak RSS while adding only ~1 s per recycle.
import threading as _threading

KALEIDO_RECYCLE_EVERY = 15
_kaleido_lock = _threading.Lock()
_kaleido_renders = 0


def trim_process_memory() -> None:
    """Run Python GC and ask glibc to return freed heap arenas to the OS."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:   # noqa: BLE001
        pass


def release_image_engine() -> None:
    """Shut down Kaleido's headless Chromium subprocess tree and trim heap.

    Safe to call from any thread; never raises. The next to_image() call
    starts a fresh Kaleido process automatically (~1 s).
    """
    global _kaleido_renders
    with _kaleido_lock:
        _kaleido_renders = 0
        try:
            import plotly.io as pio
            scope = getattr(getattr(pio, "kaleido", None), "scope", None)
            shutdown = getattr(scope, "_shutdown_kaleido", None)
            if callable(shutdown):
                shutdown()
        except Exception:   # noqa: BLE001 - memory hygiene must never break a send
            pass
    trim_process_memory()


def record_kaleido_render() -> bool:
    """Count a completed Kaleido export and recycle the engine every
    KALEIDO_RECYCLE_EVERY renders. Returns True when a recycle ran."""
    global _kaleido_renders
    should_recycle = False
    with _kaleido_lock:
        _kaleido_renders += 1
        if KALEIDO_RECYCLE_EVERY > 0 and _kaleido_renders >= KALEIDO_RECYCLE_EVERY:
            _kaleido_renders = 0
            should_recycle = True
    if should_recycle:
        release_image_engine()
    return should_recycle


def fig_to_png(fig: go.Figure, width: int = 1200, height: int = 800) -> bytes:
    """Convert a Plotly figure into PNG image bytes for Telegram / downloads.

    Always applies the light export theme on a *copy* of the figure so
    Streamlit on-screen charts (often built with PLOTLY_LAYOUT's near-white
    fonts for dark UI) are not mutated, while kaleido gets dark axis ticks
    and titles on a white background. Callers may still pre-theme with
    ``apply_theme(..., "light")``; that is harmless and redundant.
    """
    if fig is None:
        return None
    try:
        export = go.Figure(fig)
        apply_theme(export, "light")
        png = export.to_image(format="png", width=width, height=height)
        del export
        record_kaleido_render()
        return png
    except Exception as e:
        # Previously silent — a chart-image failure was indistinguishable
        # from "there was no chart." Printed so it shows up in Streamlit
        # Cloud's app logs (Manage app -> ... -> Logs) alongside the
        # matching message from dataframe_to_table_image below.
        print(f"Error generating chart image: {e}")
        return None


# ---------------------------------------------------------------------------
# Table Image Generation
# ---------------------------------------------------------------------------

def _add_table_banner(fig: go.Figure, header_text: str, plot_h: float) -> None:
    """Renders the summary banner at the top of table images."""
    if not header_text or plot_h <= 0:
        return
    parts = [p for p in re.split(r"\s{6,}", header_text.strip()) if p]
    if not parts:
        return
    lead = parts[0]
    sub = "     ".join(parts[1:]) if len(parts) > 1 else ""

    def _fmt(s: str) -> str:
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)

    def _y(px: float) -> float:
        return 1.0 + px / plot_h

    fig.add_shape(type="rect", xref="paper", yref="paper", x0=0, x1=1,
                  y0=_y(4), y1=_y(96), fillcolor=_TBL_BANNER_BG, line=dict(width=0), layer="below")
    fig.add_shape(type="line", xref="paper", yref="paper", x0=0, x1=1,
                  y0=_y(6), y1=_y(6), line=dict(color=_TBL_ACCENT, width=2))
    fig.add_annotation(text=_fmt(lead), xref="paper", yref="paper", x=0.012, y=_y(66),
                       xanchor="left", yanchor="middle", showarrow=False, align="left",
                       font=dict(size=18, color=_TBL_HEADER_FILL, family=_TBL_FONT_FAMILY))
    if sub:
        fig.add_annotation(text=_fmt(sub), xref="paper", yref="paper", x=0.012, y=_y(30),
                           xanchor="left", yanchor="middle", showarrow=False, align="left",
                           font=dict(size=13, color=_TBL_BANNER_SUB, family=_TBL_FONT_FAMILY))


def dataframe_to_table_image(df: pd.DataFrame, header_text: str = None, width: int = 1180, max_height: int = 1400) -> bytes:
    """Renders a pandas DataFrame as a styled table image for Telegram."""
    if df is None or df.empty:
        return None
    try:
        disp = df.copy()
        raw = df.copy()
        cols = list(disp.columns)
        nrows, ncols = len(df), len(cols)

        # 1. Format Values
        for col in cols:
            if col in ("Basis % (1Y APR)", "Basis %", "Basis Low %", "Basis High %"):
                disp[col] = disp[col].apply(lambda v: f"{v:+.3f}%" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col in ("ATM 3h", "ATM Open", "IV−RV", "4hr Chg", "24hr Chg"):
                disp[col] = disp[col].apply(lambda v: f"{v:+.1f}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col in ("ATM σ%", "RV%", "25d σ Call", "25d σ Put", "IV", "Fwd IV"):
                disp[col] = disp[col].apply(lambda v: f"{v:.1f}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col == "Mid Price":
                disp[col] = disp[col].apply(lambda v: f"${float(v):,.2f}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col == "Basis $":
                disp[col] = disp[col].apply(lambda v: f"${float(v):,.0f}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col in ("Delta", "Vega", "Gamma (1%)"):
                disp[col] = disp[col].apply(lambda v: f"${float(v):,.0f}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            elif col in ("Net Puts", "Net Calls", "Gross Notional"):
                disp[col] = disp[col].apply(lambda v: f"{int(v):,}" if pd.notna(v) and np.isfinite(v) else _TBL_BLANK)
            else:
                disp[col] = disp[col].apply(lambda v: _TBL_BLANK if pd.isna(v) else str(v))

        # 2. Conditional Color Matrix
        color_cols = {"ATM 3h", "ATM Open", "IV−RV", "4hr Chg", "24hr Chg", "Basis % (1Y APR)", "Basis %", "Delta", "Vega", "Gamma (1%)"}
        row_colors = [_TBL_ROW_EVEN if r % 2 == 0 else _TBL_ROW_ODD for r in range(nrows)]
        fill_color = [row_colors[:] for _ in range(ncols)]
        font_color = []

        for ci, c in enumerate(cols):
            if c in color_cols:
                col_colors, col_fills = [], []
                for ri, val in enumerate(raw[c]):
                    if pd.notna(val) and np.isfinite(val) and float(val) > 0:
                        col_colors.append(_TBL_POS)
                        col_fills.append(_TBL_POS_BG)
                    elif pd.notna(val) and np.isfinite(val) and float(val) < 0:
                        col_colors.append(_TBL_NEG)
                        col_fills.append(_TBL_NEG_BG)
                    else:
                        col_colors.append(_TBL_TEXT)
                        col_fills.append(row_colors[ri])
                font_color.append(col_colors)
                fill_color[ci] = col_fills
            else:
                font_color.append([_TBL_TEXT_MUTED if str(v) == _TBL_BLANK else _TBL_TEXT for v in disp[c]])

        header_h = 42
        row_h = 31
        has_banner = bool(header_text)
        top_margin = 108 if has_banner else 28
        bottom_margin = 46
        height = min(max_height, header_h + row_h * nrows + top_margin + bottom_margin)

        # 3. Build Plotly Table
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=[f"<b>{c}</b>" for c in disp.columns],
                fill_color=_TBL_HEADER_FILL,
                font=dict(color=_TBL_HEADER_FONT, size=13, family=_TBL_FONT_FAMILY),
                align=["left" if c in ("Token", "Expiry") else "right" for c in cols],
                height=header_h,
                line=dict(color=_TBL_HEADER_FILL, width=1),
            ),
            cells=dict(
                values=[disp[c].tolist() for c in cols],
                fill_color=fill_color,
                font=dict(size=12, color=font_color, family=_TBL_FONT_FAMILY),
                align=["left" if c in ("Token", "Expiry") else "right" for c in cols],
                height=row_h,
                line=dict(color=_TBL_GRID, width=1),
            ),
        )])

        fig.update_layout(
            margin=dict(l=22, r=22, t=top_margin, b=bottom_margin),
            paper_bgcolor="white",
            plot_bgcolor="white",
            height=height,
            width=width,
            font=dict(family=_TBL_FONT_FAMILY, color=_TBL_TEXT),
        )

        if has_banner:
            _add_table_banner(fig, header_text, plot_h=height - top_margin - bottom_margin)

        png = fig.to_image(format="png", width=width, height=height)
        del fig
        record_kaleido_render()
        return png
    except Exception as e:
        print(f"Error generating table image: {e}")
        return None