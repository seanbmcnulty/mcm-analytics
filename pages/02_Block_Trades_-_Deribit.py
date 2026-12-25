"""
Block Trades — Deribit public block trade analysis.

Replicates the Deribit Block Trades page:
- Scatter Plot overlaid with Perpetual Price (yaxis2) and DVOL Index (yaxis3)
- Strike vs Expiry Bubble Maps (Log scale)
- Net Flow Heatmaps & Gross Volume Heatmaps
- Cumulative Volume Breakdown (Buys/Sells/Calls/Puts)
- Expiry & Structure Statistics Tables with Dollar Greeks & Theo Edge
- Multi-Asset Tabs + ALL Overview Grid
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    import time
    import threading
    import concurrent.futures
    from datetime import datetime, timedelta, timezone

    import numpy as np
    import pandas as pd
    import plotly.colors as pcolors
    import plotly.graph_objects as go
    from scipy.stats import norm
    import streamlit as st

    from lib import blast, freshness
    from lib import cache as cache_lib
    from lib import deribit
    from lib import deribit_relay
    from lib import block_tape
    from lib import snapfallback
    from lib import spot_fallback
    from lib import fx_style
    from lib import telegram
    from lib.constants import TTL_SHORT, TTL_MEDIUM
    from lib.telegram_caption import caption_from_title
    from lib.flow_summary import DERIBIT_EXTRA_MIN_SIZES

    # ---------------------------------------------------------------------------
    # Page Config & Styles
    # ---------------------------------------------------------------------------
    freshness.reload_if_changed(blast)

    st.set_page_config(
        page_title="Block Trades — Deribit",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown("""
    <style>
        .main-header {
            background: linear-gradient(90deg, #1E4D7A 0%, #3790C7 100%);
            padding: 1rem;
            border-radius: 0.5rem;
            color: #fff;
            text-align: center;
            font-weight: bold;
            margin-bottom: 1rem;
        }
        .asset-header {
            background-color: #1E4D7A;
            padding: 0.5rem;
            border-radius: 0.5rem;
            color: #fff;
            text-align: center;
            font-weight: bold;
            margin-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-header"><h1>📊 BLOCK TRADES - DERIBIT</h1></div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Constants & Layout Settings
    # ---------------------------------------------------------------------------
    SGT = timezone(timedelta(hours=8))
    BACKGROUND_COLOR = '#FFFFFF'
    TEXT_COLOR = '#000000'
    SECONDARY_COLOR = '#3790C7'
    MARKER_SIZE_CAP = 80        # linear region ends here (unchanged look for normal blocks)
    MARKER_SIZE_MAX = 180       # hard ceiling for outsized blocks
    MARKER_LOG_STEP = 28        # px added per doubling of size beyond the cap


    def soft_cap_sizes(raw):
        """Marker diameter: linear up to MARKER_SIZE_CAP, then logarithmic growth
        (MARKER_LOG_STEP px per doubling) up to MARKER_SIZE_MAX, so a 27k-lot block
        still looks bigger than a 2.5k one instead of both pinning at the cap."""
        raw = pd.Series(raw, dtype=float)
        over = raw > MARKER_SIZE_CAP
        out = raw.copy()
        out[over] = MARKER_SIZE_CAP + MARKER_LOG_STEP * np.log2(raw[over] / MARKER_SIZE_CAP)
        return out.clip(upper=MARKER_SIZE_MAX)

    DEFAULT_MIN_SIZES = {
        'BTC': 12.5,
        'ETH': 125.0,
        'SOL_USDC': 125.0,
        'XRP_USDC': 1000.0,
        # TRX_USDC removed (2026-08-27): negligible volume, not worth a tab/slot.
        'AVAX_USDC': 10.0,
        'HYPE_USDC': 10.0,
    }

    ASSETS = list(DEFAULT_MIN_SIZES.keys())

    # Deribit groups every USDC-settled option under a single "USDC" currency
    # feed (SOL/XRP/AVAX/HYPE options are filtered out of it client-side by
    # instrument prefix) - so there are really only 3 distinct trades feeds to
    # fetch, not 6. Fetching by currency once and reusing it across assets cuts
    # out redundant identical API calls per page load.
    CURRENCY_MAP = {
        'BTC': 'BTC', 'ETH': 'ETH', 'SOL_USDC': 'USDC', 'XRP_USDC': 'USDC',
        'AVAX_USDC': 'USDC', 'HYPE_USDC': 'USDC',
    }

    PLOTLY_LAYOUT = dict(
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=40, t=40, b=40)
    )

    # ---------------------------------------------------------------------------
    # Sidebar Controls
    # ---------------------------------------------------------------------------
    def current_anchor_sgt(now_sg):
        seven_am = now_sg.replace(hour=7, minute=0, second=0, microsecond=0)
        seven_pm = now_sg.replace(hour=19, minute=0, second=0, microsecond=0)
        if now_sg >= seven_pm:
            return seven_pm
        elif now_sg >= seven_am:
            return seven_am
        else:
            return (now_sg - timedelta(days=1)).replace(hour=19, minute=0, second=0, microsecond=0)

    with st.sidebar:
        st.header("⚙️ Dashboard Controls")
    
        lookback_mode = st.radio("Time Window", ["Last 24 Hours", "Last 12 Hours", "Custom Start Time"], index=1)
        now_sg = datetime.now(SGT)
    
        if lookback_mode == "Last 24 Hours":
            start_datetime_sgt = now_sg - timedelta(hours=24)
        elif lookback_mode == "Last 12 Hours":
            start_datetime_sgt = now_sg - timedelta(hours=12)
        else:
            default_anchor = current_anchor_sgt(now_sg)
            start_date = st.date_input("Start Date", value=default_anchor.date())
            start_time = st.time_input("Start Time (SGT)", value=default_anchor.time())
            start_datetime_sgt = datetime.combine(start_date, start_time).replace(tzinfo=SGT)

        start_datetime_utc = start_datetime_sgt.astimezone(timezone.utc)

        st.subheader("Minimum Block Sizes")
        min_sizes = {}
        for asset, default_val in DEFAULT_MIN_SIZES.items():
            clean_name = asset.replace('_USDC', '')
            min_sizes[asset] = st.number_input(
                f"{clean_name} Min Size",
                min_value=0.1,
                value=float(default_val),
                step=1.0 if default_val >= 10 else 0.1
            )

        # Listed on Deribit but without a tab: counted in the headline only.
        with st.expander("Headline-only underlyings (no tab)"):
            extra_min_sizes = {
                a: st.number_input(f"{a.replace('_USDC', ' (USDC)')} Min Size", min_value=0.0,
                                   value=float(v), step=1.0, format="%g", key=f"extra_min_{a}")
                for a, v in DERIBIT_EXTRA_MIN_SIZES.items()
            }

        st.divider()
        auto_refresh = st.checkbox("Auto-refresh (60s)", value=False)
        if auto_refresh:
            time.sleep(60)
            st.rerun()
        cache_lib.render_refresh_button()

        st.divider()
        st.subheader("Telegram")
        if telegram.is_configured():
            st.success("Telegram ready")
        else:
            st.warning("Telegram not configured")
            st.caption(telegram.config_status())
        # Send-to-Telegram image buttons live here (bottom of the sidebar); they
        # are drawn into this container further down, once the page body is built.
        _tg_box = st.container()

    # ---------------------------------------------------------------------------
    # Auto pipeline (triggered from the Home page's "Refresh BTC/ETH & send to
    # Telegram" button, chained from pages/01_MCM_Bot.py step 1): clear caches
    # so this run re-fetches fresh block-trade data, then auto-send BTC+ETH to
    # Telegram once the tabs below are built (see the toolbar section further
    # down, and the send-dispatch block after the tab loop).
    # ---------------------------------------------------------------------------
    if cache_lib.expire_stale_auto_pipeline():
        st.caption("Auto pipeline timed out after 15 minutes and was cleared.")

    # blast.active_step also clears the flag if Telegram isn't configured.
    _blast_step = blast.active_step("bt_deribit")
    _auto_pipeline_active = _blast_step is not None
    if _auto_pipeline_active:
        blast.banner(_blast_step, "refreshing Block Trades data and sending the selected "
                                  "charts to Telegram…")
        cache_lib.clear_all_caches()

    # ---------------------------------------------------------------------------
    # API Fetching Helpers
    # ---------------------------------------------------------------------------
    @st.cache_data(ttl=TTL_SHORT, show_spinner=False, max_entries=16)
    def get_current_spot(asset: str) -> float:
        """Spot via lib.deribit shared cache (not a page-local requests.get)."""
        index_map = {
            'BTC': 'btc_usd', 'ETH': 'eth_usd', 'SOL_USDC': 'sol_usdc',
            'XRP_USDC': 'xrp_usdc',
            'AVAX_USDC': 'avax_usdc', 'HYPE_USDC': 'hype_usdc'
        }
        index_name = index_map.get(asset, f"{asset.lower()}_usd")
        try:
            price = deribit.get_index_price(index_name)
            if price is not None:
                return float(price)
        except (TypeError, ValueError):
            pass
        # Deribit unreachable (Cloudflare 403s Streamlit Cloud): the recorder's market.csv on the
        # snapshots branch has the index for BTC/ETH/SOL/HYPE; otherwise use the newest recorded
        # trade's index price for this asset.
        try:
            rec, _ts = snapfallback.latest_market(asset.replace('_USDC', ''))
            if rec.get('index'):
                return float(rec['index'])
        except Exception:
            pass
        try:
            trades, _rec = block_tape.tape_trades(CURRENCY_MAP.get(asset, asset), datetime.now(timezone.utc) - timedelta(hours=2))
            if trades:
                mine = [t for t in trades if not asset.endswith('_USDC') or str(t.get('instrument_name', '')).startswith(asset + '-')]
                px = [t.get('index_price') for t in mine if t.get('index_price')]
                if px:
                    return float(px[-1])
        except Exception:
            pass
        return 0.0

    _tape_lock = threading.Lock()
    _tape_used: dict = {}     # currency -> recorded_at of the tape the page is showing


    @st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
    def fetch_trades_by_currency(currency: str, start_dt_utc: datetime) -> pd.DataFrame:
        """Fetch+parse the raw trades feed for one Deribit currency (BTC/ETH/USDC).

        Routed through ``lib.deribit.get_last_trades_by_currency_and_time`` so this
        page shares the process-wide rate budget and TTL cache with the rest of
        the app (``clear_all_caches`` already calls ``deribit.clear_cache()``).

        Deribit exposes all USDC-settled option flow (SOL, XRP, AVAX, HYPE)
        under a single "USDC" currency - the individual assets are filtered out
        of this shared feed by instrument prefix in fetch_public_trades() below.
        Fetching here once per currency (cached) instead of once per asset avoids
        5 redundant, identical Deribit calls per page load.

        Deribit caps each response at 1000 trades and sets `has_more=True` when
        there are more in range. This walks forward page by page (advancing
        start_timestamp to just past the last trade's timestamp each time, since
        sorting=asc) until Deribit reports no more pages or a safety cap is hit.
        """
        start_ms = int(start_dt_utc.timestamp() * 1000)
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        with _tape_lock:
            _tape_used.pop(currency, None)

        all_trades = []
        cursor_ms = start_ms
        max_pages = 20  # 20 x 1000 = 20k trades/currency/load
        for _page in range(max_pages):
            result = deribit.get_last_trades_by_currency_and_time(
                currency, kind="option",
                start_ms=cursor_ms, end_ms=end_ms,
                count=1000, sorting="asc", ttl=TTL_MEDIUM,
            )
            if not result:
                break
            page_trades = result.get("trades", [])
            if not page_trades:
                break
            all_trades.extend(page_trades)
            if not result.get("has_more"):
                break
            last_ts = page_trades[-1].get("timestamp")
            if last_ts is None:
                break
            next_cursor = int(last_ts) + 1
            if next_cursor <= cursor_ms:
                break
            cursor_ms = next_cursor

        if not all_trades:
            # Live Deribit gave nothing. Serve the recorder's tape (GitHub Action, every 15 min)
            # of real Deribit trades, if it is recent enough.
            try:
                taped, recorded = block_tape.tape_trades(currency, start_dt_utc)
            except Exception:
                taped, recorded = None, None
            if not taped:
                return pd.DataFrame()
            all_trades = taped
            with _tape_lock:
                _tape_used[currency] = recorded

        df = pd.DataFrame(all_trades)

        if "trade_id" in df.columns:
            df = df.drop_duplicates(subset="trade_id", keep="last")

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(SGT)

        if "amount" in df.columns:
            df["abs_amount"] = df["amount"].abs()
            df["amount"] = np.where(df["direction"] == "buy", df["abs_amount"], -df["abs_amount"])

        if "instrument_name" in df.columns:
            df["strike"] = pd.to_numeric(df["instrument_name"].str.extract(r"-(\d+(?:\.\d+)*)-")[0], errors="coerce")
            df["expiry"] = pd.to_datetime(df["instrument_name"].str.extract(r"^[^-]*-([0-9]{1,2}[A-Z]{3}[0-9]{2})-")[0], format="%d%b%y", errors="coerce")
            df["option_type"] = df["instrument_name"].str.extract(r"-(C|P)$")[0]

        if "mark_price" not in df.columns and "price" in df.columns:
            df["mark_price"] = df["price"]

        if "iv" not in df.columns:
            df["iv"] = np.nan

        return df.dropna(subset=["strike", "expiry"]).reset_index(drop=True)

    def fetch_public_trades(asset: str, start_dt_utc: datetime) -> pd.DataFrame:
        """Per-asset view over the shared per-currency trades feed."""
        currency = CURRENCY_MAP.get(asset, asset)
        df = fetch_trades_by_currency(currency, start_dt_utc)
        if df.empty:
            return df

        if "_USDC" in asset and "instrument_name" in df.columns:
            prefix = f"{asset}-"
            df = df[df["instrument_name"].str.startswith(prefix)].copy()

        return df.reset_index(drop=True) if not df.empty else df

    @st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
    def fetch_historical_spot(asset: str, start_dt_utc: datetime) -> pd.DataFrame:
        """Perp OHLC via lib.deribit.get_tradingview_ohlc (shared cache)."""
        perp_map = {
            "BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL", "SOL_USDC": "SOL_USDC-PERPETUAL",
            "XRP_USDC": "XRP_USDC-PERPETUAL",
            "AVAX_USDC": "AVAX_USDC-PERPETUAL", "HYPE_USDC": "HYPE_USDC-PERPETUAL"
        }
        instrument = perp_map.get(asset, f"{asset}-PERPETUAL")
        start_ms = int(start_dt_utc.timestamp() * 1000)
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

        ohlc = deribit.get_tradingview_ohlc(instrument, "5", start_ms, end_ms, fallback=True)   # BTC/ETH: spot candles if Deribit refuses
        if ohlc is None or ohlc.empty or "close" not in ohlc.columns:
            print(f"Tradingview API did not return OK for {instrument}")
            return pd.DataFrame()
        # get_tradingview_ohlc returns naive UTC ms timestamps — localize then SGT.
        ts = pd.to_datetime(ohlc["timestamp"], utc=True).dt.tz_convert(SGT)
        return pd.DataFrame({"timestamp": ts, "close": ohlc["close"].values})

    @st.cache_data(ttl=TTL_MEDIUM, show_spinner=False, max_entries=16)
    def fetch_dvol(asset: str, start_dt_utc: datetime) -> pd.Series:
        """DVOL via lib.deribit.get_dvol (shared cache). BTC/ETH only."""
        if asset not in ["BTC", "ETH"]:
            return pd.Series(dtype=float)

        start_ms = int(start_dt_utc.timestamp() * 1000)
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

        df = deribit.get_dvol(asset, resolution="60", start_ms=start_ms, end_ms=end_ms)
        if df is None or df.empty or "close" not in df.columns:
            return _recorded_dvol(asset, start_ms)
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(SGT)
        out = out.set_index("timestamp")
        return out["close"].sort_index()

    def _recorded_dvol(asset: str, start_ms: int) -> pd.Series:
        """DVOL from the recorder's 15-minute market.csv rows (snapshots branch), SGT index."""
        try:
            m = snapfallback.market_frame()
            col = f"{asset}_dvol"
            if m is None or col not in m.columns:
                return pd.Series(dtype=float)
            m = m[["timestamp", col]].dropna()
            m = m[m["timestamp"] >= pd.Timestamp(start_ms, unit="ms", tz="UTC")]
            if m.empty:
                return pd.Series(dtype=float)
            out = pd.Series(m[col].astype(float).values, index=pd.DatetimeIndex(m["timestamp"]).tz_convert(SGT))
            return out.sort_index()
        except Exception:
            return pd.Series(dtype=float)

    # ---------------------------------------------------------------------------
    # Greeks Math
    # ---------------------------------------------------------------------------
    def compute_vectorized_greeks(df: pd.DataFrame, spot: float, asset: str) -> pd.DataFrame:
        if df.empty or spot <= 0:
            return df

        df = df.copy()
        now_utc = datetime.now(timezone.utc)
    
        # Calculate time to expiry in years
        expiries_utc = df['expiry'].dt.tz_localize('UTC') if df['expiry'].dt.tz is None else df['expiry'].dt.tz_convert('UTC')
        df['tte'] = ((expiries_utc - now_utc).dt.total_seconds() / (365.25 * 86400)).clip(lower=0.001)

        # IV estimate
        default_ivs = {'BTC': 0.60, 'ETH': 0.65, 'SOL_USDC': 0.75, 'XRP_USDC': 0.80}
        sigma = default_ivs.get(asset, 0.70)
    
        S = spot
        K = df['strike'].values
        T = df['tte'].values
        sqrt_T = np.sqrt(T)
        d1 = (np.log(S / K) + (0.5 * sigma**2) * T) / (sigma * sqrt_T)
    
        # Greeks
        df['delta'] = np.where(df['option_type'] == 'C', norm.cdf(d1), norm.cdf(d1) - 1)
        df['gamma'] = norm.pdf(d1) / (S * sigma * sqrt_T)
        df['vega'] = S * norm.pdf(d1) * sqrt_T * 0.01

        # Dollar Greeks
        amt = df['amount'].values
        df['dollar_delta'] = df['delta'] * amt * S
        df['dollar_gamma_1pct'] = df['gamma'] * amt * (S ** 2) * 0.01
        df['dollar_vega'] = df['vega'] * amt
        df['gross_notional'] = df['abs_amount'] * df['strike']

        # Theo Edge (Spread cross) in USD
        theo_asset_units = (df['mark_price'] - df['price']) * df['amount']
        if asset in ['BTC', 'ETH']:
            df['edge'] = (theo_asset_units * spot).abs()
        else:
            df['edge'] = theo_asset_units.abs()

        # --- Fields for the "Flow Analytics" charts (ported from
        # heatmap_live_v3.py) ---
        df['minute'] = df['timestamp'].dt.floor('min')
        df['direction_str'] = np.where(df['direction'] == 'buy', 'Buy', 'Sell')
        df['expiry_str'] = df['expiry'].dt.strftime('%d%b%y')

        # vega_usd / dollar_gamma are the exact same $ Greeks already computed
        # above (dollar_vega, dollar_gamma_1pct) - both are amount * (per-contract
        # dollar greek) - just aliased under the names heatmap_live_v3.py's chart
        # functions expect, so there's no second computation to keep in sync.
        df['vega_usd'] = df['dollar_vega']
        df['dollar_gamma'] = df['dollar_gamma_1pct']

        # Vega weighted to a standard 30-day tenor: vega scales roughly with
        # sqrt(T), so raw vega alone makes a far-dated expiry look like the
        # dominant risk just because it has more optionality, when a 1-point IV
        # move that far out is a much bigger real-world event than the same
        # 1-point move in the front week. Scaling by sqrt(30d / T) puts every
        # expiry's vega on an equal "how much does a 30-day-equivalent vol move
        # cost me here" footing, so it can be compared/aggregated fairly across
        # tenors. 365.25 matches the day-count already used for `tte` above.
        df['vega_usd_30d'] = df['vega_usd'] * np.sqrt((30 / 365.25) / df['tte'])

        # Premium paid and "aggression" (how far through mark a taker paid),
        # both signed in USD. BTC/ETH options are coin-margined - price and
        # mark_price are quoted in the underlying (e.g. 0.05 BTC) - so need
        # *spot to become USD, same asset split as the `edge` calc just above.
        # USDC-settled assets are linear/USD-margined already, so must NOT be
        # multiplied by spot again.
        if asset in ['BTC', 'ETH']:
            df['premium_usd'] = df['amount'] * df['price'] * spot
            df['aggression_usd'] = (df['price'] - df['mark_price']) * df['amount'] * spot
        else:
            df['premium_usd'] = df['amount'] * df['price']
            df['aggression_usd'] = (df['price'] - df['mark_price']) * df['amount']

        abs_vega = df['vega_usd'].abs()
        df['edge_vol'] = np.where(abs_vega > 0, df['aggression_usd'] / abs_vega, np.nan)

        # Delta bucket: |delta| > 0.65 (deep ITM) and NaN deltas both fall
        # through to 'Unknown'.
        a = df['delta'].abs()
        is_call_side = df['delta'] > 0
        bucket_conds = [
            (a >= 0.35) & (a <= 0.65),                    # ATM
            is_call_side & (a >= 0.15) & (a < 0.35),      # 25D Call
            is_call_side & (a > 0.0) & (a < 0.15),        # 10D Call
            ~is_call_side & (a >= 0.15) & (a < 0.35),     # 25D Put
            ~is_call_side & (a > 0.0) & (a < 0.15),       # 10D Put
        ]
        bucket_choices = ['ATM', '25D Call', '10D Call', '25D Put', '10D Put']
        df['delta_bucket'] = np.select(bucket_conds, bucket_choices, default='Unknown')

        return df

    # ---------------------------------------------------------------------------
    # Statistics Tables
    # ---------------------------------------------------------------------------
    def create_expiry_table(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return pd.DataFrame()
    
        df['net_puts'] = np.where(df['option_type'] == 'P', df['amount'], 0)
        df['net_calls'] = np.where(df['option_type'] == 'C', df['amount'], 0)

        grouped = df.groupby('expiry').agg({
            'dollar_delta': 'sum',
            'dollar_gamma_1pct': 'sum',
            'dollar_vega': 'sum',
            'net_puts': 'sum',
            'net_calls': 'sum',
            'gross_notional': 'sum',
            'edge': 'sum'
        }).reset_index()

        grouped['Expiry'] = grouped['expiry'].dt.strftime('%d-%b-%Y')
        grouped = grouped.sort_values('expiry').rename(columns={
            'dollar_delta': 'Delta',
            'dollar_gamma_1pct': 'Gamma (1%)',
            'dollar_vega': 'Vega',
            'net_puts': 'Net Puts',
            'net_calls': 'Net Calls',
            'gross_notional': 'Gross Notional',
            'edge': 'Edge'
        })

        total_row = pd.DataFrame([{
            'Expiry': 'Total',
            'Delta': grouped['Delta'].sum(),
            'Gamma (1%)': grouped['Gamma (1%)'].sum(),
            'Vega': grouped['Vega'].sum(),
            'Net Puts': grouped['Net Puts'].sum(),
            'Net Calls': grouped['Net Calls'].sum(),
            'Gross Notional': grouped['Gross Notional'].sum(),
            'Edge': grouped['Edge'].sum()
        }])

        return pd.concat([grouped[['Expiry', 'Delta', 'Vega', 'Gamma (1%)', 'Net Puts', 'Net Calls', 'Gross Notional', 'Edge']], total_row], ignore_index=True)

    def style_statistics_table(df: pd.DataFrame):
        if df.empty: return df
        df_disp = df.copy()

        for col in ['Delta', 'Vega', 'Gamma (1%)', 'Edge']:
            if col in df_disp.columns:
                df_disp[col] = df_disp[col].apply(lambda x: f"${x:,.0f}" if pd.notna(x) else "$0")

        for col in ['Net Puts', 'Net Calls', 'Gross Notional']:
            if col in df_disp.columns:
                df_disp[col] = df_disp[col].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "0")

        def color_val(val):
            if isinstance(val, str) and ('$' in val or ',' in val):
                try:
                    num = float(val.replace('$', '').replace(',', ''))
                    return 'color: red' if num < 0 else 'color: green' if num > 0 else ''
                except Exception:
                    return ''
            return ''

        # Handle pandas >= 2.1.0 .map() deprecation safely
        styler = df_disp.style
        subset_cols = ['Delta', 'Vega', 'Gamma (1%)', 'Net Puts', 'Net Calls']
        subset_cols = [c for c in subset_cols if c in df_disp.columns]
    
        if hasattr(styler, 'map'):
            return styler.map(color_val, subset=subset_cols)
        else:
            return styler.applymap(color_val, subset=subset_cols)

    # ---------------------------------------------------------------------------
    # Plotting Functions (Deribit Style)
    # ---------------------------------------------------------------------------
    def plot_scatter_with_spot_and_dvol(data, hist_spot, dvol_series, current_spot, asset, marker_size):
        fig = go.Figure()
        if data.empty:
            fig.update_layout(title=f'{asset} Block Trades Over Time: No Data')
            fx_style.add_watermark(fig)
            fig = fx_style.apply_theme(fig)
            return fig

        df = data.copy()
        df['minute'] = df['timestamp'].dt.floor('min').dt.tz_localize(None)

        grouped = df.groupby(['minute', 'instrument_name', 'strike', 'expiry', 'option_type']).agg({
            'amount': 'sum',
            'price': 'mean',
            'mark_price': 'mean'
        }).reset_index()

        for direction in [1, -1]:
            for opt in ['C', 'P']:
                trades = grouped[(np.sign(grouped['amount']) == direction) & (grouped['option_type'] == opt)]
                if trades.empty: continue

                marker_symbol = 'square' if opt == 'P' else 'circle'
                color = 'green' if direction == 1 else 'red'

                hover_text = []
                for row in trades.itertuples():
                    pnl = (row.mark_price - row.price) * row.amount * (current_spot if asset in ['BTC', 'ETH'] else 1.0)
                    ts_str = row.minute.strftime('%Y-%m-%d %H:%M:%S') + ' SGT'
                    exp_str = row.expiry.strftime('%d%b%y').upper() if pd.notna(row.expiry) else '—'
                    hover_text.append(
                        f"Timestamp: {ts_str}<br>"
                        f"Strike: {row.strike:,.0f}<br>"
                        f"Expiry: {exp_str}<br>"
                        f"Amount: {row.amount:.1f}<br>"
                        f"Trade Price: {row.price:.4f}<br>"
                        f"Mark Price: {row.mark_price:.4f}<br>"
                        f"Current PnL: ${pnl:,.0f}"
                    )

                sizes = soft_cap_sizes(trades['amount'].abs() * marker_size)

                fig.add_trace(go.Scatter(
                    x=trades['minute'], y=trades['strike'], mode='markers',
                    marker=dict(size=sizes, color=color, symbol=marker_symbol, opacity=0.75, line=dict(width=1, color='white')),
                    text=hover_text, hoverinfo='text',
                    name=f'{"Buy" if direction == 1 else "Sell"} {opt}'
                ))

        # Historical Spot Price (yaxis2)
        if not hist_spot.empty:
            hist_ts = hist_spot['timestamp'].dt.tz_localize(None)
            fig.add_trace(go.Scatter(
                x=hist_ts, y=hist_spot['close'], mode='lines',
                name=f'{asset} Perpetual', line=dict(color=SECONDARY_COLOR, width=1.5),
                yaxis='y2'
            ))

        # DVOL Volatility Index (yaxis3)
        if not dvol_series.empty:
            dvol_ts = dvol_series.index.tz_localize(None)
            fig.add_trace(go.Scatter(
                x=dvol_ts, y=dvol_series.values, mode='lines',
                name='DVOL', line=dict(color='orange', width=1.5),
                yaxis='y3'
            ))

        layout = dict(
            title=f'{asset} Block Trades Over Time (Perp & DVOL)',
            xaxis_title='Timestamp (SGT)',
            yaxis_title='Option Strike',
            yaxis=dict(type='linear', autorange=True),
            yaxis2=dict(title=f'{asset} Perpetual', overlaying='y', side='right', showgrid=False, autorange=True),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=600,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        if not dvol_series.empty:
            layout['yaxis3'] = dict(title='DVOL', overlaying='y', side='right', position=0.95, showgrid=False, autorange=True)

        fig.update_layout(**layout)
        fx_style.add_watermark(fig)
        fig = fx_style.apply_theme(fig)
        return fig

    def plot_strike_vs_expiry(data, asset, size_multiplier=1.0):
        fig = go.Figure()
        if data.empty:
            fig.update_layout(title=f'{asset} Aggregated Trades by Expiry and Strike: No Data')
            return fig

        df = data.copy()
        df['expiry_str'] = df['expiry'].dt.strftime('%d%b%y').str.upper()
        df['premium_usd'] = df['abs_amount'] * df['price'] * df['index_price']

        agg = df.groupby(['strike', 'expiry', 'expiry_str', 'option_type']).agg(
            amount=('amount', 'sum'),
            abs_amount=('abs_amount', 'sum'),
            premium_usd=('premium_usd', 'sum')
        ).reset_index()

        agg['direction'] = np.where(agg['amount'] >= 0, 'Buy', 'Sell')
        # Marker size by contract count (|net amount|), same scale and soft cap as
        # the Block Trades Over Time scatter (size_multiplier = that chart's m_size).
        agg['scaled_size'] = soft_cap_sizes(agg['amount'].abs() * size_multiplier).clip(lower=4)

        expiry_order = agg[['expiry_str', 'expiry']].drop_duplicates().sort_values('expiry')
        category_order = expiry_order['expiry_str'].tolist()

        for direction, color in (('Buy', 'green'), ('Sell', 'red')):
            for opt, symbol in (('C', 'circle'), ('P', 'square')):
                sel = agg[(agg['direction'] == direction) & (agg['option_type'] == opt)]
                if sel.empty: continue

                hover_text = []
                for r in sel.itertuples():
                    hover_text.append(
                        f"Expiry: {r.expiry_str}<br>"
                        f"Strike: {r.strike:,.0f}<br>"
                        f"Type: {opt}<br>"
                        f"Direction: {direction}<br>"
                        f"Premium: ${r.premium_usd:,.0f}<br>"
                        f"Net Amount: {r.amount:,.1f}"
                    )

                fig.add_trace(go.Scatter(
                    x=sel['expiry_str'], y=sel['strike'], mode='markers',
                    marker=dict(
                        size=sel['scaled_size'], sizemode='diameter',
                        color=color, symbol=symbol, opacity=0.75, line=dict(width=1, color='white')
                    ),
                    text=hover_text, hoverinfo='text',
                    name=f'{direction} {opt}'
                ))

        min_strike = max(agg['strike'].min(), 1)
        max_strike = max(agg['strike'].max(), min_strike + 1)
        ticks = np.geomspace(min_strike, max_strike, 10)
        ticks = np.unique(np.round(ticks, 0))

        fig.update_layout(
            title=f'{asset} Aggregated Trades by Expiry and Strike',
            xaxis_title='Expiry Date', yaxis_title='Strike Price (Log Scale)',
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            xaxis=dict(type='category', categoryorder='array', categoryarray=category_order),
            yaxis=dict(type='log', tickvals=ticks, ticktext=[f'{t:,.0f}' for t in ticks],
                       ticks='outside', showline=True, linewidth=1, linecolor='black', mirror=True),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=500,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        fig = fx_style.apply_theme(fig)
        return fig

    def _square_heatmap_axes(pivot):
        """xaxis/yaxis kwargs that give every cell in a strike x expiry heatmap
        uniform spacing, regardless of the actual numeric gaps between strikes
        or calendar gaps between expiries.

        By default the strike axis is numeric/continuous, so Plotly spaces
        columns by actual price distance (a 5000-wide strike gap renders visibly
        narrower than a 20000-wide one), and the expiry axis - built from
        '%Y-%m-%d' strings - gets auto-detected as a date axis and spaces rows
        by actual calendar distance (a weekly expiry next to a quarterly one
        would render with very different row heights). Forcing both to
        `type='category'` makes every column/row exactly one unit wide/tall
        regardless of the real value gap.

        This used to also pin `scaleanchor='x'`/`scaleratio=1` on the y-axis to
        make cells literally square in pixels - but strikes routinely outnumber
        expiries several-fold (e.g. ~50 strike columns vs ~11 expiry rows), and
        forcing a 1:1 pixel ratio between them squeezed the expiry axis into a
        small fraction of the chart height. That left a blank gap above the
        squeezed rows and, worse, Plotly then auto-hid every other expiry label
        to keep them from overlapping in the cramped space - so several expiries
        looked missing even though they were in the data. Dropping the
        scaleanchor lets each axis use its own full extent instead, at the cost
        of cells no longer being pixel-perfect squares.
        """
        return (
            dict(title='Strike', type='category',
                 categoryorder='array', categoryarray=list(pivot.columns)),
            dict(title='Expiry', type='category',
                 categoryorder='array', categoryarray=list(pivot.index.strftime('%Y-%m-%d'))),
        )

    def plot_net_heatmap(data, asset):
        fig = go.Figure()
        if data.empty:
            fig.update_layout(title=f'{asset} Option Net Strike vs Expiry Heatmap: No Data')
            return fig

        heatmap_data = data.groupby(['strike', 'expiry']).agg({'amount': 'sum'}).reset_index()
        pivot = heatmap_data.pivot(index='expiry', columns='strike', values='amount').fillna(0)
        pivot = pivot.reindex(sorted(pivot.index), method='nearest')

        max_abs_val = np.max(np.abs(pivot.values)) or 1
        colorscale = [[0, 'red'], [0.5, 'white'], [1, 'green']]

        fig.add_trace(go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index.strftime('%Y-%m-%d'),
            colorscale=colorscale, zmin=-max_abs_val, zmax=max_abs_val,
            colorbar=dict(title='Net Contracts', bgcolor=BACKGROUND_COLOR, bordercolor=TEXT_COLOR, tickfont=dict(color=TEXT_COLOR)),
            hovertemplate='Strike: %{x}<br>Expiry: %{y}<br>Net Flow: %{z}<extra></extra>'
        ))
        xaxis, yaxis = _square_heatmap_axes(pivot)
        fig.update_layout(
            title=f'{asset} Option Strike vs Expiry Net Flow Heatmap',
            xaxis=xaxis, yaxis=yaxis,
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            height=400,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        fig = fx_style.apply_theme(fig)
        return fig

    def plot_gross_volume_heatmap(data, asset):
        fig = go.Figure()
        if data.empty:
            fig.update_layout(title=f'{asset} Volume Heatmap: No Data')
            return fig

        heatmap_data = data.groupby(['strike', 'expiry']).agg({'abs_amount': 'sum'}).reset_index()
        pivot = heatmap_data.pivot(index='expiry', columns='strike', values='abs_amount').fillna(0)
        pivot = pivot.reindex(sorted(pivot.index), method='nearest')

        max_val = np.max(pivot.values) or 1
        volume_colorscale = [[0.0, 'white'], [0.5, '#66b2ff'], [1.0, '#0000ff']]

        fig.add_trace(go.Heatmap(
            z=pivot.values, x=pivot.columns, y=pivot.index.strftime('%Y-%m-%d'),
            colorscale=volume_colorscale, zmin=0, zmax=max_val,
            colorbar=dict(title='Gross Contracts', bgcolor=BACKGROUND_COLOR, bordercolor=TEXT_COLOR, tickfont=dict(color=TEXT_COLOR)),
            hovertemplate='Strike: %{x}<br>Expiry: %{y}<br>Gross Volume: %{z}<extra></extra>'
        ))
        xaxis, yaxis = _square_heatmap_axes(pivot)
        fig.update_layout(
            title=f'{asset} Gross Volume Heatmap',
            xaxis=xaxis, yaxis=yaxis,
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            height=400,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        fig = fx_style.apply_theme(fig)
        return fig

    def plot_cumulative_flow(data, asset):
        fig = go.Figure()
        if data.empty:
            fig.update_layout(title=f'{asset} Cumulative Flow: No Data')
            return fig

        df = data.copy()
        df['minute'] = df['timestamp'].dt.floor('min')

        vol = df.groupby('minute')['abs_amount'].sum().cumsum().reset_index()
        buys = df[df['direction'] == 'buy'].groupby('minute')['abs_amount'].sum().cumsum().reset_index()
        sells = df[df['direction'] == 'sell'].groupby('minute')['abs_amount'].sum().cumsum().reset_index()
        calls = df[df['option_type'] == 'C'].groupby('minute')['abs_amount'].sum().cumsum().reset_index()
        puts = df[df['option_type'] == 'P'].groupby('minute')['abs_amount'].sum().cumsum().reset_index()

        fig.add_trace(go.Scatter(x=vol['minute'], y=vol['abs_amount'], mode='lines', line=dict(color=SECONDARY_COLOR, width=2), name='Total Volume'))
        fig.add_trace(go.Scatter(x=buys['minute'], y=buys['abs_amount'], mode='lines', line=dict(color='green'), name='Cumulative Buys'))
        fig.add_trace(go.Scatter(x=sells['minute'], y=sells['abs_amount'], mode='lines', line=dict(color='red'), name='Cumulative Sells'))
        fig.add_trace(go.Scatter(x=calls['minute'], y=calls['abs_amount'], mode='lines', line=dict(color='blue'), name='Cumulative Calls'))
        fig.add_trace(go.Scatter(x=puts['minute'], y=puts['abs_amount'], mode='lines', line=dict(color='purple'), name='Cumulative Puts'))

        fig.update_layout(
            title=f'{asset} Cumulative Volume Over Time',
            xaxis_title='Date (SGT)', yaxis_title='Contracts',
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400,
            margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        fig = fx_style.apply_theme(fig)
        return fig

    # ---------------------------------------------------------------------------
    # Flow Analytics (ported from heatmap_live_v3.py's HeatMap class - the
    # uploaded script was a BTC/ETH-only live Dash dashboard; these are its
    # chart-building methods #5-11, reworked to run on this page's already
    # per-asset (not just BTC/ETH) df_asset frame and column names, and to use
    # this page's own color constants/fx_style finishing instead of a Dash
    # theme dict. build_structures/build_flow_table_rows/build_stats_children
    # from that script are a data TABLE, not a chart, and are not ported here.
    # ---------------------------------------------------------------------------
    def _empty_flow_fig(title):
        fig = go.Figure()
        fig.update_layout(title=title, paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR,
                           font=dict(color=TEXT_COLOR), height=400, margin=dict(l=40, r=40, t=40, b=40))
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_iv_surface_by_tenor(data, asset, marker_size=1.0):
        """Traded IV vs Strike, colour-coded by tenor, with the volume-weighted
        average IV per strike drawn as a dotted curve per expiry."""
        if data.empty or 'iv' not in data.columns:
            return _empty_flow_fig(f'{asset} Traded IV Surface: No IV Data')

        filtered = data[(data['strike'] > 0) & data['iv'].notna() & (data['iv'] > 0)].dropna(subset=['expiry']).copy()
        if filtered.empty:
            return _empty_flow_fig(f'{asset} Traded IV Surface: No IV Data')

        filtered['_w'] = filtered['abs_amount']
        filtered['_ivw'] = filtered['iv'] * filtered['_w']

        fig = go.Figure()
        expiries = filtered[['expiry', 'expiry_str']].drop_duplicates().sort_values('expiry')
        n_expiries = len(expiries)
        if n_expiries > 1:
            color_scale = pcolors.sample_colorscale('Turbo', [i / (n_expiries - 1) for i in range(n_expiries)])
        else:
            color_scale = [pcolors.sample_colorscale('Turbo', [0.5])[0]]

        for i, (_, row) in enumerate(expiries.iterrows()):
            exp_date, exp_str = row['expiry'], row['expiry_str']
            exp_data = filtered[filtered['expiry'] == exp_date]
            color = color_scale[i]

            sums = exp_data.groupby('strike')[['_ivw', '_w']].sum()
            line_data = (sums['_ivw'] / sums['_w']).rename('vwap_iv').reset_index().sort_values('strike')
            if len(line_data) > 1:
                fig.add_trace(go.Scatter(
                    x=line_data['strike'], y=line_data['vwap_iv'], mode='lines',
                    line=dict(color=color, width=2, dash='dot'), opacity=0.6, hoverinfo='skip',
                    showlegend=False, legendgroup=exp_str, name=f'{exp_str} Curve'
                ))

            buys = exp_data[exp_data['direction_str'] == 'Buy']
            if not buys.empty:
                b_sizes = (buys['abs_amount'] * marker_size * 8).clip(upper=MARKER_SIZE_CAP)
                fig.add_trace(go.Scatter(
                    x=buys['strike'], y=buys['iv'], mode='markers',
                    marker=dict(size=b_sizes, color=color, symbol='triangle-up', opacity=0.8, line=dict(width=1, color='white')),
                    text=[f"Buy {r.option_type}<br>Expiry: {exp_str}<br>Strike: {r.strike:,.0f}<br>"
                          f"Vol: {abs(r.amount):.1f}<br>IV: {r.iv:.1f}%" for r in buys.itertuples()],
                    hoverinfo='text', name=f'{exp_str} (Buy)', legendgroup=exp_str
                ))

            sells = exp_data[exp_data['direction_str'] == 'Sell']
            if not sells.empty:
                s_sizes = (sells['abs_amount'] * marker_size * 8).clip(upper=MARKER_SIZE_CAP)
                fig.add_trace(go.Scatter(
                    x=sells['strike'], y=sells['iv'], mode='markers',
                    marker=dict(size=s_sizes, color=color, symbol='triangle-down', opacity=0.8, line=dict(width=1, color='white')),
                    text=[f"Sell {r.option_type}<br>Expiry: {exp_str}<br>Strike: {r.strike:,.0f}<br>"
                          f"Vol: {abs(r.amount):.1f}<br>IV: {r.iv:.1f}%" for r in sells.itertuples()],
                    hoverinfo='text', name=f'{exp_str} (Sell)', legendgroup=exp_str,
                    showlegend=buys.empty
                ))

        fig.update_layout(
            title=f'{asset} Traded IV Surface (Coloured by Tenor)',
            xaxis_title='Strike (Log Scale)', yaxis_title='Implied Volatility (%)',
            xaxis=dict(type='log'), yaxis=dict(autorange=True),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(x=1.02, y=1, bordercolor='rgba(0,0,0,0.2)', borderwidth=1),
            height=400, margin=dict(l=40, r=120, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_term_structure_flow(data, asset):
        """Total traded volume (calls vs. puts) stacked by expiry."""
        if data.empty:
            return _empty_flow_fig(f'{asset} Term Structure Flow: No Data')

        filtered = data.dropna(subset=['expiry']).copy()
        if filtered.empty:
            return _empty_flow_fig(f'{asset} Term Structure Flow: No Data')

        agg = filtered.groupby(['expiry', 'expiry_str', 'option_type'])['abs_amount'].sum().reset_index().sort_values('expiry')

        fig = go.Figure()
        for opt_type, color, name in [('C', 'blue', 'Calls'), ('P', 'purple', 'Puts')]:
            subset = agg[agg['option_type'] == opt_type]
            if not subset.empty:
                fig.add_trace(go.Bar(x=subset['expiry_str'], y=subset['abs_amount'], name=name, marker_color=color))

        fig.update_layout(
            title=f'{asset} Term Structure Flow (Total Traded Volume)',
            xaxis_title='Expiry', yaxis_title='Absolute Volume', barmode='stack',
            xaxis=dict(categoryorder='array', categoryarray=agg['expiry_str'].unique()),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_put_call_ratio_and_cumulative(data, asset):
        """Cumulative call/put volume with the running put/call ratio on a
        secondary axis."""
        if data.empty:
            return _empty_flow_fig(f'{asset} Flow & Put/Call Ratio: No Data')

        df = data.copy()
        df['call_vol'] = np.where(df['option_type'] == 'C', df['abs_amount'], 0)
        df['put_vol'] = np.where(df['option_type'] == 'P', df['abs_amount'], 0)

        grouped = df.groupby('minute')[['abs_amount', 'call_vol', 'put_vol']].sum().reset_index()
        grouped['cum_calls'] = grouped['call_vol'].cumsum()
        grouped['cum_puts'] = grouped['put_vol'].cumsum()
        grouped['pc_ratio'] = np.where(grouped['cum_calls'] > 0, grouped['cum_puts'] / grouped['cum_calls'], 0)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=grouped['minute'], y=grouped['cum_calls'], mode='lines', line=dict(color='blue'), name='Cumul. Calls'))
        fig.add_trace(go.Scatter(x=grouped['minute'], y=grouped['cum_puts'], mode='lines', line=dict(color='purple'), name='Cumul. Puts'))
        fig.add_trace(go.Scatter(x=grouped['minute'], y=grouped['pc_ratio'], mode='lines', line=dict(color='#CC9900', dash='dot'), name='Put/Call Ratio', yaxis='y2'))

        fig.update_layout(
            title=f'{asset} Flow & Put/Call Ratio',
            xaxis_title='Time (SGT)', yaxis_title='Cumulative Volume',
            yaxis2=dict(title='Put/Call Ratio', overlaying='y', side='right', range=[0, max(3, grouped['pc_ratio'].max() * 1.2)]),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_delta_term_structure(data, asset):
        """Volume-weighted traded IV by delta bucket (ATM/25D/10D calls & puts),
        across expiries."""
        if data.empty or 'delta_bucket' not in data.columns:
            return _empty_flow_fig(f'{asset} Traded Term Structure by Delta: No Data')

        filtered = data.dropna(subset=['iv', 'expiry', 'delta_bucket']).copy()
        filtered = filtered[(filtered['delta_bucket'] != 'Unknown') & (filtered['iv'] > 0)]
        if filtered.empty:
            return _empty_flow_fig(f'{asset} Traded Term Structure by Delta: No Data')

        filtered['_w'] = filtered['abs_amount']
        filtered['_ivw'] = filtered['iv'] * filtered['_w']
        agg = filtered.groupby(['expiry', 'expiry_str', 'delta_bucket'])[['_ivw', '_w']].sum().reset_index()
        agg['vwap_iv'] = agg['_ivw'] / agg['_w']
        agg = agg.sort_values('expiry')

        styles = {
            '10D Call': {'color': '#33CCFF', 'dash': 'dot'},
            '25D Call': {'color': '#3366FF', 'dash': 'dash'},
            'ATM': {'color': '#CC9900', 'dash': 'solid'},
            '25D Put': {'color': '#CC66FF', 'dash': 'dash'},
            '10D Put': {'color': '#9933FF', 'dash': 'dot'},
        }
        expiries = agg['expiry_str'].unique()

        fig = go.Figure()
        for bucket, style in styles.items():
            bucket_data = agg[agg['delta_bucket'] == bucket]
            if not bucket_data.empty:
                fig.add_trace(go.Scatter(
                    x=bucket_data['expiry_str'], y=bucket_data['vwap_iv'], mode='lines+markers',
                    line=dict(color=style['color'], width=2, dash=style['dash']),
                    marker=dict(size=8, color=style['color']), name=bucket
                ))

        fig.update_layout(
            title=f'{asset} Traded Term Structure by Delta',
            xaxis_title='Expiry Date', yaxis_title='VWAP Implied Volatility (%)',
            xaxis=dict(categoryorder='array', categoryarray=expiries), yaxis=dict(autorange=True),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(x=1.02, y=1, bordercolor='rgba(0,0,0,0.2)', borderwidth=1),
            height=400, margin=dict(l=40, r=120, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_net_vega_by_expiry(data, asset):
        """Net (signed, buy +/sell -) vega flow, stacked calls vs. puts, by
        expiry."""
        if data.empty or 'vega_usd' not in data.columns:
            return _empty_flow_fig(f'{asset} Net Vega Flow by Expiry: No Data')

        f = data.dropna(subset=['expiry'])
        f = f[f['vega_usd'].notna()]
        if f.empty:
            return _empty_flow_fig(f'{asset} Net Vega Flow by Expiry: No Data')

        agg = f.groupby(['expiry', 'expiry_str', 'option_type'], as_index=False).agg(
            vega=('vega_usd', 'sum'), contracts=('abs_amount', 'sum'))
        order = agg[['expiry', 'expiry_str']].drop_duplicates().sort_values('expiry')['expiry_str'].tolist()

        fig = go.Figure()
        for opt, color, name in [('C', 'blue', 'Calls'), ('P', 'purple', 'Puts')]:
            sub = agg[agg['option_type'] == opt]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                x=sub['expiry_str'], y=sub['vega'], name=name, marker_color=color,
                customdata=sub['contracts'],
                hovertemplate='%{x}<br>Net vega: $%{y:,.0f}<br>Contracts: %{customdata:,.0f}<extra>' + name + '</extra>'
            ))
        fig.add_hline(y=0, line_color='rgba(0,0,0,0.3)')
        fig.update_layout(
            title=f'{asset} Net Vega Flow by Expiry (buy +, sell -)', barmode='relative',
            xaxis=dict(title='Expiry', categoryorder='array', categoryarray=order),
            yaxis=dict(title='Net Vega (USD)', tickprefix='$', tickformat='~s'),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_net_positioning_by_strike(data, asset, current_spot=0.0):
        """Net vega by strike for the session, with a marker at the strike
        nearest current spot."""
        if data.empty or 'vega_usd' not in data.columns:
            return _empty_flow_fig(f'{asset} Net Vega by Strike: No Data')

        f = data[data['strike'] > 0]
        f = f[f['vega_usd'].notna()]
        if f.empty:
            return _empty_flow_fig(f'{asset} Net Vega by Strike: No Data')

        agg = f.groupby(['strike', 'option_type'], as_index=False).agg(
            vega=('vega_usd', 'sum'), net_contracts=('amount', 'sum'), gross=('abs_amount', 'sum'))
        cat = sorted(agg['strike'].unique())

        fig = go.Figure()
        for opt, color, name in [('C', 'blue', 'Calls'), ('P', 'purple', 'Puts')]:
            sub = agg[agg['option_type'] == opt]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                x=sub['strike'], y=sub['vega'], name=name, marker_color=color,
                customdata=np.stack([sub['net_contracts'], sub['gross']], axis=-1),
                hovertemplate=('Strike %{x}<br>Net vega: $%{y:,.0f}<br>Net contracts: %{customdata[0]:,.1f}'
                               '<br>Gross contracts: %{customdata[1]:,.1f}<extra>' + name + '</extra>')
            ))
        fig.add_hline(y=0, line_color='rgba(0,0,0,0.3)')
        if current_spot and current_spot > 0 and cat:
            nearest = min(cat, key=lambda k: abs(k - current_spot))
            # Plotly's add_vline mishandles a category axis whose categories are
            # themselves numbers (plotly.py#3013): given a raw strike value like
            # 71000, it's read as a literal x-position rather than a category
            # lookup, which blows the axis range out to ~71000 while the bars
            # actually sit at category *index* positions 0..len(cat)-1 -
            # squashing every bar into an invisible sliver near the origin.
            # Passing the category's index instead keeps the vline on the same
            # index-based scale the bars are drawn on.
            fig.add_vline(x=cat.index(nearest), line_dash='dot', line_color='rgba(0,0,0,0.6)',
                          annotation_text='spot', annotation_font=dict(color=TEXT_COLOR, size=10))
        fig.update_layout(
            title=f'{asset} Net Vega by Strike (session, buy +, sell -)', barmode='relative',
            xaxis=dict(title='Strike', type='category', categoryorder='array', categoryarray=cat),
            yaxis=dict(title='Net Vega (USD)', tickprefix='$', tickformat='~s'),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_net_vega_by_expiry_weighted(data, asset):
        """Same as plot_net_vega_by_expiry, but vega is weighted to a 30-day
        tenor (vega * sqrt(30d / days-to-expiry), see vega_usd_30d in
        compute_vectorized_greeks) so expiries can be compared on an equal
        footing instead of raw vega making far-dated expiries look dominant
        just because vega grows with sqrt(T)."""
        if data.empty or 'vega_usd_30d' not in data.columns:
            return _empty_flow_fig(f'{asset} Weighted Vega Flow by Expiry: No Data')

        f = data.dropna(subset=['expiry'])
        f = f[f['vega_usd_30d'].notna()]
        if f.empty:
            return _empty_flow_fig(f'{asset} Weighted Vega Flow by Expiry: No Data')

        agg = f.groupby(['expiry', 'expiry_str', 'option_type'], as_index=False).agg(
            vega=('vega_usd_30d', 'sum'), contracts=('abs_amount', 'sum'))
        order = agg[['expiry', 'expiry_str']].drop_duplicates().sort_values('expiry')['expiry_str'].tolist()

        fig = go.Figure()
        for opt, color, name in [('C', 'blue', 'Calls'), ('P', 'purple', 'Puts')]:
            sub = agg[agg['option_type'] == opt]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                x=sub['expiry_str'], y=sub['vega'], name=name, marker_color=color,
                customdata=sub['contracts'],
                hovertemplate='%{x}<br>30d-weighted vega: $%{y:,.0f}<br>Contracts: %{customdata:,.0f}<extra>' + name + '</extra>'
            ))
        fig.add_hline(y=0, line_color='rgba(0,0,0,0.3)')
        fig.update_layout(
            title=f'{asset} Weighted Vega Flow by Expiry (30d-equiv, buy +, sell -)', barmode='relative',
            xaxis=dict(title='Expiry', categoryorder='array', categoryarray=order),
            yaxis=dict(title='30d-Weighted Vega (USD)', tickprefix='$', tickformat='~s'),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    def plot_net_positioning_by_strike_weighted(data, asset, current_spot=0.0):
        """Same as plot_net_positioning_by_strike, but vega is weighted to a
        30-day tenor - see plot_net_vega_by_expiry_weighted's docstring."""
        if data.empty or 'vega_usd_30d' not in data.columns:
            return _empty_flow_fig(f'{asset} Weighted Vega by Strike: No Data')

        f = data[data['strike'] > 0]
        f = f[f['vega_usd_30d'].notna()]
        if f.empty:
            return _empty_flow_fig(f'{asset} Weighted Vega by Strike: No Data')

        agg = f.groupby(['strike', 'option_type'], as_index=False).agg(
            vega=('vega_usd_30d', 'sum'), net_contracts=('amount', 'sum'), gross=('abs_amount', 'sum'))
        cat = sorted(agg['strike'].unique())

        fig = go.Figure()
        for opt, color, name in [('C', 'blue', 'Calls'), ('P', 'purple', 'Puts')]:
            sub = agg[agg['option_type'] == opt]
            if sub.empty:
                continue
            fig.add_trace(go.Bar(
                x=sub['strike'], y=sub['vega'], name=name, marker_color=color,
                customdata=np.stack([sub['net_contracts'], sub['gross']], axis=-1),
                hovertemplate=('Strike %{x}<br>30d-weighted vega: $%{y:,.0f}<br>Net contracts: %{customdata[0]:,.1f}'
                               '<br>Gross contracts: %{customdata[1]:,.1f}<extra>' + name + '</extra>')
            ))
        fig.add_hline(y=0, line_color='rgba(0,0,0,0.3)')
        if current_spot and current_spot > 0 and cat:
            nearest = min(cat, key=lambda k: abs(k - current_spot))
            # Same numeric-category add_vline pitfall as
            # plot_net_positioning_by_strike (plotly.py#3013) - pass the
            # category index, not the raw strike value.
            fig.add_vline(x=cat.index(nearest), line_dash='dot', line_color='rgba(0,0,0,0.6)',
                          annotation_text='spot', annotation_font=dict(color=TEXT_COLOR, size=10))
        fig.update_layout(
            title=f'{asset} Weighted Vega by Strike (30d-equiv, session, buy +, sell -)', barmode='relative',
            xaxis=dict(title='Strike', type='category', categoryorder='array', categoryarray=cat),
            yaxis=dict(title='30d-Weighted Vega (USD)', tickprefix='$', tickformat='~s'),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    # Tenor buckets for plot_cumulative_aggression, by calendar days to expiry.
    # Edges are contiguous (each bucket starts where the previous ends).
    TENOR_BUCKET_EDGES = [0, 7, 30, 90, 365, float('inf')]
    TENOR_BUCKET_LABELS = ['0d-1w', '1w-1m', '1m-3m', '3m-1y', '1y+']

    def plot_cumulative_aggression(data, asset):
        """Cumulative premium paid through mark (>0 = takers paying up): total
        plus 5 tenor buckets (by days-to-expiry, not individual expiries)."""
        if data.empty or 'aggression_usd' not in data.columns:
            return _empty_flow_fig(f'{asset} Aggression: No Data')

        f = data[data['aggression_usd'].notna()].copy()
        if f.empty:
            return _empty_flow_fig(f'{asset} Aggression: No Data')

        total = f.groupby('minute')['aggression_usd'].sum().cumsum()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=total.index, y=total.values, mode='lines', line=dict(color=TEXT_COLOR, width=2), name='Total'))

        days_to_expiry = f['tte'] * 365.25
        f['tenor_bucket'] = pd.cut(days_to_expiry, bins=TENOR_BUCKET_EDGES, labels=TENOR_BUCKET_LABELS, right=False)

        present = [b for b in TENOR_BUCKET_LABELS if (f['tenor_bucket'] == b).any()]
        colors = pcolors.sample_colorscale('Turbo', [i / max(len(TENOR_BUCKET_LABELS) - 1, 1) for i in range(len(TENOR_BUCKET_LABELS))])
        color_by_label = dict(zip(TENOR_BUCKET_LABELS, colors))
        for b in present:
            s = f[f['tenor_bucket'] == b].groupby('minute')['aggression_usd'].sum().cumsum()
            fig.add_trace(go.Scatter(x=s.index, y=s.values, mode='lines', line=dict(color=color_by_label[b], width=1.5), name=b))

        fig.add_hline(y=0, line_color='rgba(0,0,0,0.3)')
        fig.update_layout(
            title=f'{asset} Aggression - Cumulative Premium Through Mark (>0 = takers paying up)',
            xaxis_title='Time (SGT)', yaxis=dict(title='Cum. $ through mark', tickprefix='$', tickformat='~s'),
            paper_bgcolor=BACKGROUND_COLOR, plot_bgcolor=BACKGROUND_COLOR, font=dict(color=TEXT_COLOR),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            height=400, margin=dict(l=40, r=40, t=40, b=40)
        )
        fig.add_annotation(
            text='Total = all expiries. Lines = tenor buckets by days-to-expiry (0d-1w, 1w-1m, 1m-3m, 3m-1y, 1y+).',
            xref='paper', yref='paper', x=0.5, y=-0.18, showarrow=False,
            font=dict(size=10, color='rgba(128,128,128,0.9)')
        )
        fx_style.add_watermark(fig)
        return fx_style.apply_theme(fig)

    # ---------------------------------------------------------------------------
    # Telegram Sending (same rendering path as pages/01_MCM_Bot.py's
    # send_result_to_telegram, adapted for this page's plain chart set - no
    # tables here, so it's just "render each figure to PNG, sanitize its title
    # into a caption, send")
    # ---------------------------------------------------------------------------
    # caption_from_title imported from lib.telegram_caption

    def _render_png_with_reason(fig):
        """Render one themed figure to PNG bytes via kaleido - same call as
        fx_style.fig_to_png, but also returns the underlying exception text on
        failure. fx_style.fig_to_png only prints that text to stdout (visible
        in Streamlit Cloud's Manage app -> Logs), so a render failure here
        would otherwise show only a generic "failed to render" with no way to
        tell why (missing Chromium, a timeout, an unsupported layout property)
        without leaving the app. Surfacing it directly in the failure reason
        saves that round trip."""
        try:
            png = fig.to_image(format="png", width=1200, height=800)
            fx_style.record_kaleido_render()
            return png, None
        except Exception as e:
            return None, str(e)

    def _send_chart_to_telegram(fig, caption_base: str):
        """Render one chart (light theme, matching 01_MCM_Bot.py's Telegram
        rendering) and send it. Retries the render once, same as
        01_MCM_Bot.py's send_result_to_telegram, in case of a transient
        kaleido hiccup. Returns (ok, failure_reason_or_None); the reason
        marks whether the failure was at render (kaleido) or send (Telegram)
        stage, since those point at different root causes."""
        if fig is None:
            return False, f"{caption_base}: no chart to send"
        title_obj = getattr(getattr(fig, "layout", None), "title", None)
        title_text = getattr(title_obj, "text", None) if title_obj else None
        caption = caption_from_title(title_text, caption_base)

        themed = fx_style.apply_theme(fig, "light")
        png, err = _render_png_with_reason(themed)
        if png is None:
            png, err = _render_png_with_reason(themed)
        if png is None:
            detail = f" ({err})" if err else ""
            return False, f"{caption_base}: failed to **render**{detail}"
        if telegram.send_photo(png, caption):
            return True, None
        return False, f"{caption_base}: failed to **send**"

    def _send_many_to_telegram(fig_label_pairs: list, label: str) -> tuple[int, list]:
        """Send a batch of (clean_asset_name, fig) pairs to Telegram with a
        progress bar and a success/failure summary - shared by the toolbar's
        per-asset, BTC+ETH, and All buttons so there's one code path instead
        of three copies (mirrors 01_MCM_Bot.py's _send_to_telegram)."""
        if not fig_label_pairs:
            st.warning(f"Nothing to send for {label}.")
            return 0, []
        total_sent = total_failed = 0
        all_reasons: list = []
        progress = st.progress(0.0) if len(fig_label_pairs) > 1 else None
        try:
            with st.spinner(f"Sending {label} to Telegram..."):
                for i, (clean_name, fig) in enumerate(fig_label_pairs, start=1):
                    ok, reason = _send_chart_to_telegram(fig, f"{clean_name} block trades")
                    if ok:
                        total_sent += 1
                    else:
                        total_failed += 1
                        if reason:
                            all_reasons.append(reason)
                    if progress:
                        progress.progress(i / len(fig_label_pairs))
        finally:
            blast.release_image_engine()
            if progress:
                progress.empty()
        if total_sent:
            st.success(f"Sent {total_sent} chart(s) to Telegram."
                       + (f" ({total_failed} failed — see detail below.)" if total_failed else ""))
        else:
            st.error("Failed to send charts to Telegram.")
        if all_reasons:
            n_render = sum(1 for r in all_reasons if "render" in r)
            n_send = sum(1 for r in all_reasons if "send" in r)
            with st.expander(f"⚠️ {len(all_reasons)} chart(s) had trouble — "
                             f"{n_render} failed to render, {n_send} failed to send. Click for detail."):
                st.caption(
                    "**Render** failures happen before Telegram is ever contacted "
                    "(the chart image itself couldn't be built — usually kaleido; "
                    "the text in parentheses is the underlying error). **Send** "
                    "failures mean the image rendered fine but Telegram rejected "
                    "or didn't receive it.")
                for r in all_reasons:
                    st.markdown(f"- {r}")
        return total_sent, all_reasons

    # ---------------------------------------------------------------------------
    # Data Pipeline & Tab Rendering
    # ---------------------------------------------------------------------------
    asset_data_dict = {}
    hist_spot_dict = {}
    dvol_dict = {}
    spot_dict = {}

    with st.spinner("Fetching Block Trades, Spot, and DVOL data..."):
        # Previously this looped over the 7 assets sequentially, issuing 4 blocking
        # HTTP calls per asset (spot, trades, perp candles, DVOL) one after another
        # - ~26 serial round-trips (5 of the "trades" calls were also fetching the
        # exact same USDC currency feed redundantly, see fetch_public_trades).
        # That serial waterfall is what made the page slow to load, and long
        # enough that a rate-limited or timed-out call late in the sequence
        # (e.g. a later asset's perp price) would silently come back empty with
        # no retry - which is what could make the perp line look "missing" on a
        # chart even though the plotting code for it is correct.
        # Fetching every asset/currency concurrently cuts wall-clock time down to
        # roughly the slowest single call instead of the sum of all of them, and
        # the retry/backoff in lib.deribit._request makes each call more likely
        # to actually succeed.
        unique_currencies = sorted(set(CURRENCY_MAP.get(a, a) for a in ASSETS))

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
            spot_futures = {executor.submit(get_current_spot, a): a for a in ASSETS}
            trades_futures = {
                executor.submit(fetch_trades_by_currency, c, start_datetime_utc): c
                for c in unique_currencies
            }
            hist_futures = {
                executor.submit(fetch_historical_spot, a, start_datetime_utc): a
                for a in ASSETS
            }
            dvol_futures = {
                executor.submit(fetch_dvol, a, start_datetime_utc): a for a in ASSETS
            }

            for fut in concurrent.futures.as_completed(spot_futures):
                spot_dict[spot_futures[fut]] = fut.result()

            currency_trades = {}
            for fut in concurrent.futures.as_completed(trades_futures):
                currency_trades[trades_futures[fut]] = fut.result()

            for fut in concurrent.futures.as_completed(hist_futures):
                hist_spot_dict[hist_futures[fut]] = fut.result()

            for fut in concurrent.futures.as_completed(dvol_futures):
                dvol_dict[dvol_futures[fut]] = fut.result()

        for asset in ASSETS:
            spot = spot_dict[asset]
            raw_trades = currency_trades.get(CURRENCY_MAP.get(asset, asset), pd.DataFrame())
            if not raw_trades.empty and "_USDC" in asset and "instrument_name" in raw_trades.columns:
                raw_trades = raw_trades[raw_trades['instrument_name'].str.startswith(f"{asset}-")].copy()

            if not raw_trades.empty:
                filtered = raw_trades[raw_trades['abs_amount'] >= min_sizes[asset]].copy()
                filtered['index_price'] = spot
                filtered = compute_vectorized_greeks(filtered, spot, asset)
                asset_data_dict[asset] = filtered
            else:
                asset_data_dict[asset] = pd.DataFrame()

    # Summary Top Metrics
    m_cols = st.columns(len(ASSETS))
    for idx, asset in enumerate(ASSETS):
        clean = asset.replace('_USDC', '')
        cnt = len(asset_data_dict[asset])
        vol = asset_data_dict[asset]['abs_amount'].sum() if cnt > 0 else 0
        m_cols[idx].metric(f"{clean} Blocks", f"{cnt}", f"{vol:,.0f} ctrs")

    with _tape_lock:
        _taped = dict(_tape_used)
    if _taped:
        _rec_at = min(_taped.values()).tz_convert(SGT)
        _lag = max(0, int((datetime.now(SGT) - _rec_at.to_pydatetime()).total_seconds() // 60))
        st.warning(
            f"Live Deribit data is not reachable from this app's server, so the trades below come from the "
            f"GitHub recorder's copy of real Deribit trades, recorded {_rec_at:%d %b %H:%M} SGT "
            f"(about {_lag} min ago; it updates every 15 minutes). Spot, perp and DVOL lines use the "
            f"recorder's snapshots or free spot candles where Deribit is blocked.")

    if not _taped:
        _src = deribit_relay.source_label()
        if _src:
            st.caption(f"Data source: {_src}.")

    # Remaining listed underlyings (BTC/ETH-USDC, TRX-USDC): headline only, same size-threshold rule.
    _usdc_raw = currency_trades.get('USDC', pd.DataFrame())
    _extra_cols = st.columns(len(extra_min_sizes))
    for _col, (_a, _ms) in zip(_extra_cols, extra_min_sizes.items()):
        _sub = (_usdc_raw[_usdc_raw['instrument_name'].str.startswith(f"{_a}-") & (_usdc_raw['abs_amount'] >= _ms)]
                if not _usdc_raw.empty and 'instrument_name' in _usdc_raw.columns else pd.DataFrame())
        _vol = _sub['abs_amount'].sum() if len(_sub) else 0
        _col.metric(f"{_a.replace('_USDC', ' (USDC)')} Blocks", f"{len(_sub)}", f"{_vol:,.0f} ctrs")

    # ---------------------------------------------------------------------------
    # Send to Telegram — one button per asset, a BTC+ETH combo, plus "All",
    # matching pages/01_MCM_Bot.py's toolbar (send just one asset, a pair, or
    # everything) instead of a single all-or-nothing send. Clicks are captured
    # here, but the actual sending happens after the tab loop below, once
    # asset_figs_dict is fully populated with every asset's charts.
    # ---------------------------------------------------------------------------
    CHARTS_PER_ASSET = 14  # 5 original + 9 Flow Analytics - keep in sync with asset_figs_dict below

    _tg_configured = telegram.is_configured()
    send_asset_clicked = {}
    _BTC_ETH = [a for a in ASSETS if a in ("BTC", "ETH")]
    with _tg_box:
        st.caption("Send charts to Telegram (as images):")
        for _a in ASSETS:
            _clean = _a.replace('_USDC', '')
            send_asset_clicked[_a] = st.button(
                f"🖼️ {_clean}", key=f"tg_send_{_a}", width="stretch",
                disabled=not _tg_configured,
                help=f"Send {_clean}'s {CHARTS_PER_ASSET} charts to Telegram as images.")
        send_btc_eth_clicked = st.button(
            "🖼️ BTC+ETH", key="tg_send_btc_eth", width="stretch",
            disabled=not _tg_configured or not _BTC_ETH,
            help=f"Send BTC and ETH's charts to Telegram ({CHARTS_PER_ASSET * 2} charts).")
        send_all_clicked = st.button(
            "📤 All", key="tg_send_all", width="stretch",
            disabled=not _tg_configured,
            help=f"Send every asset's charts to Telegram ({CHARTS_PER_ASSET * len(ASSETS)} charts total).")

    # Tabs
    tab_names = [f"📈 {a.replace('_USDC', '')}" for a in ASSETS] + ["📊 ALL (2x2 Grid)", "📋 Block Trade Statistics"]
    tabs = st.tabs(tab_names)

    def get_asset_multipliers(asset):
        if asset == 'BTC': return 0.15, 1.0
        if asset == 'ETH': return 0.5/15, 1.0/15
        if 'SOL' in asset: return 0.5/150, 1.0/150
        if 'XRP' in asset: return 0.5/1500, 1.0/1500
        if 'AVAX' in asset: return 0.5/150, 1.0/150
        if 'HYPE' in asset: return 0.5/150, 1.0/150
        return 0.5/150, 1.0/150

    # ---------------------------------------------------------------------------
    # Render Individual Asset Tabs
    # ---------------------------------------------------------------------------
    asset_figs_dict = {}  # asset -> list of figs, built once here and reused by
                           # both st.plotly_chart (on-screen) and the Telegram
                           # send buttons below, instead of re-computing them.

    for idx, asset in enumerate(ASSETS):
        clean_name = asset.replace('_USDC', '')
        with tabs[idx]:
            st.markdown(f'<div class="asset-header">{clean_name} Option Block Flow Analysis</div>', unsafe_allow_html=True)

            df_asset = asset_data_dict[asset]
            hist_spot = hist_spot_dict[asset]
            dvol_s = dvol_dict[asset]
            spot_px = spot_dict[asset]

            m_size, s_mult = get_asset_multipliers(asset)

            fig_scatter = plot_scatter_with_spot_and_dvol(df_asset, hist_spot, dvol_s, spot_px, clean_name, m_size)
            fig_strike_expiry = plot_strike_vs_expiry(df_asset, clean_name, m_size)
            fig_net_heatmap = plot_net_heatmap(df_asset, clean_name)
            fig_gross_volume = plot_gross_volume_heatmap(df_asset, clean_name)
            fig_cumulative = plot_cumulative_flow(df_asset, clean_name)

            # Flow Analytics (ported from heatmap_live_v3.py) - 7 additional charts.
            fig_iv_surface = plot_iv_surface_by_tenor(df_asset, clean_name, m_size)
            fig_term_flow = plot_term_structure_flow(df_asset, clean_name)
            fig_pc_ratio = plot_put_call_ratio_and_cumulative(df_asset, clean_name)
            fig_delta_term = plot_delta_term_structure(df_asset, clean_name)
            fig_vega_expiry = plot_net_vega_by_expiry(df_asset, clean_name)
            fig_vega_strike = plot_net_positioning_by_strike(df_asset, clean_name, spot_px)
            fig_vega_expiry_weighted = plot_net_vega_by_expiry_weighted(df_asset, clean_name)
            fig_vega_strike_weighted = plot_net_positioning_by_strike_weighted(df_asset, clean_name, spot_px)
            fig_aggression = plot_cumulative_aggression(df_asset, clean_name)

            asset_figs_dict[asset] = [
                fig_scatter, fig_strike_expiry, fig_net_heatmap, fig_gross_volume, fig_cumulative,
                fig_iv_surface, fig_term_flow, fig_pc_ratio, fig_delta_term,
                fig_vega_expiry, fig_vega_strike, fig_vega_expiry_weighted, fig_vega_strike_weighted,
                fig_aggression,
            ]

            # 1. Scatter with Spot & DVOL
            st.plotly_chart(fig_scatter, width="stretch", key=f"tab_scatter_{asset}")

            # 2. Strike vs Expiry
            st.plotly_chart(fig_strike_expiry, width="stretch", key=f"tab_strike_expiry_{asset}")

            # 3. Heatmaps Side-by-Side (equal-width columns, so both boxes match)
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(fig_net_heatmap, width="stretch", key=f"tab_net_heatmap_{asset}")
            with col2:
                st.plotly_chart(fig_gross_volume, width="stretch", key=f"tab_gross_volume_{asset}")

            # 4. Cumulative Flow (moved out of the heatmap row so both heatmaps
            # above are equal-sized boxes instead of one being paired with this
            # chart at half width and the other sitting full-width alone)
            st.plotly_chart(fig_cumulative, width="stretch", key=f"tab_cumulative_{asset}")

            # 5. Flow Analytics - IV surface and delta term structure both carry
            # a wide right-side legend, so they get their own full-width rows;
            # the rest pair up in equal-width columns.
            st.divider()
            st.subheader(f"{clean_name} Flow Analytics")
            st.plotly_chart(fig_iv_surface, width="stretch", key=f"tab_iv_surface_{asset}")

            col3, col4 = st.columns(2)
            with col3:
                st.plotly_chart(fig_term_flow, width="stretch", key=f"tab_term_flow_{asset}")
            with col4:
                st.plotly_chart(fig_pc_ratio, width="stretch", key=f"tab_pc_ratio_{asset}")

            st.plotly_chart(fig_delta_term, width="stretch", key=f"tab_delta_term_{asset}")

            col5, col6 = st.columns(2)
            with col5:
                st.plotly_chart(fig_vega_expiry, width="stretch", key=f"tab_vega_expiry_{asset}")
            with col6:
                st.plotly_chart(fig_vega_strike, width="stretch", key=f"tab_vega_strike_{asset}")

            col7, col8 = st.columns(2)
            with col7:
                st.plotly_chart(fig_vega_expiry_weighted, width="stretch", key=f"tab_vega_expiry_weighted_{asset}")
            with col8:
                st.plotly_chart(fig_vega_strike_weighted, width="stretch", key=f"tab_vega_strike_weighted_{asset}")

            st.plotly_chart(fig_aggression, width="stretch", key=f"tab_aggression_{asset}")

    # Handle the toolbar's Telegram buttons now that every asset's figures have
    # been built (asset_figs_dict is fully populated by the tab loop above).
    def _figs_for(assets: list) -> list:
        return [(a.replace('_USDC', ''), fig) for a in assets for fig in asset_figs_dict[a]]

    for _a in ASSETS:
        if send_asset_clicked.get(_a):
            _send_many_to_telegram(_figs_for([_a]), _a.replace('_USDC', ''))

    if send_btc_eth_clicked and _BTC_ETH:
        _send_many_to_telegram(_figs_for(_BTC_ETH), "BTC+ETH")

    if send_all_clicked:
        _send_many_to_telegram(_figs_for(ASSETS), "all assets")

    # Chart order in asset_figs_dict, as Home blast selector keys (lib/blast.py
    # "bt.chart.*"). Same order as lib/block_flow.CHART_KEYS.
    BLAST_CHART_KEYS = ("scatter", "strike_expiry", "net_heatmap", "gross_heatmap", "cumulative",
                        "iv_surface", "term_flow", "put_call", "delta_term", "vega_expiry",
                        "vega_strike", "vega_expiry_w", "vega_strike_w", "aggression")

    if _auto_pipeline_active:
        # Home blast: the selected chart types for the selected assets (SOL/HYPE
        # are the USDC-settled books here), then on to the next page.
        _want = blast.selected(_blast_step)
        _bt_assets = [a for a in ASSETS
                      if a.replace('_USDC', '') in blast.assets_for(_blast_step)]
        _pairs = [(a.replace('_USDC', ''), fig) for a in _bt_assets
                  for k, fig in zip(BLAST_CHART_KEYS, asset_figs_dict[a]) if k in _want]
        _sent, _reasons = _send_many_to_telegram(_pairs, ", ".join(a.replace('_USDC', '') for a in _bt_assets))
        asset_figs_dict.clear()
        _pairs.clear()
        blast.finish(_blast_step, _sent, _reasons)

    # ---------------------------------------------------------------------------
    # Render ALL (2x2 Grid) Tab
    # ---------------------------------------------------------------------------
    with tabs[len(ASSETS)]:
        st.markdown('<div class="asset-header">📊 ALL Block Trades Overview</div>', unsafe_allow_html=True)
    
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_scatter_with_spot_and_dvol(
                    asset_data_dict['BTC'], hist_spot_dict['BTC'], dvol_dict['BTC'], spot_dict['BTC'], 'BTC', 0.15
                ), 
                width="stretch",
                key="grid_scatter_btc"
            )
        with c2:
            st.plotly_chart(
                plot_scatter_with_spot_and_dvol(
                    asset_data_dict['ETH'], hist_spot_dict['ETH'], dvol_dict['ETH'], spot_dict['ETH'], 'ETH', 0.5/15
                ), 
                width="stretch",
                key="grid_scatter_eth"
            )
        
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                plot_scatter_with_spot_and_dvol(
                    asset_data_dict['SOL_USDC'], hist_spot_dict['SOL_USDC'], pd.Series(dtype=float), spot_dict['SOL_USDC'], 'SOL', 0.5/150
                ), 
                width="stretch",
                key="grid_scatter_sol"
            )
        with c4:
            st.plotly_chart(
                plot_scatter_with_spot_and_dvol(
                    asset_data_dict['XRP_USDC'], hist_spot_dict['XRP_USDC'], pd.Series(dtype=float), spot_dict['XRP_USDC'], 'XRP', 0.5/1500
                ), 
                width="stretch",
                key="grid_scatter_xrp"
            )

    # ---------------------------------------------------------------------------
    # Render Statistics Tab
    # ---------------------------------------------------------------------------
    with tabs[len(ASSETS) + 1]:
        st.markdown('<div class="asset-header">📋 Block Trade Statistics (Greeks & Expiry Breakdown)</div>', unsafe_allow_html=True)
    
        stat_sub_tabs = st.tabs([a.replace('_USDC', '') for a in ASSETS])
        for s_idx, asset in enumerate(ASSETS):
            clean = asset.replace('_USDC', '')
            with stat_sub_tabs[s_idx]:
                df_asset = asset_data_dict[asset]
                if not df_asset.empty:
                    exp_table = create_expiry_table(df_asset)
                    st.subheader(f"{clean} Greeks & Volume by Expiry")
                    # Keys are not required for st.dataframe
                    st.dataframe(style_statistics_table(exp_table), width="stretch")
                else:
                    st.info(f"No block trades found for {clean} in the selected time range.")
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    _mem_hub.reclaim_memory()
