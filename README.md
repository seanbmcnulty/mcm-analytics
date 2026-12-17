# MCM Analytics

Crypto derivatives analytics powered by **Deribit public API data**. Public endpoints work without a key. On hosts whose IP Deribit blocks (for example Streamlit Cloud), add an optional `[deribit]` table with `client_id` and `client_secret` so requests are sent with a Bearer token.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run Home.py
```

The app will open at `http://localhost:8020`.

## Pages

| # | Page | Description |
|---|------|-------------|
| 1 | **MCM Bot** | Full markets bot: vol surface, term structure, skew, trade flow, RV |
| 2 | **Block Trades — Binance / Bullish / Bybit / Deribit / Derive / OKX / Paradex** | Option block flow per exchange with Greeks and Telegram reporting: Deribit, Derive, Paradex, OKX, Bybit (latest 1,000 trades per coin only), Bullish (no block flag; every print above a minimum size), Binance. Bybit/Binance geo-block some regions |
| 6 | **Realized Vol** | Multi-estimator RV matrix (BTC/ETH/SOL/HYPE) |
| 7 | **Regime Identifier** | Vol regime classification (GARCH + implied vol) |
| 8 | **Spot-Vol Correlation** | DVOL vs spot price analysis (BTC/ETH) |
| 10 | **Macro Event Impact** | CPI/FOMC/NFP surprise z-scores + price reactions |
| 12 | **IBIT** | IBIT (iShares Bitcoin ETF) options vs Deribit BTC options: vol surface, skew, term structure, OI, gamma/max pain, implied distribution. Free Cboe delayed chain snapshot (no trade tape) |
| 13 | **Macro Vitals** | US inflation, labour, growth, rates and the Fed, Fed path odds, the dollar, financial conditions (FRED + Kalshi). Formerly the first part of MCM Macro Charts |
| 16 | **Daily Shot** | Our Daily Shot-style global markets book: regions, equities, credit, commodities, energy, crypto (Yahoo + FRED + Deribit); duplicates of the other macro pages removed |
| 17 | **Ecoinometrics** | Our Ecoinometrics-style BTC/ETF/macro charts. Target of the Home blast "eco" step |
| 18 | **Bitcoin On-Chain** | Realized profit and loss (last 4 years), MVRV & MVRV Z-score with NUPL, Puell Multiple, exchange supply & 30-day net flow, hashrate / Hash Ribbons / difficulty, holder cohorts (BGeometrics live-only, CoinMetrics saved in `data/btc_onchain_coinmetrics.csv`, mempool.space) |
| 19 | **10x Research** | Our 10x Research chart rebuilds, newest post first |
| 20 | **Plan B** | Our own versions of PlanB's (@100trillionUSD) recurring Bitcoin charts: stock-to-flow model & S2F multiple, 200-week MA heatmap, 200-week arithmetic vs geometric mean, 14-month RSI by halving cycle, market cycle (CoinMetrics realized price + 2-year / 5-month cost-basis proxies), halving-cycle paths, return & risk vs gold / S&P 500 / Nasdaq 100 / TLT / VNQ, BTC vs S&P 500 (CoinMetrics CSV + `data/plan_b_cross_asset.csv` from Yahoo, topped up live; no BGeometrics) |

## Asset Universe

| Asset | Deribit Currency | DVOL Available | Notes |
|-------|-----------------|----------------|-------|
| BTC | BTC | ✅ | Inverse (coin-margined) |
| ETH | ETH | ✅ | Inverse (coin-margined) |
| SOL | USDC | ❌ | Linear (USDC-margined) |
| HYPE | USDC | ❌ | Linear (USDC-margined) |

## Telegram Integration

To enable Telegram blast (chart/report sharing):

1. Create a Telegram bot via [@BotFather](https://t.me/BotFather)
2. Get your chat ID (message [@userinfobot](https://t.me/userinfobot))
3. Configure credentials:

**Option A: Streamlit secrets** (recommended for Streamlit Cloud)

Create `.streamlit/secrets.toml`:
```toml
[telegram]
bot_token = "YOUR_BOT_TOKEN"
chat_id = "YOUR_CHAT_ID"
```

**Option B: Config file**

Create `~/.config/mcm-analytics/secrets.toml`:
```toml
[telegram]
bot_token = "YOUR_BOT_TOKEN"
chat_id = "YOUR_CHAT_ID"
```

**Option C: Environment variables**
```bash
export TELEGRAM_BOT_TOKEN="YOUR_BOT_TOKEN"
export TELEGRAM_CHAT_ID="YOUR_CHAT_ID"
```

## Limitations

1. **No historical vol surface on first run** — DVOL history available for BTC/ETH. Over time you can store snapshots to build historical data for z-scores and percentiles.
2. **Asset universe: BTC, ETH, SOL, HYPE only** — These are Deribit's currently listed option currencies.
3. **No DVOL for SOL/HYPE** — Those assets get live ATM IV from the option chain but no DVOL history.
4. **Funding rates: Deribit only** — No cross-exchange comparison.
5. **RV asset list: 4 assets** — Only Deribit-listed currencies with tradingview OHLC data.

## Data Sources

All data comes from Deribit's **public** API endpoints:
- Index prices (`/public/get_index_price`)
- Option chains (`/public/get_book_summary_by_currency`)
- DVOL index (`/public/get_volatility_index_data`)
- Trade history (`/public/get_last_trades_by_currency_and_time`)
- Funding rates (`/public/get_funding_rate_history`)
- OHLC/Tradingview (`/public/get_tradingview_chart_data`)
- Instruments (`/public/get_instruments`)

No API key is required for public endpoints. Optional credentials (a `[deribit]` `client_id` / `client_secret` table in Streamlit secrets, or `DERIBIT_CLIENT_ID` / `DERIBIT_CLIENT_SECRET` as top-level secrets or env vars; see `secrets.toml.example`) authenticate the same public methods so a blocked shared IP can get through.

## Requirements

- Python 3.10+
- ~150MB disk space for dependencies
- Internet connection (fetches live data from Deribit)

## Streamlit Cloud Deployment

This app is ready to deploy on [Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repo to GitHub
2. Go to share.streamlit.io → "New app"
3. Select the repo, branch `main`, main file `Home.py`
4. Add Telegram secrets in the app settings (Advanced → Secrets)
5. Optional: if the cloud host's shared IP is blocked by Deribit, add a `[deribit]` table after `[telegram]` in Secrets:
   ```
   [deribit]
   client_id = "..."
   client_secret = "..."
   ```
   Leave it out to keep unauthenticated public calls and the snapshot/CSV fallbacks.
6. Deploy!

## Project Structure

```
mcm-analytics/
├── Home.py                        # Landing page
├── requirements.txt               # Python dependencies
├── .streamlit/config.toml         # Streamlit config (port, theme)
├── secrets.toml.example           # Template for secrets
├── lib/
│   ├── deribit.py                 # Deribit public API client
│   ├── telegram.py                # Telegram integration
│   ├── vol_math.py                # Vol math (RV estimators, BS)
│   ├── instruments.py             # Instrument name parsing
│   └── constants.py               # Shared constants
├── pages/
│   ├── 01_MCM_Bot.py
│   ├── 02_Block_Trades.py
│   ├── 06_Realized_Vol.py
│   ├── 07_Regime_Identifier.py
│   ├── 08_Spot_Vol_Correlation.py
│   ├── 10_Macro_Event_Impact.py
│   ├── 13_Macro_Vitals.py         # each runs its own page_sections/ script
│   ├── 16_Daily_Shot.py
│   ├── 17_Ecoinometrics.py
│   ├── 18_Bitcoin_On_Chain.py
│   ├── 19_10x_Research.py
│   └── 20_Plan_B.py               # runs page_sections/plan_b.py
├── page_sections/                 # section scripts run by the five macro pages 13 and 16-19
└── data/
    └── macro_events_calendar.csv  # Bundled macro event calendar
```

## License

Private — for internal use only.
