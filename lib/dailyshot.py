"""Daily Shot-style chart book: data loaders, maths and the chart list. No Streamlit here.

Sean asked (27 Nov 2026) for a standing set of charts laid out like The Daily
Shot newsletter (https://thedailyshot.com/): one long page, the newsletter's
section names in its order, several charts under each, refreshed on demand.
It is not tied to any issue and holds none of The Daily Shot's text or
images: every chart is our own, drawn from free public data on a rolling
window that ends at the latest data point.

Data (all real, nothing filled or invented; a missing day stays missing)
----
* Yahoo Finance daily closes, FRED series, US Treasury daily par yields and
  Deribit DVOL (BTC, ETH), all through ``lib.data_hub`` (one shared, cached
  client for the app: FRED in batches of 12 ids, Yahoo / Treasury in
  parallel, DVOL via ``lib.deribit``).
* Committed CSVs of real earlier values: ``data/dailyshot_prices.csv``,
  ``data/dailyshot_fred.csv``, ``data/dailyshot_yields.csv``, ``data/vl_dvol.csv``.
  The page draws these first and tops them up live in the background
  (``lib.data_hub.topup``); a daily GitHub Action refreshes them.

Refresh the committed fallbacks:
``python3 -c "from lib import dailyshot as d; d.write_fallbacks()"``

Where it shows: the Daily Shot page (``pages/16_Daily_Shot.py`` runs
``page_sections/daily_shot.py``). From 30 Nov to 16 Dec 2026 it was the "Daily
Shot" part of the combined MCM Macro Charts page; Sean split that into five
pages on 16 Dec 2026.

Adding a chart: first check it is not already on the MCM Macro Charts page
(``lib.macro_vitals.CHARTS``, the Ecoinometrics part, ``DUPLICATES`` below), then
append a ``Chart`` to ``CHARTS`` with an existing ``kind``
(see ``lib.dailyshot_charts.KINDS``) and a ``section`` from ``SECTIONS``; any
new Yahoo symbol / FRED id is picked up from the chart args automatically
(``yahoo_symbols()``, ``fred_ids()``). Re-run ``write_fallbacks()``.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lib import data_hub

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_CSV, FRED_CSV, YIELDS_CSV, DVOL_CSV = ("dailyshot_prices.csv", "dailyshot_fred.csv",
                                              "dailyshot_yields.csv", "vl_dvol.csv")
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
                "&field_tdr_date_value={year}&page&_format=csv")
DERIBIT_DVOL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
FRED_UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}   # FRED stalls on a browser UA
YAHOO_RANGE = "5y"
TIMEOUT = 8
FRED_TIMEOUT = 6
TENORS = {"1 Mo": "1M", "3 Mo": "3M", "6 Mo": "6M", "1 Yr": "1Y", "2 Yr": "2Y", "3 Yr": "3Y",
          "5 Yr": "5Y", "7 Yr": "7Y", "10 Yr": "10Y", "20 Yr": "20Y", "30 Yr": "30Y"}

# The Daily Shot's section names, in the order the newsletter runs them.
SECTIONS = ("United States", "Canada", "United Kingdom", "Euro Area", "Europe", "Japan", "Asia-Pacific", "China",
            "India", "Emerging Markets", "Equities", "Rates", "Credit", "Commodities", "Energy",
            "Alternatives", "Cryptocurrency", "Global Developments")

SECTORS = [("XLK", "Tech"), ("XLC", "Comms"), ("XLY", "Discretionary"), ("XLF", "Financials"),
           ("XLI", "Industrials"), ("XLB", "Materials"), ("XLE", "Energy"), ("XLRE", "Real estate"),
           ("XLP", "Staples"), ("XLU", "Utilities"), ("XLV", "Health care")]


@dataclass(frozen=True)
class Chart:
    key: str
    section: str
    title: str
    kind: str
    caption: str               # our own one-liner (source and as-of are added by the page)
    args: dict = field(default_factory=dict)


C = Chart
CHARTS: tuple[Chart, ...] = (
    # ---------------------------------------------------------------- United States
    C("us_umich", "United States", "University of Michigan consumer sentiment", "fred",
      "Consumer sentiment index (FRED posts it with a one-month lag).",
      {"series": [("UMCSENT", "Sentiment")], "years": 25}),
    C("us_mortgage", "United States", "30-year mortgage rate (%)", "fred", "Freddie Mac 30-year fixed rate, weekly.",
      {"series": [("MORTGAGE30US", "30y mortgage")], "years": 5, "suffix": "%"}),
    C("us_housing", "United States", "US housing starts and new home sales (k, annualised)", "fred",
      "Housing starts and new single-family home sales, thousands at a seasonally adjusted annual rate.",
      {"series": [("HOUST", "Housing starts"), ("HSN1F", "New home sales")], "years": 10}),
    C("us_existing", "United States", "US existing home sales (m, annualised)", "fred",
      "NAR existing-home sales, seasonally adjusted annual rate. FRED currently carries about a year of this series.",
      {"series": [("EXHOSLUSM495S", "Existing home sales")], "years": 2, "scale": 1e-6}),
    C("us_permits", "United States", "US housing permits (k, annualised)", "fred",
      "New privately-owned housing units authorized, thousands at a seasonally adjusted annual rate.",
      {"series": [("PERMIT", "Permits")], "years": 10}),
    C("us_new_supply", "United States", "Months' supply of new homes", "fred",
      "New houses for sale relative to the current sales pace, in months.",
      {"series": [("MSACSR", "Months' supply")], "years": 10}),
    C("us_case_shiller", "United States", "US home prices, Case-Shiller (% y/y)", "fred",
      "S&P Cotality Case-Shiller national home price index, year on year.",
      {"series": [("CSUSHPISA", "Case-Shiller national")], "transform": "yoy", "years": 10, "suffix": "%"}),
    C("us_capex_pce", "United States", "Business investment vs consumer spending (real, % q/q annualised)", "fred",
      "Real private nonresidential fixed investment and real personal consumption expenditures, BEA quarterly "
      "growth at an annual rate.",
      {"series": [("A008RL1Q225SBEA", "Business investment"), ("DPCERL1Q225SBEA", "Consumer spending")],
       "years": 5, "suffix": "%"}),
    C("us_regional_mfg", "United States", "Regional Fed factory surveys: general business activity", "fred",
      "Current general activity indexes from the New York (Empire State), Philadelphia and Dallas Fed "
      "manufacturing surveys, seasonally adjusted; above zero = more firms reporting improvement.",
      {"series": [("GACDISA066MSFRBNY", "New York (Empire)"), ("GACDFSA066MSFRBPHI", "Philadelphia"),
                  ("BACTSAMFRBDAL", "Dallas (Texas)")], "years": 5}),
    C("us_adp", "United States", "ADP private payrolls, monthly change (k)", "fred",
      "ADP National Employment Report private employment, change from the previous month in thousands "
      "(a separate, payroll-processor count from the BLS private payrolls in Macro Vitals).",
      {"series": [("ADPMNUSNERSA", "ADP private payrolls")], "transform": "diff", "scale": 1e-3, "years": 3,
       "bar": True}),
    C("us_core_goods_services", "United States", "US core goods vs core services CPI (% y/y)", "fred",
      "BLS CPI for goods excluding food and energy and for services excluding energy services, seasonally "
      "adjusted, change from a year earlier: goods prices are set by trade and supply chains, services by wages "
      "and rents. Added 14 Dec 2026 weekly check.",
      {"series": [("CUSR0000SACL1E", "Core goods"), ("CUSR0000SASLE", "Core services")], "transform": "yoy",
       "years": 8, "suffix": "%"}),
    # ----------------------------------------------------------------------- Canada
    C("ca_tsx_cad", "Canada", "TSX and the Canadian dollar", "dual",
      "S&P/TSX Composite (left) and USD/CAD on an inverted right axis (up = stronger loonie).",
      {"left": ("^GSPTSE", "S&P/TSX"), "right": ("CAD=X", "USD/CAD"), "years": 2, "invert_right": True}),
    # --------------------------------------------------------------- United Kingdom
    C("uk_ftse_gbp", "United Kingdom", "FTSE 100 and sterling", "dual", "FTSE 100 (left) and GBP/USD (right).",
      {"left": ("^FTSE", "FTSE 100"), "right": ("GBPUSD=X", "GBP/USD"), "years": 2}),
    # -------------------------------------------------------------------- Euro Area
    C("ea_stoxx_eur", "Euro Area", "Euro Stoxx 50 and the euro", "dual", "Euro Stoxx 50 (left) and EUR/USD (right).",
      {"left": ("^STOXX50E", "Euro Stoxx 50"), "right": ("EURUSD=X", "EUR/USD"), "years": 2}),
    C("ea_ecb", "Euro Area", "ECB deposit facility rate (%)", "fred", "The ECB's deposit rate.",
      {"series": [("ECBDFR", "Deposit rate")], "years": 10, "suffix": "%", "step": True}),
    # ----------------------------------------------------------------------- Europe
    C("eu_fx_vs_eur", "Europe", "Swiss franc, Nordic currencies and zloty vs the euro", "lines",
      "EUR/CHF, EUR/SEK, EUR/NOK and EUR/PLN, rebased to 100 a year ago (up = weaker local currency).",
      {"syms": [("EURCHF=X", "CHF"), ("EURSEK=X", "SEK"), ("EURNOK=X", "NOK"), ("EURPLN=X", "PLN")], "years": 1,
       "rebase": True}),
    # ------------------------------------------------------------------------ Japan
    C("jp_nikkei_jpy", "Japan", "Nikkei 225 and the yen", "dual",
      "Nikkei 225 (left) and USD/JPY on an inverted right axis (up = stronger yen).",
      {"left": ("^N225", "Nikkei 225"), "right": ("JPY=X", "USD/JPY"), "years": 2, "invert_right": True}),
    C("jp_boj_policy", "Japan", "Bank of Japan policy rate (%)", "fred",
      "The Bank of Japan's short-term policy rate (uncollateralized overnight call rate target, or the rate "
      "applied to reserves), daily, from the BIS central bank policy rates dataset. Added 21 Dec 2026 weekly check.",
      {"series": [("BOJ_POLICY", "BoJ policy rate")], "years": 15, "suffix": "%", "step": True}),
    # ----------------------------------------------------------------- Asia-Pacific
    C("ap_markets", "Asia-Pacific", "Korea, Taiwan, Singapore and Australia", "lines",
      "KOSPI, iShares MSCI Taiwan, Straits Times Index and AUD/USD, rebased to 100 a year ago. "
      "Singapore added 10 Dec 2026.",
      {"syms": [("^KS11", "KOSPI"), ("EWT", "Taiwan (EWT)"), ("^STI", "Straits Times Index"), ("AUDUSD=X", "AUD/USD")], "years": 1, "rebase": True}),
    C("ap_korea_exports", "Asia-Pacific", "South Korea and Singapore goods exports (% y/y)", "fred",
      "Merchandise exports in US dollars, seasonally adjusted, change on a year earlier: Korea (OECD via FRED) and "
      "Singapore (SingStat, converted from S$ at the monthly average S$ per US$). Singapore added 10 Dec 2026.",
      {"series": [("XTEXVA01KRM667S", "Korea exports"), ("SG_EXPORTS_USD", "Singapore exports")], "transform": "yoy", "years": 10, "suffix": "%"}),
    # ------------------------------------------------------------------------ China
    C("cn_equities", "China", "Chinese equities", "lines",
      "Shanghai Composite, Hang Seng and FXI, rebased to 100 a year ago.",
      {"syms": [("000001.SS", "Shanghai Comp."), ("^HSI", "Hang Seng"), ("FXI", "FXI (USD)")], "years": 1,
       "rebase": True}),
    C("cn_cny", "China", "USD/CNY", "lines", "Onshore yuan per dollar (up = weaker yuan).",
      {"syms": [("CNY=X", "USD/CNY")], "years": 2}),
    C("cn_trade", "China", "China and Singapore goods exports and imports (USD bn)", "fred",
      "Merchandise trade, seasonally adjusted, in US dollars: China (OECD via FRED) and Singapore (SingStat, "
      "converted from S$ at the monthly average S$ per US$; Singapore lines dashed). Singapore added 10 Dec 2026.",
      {"series": [("XTEXVA01CNM667S", "China exports"), ("XTIMVA01CNM667S", "China imports"),
                  ("SG_EXPORTS_USD", "Singapore exports"), ("SG_IMPORTS_USD", "Singapore imports")],
       "dash": ["Singapore exports", "Singapore imports"], "years": 10, "scale": 1e-9}),
    C("cn_us_trade", "China", "US goods trade with China and Singapore (USD bn)", "fred",
      "US imports from and exports to China and Singapore (Census basis via FRED), not seasonally adjusted; "
      "Singapore lines dashed. Singapore added 10 Dec 2026.",
      {"series": [("IMPCH", "US imports from China"), ("EXPCH", "US exports to China"),
                  ("IMP5590", "US imports from Singapore"), ("EXP5590", "US exports to Singapore")],
       "dash": ["US imports from Singapore", "US exports to Singapore"], "years": 10, "scale": 0.001}),
    C("in_nifty_inr", "India", "Nifty 50 and the rupee", "dual",
      "Nifty 50 (left) and USD/INR on an inverted right axis (up = stronger rupee).",
      {"left": ("^NSEI", "Nifty 50"), "right": ("INR=X", "USD/INR"), "years": 2, "invert_right": True}),
    C("sg_sti_sgd", "Asia-Pacific", "Straits Times Index and the Singapore dollar", "dual",
      "Straits Times Index (left) and USD/SGD on an inverted right axis (up = stronger Singapore dollar). "
      "Singapore companion to the Japan and India stock-market-and-currency charts.",
      {"left": ("^STI", "Straits Times Index"), "right": ("SGD=X", "USD/SGD"), "years": 2, "invert_right": True}),
    # ------------------------------------------------------------- Emerging Markets
    C("em_vs_us", "Emerging Markets", "EM equities relative to the S&P 500", "ratio",
      "EEM / SPY price ratio with its 200-day average.",
      {"num": "EEM", "den": "SPY", "years": 5, "ma": 200}),
    C("em_countries", "Emerging Markets", "EM country ETFs, last month (%)", "returns",
      "1-month price return of iShares country ETFs (USD).",
      {"syms": [("EWZ", "Brazil"), ("EWW", "Mexico"), ("INDA", "India"), ("FXI", "China"), ("EWY", "Korea"),
                ("EWT", "Taiwan"), ("EZA", "South Africa"), ("TUR", "Turkey")], "period": "1M"}),
    C("em_fx", "Emerging Markets", "EM currencies vs the dollar", "lines",
      "Local currency per USD, rebased to 100 a year ago (up = weaker local currency).",
      {"syms": [("MXN=X", "MXN"), ("BRL=X", "BRL"), ("INR=X", "INR"), ("CNY=X", "CNY")], "years": 1, "rebase": True}),
    # --------------------------------------------------------------------- Equities
    C("eq_spx", "Equities", "S&P 500 with 50- and 200-day averages", "lines", "S&P 500 index level.",
      {"syms": [("^GSPC", "S&P 500")], "years": 2, "ma": [50, 200]}),
    C("eq_sectors_1m", "Equities", "S&P 500 sectors, last month (%)", "returns",
      "1-month price return of the SPDR sector ETFs.", {"syms": SECTORS, "period": "1M"}),
    C("eq_sectors_ytd", "Equities", "S&P 500 sectors, year to date (%)", "returns",
      "Year-to-date price return of the SPDR sector ETFs.", {"syms": SECTORS, "period": "YTD"}),
    C("eq_equal_weight", "Equities", "Equal-weight vs cap-weight S&P 500", "ratio",
      "RSP / SPY: falling = mega-caps leading.", {"num": "RSP", "den": "SPY", "years": 3, "ma": 200}),
    C("eq_small_large", "Equities", "Small caps vs large caps", "ratio", "IWM / SPY price ratio.",
      {"num": "IWM", "den": "SPY", "years": 3, "ma": 200}),
    C("eq_growth_value", "Equities", "Growth vs value", "ratio", "Russell 1000 Growth / Value (IWF / IWD).",
      {"num": "IWF", "den": "IWD", "years": 3, "ma": 200}),
    C("eq_semis", "Equities", "Semiconductors vs the S&P 500", "ratio",
      "SMH / SPY price ratio: rising = chip stocks leading the market.",
      {"num": "SMH", "den": "SPY", "years": 3, "ma": 200}),
    C("eq_beta_lowvol", "Equities", "High beta vs low volatility stocks", "ratio",
      "SPHB / SPLV: falling = investors rotating into defensive, low-volatility names.",
      {"num": "SPHB", "den": "SPLV", "years": 3, "ma": 200}),
    C("eq_ndx_dd", "Equities", "Nasdaq 100 drawdown from its high (%)", "drawdown",
      "Distance of the Nasdaq 100 from its running peak.", {"sym": "^NDX", "years": 5}),
    C("eq_dow", "Equities", "Dow Jones Industrial Average", "lines",
      "Dow Jones Industrial Average with its 50- and 200-day averages. Added 21 Dec 2026 weekly check.",
      {"syms": [("^DJI", "Dow Jones Industrial Average")], "years": 2, "ma": [50, 200]}),
    C("eq_stock_bond_corr", "Equities", "US stocks and long Treasuries: rolling return correlation", "stockbond_corr",
      "Rolling correlation of daily returns of SPY and TLT, over about 3 months (63 trading days) and about "
      "6 months (126 trading days). Below zero, stocks and long bonds have tended to move in opposite directions. "
      "Added 28 Dec 2026 weekly check.",
      {"a": "SPY", "b": "TLT", "windows": [63, 126], "years": 15}),
    C("us_banks_curve", "United States", "Bank stocks vs the S&P 500, and the 10-year minus 2-year Treasury spread", "bank_curve",
      "KBWB / SPY price ratio (left) against the 10-year minus 2-year Treasury yield (right). "
      "Added 28 Dec 2026 weekly check.",
      {"num": "KBWB", "den": "SPY", "years": 12}),
    C("eq_spx_monthly", "Equities", "S&P 500 monthly returns (%)", "monthly",
      "Price return in each calendar month from the previous month's last close; the latest month is month to "
      "date. The panel counts down months in the current calendar year. Added 14 Dec 2026 weekly check.",
      {"sym": "^GSPC", "months": 36}),
    # ------------------------------------------------------------------------ Rates
    C("rt_fed_2y", "Rates", "Fed funds target and the 2-year Treasury yield (%)", "fred",
      "Upper bound of the Fed funds target range against the 2-year yield (2-year below = cuts priced in).",
      {"series": [("DFEDTARU", "Fed funds target (upper)"), ("DGS2", "2-year yield")], "years": 5, "suffix": "%",
       "step": True}),
    # ----------------------------------------------------------------------- Credit
    C("cr_ig_oas", "Credit", "US investment-grade spread (%)", "fred",
      "ICE BofA US Corporate option-adjusted spread (FRED carries 3 years).",
      {"series": [("BAMLC0A0CM", "IG OAS")], "years": 3, "suffix": "%"}),
    C("cr_sloos", "Credit", "Banks tightening lending standards (net % of banks)", "fred",
      "Federal Reserve Senior Loan Officer Opinion Survey: net percentage of domestic banks tightening standards "
      "on commercial real estate loans secured by nonfarm nonresidential property, on commercial and industrial "
      "loans to large and middle-market firms, and on credit card loans. Above zero = more banks tightening than easing. "
      "Added 28 Dec 2026 weekly check.",
      {"series": [("SLOOS_CRE", "Commercial real estate"), ("SLOOS_CI", "Business loans, large and mid-size firms"),
                  ("SLOOS_CC", "Credit cards")], "years": 20, "suffix": "%"}),
    C("cr_hyg_ief", "Credit", "High yield vs Treasuries", "ratio",
      "HYG / IEF price ratio: falling = credit underperforming.", {"num": "HYG", "den": "IEF", "years": 3, "ma": 200}),
    # ------------------------------------------------------------------ Commodities
    C("cm_ytd", "Commodities", "Commodity futures, year to date (%)", "returns",
      "Front-month futures, year-to-date price change.",
      {"syms": [("GC=F", "Gold"), ("SI=F", "Silver"), ("HG=F", "Copper"), ("CL=F", "WTI"), ("BZ=F", "Brent"),
                ("NG=F", "Nat gas"), ("ZW=F", "Wheat"), ("ZC=F", "Corn"), ("ZS=F", "Soybeans")], "period": "YTD"}),
    C("cm_gold_silver", "Commodities", "Gold and silver", "lines", "Front-month futures, rebased to 100 two years ago.",
      {"syms": [("GC=F", "Gold"), ("SI=F", "Silver")], "years": 2, "rebase": True}),
    C("cm_gs_ratio", "Commodities", "Gold / silver ratio", "ratio", "Gold price over silver price.",
      {"num": "GC=F", "den": "SI=F", "years": 5, "ma": 200}),
    C("cm_copper", "Commodities", "Copper (USD/lb)", "lines", "COMEX front-month copper with 50/200-day averages.",
      {"syms": [("HG=F", "Copper")], "years": 2, "ma": [50, 200]}),
    C("cm_grains", "Commodities", "Grains", "lines", "Wheat, corn and soybean futures, rebased to 100 a year ago.",
      {"syms": [("ZW=F", "Wheat"), ("ZC=F", "Corn"), ("ZS=F", "Soybeans")], "years": 1, "rebase": True}),
    # ----------------------------------------------------------------------- Energy
    C("en_crude", "Energy", "Crude oil (USD/bbl)", "lines", "WTI and Brent front-month futures.",
      {"syms": [("CL=F", "WTI"), ("BZ=F", "Brent")], "years": 2}),
    C("en_brent_wti", "Energy", "Brent-WTI spread (USD/bbl)", "spread", "Brent minus WTI, front month.",
      {"a": "BZ=F", "b": "CL=F", "years": 2}),
    C("en_natgas", "Energy", "US natural gas (USD/MMBtu)", "lines", "Henry Hub front-month futures.",
      {"syms": [("NG=F", "Nat gas")], "years": 2, "ma": [50]}),
    C("en_gasoline", "Energy", "RBOB gasoline (USD/gal)", "lines", "NYMEX front-month gasoline futures.",
      {"syms": [("RB=F", "RBOB")], "years": 2}),
    # ----------------------------------------------------------------- Alternatives
    C("alt_reits", "Alternatives", "REITs vs the S&P 500", "ratio", "VNQ / SPY price ratio.",
      {"num": "VNQ", "den": "SPY", "years": 3, "ma": 200}),
    C("alt_private", "Alternatives", "Listed private equity and BDCs", "lines",
      "PSP (listed PE) and BIZD (BDCs) against SPY, rebased to 100 two years ago.",
      {"syms": [("PSP", "Listed PE (PSP)"), ("BIZD", "BDCs (BIZD)"), ("SPY", "S&P 500 (SPY)")], "years": 2,
       "rebase": True}),
    # --------------------------------------------------------------- Cryptocurrency
    C("cx_eth_btc", "Cryptocurrency", "ETH / BTC", "ratio", "Ether priced in bitcoin.",
      {"num": "ETH-USD", "den": "BTC-USD", "years": 2, "ma": 200}),
    C("cx_vol", "Cryptocurrency", "Bitcoin implied vs realised volatility (%)", "rvol_dvol",
      "Deribit DVOL (30-day implied) against 30-day realised volatility of daily closes.",
      {"coin": "BTC", "sym": "BTC-USD", "years": 1}),
    C("cx_dd", "Cryptocurrency", "Bitcoin drawdown from its high (%)", "drawdown",
      "Distance of BTC from its running peak.", {"sym": "BTC-USD", "years": 5}),
    C("cx_1m", "Cryptocurrency", "Crypto, last month (%)", "returns", "1-month price return.",
      {"syms": [("BTC-USD", "BTC"), ("ETH-USD", "ETH"), ("SOL-USD", "SOL"), ("XRP-USD", "XRP"), ("BNB-USD", "BNB"),
                ("DOGE-USD", "DOGE"), ("IBIT", "IBIT")], "period": "1M"}),
    # ---------------------------------------------------------- Global Developments
    C("gl_dxy", "Global Developments", "US dollar index", "lines", "ICE dollar index (DXY) with its 200-day average.",
      {"syms": [("DX-Y.NYB", "DXY")], "years": 2, "ma": [200]}),
    C("gl_world_ytd", "Global Developments", "World equity indices, year to date (%)", "returns",
      "Year-to-date return in local currency.",
      {"syms": [("^GSPC", "S&P 500"), ("^GSPTSE", "TSX"), ("^FTSE", "FTSE 100"), ("^STOXX50E", "Euro Stoxx 50"),
                ("^N225", "Nikkei"), ("^KS11", "KOSPI"), ("^STI", "Straits Times"), ("^HSI", "Hang Seng"),
                ("000001.SS", "Shanghai"),
                ("^NSEI", "Nifty 50"), ("^BVSP", "Ibovespa"), ("ACWI", "MSCI ACWI (USD)")], "period": "YTD"}),
    C("gl_vix_move", "Global Developments", "Equity and bond volatility", "dual",
      "VIX (left) and the ICE BofA MOVE index of Treasury volatility (right).",
      {"left": ("^VIX", "VIX"), "right": ("^MOVE", "MOVE"), "years": 2}),
)


# Charts dropped when the Daily Shot book became a part of the MCM Macro Charts
# page (Sean, 30 Nov 2026: "remove the duplicates and then just have one big page").
# Each plotted the same series (and transform) as a chart that stays elsewhere on
# that page; the value names the copy that was kept. The weekly Daily Shot check
# must not add these back: check here (and in lib/macro_vitals.CHARTS and the
# Ecoinometrics part) before adding a chart.
DUPLICATES: dict[str, str] = {
    "us_cpi": "Macro Vitals cpi (headline and core CPI y/y)",
    "us_payrolls": "Macro Vitals payrolls (monthly change with 3-month average)",
    "us_unrate": "Macro Vitals unrate",
    "us_claims": "Macro Vitals claims (with 4-week average)",
    "us_mich_inf": "Macro Vitals survey_exp (UMich and Cleveland Fed 1-year expectations)",
    "us_gdp": "Macro Vitals gdp",
    "jp_jgb": "Macro Vitals g10 (Japan 10-year is one of its lines)",
    "rt_curve": "Ecoinometrics yield_curve (Treasury curve now vs a year ago, with the change)",
    "rt_2y10y": "Macro Vitals yields (2-year and 10-year)",
    "rt_2s10s": "Macro Vitals curve (10y-2y and 10y-3m spreads)",
    "rt_3m10y": "Macro Vitals curve (10y-2y and 10y-3m spreads)",
    "rt_real": "Macro Vitals real10 (10-year TIPS vs nominal)",
    "rt_breakevens": "Macro Vitals breakevens (now 5-year, 10-year and 5y5y forward)",
    "cr_hy_oas": "Macro Vitals hyoas",
    "cx_btc": "Ecoinometrics btc_200dma (Bitcoin vs its 200-day average)",
    "cx_corr": "Ecoinometrics nasdaq_corr (Bitcoin-Nasdaq rolling correlation)",
}


def sections() -> list[tuple[str, list[Chart]]]:
    """[(section, charts)] in newsletter order, only sections that have charts."""
    return [(s, [c for c in CHARTS if c.section == s]) for s in SECTIONS if any(c.section == s for c in CHARTS)]


def anchor(*parts) -> str:
    return "ds-" + re.sub(r"[^a-z0-9]+", "-", "-".join(str(p) for p in parts).lower()).strip("-")


def yahoo_symbols() -> list[str]:
    out = []
    for c in CHARTS:
        a = c.args
        for s, _ in a.get("syms", []):
            out.append(s)
        for k in ("num", "den", "sym", "a", "b"):
            if k in a and c.kind not in ("yspread",):
                out.append(a[k])
        for k in ("left", "right"):
            if k in a:
                out.append(a[k][0])
    return list(dict.fromkeys(out))


def fred_ids() -> list[str]:
    """FRED ids used by the fred charts (the Singapore trade columns come from SingStat, not FRED)."""
    return list(dict.fromkeys(i for c in CHARTS if c.kind == "fred" for i, _ in c.args["series"]
                              if i not in SG_TRADE and i != BOJ_POLICY and i not in SLOOS_COLS))


# ---------------------------------------------------------------------- data
@dataclass
class Dataset:
    df: pd.DataFrame       # date index, one column per symbol / id / tenor
    source: dict           # column -> "live" | "csv" | "live+csv" | "none"
    errors: list


def parse_yahoo_chart(payload: dict, name: str) -> pd.Series:
    """Yahoo v8 chart JSON -> Series of daily closes (the one parser in lib.data_hub)."""
    return data_hub.parse_yahoo_chart(payload, name)


def parse_fred_csv(text: str) -> dict[str, pd.Series]:
    """fredgraph.csv -> {id: Series}; '.' and blanks dropped."""
    df = data_hub.parse_fred_csv(text)
    return {c: df[c].dropna().rename(c) for c in df.columns}


def _treasury_tenors(raw: pd.DataFrame) -> pd.DataFrame:
    """lib.data_hub raw Treasury frame ("1 Mo" .. "30 Yr") -> our tenor labels."""
    out = pd.DataFrame(index=raw.index)
    for src, lab in TENORS.items():
        if src in raw.columns:
            out[lab] = pd.to_numeric(raw[src], errors="coerce")
    out.index.name = "date"
    return out.sort_index()


def parse_treasury_csv(text: str) -> pd.DataFrame:
    return _treasury_tenors(data_hub.parse_treasury_raw(text))


def parse_dvol(payload: dict, name: str) -> pd.Series:
    rows = ((payload or {}).get("result") or {}).get("data") or []
    if not rows:
        raise ValueError(f"Deribit {name}: no rows")
    idx = pd.to_datetime([r[0] for r in rows], unit="ms").normalize()
    s = pd.Series([float(r[4]) for r in rows], index=idx, name=name)
    s.index.name = "date"
    return s[~s.index.duplicated(keep="last")].sort_index()


def _read_csv(name: str, data_dir: Path | None) -> pd.DataFrame:
    return data_hub.read_csv(name, data_dir or DATA_DIR)


def merge_live_csv(live: dict, csv: pd.DataFrame, names) -> tuple[pd.DataFrame, dict]:
    """Live values win on a shared date; the CSV supplies dates live did not return."""
    return data_hub.merge_live_csv(live, csv, names)


def _parallel(fn, keys, workers=12):
    """{key: result} for keys whose fn(key) succeeded; errors as 'key: ExcType'."""
    got, errors = {}, []
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(keys) or 1))) as ex:
        futs = {ex.submit(fn, k): k for k in keys}
        for f in cf.as_completed(futs):
            k = futs[f]
            try:
                got[k] = f.result()
            except Exception as e:
                text = str(e).strip().replace("\n", " ")[:220]
                errors.append(f"{k}: {type(e).__name__}" + (f" ({text})" if text else ""))
    return got, sorted(errors)


# Loaders: committed CSV of real values, plus live through lib.data_hub when
# ``live`` (shared process-wide store, so a symbol / FRED id / Treasury year
# another page already fetched this hour is not requested again).
def load_prices(get=None, data_dir=None, live=True, symbols=None) -> Dataset:
    syms = symbols or yahoo_symbols()
    live_cols, errors = (data_hub.yahoo_many(syms, range_=YAHOO_RANGE, get=get, timeout=TIMEOUT)
                         if live else ({}, []))
    df, src = merge_live_csv(live_cols, _read_csv(PRICES_CSV, data_dir), syms)
    return Dataset(df, src, [f"Yahoo {e}" for e in errors])


# Singapore merchandise trade (SingStat, seasonally adjusted, S$m) converted to US$ with the FRED monthly
# average S$ per US$ (EXSIUS). Stored as extra columns of dailyshot_fred.csv (not FRED ids themselves).
SG_TRADE = {"SG_EXPORTS_USD": "SG_EXPORTS_SGD", "SG_IMPORTS_USD": "SG_IMPORTS_SGD"}
SG_FX = "EXSIUS"


def _attach_singapore_trade(df: pd.DataFrame, src: dict, csv: pd.DataFrame, live: bool,
                            live_ok: bool = True) -> list[str]:
    """Add SG_EXPORTS_USD / SG_IMPORTS_USD to ``df``: live SingStat when it answers, else the committed columns."""
    from lib import singapore_data as sg
    errors = []
    got = {}
    if live and live_ok:
        try:
            sgd = sg.fetch_singstat_trade()
            fx = df[SG_FX].dropna() if SG_FX in df else pd.Series(dtype=float)
            if fx.empty:
                live_fx, _ = data_hub.fred_many([SG_FX], timeout=FRED_TIMEOUT)
                fx = live_fx.get(SG_FX, pd.Series(dtype=float))
            for usd_col, sgd_col in SG_TRADE.items():
                u = sg.to_usd(sgd[sgd_col], fx) * 1e6   # US$ million -> US$, the unit of the OECD trade series
                if len(u):
                    got[usd_col] = u
        except Exception as ex:
            errors.append(f"SingStat Singapore trade did not answer ({type(ex).__name__}); committed CSV used")
    cols = {}
    for usd_col in SG_TRADE:
        old = csv[usd_col].dropna() if usd_col in csv else pd.Series(dtype=float)
        if usd_col in got:
            cols[usd_col] = got[usd_col].combine_first(old)
            src[usd_col] = "live+csv" if len(old) else "live"
        else:
            cols[usd_col] = old
            src[usd_col] = "csv" if len(old) else "none"
    cols = {k: v for k, v in cols.items() if len(v)}
    if cols:
        idx = df.index
        for v in cols.values():
            idx = idx.union(v.index)
        df = df.reindex(idx).sort_index()
        for k, v in cols.items():
            df[k] = v.reindex(idx)
    return df, errors


# Bank of Japan policy rate: BIS central bank policy rates (WS_CBPOL), Japan, daily. Stored as an extra
# column of dailyshot_fred.csv (not a FRED id). The BIS posts with a few days' lag.
BOJ_POLICY = "BOJ_POLICY"
BIS_CBPOL_JP = ("https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.JP"
                "?startPeriod=1995-01-01&detail=dataonly")


def parse_bis_cbpol_csv(text: str, area: str = "JP") -> pd.Series:
    """BIS WS_CBPOL csv -> daily policy-rate Series for one reference area."""
    raw = pd.read_csv(io.StringIO(text))
    raw = raw[(raw["FREQ"] == "D") & (raw["REF_AREA"] == area)]
    s = pd.Series(pd.to_numeric(raw["OBS_VALUE"], errors="coerce").values,
                  index=pd.to_datetime(raw["TIME_PERIOD"]), name=BOJ_POLICY).dropna()
    s.index.name = "date"
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_boj_policy(get=None, timeout=20) -> pd.Series:
    import requests
    r = (get or requests.get)(BIS_CBPOL_JP, headers={"Accept": "application/vnd.sdmx.data+csv"}, timeout=timeout)
    r.raise_for_status()
    s = parse_bis_cbpol_csv(r.text)
    if s.empty:
        raise ValueError("BIS CBPOL Japan: no rows")
    return s


def _attach_boj_policy(df: pd.DataFrame, src: dict, csv: pd.DataFrame, live: bool,
                       get=None) -> pd.DataFrame:
    """Return ``df`` with BOJ_POLICY added: live BIS when it answers, topped up by the committed column."""
    old = csv[BOJ_POLICY].dropna() if BOJ_POLICY in csv else pd.Series(dtype=float)
    new = pd.Series(dtype=float)
    if live:
        try:
            new = fetch_boj_policy(get=get)
        except Exception as ex:
            print(f"BIS BoJ policy rate did not answer ({type(ex).__name__}); committed CSV used")
    if len(new):
        col = new.combine_first(old).sort_index()
        src[BOJ_POLICY] = "live+csv" if len(col.index.difference(new.index)) else "live"
    else:
        col = old
        src[BOJ_POLICY] = "csv" if len(old) else "none"
    if len(col):
        idx = df.index.union(col.index).sort_values()
        df = df.reindex(idx)
        df[BOJ_POLICY] = col.reindex(idx)
    return df



# Senior Loan Officer Opinion Survey: net percent of domestic banks tightening standards.
# Stored as extra columns of dailyshot_fred.csv (not FRED ids). Source: Federal Reserve SLOOS XML.
SLOOS_COLS = ("SLOOS_CRE", "SLOOS_CI", "SLOOS_CC")
SLOOS_SERIES = {
    "SUBLPDRCSN_N.Q": "SLOOS_CRE",   # CRE loans secured by nonfarm nonresidential structures, standards
    "SUBLPDCILS_N.Q": "SLOOS_CI",     # C&I loans to large and middle-market firms, standards
    "SUBLPDCLCS_N.Q": "SLOOS_CC",     # credit card loans, standards
}
SLOOS_ZIP = "https://www.federalreserve.gov/releases/sloos/data/FRB_SLOOS_xml.zip"


def parse_sloos_xml(xml_bytes: bytes) -> pd.DataFrame:
    """Fed SLOOS compact XML -> quarterly columns SLOOS_CRE, SLOOS_CI, SLOOS_CC."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_bytes)
    cols = {}
    for el in root.iter():
        if not el.tag.endswith("Series"):
            continue
        name = el.attrib.get("SERIES_NAME")
        if name not in SLOOS_SERIES:
            continue
        rows = []
        for o in el:
            if not o.tag.endswith("Obs"):
                continue
            d, v = o.attrib.get("TIME_PERIOD"), o.attrib.get("OBS_VALUE")
            if d and v not in (None, "", "NA"):
                rows.append((pd.Timestamp(d), float(v)))
        if rows:
            s = pd.Series({d: v for d, v in rows}).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            cols[SLOOS_SERIES[name]] = s
    if len(cols) != len(SLOOS_SERIES):
        raise ValueError(f"SLOOS XML missing series: {sorted(set(SLOOS_SERIES.values()) - set(cols))}")
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    return df


def fetch_sloos(get=None, timeout=30) -> pd.DataFrame:
    import io as _io
    import zipfile
    import requests
    r = (get or requests.get)(SLOOS_ZIP, headers={"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"},
                              timeout=timeout)
    r.raise_for_status()
    with zipfile.ZipFile(_io.BytesIO(r.content)) as z:
        xml_name = next(n for n in z.namelist() if n.lower().endswith("sloos_data.xml"))
        return parse_sloos_xml(z.read(xml_name))


def _attach_sloos(df: pd.DataFrame, src: dict, csv: pd.DataFrame, live: bool, get=None) -> pd.DataFrame:
    """Add SLOOS columns: live Federal Reserve XML when it answers, topped up by the committed columns."""
    live_df = pd.DataFrame()
    if live:
        try:
            live_df = fetch_sloos(get=get)
        except Exception as ex:
            print(f"Federal Reserve SLOOS did not answer ({type(ex).__name__}); committed CSV used")
    for col in SLOOS_COLS:
        old = csv[col].dropna() if col in csv else pd.Series(dtype=float)
        new = live_df[col].dropna() if col in live_df else pd.Series(dtype=float)
        if len(new):
            merged = new.combine_first(old).sort_index()
            src[col] = "live+csv" if len(merged.index.difference(new.index)) else "live"
        else:
            merged = old
            src[col] = "csv" if len(old) else "none"
        if len(merged):
            idx = df.index.union(merged.index).sort_values()
            df = df.reindex(idx)
            df[col] = merged.reindex(idx)
    return df


def load_fred(get=None, data_dir=None, live=True, timeout=FRED_TIMEOUT) -> Dataset:
    """One combined FRED request per 12 ids (lib.data_hub); if FRED does not answer
    at all (as from Streamlit Cloud), no per-id retries: the committed CSV fills in.
    Also carries the Singapore trade columns (SingStat, converted to US$)."""
    ids = fred_ids() + [SG_FX]
    live_cols, errors = data_hub.fred_many(ids, get=get, timeout=timeout) if live else ({}, [])
    csv = _read_csv(FRED_CSV, data_dir)
    df, src = merge_live_csv(live_cols, csv, ids)
    df, sg_err = _attach_singapore_trade(df, src, csv, live, live_ok=bool(live_cols) or not live)
    df = _attach_boj_policy(df, src, csv, live, get=get)
    df = _attach_sloos(df, src, csv, live, get=get)
    errors = list(errors)   # Singapore notes are kept apart: they must not make the daily FRED refresh fail
    if not errors:
        err = []
    elif not live_cols:
        err = ["FRED unreachable (all FRED charts on the committed CSV)"]
    else:
        err = [f"FRED: {len(errors)} of {len(ids)} series failed"]
    if sg_err:
        print("; ".join(sg_err))
    return Dataset(df, src, err)


def load_yields(get=None, data_dir=None, live=True, years=5, now=None) -> Dataset:
    y0 = (pd.Timestamp(now) if now is not None else pd.Timestamp.now()).year
    got, errors = (data_hub.treasury_years(range(y0 - years, y0 + 1), get=get, timeout=TIMEOUT)
                   if live else ({}, []))
    names = list(TENORS.values())
    live_cols = {}
    if got:
        ldf = pd.concat([_treasury_tenors(v) for v in got.values()]).sort_index()
        ldf = ldf[~ldf.index.duplicated(keep="last")]
        live_cols = {n: ldf[n].dropna() for n in names if n in ldf}
    df, src = merge_live_csv(live_cols, _read_csv(YIELDS_CSV, data_dir), names)
    return Dataset(df, src, [f"Treasury {e}" for e in errors])


def load_dvol(get=None, data_dir=None, live=True) -> Dataset:
    """Deribit DVOL daily. Live goes through lib.deribit (shared cache, limiter, auth)
    unless a ``get`` is injected (tests)."""
    if get is None:
        def one(coin):
            return data_hub.dvol_daily(coin, days=800)
    else:
        end = int(time.time() * 1000)

        def one(coin):
            r = get(DERIBIT_DVOL, params={"currency": coin, "start_timestamp": end - 800 * 86_400_000,
                                          "end_timestamp": end, "resolution": "1D"}, timeout=5)
            r.raise_for_status()
            return parse_dvol(r.json(), coin)

    got, errors = _parallel(one, ["BTC", "ETH"], workers=2) if live else ({}, [])
    csv = _read_csv(DVOL_CSV, data_dir).rename(columns={"DVOL_BTC": "BTC", "DVOL_ETH": "ETH"})
    df, src = merge_live_csv(got, csv, ["BTC", "ETH"])
    return Dataset(df, src, [f"Deribit {e}" for e in errors])


def load_all(live: bool = True, data_dir=None) -> dict:
    """{"prices"|"fred"|"yields"|"dvol": Dataset}, the four sources in parallel.

    No Streamlit calls, so the page can run it in a background thread."""
    loaders = {"prices": load_prices, "fred": load_fred, "yields": load_yields, "dvol": load_dvol}
    if not live:
        return {k: fn(data_dir=data_dir, live=False) for k, fn in loaders.items()}
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {k: ex.submit(fn, data_dir=data_dir) for k, fn in loaders.items()}
        return {k: f.result() for k, f in futs.items()}


def write_fallbacks(data_dir: Path | None = None) -> dict:
    """Refresh the committed fallbacks from live (real values only, today's partial bar dropped).

    Each file is written on its own: a dead source (FRED times out from GitHub
    Actions) leaves its CSV as it was and does not block the others. Raises
    after writing what it could, naming the sources that failed."""
    d = data_dir or DATA_DIR
    out, failed = {}, []
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    steps = (
        (PRICES_CSV, lambda: load_prices(data_dir=d),
         lambda ds: ds.df[ds.df.index < today].astype(float).round(4).to_csv(d / PRICES_CSV, date_format="%Y-%m-%d")),
        (FRED_CSV, lambda: load_fred(data_dir=d, timeout=40),
         lambda ds: ds.df[ds.df.index >= "1995-01-01"].to_csv(d / FRED_CSV, date_format="%Y-%m-%d",
                                                              float_format="%.3f")),
        (YIELDS_CSV, lambda: load_yields(data_dir=d),
         lambda ds: ds.df.to_csv(d / YIELDS_CSV, date_format="%Y-%m-%d", float_format="%.2f")),
    )
    for name, load, write in steps:
        try:
            ds = load()
            if ds.errors:
                raise RuntimeError("; ".join(ds.errors))
            write(ds)
            out[name] = (d / name).stat().st_size
        except Exception as ex:   # keep going; report below
            failed.append(f"{name}: {ex}")
    if failed:
        raise RuntimeError(f"wrote {sorted(out) or 'nothing'}; failed {'; '.join(failed)}")
    return out


# --------------------------------------------------------------------- maths
def window(s, years: float, end=None):
    s = s.dropna() if isinstance(s, pd.Series) else s.dropna(how="all")
    if s.empty:
        return s
    end = pd.Timestamp(end) if end is not None else s.index[-1]
    return s[(s.index > end - pd.DateOffset(days=int(round(365.25 * years)))) & (s.index <= end)]


def rebase(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({c: df[c] / df[c].dropna().iloc[0] * 100 for c in df.columns if df[c].notna().any()})


def period_return(s: pd.Series, period: str) -> float:
    """% change over '1M' / '3M' / 'YTD' / '1Y' ending at the last close."""
    s = s.dropna()
    if s.empty:
        return np.nan
    end = s.index[-1]
    if period == "YTD":
        base = s[s.index.year < end.year]
    else:
        n = {"1M": 1, "3M": 3, "1Y": 12}[period]
        base = s[s.index <= end - pd.DateOffset(months=n)]
    return float((s.iloc[-1] / base.iloc[-1] - 1) * 100) if len(base) else np.nan


def yoy(s: pd.Series) -> pd.Series:
    """% change on the same date a year earlier (monthly or quarterly series)."""
    s = s.dropna()
    prev = s.reindex(s.index - pd.DateOffset(years=1))
    return pd.Series((s.values / prev.values - 1) * 100, index=s.index).dropna()


def monthly_returns(s: pd.Series) -> pd.Series:
    """% change of each calendar month's last close over the previous month's (index = month start)."""
    s = s.dropna()
    if s.empty:
        return pd.Series(dtype=float)
    last = s.groupby(s.index.to_period("M")).last()
    r = (last / last.shift(1) - 1).dropna() * 100
    r.index = r.index.to_timestamp()
    return r


def drawdown(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return (s / s.cummax() - 1) * 100


def realised_vol(s: pd.Series, n: int = 30, ann: int = 365) -> pd.Series:
    r = np.log(s.dropna()).diff()
    return r.rolling(n).std() * np.sqrt(ann) * 100


def rolling_corr(a: pd.Series, b: pd.Series, n: int = 60) -> pd.Series:
    """Correlation of daily log returns on dates both have (b's calendar)."""
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    r = np.log(df).diff().dropna()
    return r.iloc[:, 0].rolling(n).corr(r.iloc[:, 1]).dropna()
