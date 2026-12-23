"""Macro Vitals: chart list, maths and Kalshi parsing. No Streamlit or plotly here.

Sean asked (29 Nov 2026) for a US macro dashboard in the style of econvitals.org
(https://econvitals.org/): a standing single-scroll page of the macro series that
matter for crypto. It is our own: our titles and captions, no images, text,
composite score or estimates copied from them. Every chart is drawn from free
public source data and nothing is filled or invented (a missing date stays
missing):

* FRED, keyless ``fredgraph.csv`` (CPI, PCE, Cleveland Fed, UMich, Atlanta Fed
  GDPNow, BLS/BEA/Census/Fed H.4.1 series, Treasury yields, NFCI, ICE BofA OAS,
  OECD yields), fetched in one request through ``lib.data_hub`` with the
  committed ``data/macrovitals_fred.csv`` (real FRED values) as the fallback for
  when Streamlit Cloud cannot reach FRED.
* Kalshi's public FOMC markets (no key), through ``lib.data_hub``. No fallback:
  if Kalshi does not answer, the Fed path charts say so and are skipped.

Refresh the committed fallback:
``python3 tools/build_macro_vitals_cache.py``

Adding a chart: append a ``Chart`` to ``CHARTS`` with an existing ``kind``
(``lib.macro_vitals_charts.KINDS``) and a section from ``SECTIONS``; list every
FRED id it reads in ``ids`` and rebuild the CSV.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FRED_CSV = "macrovitals_fred.csv"
CSV_START = "2000-01-01"
# Series kept in the committed CSV from their first observation (charts that need the long history).
FULL_HISTORY = ("OPHNFB", "PAYEMS")
EPOP_COMPARE_CSV = "oecd_epop_compare.csv"   # OECD LFS rebuild, tools/build_oecd_epop_compare.py
# Grocery prices, official CPI vs RESET scanner index (tools/build_grocery_scanner_cache.py)
RESET_GROCERY_CSV = "reset_grocery_cpi_emulating.csv"
BLS_GROCERY_CSV = "bls_grocery_cpi.csv"
# BLS relative importance (share of the CPI-U, %), December 2024, from
# https://www.bls.gov/cpi/tables/relative-importance/2024.xlsx (Table 1). Used as the spending weights.
GROCERY_RI_DEC2024 = {"F11": 8.043}
GROCERY_ITEMS = (   # (label, RESET item code, BLS CPI series)
    ("Groceries\n(food at home)", "F11", "CUUR0000SAF11"),
    ("Lettuce", "FL021", "CUUR0000SEFL02"),
    ("Tomatoes", "FL031", "CUUR0000SEFL03"),
    ("Ground beef", "FC011", "CUUR0000SEFC01"),
    ("Beef roasts", "FC021", "CUUR0000SEFC02"),
    ("Beef steaks", "FC031", "CUUR0000SEFC03"),
    ("Other beef\nand veal", "FC041", "CUUR0000SEFC04"),
    ("Candy and\nchewing gum", "FR021", "CUUR0000SEFR02"),
)
# NBER business-cycle peak quarters since 1948 (https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions).
# Productivity growth is measured peak to peak so each cycle has a whole expansion and recession.
NBER_PEAKS = ("1948Q4", "1953Q2", "1957Q3", "1960Q2", "1969Q4", "1973Q4", "1980Q1", "1990Q3",
              "2001Q1", "2007Q4", "2019Q4")
PATH_MEETINGS = 5          # Kalshi quotes thin, scattered strikes beyond ~5 meetings out
SECTIONS = ("Inflation", "Labor", "Growth", "Rates & Fed", "Fed path odds", "Dollar & global",
            "Liquidity & financial conditions")


@dataclass(frozen=True)
class Chart:
    key: str
    section: str
    title: str
    kind: str
    caption: str               # our own one-liner; the page adds source and latest value
    ids: tuple = ()            # FRED series this chart reads ((): Kalshi charts)
    args: dict = field(default_factory=dict)


C = Chart
CHARTS: tuple[Chart, ...] = (
    # ------------------------------------------------------------------ Inflation
    C("cpi", "Inflation", "Consumer prices: headline and core CPI (% y/y)", "yoy",
      "Year-on-year change in the CPI for all items and for all items less food and energy.",
      ("CPIAUCSL", "CPILFESL"),
      dict(series=[("CPIAUCSL", "Headline CPI"), ("CPILFESL", "Core CPI")], years=6, target=None)),
    C("pce", "Inflation", "The Fed's gauge: headline, core and core services PCE prices (% y/y)", "yoy",
      "Year-on-year change in the PCE price index: headline, excluding food and energy, and services excluding "
      "energy and housing (\"supercore\"), against the Fed's 2% goal. Core services added 30 Nov 2026 after the "
      "27 Nov Ecoinometrics issue flagged all three rising for a third month.",
      ("PCEPI", "PCEPILFE", "IA001260M"),
      dict(series=[("PCEPI", "Headline PCE"), ("PCEPILFE", "Core PCE"),
                   ("IA001260M", "Core services ex-housing")], years=8, target=2.0)),
    C("core_pce_ann", "Inflation", "Core PCE momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in the core PCE price index (excludes food and energy), annualised (bars), against "
      "the 3-month annualised change (line). Shows the recent pace that the year-on-year rate lags. "
      "Added 5 Dec 2026 after the October PCE release.",
      ("PCEPILFE",),
      dict(series="PCEPILFE", mode="pct_ann", ma=3, years=4, unit="%", scale=1.0)),
    C("mkt_core_pce_ann", "Inflation",
      "Market-based core PCE momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in the market-based core PCE price index (excluding food and energy, and leaving out "
      "most prices that are imputed rather than observed in market transactions), annualised (bars), against the "
      "3-month annualised change (line). Added 23 Dec 2026 after the November PCE release.",
      ("DPCXRG3M086SBEA",),
      dict(series="DPCXRG3M086SBEA", mode="pct_ann", ma=3, years=4, unit="%", scale=1.0)),
    C("core_cpi_vs_core_pce", "Inflation", "Core inflation by the two indexes: core CPI vs core PCE (% y/y)", "yoy",
      "Twelve-month change in core consumer prices on the two main indexes: the CPI less food and energy and the "
      "PCE price index excluding food and energy. The two weight and measure items differently (housing and "
      "health care weigh differently), so their levels can drift apart while usually moving in the same direction. "
      "Added 23 Dec 2026 after the November PCE release.",
      ("CPILFESL", "PCEPILFE"),
      dict(series=[("CPILFESL", "Core CPI"), ("PCEPILFE", "Core PCE")], years=4, target=2.0)),
    C("pce_contributions", "Inflation",
      "What added to PCE inflation: housing, other core services, core goods, and food and energy",
      "pce_contributions",
      "Each month's change in the PCE price index, annualised (line), split into the contributions of housing, "
      "core services excluding housing and energy, core goods (excluding food and energy) and food and energy "
      "(stacked bars, percentage points at an annual rate). Contributions use BEA's formula for chained indexes, "
      "scaled so the parts add up to the published headline change. Housing, core goods and food and energy prices "
      "are backed out of BEA's published aggregates (PCE, core PCE, PCE excluding food, energy and housing, and "
      "core services excluding housing and energy) with the Fisher index formula. "
      "Added 23 Dec 2026 after the November PCE release.",
      ("PCE", "PCEPI", "PCEC96", "DPCCRC1M027SBEA", "DPCCRX1M020SBEA", "LA001176M", "LB001176M",
       "LA001260M", "LB001260M"),
      dict(years=4)),
    C("core_cpi_ann", "Inflation", "Core CPI momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in the CPI excluding food and energy, annualised (bars), against the 3-month "
      "annualised change (line). Shows the recent pace that the year-on-year rate lags. "
      "Added 10 Dec 2026 after the November CPI release.",
      ("CPILFESL",),
      dict(series="CPILFESL", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("headline_cpi_ann", "Inflation", "Headline CPI momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in the all-items CPI, annualised (bars), against the 3-month annualised change "
      "(line). Energy swings (November's gasoline drop) show up here long before the year-on-year rate moves. "
      "Added 10 Dec 2026 after the November CPI release.",
      ("CPIAUCSL",),
      dict(series="CPIAUCSL", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("shelter_cpi_ann", "Inflation", "Shelter CPI momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in the CPI for shelter (rent plus owners' equivalent rent and lodging), annualised "
      "(bars), against the 3-month annualised change (line). Shelter is the largest single CPI group. "
      "Added 10 Dec 2026 after the November CPI release.",
      ("CUSR0000SAH1",),
      dict(series="CUSR0000SAH1", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("used_cars_cpi_ann", "Inflation", "Used cars and trucks CPI momentum: monthly and 3-month annualised rates",
      "bars",
      "Month-on-month change in the CPI for used cars and trucks, annualised (bars), against the 3-month "
      "annualised change (line). A volatile core-goods component that moved the core reading in October and "
      "November. Added 10 Dec 2026 after the November CPI release.",
      ("CUSR0000SETA02",),
      dict(series="CUSR0000SETA02", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("grocery_cpi_vs_scanner", "Inflation",
      "Grocery prices: official CPI vs checkout scanner data, two-year annual rate", "grocery_scanner",
      "Average yearly price change over the two years to the latest month for groceries overall (food at home) "
      "and for lettuce, tomatoes, the four uncooked beef cuts and candy. Blue bars are the BLS CPI for each item; "
      "orange bars are the RESET Demonstration Project's CPI-style index built from checkout (scanner) data, which "
      "covers nearly every item sold rather than a small sample of prices. Not seasonally adjusted, so the same "
      "month two years apart is compared. Added 18 Dec 2026 after the 18 Dec EconVitals Morning Note on scanner "
      "grocery prices.",
      (), dict(years=2)),
    C("scanner_adjusted_macro", "Inflation",
      "Inflation and real growth if groceries followed scanner prices, two-year annual rate", "scanner_macro",
      "Core CPI, headline CPI and real GDP growth at an average yearly rate over the two years to the latest "
      "month, as published and as they would read if grocery prices had followed the RESET scanner index while "
      "everything else stayed official. Groceries are about 8% of the CPI, so the headline CPI shifts by roughly "
      "that share times the gap between CPI and scanner grocery inflation; core CPI leaves food out and does not "
      "move; real GDP growth moves the other way by about the same amount, because nominal spending is unchanged "
      "when measured prices change (the grocery share of the CPI is used as a stand-in for its share of consumer "
      "spending). CPI is not seasonally adjusted. Added 18 Dec 2026 after the 18 Dec EconVitals Morning Note on "
      "scanner grocery prices.",
      ("CPIAUCNS", "CPILFENS", "GDPC1"), dict(years=2)),
    C("ppi_fd_ann", "Inflation", "Producer prices: final demand momentum, monthly and 3-month annualised", "bars",
      "PPI for final demand, the broadest measure of prices received by US producers. Month-on-month change annualised (bars), against the 3-month annualised change (line). "
      "Added 15 Dec 2026 after the November PPI release.",
      ("PPIFIS",),
      dict(series="PPIFIS", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("ppi_core_ann", "Inflation", "Producer prices excluding food and energy: monthly and 3-month annualised", "bars",
      "PPI for final demand less foods and energy (core PPI). Month-on-month change annualised (bars), against the 3-month annualised change (line). "
      "Added 15 Dec 2026 after the November PPI release.",
      ("PPIFES",),
      dict(series="PPIFES", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("ppi_trade_ann", "Inflation", "Producer prices excluding food, energy and trade margins: monthly and 3-month annualised", "bars",
      "PPI for final demand less foods, energy and trade services, which strips out wholesaler and retailer margins. Month-on-month change annualised (bars), against the 3-month annualised change (line). "
      "Added 15 Dec 2026 after the November PPI release.",
      ("WPSFD49116",),
      dict(series="WPSFD49116", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("ppi_gs_ann", "Inflation", "Producer prices: goods versus services, monthly annualised", "bars_pair",
      "PPI final demand for goods and for services, month-on-month change annualised. Goods swing with energy; "
      "services are steadier. Added 15 Dec 2026 after the November PPI release.",
      ("PPIFDG", "PPIFDS"),
      dict(series=[("PPIFDG", "Goods"), ("PPIFDS", "Services")], years=3, unit="%")),
    C("cleveland", "Inflation", "Underlying inflation: Cleveland Fed trimmed-mean and median CPI", "cleveland",
      "Cleveland Fed trimmed-mean and median CPI, which strip out the most extreme price moves. "
      "Lines are 12-month averages of the monthly annualised rates; the faint lines are the monthly rates.",
      ("TRMMEANCPIM158SFRBCLE", "MEDCPIM158SFRBCLE"),
      dict(trim="TRMMEANCPIM158SFRBCLE", med="MEDCPIM158SFRBCLE", years=6)),
    C("breakevens", "Inflation", "Market inflation expectations: 5-year and 10-year breakevens and 5y5y forward",
      "lines",
      "What the Treasury/TIPS market prices for average inflation over the next 5 years (T5YIE), "
      "the next 10 years (T10YIE) and the 5 years starting 5 years out (T5YIFR).",
      ("T5YIE", "T10YIE", "T5YIFR"),
      dict(series=[("T5YIE", "5-year breakeven"), ("T10YIE", "10-year breakeven"), ("T5YIFR", "5y5y forward")],
           years=5, unit="%", target=2.0)),
    C("survey_exp", "Inflation", "Households and models: 1-year inflation expectations", "lines",
      "University of Michigan consumers' median expected inflation over the next year (MICH) "
      "and the Cleveland Fed's model-based 1-year expectation (EXPINF1YR).",
      ("MICH", "EXPINF1YR"),
      dict(series=[("MICH", "UMich survey, 1 year"), ("EXPINF1YR", "Cleveland Fed model, 1 year")], years=8, unit="%")),
    C("umich_components", "Inflation", "Consumer sentiment split: current conditions and expectations", "umich_components",
      "The two halves of the University of Michigan consumer sentiment index (1966 Q1 = 100): how households "
      "see their finances and business conditions now, and how they expect them to look over the next year. "
      "Taken from the survey's own free monthly tables, which are up to date, unlike FRED's lagged copy of the "
      "headline index. Added 18 Dec 2026 after the December final sentiment release.",
      (), dict(years=3)),
    C("household_infl_exp", "Inflation",
      "Household inflation expectations: Michigan and New York Fed surveys, 1-year and 5-year horizons",
      "household_infl_exp",
      "Median inflation households expect: University of Michigan survey for the next year and for the next "
      "5 to 10 years, and the New York Fed Survey of Consumer Expectations for one year and five years ahead. "
      "Michigan asks about prices in general; the New York Fed asks about inflation, so its readings usually "
      "run a little lower. From each survey's free monthly data: Michigan through the latest month, the "
      "New York Fed through the previous month. Added 18 Dec 2026 after the December final sentiment release.",
      (), dict(years=3)),
    # ---------------------------------------------------------------------- Labor
    C("payrolls", "Labor", "Jobs added: nonfarm payrolls, monthly change", "bars",
      "Month-on-month change in total nonfarm payroll employment, with a 3-month average.",
      ("PAYEMS",),
      dict(series="PAYEMS", mode="diff", ma=3, years=4, unit="k", scale=1.0)),
    C("private_payrolls", "Labor", "Private-sector jobs added: monthly change in private payrolls", "bars",
      "Month-on-month change in total private payroll employment (excludes government), with a 3-month average. "
      "Added 4 Dec 2026 after the November jobs report.",
      ("USPRIV",),
      dict(series="USPRIV", mode="diff", ma=3, years=4, unit="k", scale=1.0)),
    C("payroll_revision_size", "Labor", "How big are payroll revisions? Average size by year, in today's jobs",
      "revisions",
      "Average absolute gap, per year, between the first estimate of the monthly change in nonfarm payrolls and the "
      "third (after both monthly revisions, before the annual benchmark), from the BLS revisions table. Each year "
      "is rescaled by total payroll employment (today's level over that year's average) so years with fewer jobs "
      "compare fairly; hover for the unscaled figure and the share of jobs. The latest year is to date. "
      "Added 7 Dec 2026 after the November jobs report.",
      ("PAYEMS",), dict(col="rev3_1", how="abs", emp="PAYEMS")),
    C("payroll_revision_direction", "Labor", "Which way do payroll revisions go? Average net revision by year",
      "revisions",
      "Average signed gap, per year, between the first and third estimates of the monthly change in nonfarm "
      "payrolls (BLS revisions table; below zero means first prints were too high). The latest year is to date. "
      "Added 7 Dec 2026 after the November jobs report.",
      ("PAYEMS",), dict(col="rev3_1", how="net", emp="PAYEMS")),
    C("wages_ann", "Labor", "Pay growth: average hourly earnings, annualised monthly rate", "bars",
      "Month-on-month change in private average hourly earnings, annualised (bars), against the 3-month "
      "annualised change (line). Added 4 Dec 2026 after the November jobs report.",
      ("CES0500000003",),
      dict(series="CES0500000003", mode="pct_ann", ma=3, years=4, unit="%", scale=1.0)),
    C("unrate", "Labor", "Unemployment rate", "lines",
      "Share of the labour force that is unemployed (U-3).",
      ("UNRATE",), dict(series=[("UNRATE", "Unemployment rate")], years=10, unit="%")),
    C("participation", "Labor", "Who is in the workforce: labour force participation, overall and ages 25-54", "lines",
      "Share of the population that is working or looking for work: all adults 16+ (CIVPART) and the prime-age "
      "25-54 group (LNS11300060), which strips out retirement effects. Added 5 Dec 2026 after the November jobs "
      "report, when the unemployment rate fell as the labour force shrank.",
      ("CIVPART", "LNS11300060"),
      dict(series=[("CIVPART", "Participation, 16+"), ("LNS11300060", "Participation, 25-54")], years=10, unit="%")),
    C("jolts", "Labor", "Hiring appetite: job openings and the quits rate", "jolts",
      "JOLTS job openings (bars, millions) and the quits rate (line, % of employment), "
      "a gauge of workers' confidence in finding a new job.",
      ("JTSJOL", "JTSQUR"), dict(openings="JTSJOL", quits="JTSQUR", years=8)),
    C("jolts_flows", "Labor", "Job flows: private-sector hires and separations rates", "lines",
      "JOLTS private-sector hires and total separations (quits, layoffs and other), each as a % of employment. "
      "Added 2 Dec 2026 after the JOLTS release; when hires run below separations, employment is shrinking.",
      ("JTS1000HIR", "JTS1000TSR"),
      dict(series=[("JTS1000HIR", "Hires rate"), ("JTS1000TSR", "Separations rate")], years=8, unit="%")),
    C("openings_per_unemployed", "Labor", "Slack check: job openings per unemployed worker", "ratio",
      "JOLTS job openings divided by the number of unemployed people (BLS). Above 1 means more vacancies than "
      "jobseekers; the dotted line marks 1.0.",
      ("JTSJOL", "UNEMPLOY"), dict(num="JTSJOL", den="UNEMPLOY", years=12, label="Openings per unemployed worker")),
    C("beveridge", "Labor", "Beveridge curve: vacancies vs unemployment", "beveridge",
      "Each dot is a month since Dec 2000: unemployment rate (x) against the JOLTS job openings rate (y), "
      "coloured by year. Moves up and to the left mean more vacancies with less unemployment at once; the last "
      "12 months are outlined.",
      ("UNRATE", "JTSJOR"), dict(x="UNRATE", y="JTSJOR", recent=12)),
    C("tightness", "Labor", "Labour market tightness: five gauges against February 2020", "tightness",
      "Each gauge is measured in standard deviations (of its monthly values since 2015) from its February 2020 "
      "level, so 0 is the pre-pandemic market and higher is tighter. The unemployment rate is inverted so that "
      "up always means tighter.",
      ("LNS12300060", "UNRATE", "JTSJOL", "UNEMPLOY", "JTSQUR", "JTSHIR"),
      dict(base="2020-02-01", since="2015-01-01", years=4.5,
           lines=[("LNS12300060", "Employment rate, 25-54", 1), ("UNRATE", "Unemployment rate (inverted)", -1),
                  ("RATIO", "Openings per unemployed", 1), ("JTSQUR", "Quits rate", 1), ("JTSHIR", "Hires rate", 1)])),
    C("claims", "Labor", "Layoffs: initial jobless claims", "lines",
      "Weekly new unemployment insurance claims (seasonally adjusted) and their 4-week average.",
      ("ICSA",), dict(series=[("ICSA", "Initial claims")], years=3, unit="k", scale=1e-3, ma=4)),
    C("claims_continuing", "Labor", "Staying unemployed: continuing jobless claims", "lines",
      "People still drawing unemployment insurance after their first week (seasonally adjusted, weekly). "
      "Rising levels with low layoffs mean job losers are taking longer to find work.",
      ("CCSA",), dict(series=[("CCSA", "Continuing claims")], years=3, unit="k", scale=1e-3, ma=4)),
    C("epop_15plus_intl", "Labor",
      "Share of adults in work: United States vs other advanced economies, ages 15 and over", "epop_compare",
      "Employment-population ratio, annual: people aged 15 and over with a job as a % of the population aged 15 "
      "and over. The comparison line covers the 24 other advanced OECD economies; each is re-weighted to the US "
      "age and sex mix so that different age structures do not drive the gap, then averaged by population. "
      "Before 1994 not every country reports, so earlier years are chain-linked on the countries that do. "
      "Bars (right axis) show the US minus the other advanced economies, in percentage points. Annual, OECD "
      "labour force statistics. Added 16 Dec 2026 after an EconVitals Morning Note on US and international "
      "employment rates.",
      (), dict(group="15plus", start=1975)),
    C("epop_women_2554_intl", "Labor",
      "Prime-age women in work: United States vs other advanced economies, ages 25-54", "epop_compare",
      "Employment-population ratio, annual: women aged 25-54 with a job as a % of women aged 25-54. The "
      "comparison line covers the 24 other advanced OECD economies, each re-weighted to the US age mix within "
      "the group and averaged by population. Shown from 1994, when all 24 economies report; earlier years would "
      "rest on chain-linking a changing set of countries. Bars (right axis) show the US minus the other advanced "
      "economies, in percentage points. Annual, OECD labour force statistics. Added 16 Dec 2026 after an "
      "EconVitals Morning Note on US and international employment rates.",
      (), dict(group="w2554", start=1994)),
    # --------------------------------------------------------------------- Growth
    C("gdp", "Growth", "Economic growth: real GDP, quarter on quarter annualised", "bars",
      "Real GDP growth, annualised quarterly rate (BEA), with the average of the last four quarters as a line "
      "(added 5 Dec 2026 to show the trend behind the volatile quarterly prints).",
      ("A191RL1Q225SBEA",),
      dict(series="A191RL1Q225SBEA", mode="level", ma=4, ma_unit="quarter", years=8, unit="%", scale=1.0)),
    C("gdpnow", "Growth", "The running estimate: Atlanta Fed GDPNow vs reported GDP", "gdpnow",
      "Atlanta Fed GDPNow's latest estimate for each quarter (dots) against BEA's reported growth (bars). "
      "The last dot is the current-quarter estimate.",
      ("GDPNOW", "A191RL1Q225SBEA"), dict(now="GDPNOW", actual="A191RL1Q225SBEA", years=5)),
    # ------------------------------------- 23 Dec 2026: BEA GDP third estimate, Q3 2026
    C("final_sales_private_q", "Growth",
      "Private demand: final sales to private domestic purchasers, quarterly (annualised) and over four quarters",
      "bars",
      "Real final sales to private domestic purchasers (consumer spending plus private fixed investment, leaving out "
      "inventories, trade and government): growth in each quarter at an annual rate (bars) and the change from the same "
      "quarter a year earlier (line). A steadier read on private spending than GDP itself. BEA via FRED. "
      "Added 23 Dec 2026 after the Q3 2026 GDP third estimate.",
      ("PB0000031Q225SBEA", "PE0000031Q156NBEA"),
      dict(series="PB0000031Q225SBEA", mode="level", line="PE0000031Q156NBEA", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("gpdi_q", "Growth", "Private investment: gross private domestic investment, quarterly (annualised) and over four quarters",
      "bars",
      "Real gross private domestic investment (business fixed investment, homebuilding and the change in inventories): "
      "growth in each quarter at an annual rate (bars) and the change from the same quarter a year earlier (line). "
      "Inventories make this the most volatile part of GDP. BEA via FRED. "
      "Added 23 Dec 2026 after the Q3 2026 GDP third estimate.",
      ("A006RL1Q225SBEA", "B006RO1Q156NBEA"),
      dict(series="A006RL1Q225SBEA", mode="level", line="B006RO1Q156NBEA", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("indpro", "Growth", "Factory and mining output: industrial production (% y/y)", "yoy",
      "Year-on-year change in the Fed's industrial production index.",
      ("INDPRO",), dict(series=[("INDPRO", "Industrial production")], years=8, target=None)),
    C("real_pce_ann", "Growth", "Real consumer spending momentum: monthly and 3-month annualised rates", "bars",
      "Month-on-month change in real (inflation-adjusted) personal consumption expenditures, annualised (bars), "
      "against the 3-month annualised change (line). Added 23 Dec 2026 after the November PCE release.",
      ("PCEC96",),
      dict(series="PCEC96", mode="pct_ann", ma=3, years=4, unit="%", scale=1.0)),
    C("saving_rate", "Growth", "Household saving: personal saving as a share of disposable income", "lines",
      "Personal saving as a percentage of disposable personal income (BEA, monthly, seasonally adjusted). "
      "Added 23 Dec 2026 after the November PCE release.",
      ("PSAVERT",),
      dict(series=[("PSAVERT", "Personal saving rate")], years=6, unit="%")),
    C("retail", "Growth", "Consumer demand: retail and food services sales (% y/y)", "yoy",
      "Year-on-year change in nominal retail and food services sales (Census).",
      ("RSAFS",), dict(series=[("RSAFS", "Retail sales")], years=8, target=None)),
    C("retail_momentum", "Growth", "Retail sales momentum: monthly and 3-month annualised rates", "bars",
      "Census retail and food services sales (nominal, seasonally adjusted). Month-on-month change at an annual "
      "rate (bars), against the 3-month annualised change (line), so a single noisy month can be read against the "
      "recent trend. The 1-month bars are annualised, not the plain monthly percent change in the Census release. "
      "Added 16 Dec 2026 after the November retail sales release.",
      ("RSAFS",),
      dict(series="RSAFS", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("retail_ex_food_momentum", "Growth", "Store sales excluding restaurants: monthly and 3-month annualised rates", "bars",
      "Census retail trade sales excluding food services and drinking places (nominal, seasonally adjusted), i.e. "
      "goods bought in stores and online without restaurants and bars. Month-on-month change at an annual rate "
      "(bars), against the 3-month annualised change (line). Added 16 Dec 2026 after the November retail sales release.",
      ("RSXFS",),
      dict(series="RSXFS", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("retail_categories_yoy", "Growth", "Where spending grows: online, restaurants, autos and gasoline sales (% y/y)", "yoy",
      "Year-on-year change in nominal sales (Census, seasonally adjusted) for nonstore retailers (mostly online), "
      "food services and drinking places, motor vehicle and parts dealers, and gasoline stations. Gasoline sales "
      "move with pump prices as well as volumes. Added 16 Dec 2026 after the November retail sales release.",
      ("RSNSR", "RSFSDP", "RSMVPD", "RSGASS"),
      dict(series=[("RSNSR", "Nonstore (online)"), ("RSFSDP", "Food services and drinking places"),
                   ("RSMVPD", "Motor vehicles and parts"), ("RSGASS", "Gasoline stations")], years=8, target=None)),
    C("core_capgoods_orders_ann", "Growth",
      "Business equipment demand: core capital goods orders, monthly and 3-month annualised rates", "bars",
      "Census new orders for nondefense capital goods excluding aircraft (nominal, seasonally adjusted), a proxy for "
      "business equipment investment plans. Month-on-month change at an annual rate (bars), against the 3-month "
      "annualised change (line). The 1-month bars are annualised, not the plain monthly percent change in the "
      "Census release. Added 23 Dec 2026 after the November durable goods orders release.",
      ("NEWORDER",),
      dict(series="NEWORDER", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("core_capgoods_shipments_ann", "Growth",
      "Business equipment delivered: core capital goods shipments, monthly and 3-month annualised rates", "bars",
      "Census shipments of nondefense capital goods excluding aircraft (nominal, seasonally adjusted), the equipment "
      "actually delivered rather than ordered. Month-on-month change at an annual rate (bars), against the 3-month "
      "annualised change (line). Added 23 Dec 2026 after the November durable goods orders release.",
      ("ANXAVS",),
      dict(series="ANXAVS", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("core_capgoods_yoy", "Growth", "Business equipment orders and shipments: core capital goods (% y/y)", "yoy",
      "Change from a year earlier in new orders and in shipments of nondefense capital goods excluding aircraft "
      "(Census, nominal, seasonally adjusted). The yearly comparison smooths monthly swings and shows whether "
      "equipment demand is still above last year's level. Added 23 Dec 2026 after the November durable goods "
      "orders release.",
      ("NEWORDER", "ANXAVS"),
      dict(series=[("NEWORDER", "New orders"), ("ANXAVS", "Shipments")], years=3, target=None)),
    C("durables_ex_transport_ann", "Growth",
      "Durable goods orders excluding transportation: monthly and 3-month annualised rates", "bars",
      "Census new orders for durable goods excluding transportation equipment (nominal, seasonally adjusted), which "
      "leaves out the large, irregular aircraft and vehicle orders. Month-on-month change at an annual rate (bars), "
      "against the 3-month annualised change (line). Added 23 Dec 2026 after the November durable goods orders "
      "release.",
      ("ADXTNO",),
      dict(series="ADXTNO", mode="pct_ann", ma=3, years=3, unit="%", scale=1.0)),
    C("productivity_q", "Growth", "Output per hour: US productivity growth, quarterly (annualised) and over four quarters",
      "bars",
      "Nonfarm business output per hour (BLS): growth in each quarter at an annual rate (bars) and the change from "
      "the same quarter a year earlier (line). Added 9 Dec 2026 after the revised Q3 productivity release.",
      ("PRS85006092", "PRS85006091"),
      dict(series="PRS85006092", mode="level", line="PRS85006091", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("ulc_q", "Growth", "Labour costs: unit labour cost growth, quarterly (annualised) and over four quarters", "bars",
      "Nonfarm business unit labour costs (compensation per unit of output): growth in each quarter at an annual "
      "rate (bars) and the change from a year earlier (line). Added 9 Dec 2026 after the revised Q3 productivity "
      "release.",
      ("PRS85006112", "PRS85006111"),
      dict(series="PRS85006112", mode="level", line="PRS85006111", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("comp_q", "Growth", "Pay per hour: hourly compensation growth, quarterly (annualised) and over four quarters",
      "bars",
      "Nonfarm business hourly compensation: growth in each quarter at an annual rate (bars) and the change from a "
      "year earlier (line). Added 9 Dec 2026 after the revised Q3 productivity release.",
      ("PRS85006102", "PRS85006101"),
      dict(series="PRS85006102", mode="level", line="PRS85006101", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("hours_q", "Growth", "Hours worked: nonfarm business hours growth, quarterly (annualised) and over four quarters",
      "bars",
      "Total hours worked in the nonfarm business sector: growth in each quarter at an annual rate (bars) and the "
      "change from a year earlier (line). Output growth with flat hours is what lifts productivity. Added 9 Dec "
      "2026 after the revised Q3 productivity release.",
      ("PRS85006032", "PRS85006031"),
      dict(series="PRS85006032", mode="level", line="PRS85006031", line_name="4-quarter change",
           years=3, unit="%", scale=1.0)),
    C("productivity_cycles", "Growth", "US Productivity Growth by Business Cycle", "cycles",
      "Average annual growth of output per hour in the nonfarm business sector (BLS), compounded from one NBER "
      "business-cycle peak quarter to the next; the last bar runs from the 2019 peak to the latest quarter, so that "
      "cycle is not finished. The dotted line is the average since 1947. Added 6 Dec 2026 to put the AI "
      "productivity debate in historical context.",
      ("OPHNFB",), dict(series="OPHNFB", peaks=NBER_PEAKS)),
    C("corp_cashflow_capex", "Growth", "Corporate cash flow vs capital spending, all US corporations ($bn, SAAR)",
      "corp_flows",
      "Fed Z.1 flow of funds, nonfinancial plus domestic financial corporations added together: cash flow (gross "
      "saving incl. foreign earnings retained abroad, after capital-consumption adjustment) against total capital "
      "spending (nonfinancial capital expenditures plus financial-sector gross fixed investment). Added 14 Dec 2026 "
      "after the Q3 Z.1 release. Single-company hyperscaler figures are from filings, not free series, so are not shown.",
      ("BOGZ1FA106000125Q", "BOGZ1FA796000105Q", "BOGZ1FA105050005Q", "FBGFEEQ027S"),
      dict(cf=("BOGZ1FA106000125Q", "BOGZ1FA796000105Q"), capex=("BOGZ1FA105050005Q", "FBGFEEQ027S"), years=15,
           mode="levels")),
    C("corp_financing_surplus", "Growth", "Do corporations fund their own investment? Financing surplus as % of capital spending",
      "corp_flows",
      "Cash flow minus capital spending, as a share of capital spending, using four-quarter sums, for all US "
      "corporations (Fed Z.1). Above zero means corporations generate more cash than they invest; below zero they must "
      "borrow or issue shares. Added 14 Dec 2026; the five-hyperscaler comparison needs company filings and is not shown.",
      ("BOGZ1FA106000125Q", "BOGZ1FA796000105Q", "BOGZ1FA105050005Q", "FBGFEEQ027S"),
      dict(cf=("BOGZ1FA106000125Q", "BOGZ1FA796000105Q"), capex=("BOGZ1FA105050005Q", "FBGFEEQ027S"), years=25,
           mode="surplus")),
    C("saving_investment_gdp", "Growth", "US saving and investment as a share of GDP", "gdp_share",
      "Gross saving (national saving before depreciation) against gross domestic investment (private plus "
      "government), both as % of nominal GDP (BEA NIPA, quarterly). Investment above saving is the gap financed by "
      "borrowing from abroad, which is the other side of the current-account deficit. Added 15 Dec 2026 after an "
      "EconVitals post on the AI boom and the trade deficit.",
      ("GSAVE", "GPDI", "A782RC1Q027SBEA", "GDP"),
      dict(parts=[("Gross saving", (("GSAVE", 1.0),), "q", 1.0),
                  ("Gross domestic investment", (("GPDI", 1.0), ("A782RC1Q027SBEA", 1.0)), "q", 1.0)], years=26)),
    C("starts_by_type", "Growth", "Homebuilding by type: single-family and multifamily (5+ units) housing starts", "lines",
      "New privately owned housing units started, single-family homes and units in buildings with five or more "
      "units, thousands at a seasonally adjusted annual rate (Census/HUD via FRED). Single-family starts track "
      "demand for owner-occupied homes; multifamily starts are lumpier and follow apartment construction. "
      "Added 17 Dec 2026 after the November residential construction release.",
      ("HOUST1F", "HOUST5F"),
      dict(series=[("HOUST1F", "Single-family"), ("HOUST5F", "Multifamily (5+ units)")], years=10, unit="k")),
    C("permits_by_type", "Growth", "Plans to build by type: single-family and multifamily (5+ units) building permits", "lines",
      "New privately owned housing units authorised by building permits, single-family homes and units in "
      "buildings with five or more units, thousands at a seasonally adjusted annual rate (Census via FRED). "
      "Permits lead starts, so they show what builders plan to begin next. "
      "Added 17 Dec 2026 after the November residential construction release.",
      ("PERMIT1", "PERMIT5"),
      dict(series=[("PERMIT1", "Single-family"), ("PERMIT5", "Multifamily (5+ units)")], years=10, unit="k")),
    C("completions", "Growth", "Homes finished: housing completions, all units", "lines",
      "New privately owned housing units completed, thousands at a seasonally adjusted annual rate (Census/HUD "
      "via FRED), with a 3-month average to smooth the noisy monthly readings. Completions lag starts and drive "
      "new supply coming onto the market. "
      "Added 17 Dec 2026 after the November residential construction release.",
      ("COMPUTSA",),
      dict(series=[("COMPUTSA", "Completions")], years=10, unit="k", ma=3)),
    # --------------------------------------------------------------- Rates & Fed
    C("fedfunds", "Rates & Fed", "Policy rate: fed funds target range and effective rate", "fedrange",
      "The FOMC's target range for the federal funds rate (band) and the effective rate banks actually trade at.",
      ("DFEDTARU", "DFEDTARL", "EFFR"), dict(upper="DFEDTARU", lower="DFEDTARL", effr="EFFR", years=5)),
    C("yields", "Rates & Fed", "Treasury yields: 2-year and 10-year", "lines",
      "Constant-maturity Treasury yields, daily.",
      ("DGS2", "DGS10"), dict(series=[("DGS2", "2-year"), ("DGS10", "10-year")], years=4, unit="%")),
    C("curve", "Rates & Fed", "Yield curve: 10y-2y and 10y-3m spreads", "lines",
      "10-year minus 2-year and 10-year minus 3-month Treasury yields, in percentage points. Below zero is inverted.",
      ("T10Y2Y", "T10Y3M"),
      dict(series=[("T10Y2Y", "10y minus 2y"), ("T10Y3M", "10y minus 3m")], years=6, unit=" pp", zero=True)),
    C("real10", "Rates & Fed", "Real rates: 10-year TIPS yield vs nominal 10-year", "lines",
      "The 10-year inflation-indexed (TIPS) yield, the market's real borrowing cost, next to the nominal 10-year.",
      ("DFII10", "DGS10"),
      dict(series=[("DFII10", "10-year real yield (TIPS)"), ("DGS10", "10-year nominal")], years=5, unit="%")),
    C("walcl", "Rates & Fed", "Fed balance sheet: total assets", "lines",
      "Federal Reserve total assets (H.4.1, Wednesday level), in $ trillions.",
      ("WALCL",), dict(series=[("WALCL", "Fed total assets")], years=6, unit=" $tn", scale=1e-6)),
    # ------------------------------------------------------------- Fed path odds
    C("kalshi_path", "Fed path odds", "Where the market sees the Fed going: implied rate by meeting", "kalshi_path",
      "Kalshi's traded odds for the upper bound of the target range after each FOMC meeting, "
      "turned into an expected rate, against today's range.",
      ("DFEDTARU",), dict(upper="DFEDTARU")),
    C("kalshi_next", "Fed path odds", "Next FOMC meetings: probability of each target range", "kalshi_next",
      "Kalshi's traded odds for the upper bound of the target range after the next two FOMC meetings.",
      ()),
    # ---------------------------------------------------------- Dollar & global
    C("dollar", "Dollar & global", "The dollar: Fed broad trade-weighted index", "lines",
      "Fed broad trade-weighted US dollar index against a basket of major trading partners (Jan 2006 = 100).",
      ("DTWEXBGS",), dict(series=[("DTWEXBGS", "Broad dollar index")], years=6, unit="")),
    C("trade_balance", "Dollar & global", "US trade balance: goods and services, monthly with 3-month average", "bars",
      "Monthly US balance on goods and services (Census / BEA, seasonally adjusted); below zero is a deficit. "
      "Bars are the month, the line is the 3-month average. Added 9 Dec 2026 after the October trade report.",
      ("BOPGSTB",),
      dict(series="BOPGSTB", mode="level", ma=3, years=3, unit="$bn", scale=1e-3)),
    C("trade_deficit_gdp", "Dollar & global", "US trade deficit as a share of GDP (goods and services, quarterly)",
      "gdp_share",
      "Balance-of-payments deficit on goods and services (Census / BEA), each quarter's three months added and "
      "annualised, as a % of nominal GDP. Shows the deficit relative to the size of the economy rather than in "
      "dollars. Added 15 Dec 2026 after an EconVitals post on the trade deficit and the AI-related import boom; "
      "the data-center-goods split needs detailed Census product data and is not shown.",
      ("BOPGSTB", "GDP"),
      dict(parts=[("Trade deficit", (("BOPGSTB", 1.0),), "m", -1e-3)], years=26)),
    C("trade_flows", "Dollar & global", "Trade flows: US exports and imports, % change from a year earlier", "yoy",
      "Year-on-year change in nominal US exports and imports of goods and services (BEA, seasonally adjusted). "
      "Added 9 Dec 2026 after the October trade report.",
      ("BOPTEXP", "BOPTIMP"),
      dict(series=[("BOPTEXP", "Exports"), ("BOPTIMP", "Imports")], years=3, target=None)),
    C("imports_by_country_2y", "Dollar & global",
      "Where US goods imports rose and fell: change by trading partner over two years ($bn)", "country_change",
      "Change in US goods imports from each trading partner (Census basis, customs value, not seasonally "
      "adjusted): the 12 months through the latest month against the same 12 months two years earlier. Partners "
      "with a change of at least $5bn either way are shown; areas and special groups (EU, Asia, USMCA, ...) are "
      "left out. One year earlier is skipped because the 2025 tariff front-running distorted it. "
      "Added 9 Dec 2026 after the 9 Dec EconVitals Morning Note on the import surge. Singapore is always shown, "
      "with a hatched bar, even when its change is under $5bn (10 Dec 2026).",
      (), dict(years_apart=2, min_abs_bn=5.0, always=("Singapore",))),
    # ------------------------------------- 18 Dec 2026: BEA international transactions / investment position, Q3 2026
    C("current_account_gdp", "Dollar & global",
      "US current account balance as a share of GDP (quarterly, annualised)", "gdp_share",
      "Balance on the current account (BEA international transactions: trade in goods and services plus "
      "cross-border income and transfers), seasonally adjusted and multiplied by four, as a % of nominal GDP. "
      "Below zero the US pays more to the rest of the world than it receives. Broader than the goods-and-services "
      "trade deficit chart above, which leaves out income and transfers. Added 18 Dec 2026 after the Q3 2026 "
      "international transactions release.",
      ("IEABC", "GDP"),
      dict(parts=[("Current account", (("IEABC", 1.0),), "q", 4e-3)], years=27)),
    C("current_account_components", "Dollar & global",
      "What makes up the US current account: goods, services, primary and secondary income (% of GDP)",
      "ca_components",
      "The four current-account balances each quarter, seasonally adjusted and annualised, as a % of nominal GDP "
      "(stacked bars), with the current-account balance as a line. Goods is the deficit; the services surplus "
      "offsets part of it; primary income is cross-border investment income and pay, secondary income is "
      "transfers such as taxes and aid. Added 18 Dec 2026 after the Q3 2026 international transactions release.",
      ("IEABCG", "IEABCS", "IEABCPI", "IEABCSI", "IEABC", "GDP"),
      dict(parts=[("Goods", "IEABCG"), ("Services", "IEABCS"), ("Primary income", "IEABCPI"),
                  ("Secondary income", "IEABCSI")], total=("Current account", "IEABC"), start="2024-01-01")),
    C("financial_account_gdp", "Dollar & global",
      "How the US finances its deficit: cross-border financial flows by type (% of GDP)", "fin_account",
      "Left: net US purchases of foreign financial assets. Right: net foreign purchases of US assets "
      "(US liabilities). Each quarter, seasonally adjusted and annualised, as a % of nominal GDP, split into "
      "direct investment, portfolio investment, other investment (bank deposits and loans) and, for assets, "
      "reserve assets; financial derivatives are left out. The line is each side's total. Added 18 Dec 2026 "
      "after the Q3 2026 international transactions release.",
      ("IEAADI", "IEAAPI", "IEAAOI", "IEAAR", "IEAA", "IEAIDI", "IEAIPI", "IEAIOI", "IEAI", "IEANLF", "GDP"),
      dict(assets=[("Direct investment", "IEAADI"), ("Portfolio investment", "IEAAPI"),
                   ("Other investment", "IEAAOI"), ("Reserve assets", "IEAAR")],
           assets_total=("Total assets", "IEAA"),
           liabilities=[("Direct investment", "IEAIDI"), ("Portfolio investment", "IEAIPI"),
                        ("Other investment", "IEAIOI")],
           liabilities_total=("Total liabilities", "IEAI"), net="IEANLF", start="2024-01-01")),
    C("iip_gdp", "Dollar & global",
      "US assets abroad and foreign-owned US assets as a share of GDP, with the net position", "iip_gdp",
      "Quarter-end value of US residents' foreign assets and of foreign residents' US assets (BEA international "
      "investment position, market value, including financial derivatives), each as a % of nominal GDP (lines), "
      "and the net position, assets minus liabilities (bars). A negative net position means the US owes more to "
      "the rest of the world than it owns abroad. Added 18 Dec 2026 after the Q3 2026 investment position release.",
      ("GDP",), dict(years=21)),
    C("primary_income_balance", "Dollar & global",
      "Balance on primary income: US investment income and pay received from abroad minus paid to foreigners ($bn)",
      "lines",
      "Quarterly balance on primary income (BEA international transactions, seasonally adjusted, billions of "
      "dollars): income US residents earn on foreign investments and work abroad, less what foreign residents "
      "earn on US investments and work in the US. Added 18 Dec 2026 after the Q3 2026 international transactions "
      "release.",
      ("IEABCPI",),
      dict(series=[("IEABCPI", "Primary income balance")], years=27, unit="$bn", scale=1e-3, zero=True,
           quarter=True)),
    C("g10", "Dollar & global", "Global yields: US, Germany, UK, Japan, Canada and Singapore 10-year", "g10",
      "Monthly average 10-year government bond yields (OECD via FRED) with the US 10-year as a monthly average, "
      "plus the Singapore 10-year SGS benchmark yield (monthly average of primary-dealer bid rates, MAS). "
      "Singapore added 10 Dec 2026.",
      ("IRLTLT01DEM156N", "IRLTLT01GBM156N", "IRLTLT01JPM156N", "IRLTLT01CAM156N", "DGS10"),
      dict(series=[("DGS10", "US"), ("IRLTLT01DEM156N", "Germany"), ("IRLTLT01GBM156N", "UK"),
                   ("IRLTLT01JPM156N", "Japan"), ("IRLTLT01CAM156N", "Canada"),
                   ("SGS10Y", "Singapore")], years=8)),
    # ---------------------------------------------- Liquidity & financial conditions
    C("nfci", "Liquidity & financial conditions", "Financial conditions: Chicago Fed NFCI", "lines",
      "Chicago Fed National Financial Conditions Index. Above zero is tighter than average, below zero looser.",
      ("NFCI",), dict(series=[("NFCI", "NFCI")], years=8, unit="", zero=True)),
    C("hyoas", "Liquidity & financial conditions", "Credit stress: US high-yield spread (OAS)", "lines",
      "ICE BofA US High Yield option-adjusted spread over Treasuries, in percentage points "
      "(FRED carries only the last three years of this series).",
      ("BAMLH0A0HYM2",), dict(series=[("BAMLH0A0HYM2", "HY OAS")], years=3, unit=" pp")),
    C("ebp", "Liquidity & financial conditions", "Credit risk appetite: the excess bond premium", "lines",
      "Federal Reserve Board's excess bond premium: the part of US corporate bond spreads that default risk does not "
      "explain, in percentage points. Above zero means investors demand extra pay for credit risk, below zero "
      "less than usual. Monthly. Added 15 Dec 2026 after the EconVitals Monthly Risk Monitor.",
      (), dict(series=[("EBP", "Excess bond premium")], years=15, unit=" pp", zero=True,
               source_note="Federal Reserve Board FEDS Note, excess bond premium (committed CSV)")),
    C("repo_iorb", "Liquidity & financial conditions", "Funding pressure: overnight repo rate minus the rate on reserves", "spread_bp",
      "Secured Overnight Financing Rate (SOFR) less the interest rate on reserve balances (IORB), in basis points. "
      "Above zero, repo borrowers pay more than the Fed pays banks to hold reserves, a sign reserves are getting "
      "scarce. Daily from IORB's start in July 2021. Added 15 Dec 2026 after the EconVitals Monthly Risk Monitor.",
      ("SOFR", "IORB"), dict(a="SOFR", b="IORB", years=3, label="SOFR minus IORB")),
    C("termprem", "Liquidity & financial conditions", "Compensation for holding long bonds: 10-year term premium", "lines",
      "Kim-Wright estimate of the 10-year Treasury term premium (Federal Reserve Board model), in percentage "
      "points: the extra yield investors demand for locking money up for ten years. Added 15 Dec 2026 after the "
      "EconVitals Monthly Risk Monitor, which tracks the New York Fed's similar ACM measure.",
      ("THREEFYTP10",), dict(series=[("THREEFYTP10", "Term premium")], years=10, unit=" pp", zero=True)),
)


def sections() -> list[tuple[str, list[Chart]]]:
    return [(s, [c for c in CHARTS if c.section == s]) for s in SECTIONS if any(c.section == s for c in CHARTS)]


def anchor(*parts) -> str:
    return "mv-" + "-".join(re.sub(r"[^a-z0-9]+", "-", str(p).lower()).strip("-") for p in parts)


def fred_ids() -> list[str]:
    """Every FRED id the page reads, in chart order, no duplicates."""
    return list(dict.fromkeys(i for c in CHARTS for i in c.ids))


# --------------------------------------------------------------------- maths
def window(s: pd.Series, years: float) -> pd.Series:
    s = s.dropna()
    if s.empty:
        return s
    return s[s.index > s.index[-1] - pd.DateOffset(days=int(round(365.25 * years)))]


def yoy(s: pd.Series) -> pd.Series:
    """% change on the same date a year earlier (monthly series); a missing base month stays missing."""
    s = s.dropna()
    prev = s.reindex(s.index - pd.DateOffset(years=1))
    return pd.Series((s.values / prev.values - 1) * 100, index=s.index).dropna()


def ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den on the dates both have a value (no fill)."""
    both = pd.concat([num.dropna(), den.dropna()], axis=1, join="inner")
    return (both.iloc[:, 0] / both.iloc[:, 1]).dropna()


def sd_from_base(s: pd.Series, base, since, sign: int = 1) -> pd.Series:
    """Standard deviations from the value at ``base`` (nearest month on or before), using the standard deviation of
    the series since ``since``. ``sign`` -1 flips the series first (unemployment: higher is looser)."""
    s = s.dropna() * sign
    ref = s[s.index <= pd.Timestamp(base)]
    sd = s[s.index >= pd.Timestamp(since)].std()
    if ref.empty or not sd or np.isnan(sd):
        return pd.Series(dtype=float)
    return (s - ref.iloc[-1]) / sd


def monthly_change(s: pd.Series) -> pd.Series:
    """Level change from the previous month; a gap in the data gives no value for the month after it."""
    s = s.dropna()
    prev = s.reindex(s.index - pd.DateOffset(months=1))
    return pd.Series(s.values - prev.values, index=s.index).dropna()


def pct_annualised(s: pd.Series, months: int) -> pd.Series:
    """% change over `months` months, annualised (compounded); a gap in the data gives no value."""
    s = s.dropna()
    prev = s.reindex(s.index - pd.DateOffset(months=months))
    return pd.Series(((s.values / prev.values) ** (12.0 / months) - 1.0) * 100.0, index=s.index).dropna()


def cycle_growth(s: pd.Series, peaks=NBER_PEAKS) -> pd.DataFrame:
    """Compound annual % growth of a quarterly level series between consecutive peak quarters, then from the
    last peak to the latest quarter. Columns: label, start, end, growth, ongoing. A cycle whose start or end
    quarter has no value is left out (nothing is filled)."""
    s = s.dropna()
    if s.empty:
        return pd.DataFrame(columns=["label", "start", "end", "growth", "ongoing"])
    q = s.groupby(s.index.to_period("Q")).last()
    pts = [pd.Period(p, "Q") for p in peaks]
    last = q.index[-1]
    if last > pts[-1]:
        pts.append(last)
    rows = []
    for a, b in zip(pts, pts[1:]):
        if a not in q.index or b not in q.index:
            continue
        n = (b - a).n
        ongoing = b == last and str(b) not in peaks
        label = f"{a.year}-{str(b.year)[2:]}" if not ongoing else f"{a.year}-Q{b.quarter} {b.year}"
        rows.append(dict(label=label, start=a.start_time, end=b.start_time,
                         growth=((q[b] / q[a]) ** (4.0 / n) - 1.0) * 100.0, ongoing=ongoing))
    return pd.DataFrame(rows, columns=["label", "start", "end", "growth", "ongoing"])


def long_run_growth(s: pd.Series) -> float:
    """Compound annual % growth from the first to the last quarter of a quarterly level series."""
    q = s.dropna()
    q = q.groupby(q.index.to_period("Q")).last()
    n = (q.index[-1] - q.index[0]).n
    if n <= 0:
        return float("nan")
    return ((q.iloc[-1] / q.iloc[0]) ** (4.0 / n) - 1.0) * 100.0


def revisions_by_year(rev: pd.DataFrame, emp: pd.Series | None = None, col: str = "rev3_1") -> pd.DataFrame:
    """Per calendar year of a monthly revisions frame (column ``col``, thousands): mean absolute and mean signed
    revision over the months that have one (missing months are skipped, never filled), month count, average
    employment that year (``emp``, a monthly level in thousands) and the absolute mean rescaled to the latest
    employment level (``abs_scaled``) and as a % of that year's jobs (``abs_pct``)."""
    cols = ["n", "abs", "net", "emp", "abs_scaled", "abs_pct"]
    r = rev[col].dropna() if col in rev.columns else pd.Series(dtype=float)
    if r.empty:
        return pd.DataFrame(columns=cols)
    g = r.groupby(r.index.year)
    out = pd.DataFrame({"n": g.size(), "abs": g.apply(lambda x: x.abs().mean()), "net": g.mean()})
    out["emp"] = out["abs_scaled"] = out["abs_pct"] = float("nan")
    if emp is not None and len(emp.dropna()):
        e = emp.dropna()
        out["emp"] = e.groupby(e.index.year).mean().reindex(out.index)
        out["abs_scaled"] = out["abs"] * float(e.iloc[-1]) / out["emp"]
        out["abs_pct"] = out["abs"] / out["emp"] * 100.0
    out.index.name = "year"
    return out[cols]


def sign_streak(net: pd.Series) -> tuple[int, int]:
    """(length of the run of same-signed values ending at the last value, signed +1/-1/0)."""
    v = net.dropna()
    if v.empty:
        return 0, 0
    sgn = int(np.sign(v.iloc[-1]))
    n = 0
    for x in v.iloc[::-1]:
        if sgn == 0 or int(np.sign(x)) != sgn:
            break
        n += 1
    return n, sgn


def longest_streak(net: pd.Series, sgn: int) -> int:
    best = cur = 0
    for x in net.dropna():
        cur = cur + 1 if int(np.sign(x)) == sgn else 0
        best = max(best, cur)
    return best


def rolling_mean_dated(s: pd.Series, n: int) -> pd.Series:
    return s.dropna().rolling(n).mean().dropna()


def month_average(s: pd.Series) -> pd.Series:
    """Daily -> monthly mean, stamped on the first of the month (the OECD series' convention)."""
    s = s.dropna()
    out = s.groupby(s.index.to_period("M")).mean()
    out.index = out.index.to_timestamp()
    return out


# --------------------------------------------------------------------- Kalshi
_MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                                           "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


def meeting_label(event_ticker: str) -> str:
    """'KXFED-26DEC' -> 'Dec 2026'."""
    m = re.search(r"-(\d{2})([A-Z]{3})", event_ticker or "")
    if not m or m.group(2) not in _MONTHS:
        return event_ticker or "?"
    return f"{m.group(2).title()} 20{m.group(1)}"


def market_probability(m: dict) -> float | None:
    """P(yes) in 0-1 from a Kalshi market: bid/ask mid when quoted, else the last trade."""
    def f(k):
        try:
            return float(m.get(k))
        except (TypeError, ValueError):
            return None
    bid, ask, last = f("yes_bid_dollars"), f("yes_ask_dollars"), f("last_price_dollars")
    if bid is not None and ask is not None and ask > 0 and ask >= bid:
        return (bid + ask) / 2
    return last if last is not None else None


def parse_meetings(events: list[dict], center: float | None = None, band: float = 1.5) -> list[dict]:
    """Kalshi KXFED events -> meetings sorted by date, each with the rate-bound distribution.

    A market "Above X%" is P(upper bound of the range after the meeting > X).
    ``dist`` is [(bound, probability)] built from those cumulative odds (made
    monotone so thin, stale quotes cannot give a negative probability): the
    first bucket is "at or below the lowest strike", the last is "above the
    highest strike" (one 0.25 step higher).  ``expected`` is the probability-
    weighted bound, a market-implied rate.

    Far-dated meetings quote a few scattered strikes with wide spreads. With
    ``center`` (today's upper bound) only strikes within +/- ``band`` points of it
    are used, so the first and last buckets absorb the tails.
    """
    meetings = []
    for e in events:
        pts = []
        for m in e.get("markets") or []:
            if m.get("strike_type") != "greater" or m.get("floor_strike") is None:
                continue
            p = market_probability(m)
            if center is not None and abs(float(m["floor_strike"]) - center) > band:
                continue
            if p is not None:
                pts.append((float(m["floor_strike"]), min(max(p, 0.0), 1.0)))
        pts.sort()
        if len(pts) < 2:
            continue
        strikes = [s for s, _ in pts]
        p = np.minimum.accumulate([q for _, q in pts])      # P(>s) must not rise with s
        step = float(np.median(np.diff(strikes)))
        dist = [(strikes[0], float(1 - p[0]))]
        dist += [(strikes[i + 1], float(p[i] - p[i + 1])) for i in range(len(strikes) - 1)]
        dist.append((strikes[-1] + step, float(p[-1])))
        total = sum(q for _, q in dist)
        dist = [(b, q / total) for b, q in dist]
        expected = sum(b * q for b, q in dist)
        close = pd.to_datetime((e.get("markets") or [{}])[0].get("close_time"), errors="coerce", utc=True)
        meetings.append(dict(ticker=e.get("event_ticker", ""), label=meeting_label(e.get("event_ticker", "")),
                             close=close, dist=dist, expected=float(expected)))
    meetings.sort(key=lambda m: (pd.isna(m["close"]), m["close"]))
    return meetings


# ------------------------------------------- Census goods imports by country
CENSUS_WORLD_COL_PREFIX = "0015|"
# Census names written the other way round, as readers expect them.
COUNTRY_DISPLAY = {"Korea, South": "South Korea", "Korea, North": "North Korea"}


def census_split_columns(df: pd.DataFrame) -> tuple[dict, dict]:
    """Column ``"<code>|<name>"`` -> ({code: column}, {code: display name})."""
    cols, names = {}, {}
    for c in df.columns:
        code, _, name = str(c).partition("|")
        cols[code] = c
        names[code] = COUNTRY_DISPLAY.get(name, name) if name else code
    return cols, names


def imports_change_by_country(df: pd.DataFrame, years_apart: int = 2) -> pd.DataFrame:
    """Change in US goods imports by partner ($bn): the 12 months through the latest published month against the
    12 months ending ``years_apart`` years earlier. Countries only (Census codes 00xx are areas and special
    groups). Columns: ``country``, ``then``, ``now`` (12-month totals, $bn), ``change``. Sorted by change,
    largest rise first. A partner missing any of the 24 months is dropped (never filled)."""
    cols, names = census_split_columns(df)
    world = cols.get("0015")
    if world is None:
        return pd.DataFrame(columns=["code", "country", "then", "now", "change"])
    w = df[world].dropna()
    w = w[w > 0]
    if w.empty:
        return pd.DataFrame(columns=["code", "country", "then", "now", "change"])
    end = w.index[-1]
    base = end - pd.DateOffset(years=years_apart)

    def total(e):
        win = df.loc[e - pd.DateOffset(months=11):e]
        return win.sum(min_count=12)

    now, then = total(end), total(base)
    rows = []
    for code, col in cols.items():
        if code.startswith("00"):
            continue
        a, b = now[col], then[col]
        if pd.isna(a) or pd.isna(b):
            continue
        rows.append({"code": code, "country": names[code], "then": b / 1000, "now": a / 1000,
                     "change": (a - b) / 1000})
    out = pd.DataFrame(rows, columns=["code", "country", "then", "now", "change"])
    out = out.sort_values("change", ascending=False).reset_index(drop=True)
    out.attrs["end"] = end
    out.attrs["base"] = base
    out.attrs["world_now"] = float(now[world]) / 1000
    out.attrs["world_then"] = float(then[world]) / 1000
    return out



# Columns in data/macrovitals_fred.csv that are not FRED series (kept by tools/build_macro_vitals_cache.py).
EXTRA_CSV_COLS = ("SGS10Y", "EBP")     # SGS10Y: Singapore 10-year SGS yield, monthly average (MAS); EBP: Fed excess bond premium


# ------------------------------------------------ grocery CPI vs scanner data
def reset_grocery_frame() -> pd.DataFrame:
    """Committed RESET CPI-Emulating grocery price indices (real RESET values)."""
    from lib import data_hub
    return data_hub.read_csv(RESET_GROCERY_CSV)


# --------------------------------------- household surveys: UMich and NY Fed SCE
CONSUMER_SURVEYS_CSV = "consumer_surveys_monthly.csv"   # tools/build_consumer_surveys_cache.py


def consumer_surveys_frame() -> pd.DataFrame:
    """Committed UMich Surveys of Consumers and NY Fed SCE monthly values (real published values)."""
    from lib import data_hub
    return data_hub.read_csv(CONSUMER_SURVEYS_CSV)


def bls_grocery_frame() -> pd.DataFrame:
    """Committed BLS CPI-U (NSA) grocery item indices (real BLS values)."""
    from lib import data_hub
    return data_hub.read_csv(BLS_GROCERY_CSV)


def annual_rate(s: pd.Series, start, end, years: float) -> float:
    """Average yearly % change from ``start`` to ``end`` (NaN if either month is missing)."""
    s = s.dropna()
    if start not in s.index or end not in s.index or s[start] <= 0:
        return float("nan")
    return ((float(s[end]) / float(s[start])) ** (1.0 / years) - 1.0) * 100.0


def grocery_scanner_table(reset: pd.DataFrame, bls: pd.DataFrame, years: int = 2) -> pd.DataFrame:
    """Two-year annual-rate % change, CPI vs RESET scanner index, for each grocery item in GROCERY_ITEMS.

    End month = latest month both sources have for food at home. Columns: label, code, cpi, scanner."""
    if reset is None or bls is None or reset.empty or bls.empty:
        return pd.DataFrame(columns=["label", "code", "cpi", "scanner"])
    common = reset["F11"].dropna().index.intersection(bls["CUUR0000SAF11"].dropna().index)
    if common.empty:
        return pd.DataFrame(columns=["label", "code", "cpi", "scanner"])
    end = common[-1]
    start = end - pd.DateOffset(years=years)
    rows = []
    for label, code, sid in GROCERY_ITEMS:
        cpi = annual_rate(bls[sid], start, end, years) if sid in bls else float("nan")
        sc = annual_rate(reset[code], start, end, years) if code in reset else float("nan")
        rows.append({"label": label, "code": code, "cpi": cpi, "scanner": sc})
    out = pd.DataFrame(rows)
    out.attrs["end"], out.attrs["start"] = end, start
    return out


def scanner_macro_table(reset: pd.DataFrame, bls: pd.DataFrame, fred: pd.DataFrame, years: int = 2) -> pd.DataFrame:
    """Core CPI, headline CPI and real GDP growth, published vs with scanner grocery prices (annual rate, %).

    Grocery window: two years to the latest month RESET and the BLS food-at-home CPI share. Headline and core CPI
    (NSA, FRED CPIAUCNS / CPILFENS) use the same window. Real GDP (GDPC1) uses the two years to its latest quarter.
    Adjustment to the headline annual rate = grocery share of the CPI (Dec 2024 relative importance)
    x (scanner grocery annual rate - CPI grocery annual rate). Core CPI excludes food. Real GDP moves by minus
    that adjustment. Columns: label, official, scanner."""
    g = grocery_scanner_table(reset, bls, years)
    cols = ["label", "official", "scanner"]
    if g.empty:
        return pd.DataFrame(columns=cols)
    end, start = g.attrs["end"], g.attrs["start"]
    f = g[g["code"] == "F11"].iloc[0]
    if pd.isna(f["cpi"]) or pd.isna(f["scanner"]):
        return pd.DataFrame(columns=cols)
    w = GROCERY_RI_DEC2024["F11"] / 100.0
    adj = w * (float(f["scanner"]) - float(f["cpi"]))
    rows = []
    for label, sid in (("Core CPI", "CPILFENS"), ("Headline CPI", "CPIAUCNS")):
        v = annual_rate(fred[sid], start, end, years) if fred is not None and sid in fred else float("nan")
        rows.append({"label": label, "official": v, "scanner": v if label == "Core CPI" else v + adj})
    gdp_off = gdp_adj = float("nan")
    g_end = None
    if fred is not None and "GDPC1" in fred:
        gdp = fred["GDPC1"].dropna()
        if len(gdp):
            g_end = gdp.index[-1]
            gdp_off = annual_rate(gdp, g_end - pd.DateOffset(years=years), g_end, years)
            gdp_adj = gdp_off - adj
    rows.append({"label": "Real GDP", "official": gdp_off, "scanner": gdp_adj})
    out = pd.DataFrame(rows, columns=cols)
    out.attrs.update(end=end, start=start, adj=adj, weight=w, grocery_cpi=float(f["cpi"]),
                     grocery_scanner=float(f["scanner"]), gdp_end=g_end)
    return out


# ------------------------------------- contributions to PCE inflation (23 Dec 2026)
# BEA publishes monthly PCE prices for housing, core goods and food and energy only in its
# underlying-detail tables, which FRED does not carry for those groups. The four groups below
# partition PCE, and each published aggregate is a Fisher index of its parts, so the missing
# group prices can be recovered from the aggregates FRED does carry:
#   PCE ex food, energy and housing = core goods + core services ex housing and energy
#   core PCE                        = housing + core goods + core services ex housing and energy
#   PCE                             = food and energy + core PCE
PCE_CONTRIB_IDS = ("PCE", "PCEPI", "PCEC96", "DPCCRC1M027SBEA", "DPCCRX1M020SBEA", "LA001176M", "LB001176M",
                   "LA001260M", "LB001260M")
PCE_CONTRIB_PARTS = (("H", "Housing"), ("S", "Core services ex housing"), ("G", "Core goods"),
                     ("F", "Food and energy"))


def _solve_fisher(known, unk_n, target: float) -> float:
    """Price ratio of the one unknown part of a Fisher aggregate.

    known: [(nominal previous, nominal current, price ratio)] of the known parts; unk_n: (nominal previous,
    nominal current) of the unknown part; target: the aggregate's price ratio. Bisection.
    """
    def f(u):
        lp = (sum(r * n0 for n0, _, r in known) + u * unk_n[0]) / (sum(n0 for n0, _, _ in known) + unk_n[0])
        pp = (sum(n1 for _, n1, _ in known) + unk_n[1]) / (sum(n1 / r for _, n1, r in known) + unk_n[1] / u)
        return float(np.sqrt(lp * pp)) - target
    lo, hi = 0.5, 1.5
    if f(lo) > 0 or f(hi) < 0:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pce_contributions(fred: pd.DataFrame) -> pd.DataFrame:
    """Monthly contributions to PCE inflation, percentage points at an annual rate.

    Columns: H housing, S core services ex housing, G core goods, F food and energy, headline (published PCE
    price index, monthly change annualised). The parts are scaled to add up to the headline. A month whose
    previous month is missing is left out (nothing is filled in).
    """
    miss = [i for i in PCE_CONTRIB_IDS if i not in fred.columns]
    if miss:
        return pd.DataFrame()
    f = fred[list(PCE_CONTRIB_IDS)].apply(pd.to_numeric, errors="coerce")
    d = pd.DataFrame(index=f.index)
    # Implied prices (nominal / real chained dollars) carry more decimals than the rounded published indexes.
    d["A_n"], d["A_p"] = f["PCE"] * 1000.0, f["PCE"] / f["PCEC96"]
    d["C_p"] = f["DPCCRC1M027SBEA"] / f["DPCCRX1M020SBEA"]
    d["X_p"] = f["LA001176M"] / f["LB001176M"]
    d["S_p"] = f["LA001260M"] / f["LB001260M"]
    d["H_n"] = f["DPCCRC1M027SBEA"] * 1000.0 - f["LA001176M"]
    d["G_n"] = f["LA001176M"] - f["LA001260M"]
    d["S_n"] = f["LA001260M"]
    d["F_n"] = (f["PCE"] - f["DPCCRC1M027SBEA"]) * 1000.0
    d["pub"] = f["PCEPI"]
    d = d.dropna()
    rows = []
    for t in d.index:
        t0 = t - pd.DateOffset(months=1)
        if t0 not in d.index:
            continue
        a, b = d.loc[t0], d.loc[t]
        rr = lambda k: float(b[k + "_p"] / a[k + "_p"])
        S = (a["S_n"], b["S_n"], rr("S"))
        uG = _solve_fisher([S], (a["G_n"], b["G_n"]), rr("X"))
        G = (a["G_n"], b["G_n"], uG)
        uH = _solve_fisher([G, S], (a["H_n"], b["H_n"]), rr("C"))
        H = (a["H_n"], b["H_n"], uH)
        uF = _solve_fisher([H, G, S], (a["F_n"], b["F_n"]), rr("A"))
        parts = {"H": H, "G": G, "S": S, "F": (a["F_n"], b["F_n"], uF)}
        if any(not np.isfinite(v[2]) for v in parts.values()):
            continue
        # Fisher decomposition: average of the Laspeyres-weighted and Paasche-weighted price changes.
        p = {k: (1.0, v[2]) for k, v in parts.items()}          # previous price = 1, current = ratio
        q = {k: (v[0], v[1] / v[2]) for k, v in parts.items()}   # quantities = nominal / price
        lp = sum(p[k][1] * q[k][0] for k in parts) / sum(p[k][0] * q[k][0] for k in parts)
        pp = sum(p[k][1] * q[k][1] for k in parts) / sum(p[k][0] * q[k][1] for k in parts)
        cs = {}
        for k in parts:
            cl = (p[k][1] - p[k][0]) * q[k][0] / sum(p[j][0] * q[j][0] for j in parts)
            cp = (p[k][1] - p[k][0]) * q[k][1] / sum(p[j][0] * q[j][1] for j in parts)
            cs[k] = (cl * np.sqrt(pp / lp) + cp * np.sqrt(lp / pp)) / 2.0 * 100.0
        m = float(b["pub"] / a["pub"] - 1.0) * 100.0
        head = ((1.0 + m / 100.0) ** 12 - 1.0) * 100.0
        tot = sum(cs.values())
        scale = head / tot if abs(tot) > 1e-9 else 12.0
        rows.append({"date": t, **{k: cs[k] * scale for k in parts}, "headline": head})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("date")
