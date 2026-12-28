"""10x Research chart collection: data, maths and the chart registry. No Streamlit here.

Sean asked (27 Nov 2026) for our own copy of the charts in the 10x Research
emails (reports@update.10xresearch.com, Gmail label "Markets"). Each chart is
rebuilt from free public data. The 10x images and text are licensed to the
recipient only, so nothing of theirs is stored in this (public) repo: each
registry entry carries just the post title, date and link, and our own
one-line description.

Adding a chart from a new email
-------------------------------
1. Write the maths here (pure functions on pandas objects) and a figure
   builder in ``lib.tenx_charts``.
2. Add any new Yahoo symbol to ``YAHOO_SYMBOLS`` and run
   ``python3 -c "from lib import tenx; tenx.write_prices_csv()"`` so the
   committed fallback CSV carries it.
3. Put a ``TenXChart`` at the TOP of ``REGISTRY`` (newest first) and map its
   ``key`` to the builder in ``lib.tenx_charts.BUILDERS``.

The registry is keyed by post: ``post_id`` is "YYYY-MM-DD | post title" (date
the email arrived, SGT). Before adding a chart, check ``has_post(date, title)``
so a re-run of the daily 10x check never adds the same post twice;
``charts_by_post()`` groups the registry per post, newest first.

Posts with nothing to rebuild
-----------------------------
A post whose free part has no chart, or whose charts are not reproducible from
free data, or are already drawn elsewhere on MCM Macro Charts, goes in
``SKIPPED`` (newest first) as a ``TenXSkip`` with ``outcome`` one of
``"no_free_chart"``, ``"not_reproducible"`` or ``"already_had"`` and our own
one-line ``reason``. ``has_post()`` is True for those too, so the daily check
does not look at them again; the page lists them in a collapsed note. A post
with some charts built and some skipped carries both: its ``TenXChart`` rows
and a ``TenXSkip`` per skipped exhibit.

Data
----
Daily closes come from Yahoo Finance's chart API through ``lib.data_hub``
(the app's one shared, cached Yahoo client). ``data/tenx_prices.csv`` is a committed copy of
those same real Yahoo closes. The page uses live data where it gets it and
the CSV for anything live did not return. Chart windows have a fixed left
edge and run through the latest live close (not the post date); titles and
section headers are the descriptive name only, with no as-of or post date.
Nothing is filled or invented: a missing day stays missing.

Two series are not Yahoo closes (``EXTRA_SERIES``, kept in ``Prices.extra``):

* ``BTC_OHLC``: Yahoo BTC-USD daily open / high / low / close (UTC days) for
  candle charts, committed as the ``OHLC_open`` ... ``OHLC_close`` columns of
  ``data/tenx_prices.csv``.
* ``IV1W``: our estimate of Bitcoin's 1-week at-the-money implied volatility
  from Deribit's free public trade history (history.deribit.com,
  ``get_last_trades_by_currency_and_time``; every option trade carries its
  implied vol). Per UTC day: six samples (the first 1,000 BTC option trades
  in each 4-hour window); in each sample, the median IV of trades within 5%
  of the index price per expiry 1-16 days out, interpolated in total variance
  to exactly 7 days. The day's value is the mean of the samples, with the
  highest sample kept as ``iv_max``. Deribit's public history only reaches back
  about two years (late Nov 2024 when this was built), so the committed
  ``IV1W_iv`` / ``IV1W_iv_max`` / ``IV1W_samples`` columns of
  ``data/tenx_prices.csv`` keep every day once fetched, and
  ``write_prices_csv()`` (run by the daily data Action) appends new days.
  It is our own estimate, not Glassnode's series.

Both live in ``tenx_prices.csv`` (the file the daily Action already commits)
so no workflow change is needed. ``write_prices_csv()`` needs the Yahoo
closes; a failed candle or Deribit fetch keeps the stored columns as they are.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from lib import data_hub

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_CSV = "tenx_prices.csv"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")}
PRICES_START = "2023-01-01"
# column name -> Yahoo symbol
YAHOO_SYMBOLS = {"BTC": "BTC-USD", "GOLD": "GC=F", "COIN": "COIN"}
SYMBOL_LABELS = {"BTC": "Bitcoin (Yahoo BTC-USD, daily close UTC)",
                 "GOLD": "Gold front-month future (Yahoo GC=F, COMEX settle)",
                 "COIN": "Coinbase (Yahoo COIN, Nasdaq close)"}


OHLC_START = "2025-01-01"
OHLC_PREFIX, IV_PREFIX = "OHLC_", "IV1W_"     # extra columns of tenx_prices.csv
DERIBIT_HISTORY_URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
IV_TENOR_DAYS = 7.0
IV_MONEYNESS = 0.05            # |ln(strike / index)| at most this: "at the money"
IV_EXPIRY_DAYS = (1.0, 16.0)   # expiries used for the 7-day interpolation
IV_WINDOW_HOURS = 4            # six samples per UTC day
IV_SAMPLE_TRADES = 1000        # Deribit's page size: first 1,000 trades of each window
EXTRA_SERIES = ("BTC_OHLC", "IV1W", "CRYPTO", "BREADTH")
# CoinMarketCap global metrics (public data-api behind coinmarketcap.com/charts): daily snapshot at
# 00:00 UTC of total crypto market cap and trailing-24h volume, USD.
CMC_GLOBAL_URL = "https://api.coinmarketcap.com/data-api/v3/global-metrics/quotes/historical"
CRYPTO_PREFIX = "CRYPTO_"
CRYPTO_START = "2025-08-01"
BREADTH_PREFIX = "BREADTH_"
BREADTH_COLS = ("pct50", "pct200", "n")
BREADTH_START = "2026-03-01"
# Fixed basket of 50 major non-stablecoin crypto tokens on Yahoo Finance (daily USD closes).
BREADTH_SYMBOLS = (
    "BTC-USD", "ETH-USD", "XRP-USD", "BNB-USD", "SOL-USD",
    "DOGE-USD", "ADA-USD", "TRX-USD", "LINK-USD", "XLM-USD",
    "AVAX-USD", "SUI20947-USD", "HBAR-USD", "BCH-USD", "LTC-USD",
    "DOT-USD", "UNI7083-USD", "SHIB-USD", "AAVE-USD", "NEAR-USD",
    "APT21794-USD", "ICP-USD", "ETC-USD", "ATOM-USD", "ALGO-USD",
    "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD", "INJ-USD",
    "TAO22974-USD", "FET-USD", "STX4847-USD", "IMX10603-USD", "GRT6719-USD",
    "THETA-USD", "QNT-USD", "XMR-USD", "ZEC-USD", "CRO-USD",
    "OKB-USD", "MNT27075-USD", "HYPE32196-USD", "ENA-USD", "ONDO-USD",
    "JUP29210-USD", "WLD-USD", "PEPE24478-USD", "RENDER-USD", "POL28321-USD",
)
SYMBOL_LABELS.update({
    "BTC_OHLC": "Bitcoin daily candles (Yahoo BTC-USD open/high/low/close, UTC days)",
    "IV1W": ("Bitcoin 1-week ATM implied vol, MCM estimate from Deribit public option trades "
             "(history.deribit.com)"),
    "CRYPTO": ("Total crypto market cap and 24h trading volume (CoinMarketCap global metrics, "
               "daily 00:00 UTC snapshot)"),
    "BREADTH": ("Crypto breadth: share of 50 major non-stablecoin tokens above 50D / 200D MA "
                "(Yahoo Finance daily USD closes)"),
})


# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class TenXChart:
    key: str              # stable id, maps to a builder in lib.tenx_charts
    tab: str              # short tab label
    exhibit: str          # 10x's exhibit name
    post_title: str
    post_date: str        # email received date, SGT, YYYY-MM-DD
    post_url: str
    summary: str          # our own one-line description of the chart
    series: tuple = field(default_factory=tuple)  # columns of the prices frame it needs

    @property
    def post_id(self) -> str:
        return post_id(self.post_date, self.post_title)


@dataclass(frozen=True)
class TenXSkip:
    """A post (or one exhibit of it) checked and deliberately not rebuilt."""
    post_title: str
    post_date: str        # email received date, SGT, YYYY-MM-DD
    post_url: str
    outcome: str          # "no_free_chart" | "not_reproducible" | "already_had"
    reason: str           # our own one-line reason
    exhibit: str = ""     # the exhibit it concerns ("" = the whole post)

    @property
    def post_id(self) -> str:
        return post_id(self.post_date, self.post_title)


SKIP_OUTCOMES = ("no_free_chart", "not_reproducible", "already_had")

REGISTRY: tuple[TenXChart, ...] = (
    TenXChart(
        key="crypto_ma_breadth",
        tab="Crypto MA breadth",
        exhibit="% above 50D MA vs. % above 200D MA",
        post_title="Time to Buy Bitcoin / Crypto Again? If So, Which Coins?",
        post_date="2026-12-27",
        post_url="https://update.10xresearch.com/p/time-to-buy-bitcoin-crypto-again-if-so-which-coins",
        summary=("Share of 50 major non-stablecoin crypto tokens trading above their 50-day and 200-day "
                 "moving averages (weekly closes since Mar 2026), marking where the 50-day share crosses "
                 "above or below the 200-day share."),
        series=("BREADTH",),
    ),
    TenXChart(
        key="btc_channel",
        tab="BTC channel",
        exhibit="Bitcoin downward channel with 13 / 21-day averages",
        post_title="10x Weekly Crypto Kickoff – Something Changed Beneath the Surface. Is It Enough for Bitcoin Bulls?",
        post_date="2026-12-21",
        post_url="https://update.10xresearch.com/p/10x-weekly-crypto-kickoff-something-changed-beneath-the-surface-is-it-enough-for-bitcoin-bulls",
        summary=("Bitcoin daily closes since Jul 2024 with 13 and 21-day averages and our own fitted "
                 "downward channel from the Oct 2025 high, showing price pressing the channel's lower edge."),
        series=("BTC",),
    ),
    TenXChart(
        key="btc_etf_cum",
        tab="BTC ETF flows",
        exhibit="Bitcoin spot ETF cumulative inflows vs Bitcoin",
        post_title="The Date Bitcoin ETF Selling Could Finally Run Out",
        post_date="2026-12-18",
        post_url="https://update.10xresearch.com/p/the-date-bitcoin-etf-selling-could-finally-run-out",
        summary=("Cumulative net flows into US spot Bitcoin ETFs since Jan 2024 (bars, left axis) against "
                 "the Bitcoin price (line, right axis): inflows have been slow to react to the price fall."),
        series=("BTC",),
    ),
    TenXChart(
        key="btc_gold",
        tab="Bitcoin vs gold",
        exhibit="Bitcoin (LHS) vs. Gold (RHS)",
        post_title="Gold Knew What Warsh Would Do. What Is It Telling Bitcoin Now?",
        post_date="2026-12-09",
        post_url="https://update.10xresearch.com/p/gold-knew-what-warsh-would-do-what-is-it-telling-bitcoin-now",
        summary=("Bitcoin (left axis) against gold futures (right axis) since Jan 2023: gold has fallen back "
                 "from its 2026 peak while Bitcoin has dropped much further."),
        series=("BTC", "GOLD"),
    ),
    TenXChart(
        key="crypto_cap_volume",
        tab="Crypto market cap and volume",
        exhibit="Crypto trading volumes and crypto market cap",
        post_title="Bitcoin's Buyers Are Gone, but the Panic Is Overpriced: The Smart Trade Now",
        post_date="2026-12-07",
        post_url=("https://update.10xresearch.com/p/"
                  "bitcoin-s-buyers-are-gone-but-the-panic-is-overpriced-the-smart-trade-now"),
        summary=("Total crypto market capitalisation (line, left axis, USD tn) against daily crypto trading "
                 "volume (bars, right axis, USD bn) since Aug 2025, marking the October 2025 peak and the "
                 "largest volume spikes."),
        series=("CRYPTO",),
    ),
    TenXChart(
        key="btc_slide_candles",
        tab="BTC slide from the high",
        exhibit="Bitcoin's 50% decline in 10 weeks and the support zone",
        post_title="Five Signals, One Zone: Where Bitcoin's Capitulation Could End",
        post_date="2026-12-06",
        post_url="https://update.10xresearch.com/p/five-signals-one-zone-where-bitcoin-s-capitulation-could-end",
        summary=("Bitcoin daily candles since late Aug 2026 with 10- and 20-day averages of the close, marking the "
                 "October high and the low since, and the size of the fall between them."),
        series=("BTC_OHLC",),
    ),
    TenXChart(
        key="btc_iv1w",
        tab="BTC 1-week implied vol",
        exhibit="Bitcoin 1-week implied volatility",
        post_title="The Hidden Structure That Turned a Bitcoin Dip Into a 3-Sigma Crash",
        post_date="2026-12-05",
        post_url="https://update.10xresearch.com/p/the-hidden-structure-that-turned-a-bitcoin-dip-into-a-3-sigma-crash",
        summary=("Our daily estimate of Bitcoin's 1-week at-the-money implied volatility from Deribit's public "
                 "option trades (from late 2024, as far back as Deribit's free history goes), with Deribit's "
                 "30-day DVOL for comparison."),
        series=("IV1W",),
    ),
    TenXChart(
        key="btc_triangle",
        tab="BTC range",
        exhibit="Bitcoin narrowing triangle, $58,000 support",
        post_title="Could Bitcoin Fall Into an Air Pocket?",
        post_date="2026-12-01",
        post_url="https://update.10xresearch.com/p/could-bitcoin-fall-into-an-air-pocket",
        summary=("Bitcoin daily closes since Aug 2026 with short and medium moving averages and the "
                 "52-day closing high / low band, plus the $58,000 support level 10x flagged as price "
                 "squeezes into a narrowing range."),
        series=("BTC",),
    ),
    TenXChart(
        key="btc_rsi",
        tab="BTC daily RSI",
        exhibit="Exhibit 2: Bitcoin daily RSI",
        post_title="Bitcoin and Gold: The Thanksgiving Charts",
        post_date="2026-11-27",
        post_url="https://update.10xresearch.com/p/bitcoin-and-gold-the-thanksgiving-charts",
        summary=("Bitcoin price against its 14-day RSI, with 30 / 70 bands. 10x flagged RSI near 26 as "
                 "a buy reversal signal, like the Feb and Jun 2026 lows."),
        series=("BTC",),
    ),
    TenXChart(
        key="gold_channel",
        tab="Gold channel",
        exhibit="Exhibit 30: Gold (GC)",
        post_title="Bitcoin and Gold: The Thanksgiving Charts",
        post_date="2026-11-27",
        post_url="https://update.10xresearch.com/p/bitcoin-and-gold-the-thanksgiving-charts",
        summary=("Gold futures with 7-day and 30-day moving averages, the bearish channel from the "
                 "2026 peak, and gold's 1-year return relative to Bitcoin. 10x: gold has reached "
                 "the channel's lower boundary."),
        series=("GOLD", "BTC"),
    ),
    TenXChart(
        key="btc_coin",
        tab="BTC vs Coinbase",
        exhibit="Exhibit 8: Bitcoin vs. Coinbase",
        post_title="One Liners: Crypto Market Drivers — 6 Charts That Matter Now",
        post_date="2026-11-27",
        post_url="https://update.10xresearch.com/p/one-liners-crypto-market-drivers-6-charts-that-matter-now-d444",
        summary=("Bitcoin (left axis) against Coinbase stock (right axis) since Dec 2023. COIN has "
                 "fallen further than BTC in the latest leg down."),
        series=("BTC", "COIN"),
    ),
)


SKIPPED: tuple[TenXSkip, ...] = (
    TenXSkip(
        post_title="The Token That Ignored the 2026 Bear Market",
        post_date="2026-12-24",
        post_url="https://update.10xresearch.com/p/the-token-that-ignored-the-2026-bear-market",
        outcome="not_reproducible",
        exhibit="Token's Relative Return vs. Bitcoin",
        reason=("The only free chart plots an unnamed token's relative return against Bitcoin; the token's "
                "identity is behind the paying-subscriber paywall, so the series cannot be rebuilt from "
                "the free post."),
    ),
    TenXSkip(
        post_title="After the Quantum Panic, One Coin Has Already Turned Bullish",
        post_date="2026-12-23",
        post_url=("https://update.10xresearch.com/p/"
                  "after-the-quantum-panic-one-coin-has-already-turned-bullish"),
        outcome="already_had",
        exhibit="Bitcoin (LHS) vs. daily RSI (RHS)",
        reason=("The only free chart is Bitcoin against its daily RSI, with the RSI's moving average, "
                "30 / 70 bands and buy-reversal arrows, the same series and layout as our 27 Nov "
                "'Bitcoin daily RSI' chart, which already runs from Jul 2024 to the latest close; "
                "the rest of the post is for paying subscribers."),
    ),
    TenXSkip(
        post_title="The Force Behind Bitcoin's Collapse, and Why Its Turn Could Spark the Next Rally",
        post_date="2026-12-15",
        post_url=("https://update.10xresearch.com/p/"
                  "the-force-behind-bitcoin-s-collapse-and-why-its-turn-could-spark-the-next-rally"),
        outcome="no_free_chart",
        reason=("The free part is a few introductory paragraphs with no chart; the rest of the post, "
                "including its charts, is for paying subscribers."),
    ),
    TenXSkip(
        post_title="10x Weekly Crypto Kickoff \u2013 Bitcoin's Capitulation Is Over. Has the Recovery Begun?",
        post_date="2026-12-14",
        post_url=("https://update.10xresearch.com/p/"
                  "10x-weekly-crypto-kickoff-bitcoin-s-capitulation-is-over-has-the-recovery-begun"),
        outcome="already_had",
        exhibit="Crypto trading volumes and crypto market cap (ETF selling could slow into the holidays)",
        reason=("The only free chart is total crypto market cap against daily trading volume, the same series "
                "and layout as our 7 Dec 'Crypto market cap and volume' chart, which already runs to the latest "
                "daily snapshot; the rest of the post is for paying subscribers."),
    ),
    TenXSkip(
        post_title="Bitcoin's Long-Term Holders Are Selling, but Not the Ones You Think",
        post_date="2026-12-08",
        post_url="https://update.10xresearch.com/p/bitcoin-s-long-term-holders-are-selling-but-not-the-ones-you-think",
        outcome="not_reproducible",
        exhibit="Bitcoin vs. Value Days Destroyed (selling into a bear market)",
        reason=("Value Days Destroyed with its high / low bands and multiple is a paid on-chain metric "
                "(Glassnode); no free public source carries it, and we do not approximate it from price."),
    ),
    TenXSkip(
        post_title="What we told paying subscribers on December 1",
        post_date="2026-12-06",
        post_url="https://update.10xresearch.com/p/what-we-told-paying-subscribers-on-december-1",
        outcome="not_reproducible",
        exhibit="What Matters post card (trend model signal)",
        reason=("The only image is a promotional card for 10x's What Matters post on its proprietary trend-model "
                "signal; there is no data chart to rebuild."),
    ),
    TenXSkip(
        post_title="Bitcoin Just Broke the Level We Warned About",
        post_date="2026-12-03",
        post_url="https://update.10xresearch.com/p/bitcoin-just-broke-the-level-we-warned-about",
        outcome="no_free_chart",
        reason=("The free part is one sentence pointing back to the 1 Dec air-pocket report (already rebuilt); "
                "the rest is for paying subscribers."),
    ),
)


def post_id(post_date: str, post_title: str) -> str:
    """Registry key for one 10x post: "YYYY-MM-DD | title" (whitespace-normalised)."""
    return f"{pd.Timestamp(post_date):%Y-%m-%d} | {' '.join(str(post_title).split())}"


def registry_keys() -> list[str]:
    return [c.key for c in REGISTRY]


def charts_by_post() -> dict[str, list[TenXChart]]:
    """post_id -> its charts, posts newest first (registry order kept within a post)."""
    out: dict[str, list[TenXChart]] = {}
    for c in sorted(REGISTRY, key=lambda c: c.post_date, reverse=True):
        out.setdefault(c.post_id, []).append(c)
    return out


def skipped_by_post() -> dict[str, list[TenXSkip]]:
    """post_id -> its skip records, posts newest first."""
    out: dict[str, list[TenXSkip]] = {}
    for s in sorted(SKIPPED, key=lambda s: s.post_date, reverse=True):
        out.setdefault(s.post_id, []).append(s)
    return out


def has_post(post_date: str, post_title: str) -> bool:
    """True when the post is recorded: rebuilt charts and/or a skip record."""
    pid = post_id(post_date, post_title)
    return pid in charts_by_post() or pid in skipped_by_post()


def anchor(*parts) -> str:
    """URL fragment for a post section or chart header on the scrolling page."""
    slug = re.sub(r"[^a-z0-9]+", "-", "-".join(str(p) for p in parts).lower()).strip("-")
    return "tenx-" + slug


# ---------------------------------------------------------------------- data
@dataclass
class Prices:
    df: pd.DataFrame                 # index date (naive), one column per YAHOO_SYMBOLS key
    source: dict                     # column -> "live" | "csv" | "live+csv" | "none"
    errors: list                     # human-readable fetch errors
    extra: dict = field(default_factory=dict)   # EXTRA_SERIES name -> DataFrame (source in ``source``)


def parse_yahoo_chart(payload: dict, name: str) -> pd.Series:
    """Yahoo v8 chart JSON -> Series of daily closes (the one parser in lib.data_hub)."""
    return data_hub.parse_yahoo_chart(payload, name)


def fetch_yahoo(sym: str, name: str, start: str = PRICES_START, get=None, timeout: int = 20) -> pd.Series:
    return data_hub.fetch_yahoo_close(sym, get=get, timeout=timeout, start=start).rename(name)


def load_prices_csv(data_dir: Path | None = None) -> pd.DataFrame:
    p = (data_dir or DATA_DIR) / PRICES_CSV
    if not p.exists():
        return pd.DataFrame(columns=list(YAHOO_SYMBOLS)).rename_axis("date")
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def merge_live_csv(live: dict, csv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Live closes win on a shared date; the CSV supplies dates live did not return."""
    return data_hub.merge_live_csv(live, csv, list(YAHOO_SYMBOLS))


def load_prices(get=None, data_dir: Path | None = None, live: bool = True) -> Prices:
    """Committed CSV, plus live Yahoo through lib.data_hub when ``live``.

    The hub asks Yahoo for the same 5-year range as Daily Shot, so BTC-USD and
    GC=F are fetched once for both pages; closes before PRICES_START are dropped.
    ``extra`` carries the BTC candles and the 1-week implied vol estimate
    (committed CSVs, topped up live when ``live``)."""
    live_cols, errors = {}, []
    if live:
        got, errs = data_hub.yahoo_many(list(YAHOO_SYMBOLS.values()), range_="5y", get=get, timeout=20)
        start = pd.Timestamp(PRICES_START)
        for name, sym in YAHOO_SYMBOLS.items():
            if sym in got:
                live_cols[name] = got[sym][got[sym].index >= start].rename(name)
        errors = list(errs)
    df, source = merge_live_csv(live_cols, load_prices_csv(data_dir))
    extra = {}
    ohlc, src, err = load_btc_ohlc(get=get, data_dir=data_dir, live=live)
    extra["BTC_OHLC"], source["BTC_OHLC"] = ohlc, src
    errors += err
    iv, src, err = load_iv1w(get=get, data_dir=data_dir, live=live)
    extra["IV1W"], source["IV1W"] = iv, src
    errors += err
    cg, src, err = load_crypto_global(get=get, data_dir=data_dir, live=live)
    extra["CRYPTO"], source["CRYPTO"] = cg, src
    errors += err
    br, src, err = load_crypto_breadth(get=get, data_dir=data_dir, live=live)
    extra["BREADTH"], source["BREADTH"] = br, src
    errors += err
    try:   # Deribit DVOL (30-day), committed by the vol-lead Action, for comparison only
        extra["DVOL"] = data_hub.read_csv("vl_dvol.csv", data_dir)["DVOL_BTC_UTC"].dropna()
    except Exception:   # noqa: BLE001 - the comparison line is optional
        extra["DVOL"] = pd.Series(dtype=float)
    return Prices(df, source, errors, extra)


def write_prices_csv(data_dir: Path | None = None, get=None, iv_refetch_days: int = 3,
                     iv_backfill_from: str | None = None) -> Path:
    """Refresh the committed fallback: live Yahoo closes (required), the BTC candles,
    the 1-week implied vol estimate and the CoinMarketCap crypto totals (new days
    appended; on a failed fetch the stored columns are kept). Real data only; today's
    partial Yahoo bar is dropped."""
    pr = load_prices(get=get, data_dir=data_dir)
    yahoo_errs = [e for e in pr.errors if not e.startswith(("Yahoo BTC-USD OHLC", "Deribit history", "CoinMarketCap", "Crypto breadth"))]
    if yahoo_errs:
        raise RuntimeError("; ".join(yahoo_errs))
    p = (data_dir or DATA_DIR) / PRICES_CSV
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    ohlc = pr.extra.get("BTC_OHLC", pd.DataFrame())
    ohlc = ohlc[ohlc.index >= pd.Timestamp(OHLC_START)] if len(ohlc) else ohlc
    try:
        iv = updated_iv1w(data_dir=data_dir, get=get, refetch_days=iv_refetch_days, backfill_from=iv_backfill_from)
    except Exception:   # noqa: BLE001 - keep the stored estimate
        iv = _read_extra(IV_PREFIX, data_dir)
    parts = [pr.df]
    if len(ohlc):
        parts.append(ohlc[list(OHLC_COLS)].add_prefix(OHLC_PREFIX))
    if len(iv):
        parts.append(iv[["iv", "iv_max", "samples"]].add_prefix(IV_PREFIX))
    df = pd.concat(parts, axis=1).sort_index()
    df.index.name = "date"
    df = df[(df.index >= pd.Timestamp(PRICES_START)) & (df.index < today)]
    # CMC daily points are 00:00 UTC snapshots; today's is dropped like the Yahoo bar so the CSV's
    # date index stays the Yahoo calendar.
    cg = pr.extra.get("CRYPTO", pd.DataFrame())
    if len(cg):
        cg = cg[(cg.index >= pd.Timestamp(PRICES_START)) & (cg.index < today)]
        df = df.join(cg[list(CRYPTO_COLS)].add_prefix(CRYPTO_PREFIX), how="outer").sort_index()
        df.index.name = "date"
    br = pr.extra.get("BREADTH", pd.DataFrame())
    if len(br):
        br = br[(br.index >= pd.Timestamp(PRICES_START)) & (br.index < today)]
        df = df.join(br[list(BREADTH_COLS)].add_prefix(BREADTH_PREFIX), how="outer").sort_index()
        df.index.name = "date"
    df.to_csv(p, date_format="%Y-%m-%d", float_format="%.4f")
    return p


# ------------------------------------------------------------ BTC candles
OHLC_COLS = ("open", "high", "low", "close")


def parse_yahoo_ohlc(payload: dict) -> pd.DataFrame:
    """Yahoo v8 chart JSON (crypto, UTC days) -> open/high/low/close by UTC date.
    A day with any missing field is dropped, not filled."""
    res = (payload.get("chart") or {}).get("result") or []
    if not res:
        raise ValueError("Yahoo OHLC: empty result")
    res = res[0]
    ts = res.get("timestamp") or []
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    cols = {c: q.get(c) or [] for c in OHLC_COLS}
    if any(len(v) != len(ts) for v in cols.values()):
        raise ValueError("Yahoo OHLC: field lengths differ")
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize()
    df = pd.DataFrame({c: pd.to_numeric(pd.Series(v, dtype="float64"), errors="coerce").values
                       for c, v in cols.items()}, index=idx)
    df = df[(df > 0).all(axis=1)]
    df = df[~df.index.duplicated(keep="last")]
    df.index.name = "date"
    return df.sort_index()


def fetch_btc_ohlc(get=None, start: str = OHLC_START, timeout: float = 15) -> pd.DataFrame:
    import requests
    get = get or requests.get
    params = {"period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
              "period2": int(time.time()) + 86400, "interval": "1d"}
    r = get(YAHOO_URL.format(sym="BTC-USD"), params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return parse_yahoo_ohlc(r.json())


def _read_extra(prefix: str, data_dir: Path | None) -> pd.DataFrame:
    """The ``prefix`` columns of the committed tenx_prices.csv, prefix stripped, empty rows dropped."""
    p = (data_dir or DATA_DIR) / PRICES_CSV
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    cols = [c for c in df.columns if c.startswith(prefix)]
    if not cols:
        return pd.DataFrame()
    out = df[cols].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    out.columns = [c[len(prefix):] for c in cols]
    return out


def _merge_frames(live: pd.DataFrame | None, csv: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Live rows win on a shared date; the CSV supplies the rest."""
    has_live = live is not None and not live.empty
    if not has_live:
        return csv, ("csv" if not csv.empty else "none")
    if csv.empty:
        return live, "live"
    out = pd.concat([csv[~csv.index.isin(live.index)], live]).sort_index()
    return out, "live+csv"


def load_btc_ohlc(get=None, data_dir: Path | None = None, live: bool = True) -> tuple[pd.DataFrame, str, list]:
    csv = _read_extra(OHLC_PREFIX, data_dir)
    live_df, errors = None, []
    if live:
        try:
            live_df = fetch_btc_ohlc(get=get)
        except Exception as ex:   # noqa: BLE001 - the CSV still draws the chart
            errors.append(f"Yahoo BTC-USD OHLC: {type(ex).__name__}")
    df, src = _merge_frames(live_df, csv)
    return df, src, errors


def slide_frame(ohlc: pd.DataFrame, fast: int = 10, slow: int = 20, start=None,
                peak_after=None) -> tuple[pd.DataFrame, dict]:
    """Candles with fast / slow averages of the close, the highest high in the window
    (from ``peak_after`` if given) and the lowest low after it."""
    if ohlc is None or ohlc.empty or not set(OHLC_COLS) <= set(ohlc.columns):
        return pd.DataFrame(), {}
    o = ohlc.dropna(subset=list(OHLC_COLS)).sort_index()
    df = o[list(OHLC_COLS)].copy()
    df["fast"] = df["close"].rolling(fast, min_periods=fast).mean()
    df["slow"] = df["close"].rolling(slow, min_periods=slow).mean()
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    seg = df if peak_after is None else df[df.index >= pd.Timestamp(peak_after)]
    hi_d = seg["high"].idxmax()
    after = df[df.index >= hi_d]
    lo_d = after["low"].idxmin()
    last = df.iloc[-1]
    st = {"date": df.index[-1], "close": float(last["close"]), "fast": float(last["fast"]),
          "slow": float(last["slow"]), "fast_n": fast, "slow_n": slow,
          "high_date": hi_d, "high": float(df.loc[hi_d, "high"]),
          "low_date": lo_d, "low": float(df.loc[lo_d, "low"])}
    st["fall"] = (st["low"] / st["high"] - 1) * 100
    st["weeks"] = (lo_d - hi_d).days / 7
    st["from_low"] = (st["close"] / st["low"] - 1) * 100
    return df, st


# ------------------------------------------------- 1-week implied volatility
_MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}


def deribit_expiry(token: str) -> pd.Timestamp:
    """'11DEC26' -> 2026-12-11 08:00 UTC (Deribit options expire at 08:00 UTC)."""
    m = re.fullmatch(r"(\d{1,2})([A-Z]{3})(\d{2})", token)
    if not m:
        raise ValueError(f"bad expiry {token!r}")
    return pd.Timestamp(2000 + int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)), 8, tz="UTC")


def iv_sample(trades: list, tenor: float = IV_TENOR_DAYS, moneyness: float = IV_MONEYNESS,
              expiry_days: tuple = IV_EXPIRY_DAYS, min_trades: int = 3) -> float:
    """One sample of ATM implied vol at ``tenor`` days from a list of Deribit trades.

    Per expiry: median trade IV and median time to expiry of trades within
    ``moneyness`` (log strike / index) of the money. The two expiries either side
    of ``tenor`` are interpolated linearly in total variance (sigma^2 * t); if
    ``tenor`` is not bracketed, NaN (no extrapolation)."""
    by: dict = {}
    for t in trades:
        parts = str(t.get("instrument_name", "")).split("-")
        iv, idx, ts = t.get("iv"), t.get("index_price"), t.get("timestamp")
        if len(parts) != 4 or parts[3] not in ("C", "P") or not iv or not idx or not ts:
            continue
        try:
            tte = (deribit_expiry(parts[1]).value / 1e6 - float(ts)) / 86_400_000
            k = float(parts[2])
        except (ValueError, KeyError):
            continue
        if not expiry_days[0] <= tte <= expiry_days[1] or abs(np.log(k / float(idx))) > moneyness:
            continue
        by.setdefault(parts[1], []).append((tte, float(iv)))
    pts = sorted((float(np.median([a for a, _ in v])), float(np.median([b for _, b in v])))
                 for v in by.values() if len(v) >= min_trades)
    lo = [q for q in pts if q[0] <= tenor]
    hi = [q for q in pts if q[0] > tenor]
    if not lo or not hi:
        return float("nan")
    (t1, v1), (t2, v2) = lo[-1], hi[0]
    w1, w2 = (v1 / 100) ** 2 * t1, (v2 / 100) ** 2 * t2
    w = w1 + (tenor - t1) / (t2 - t1) * (w2 - w1)
    return float(100 * np.sqrt(w / tenor)) if w > 0 else float("nan")


def fetch_iv1w_day(day, get=None, timeout: float = 20) -> dict:
    """{"iv": mean of the day's samples, "iv_max": highest sample, "samples": n} for one UTC day."""
    from lib.deribit import deribit_get   # direct, else the Render relay (Cloudflare 403s Streamlit Cloud)
    get = get or deribit_get
    d0 = pd.Timestamp(day).normalize()
    if d0.tzinfo is None:
        d0 = d0.tz_localize("UTC")
    vals = []
    for h in range(0, 24, IV_WINDOW_HOURS):
        s = int((d0 + pd.Timedelta(hours=h)).timestamp() * 1000)
        e = s + IV_WINDOW_HOURS * 3_600_000 - 1
        r = get(DERIBIT_HISTORY_URL, params={"currency": "BTC", "kind": "option", "start_timestamp": s,
                                             "end_timestamp": e, "count": IV_SAMPLE_TRADES, "sorting": "asc"},
                timeout=timeout)
        r.raise_for_status()
        v = iv_sample((r.json().get("result") or {}).get("trades") or [])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"iv": float("nan"), "iv_max": float("nan"), "samples": 0}
    return {"iv": float(np.mean(vals)), "iv_max": float(np.max(vals)), "samples": len(vals)}


def fetch_iv1w(days, get=None, workers: int = 6) -> tuple[pd.DataFrame, list]:
    """Frame (date -> iv, iv_max, samples) for the given UTC days; failed days are left out."""
    import concurrent.futures as cf
    rows, errors = {}, []
    days = [pd.Timestamp(d).normalize() for d in days]
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(days) or 1))) as ex:
        futs = {ex.submit(fetch_iv1w_day, d, get): d for d in days}
        for f in cf.as_completed(futs):
            d = futs[f]
            try:
                row = f.result()
                if row["samples"]:
                    rows[d] = row
            except Exception as e:   # noqa: BLE001
                errors.append(f"Deribit history {d:%Y-%m-%d}: {type(e).__name__}")
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["iv", "iv_max", "samples"])
    df.index.name = "date"
    return df.sort_index(), sorted(errors)


def load_iv1w(get=None, data_dir: Path | None = None, live: bool = True,
              max_live_days: int = 10) -> tuple[pd.DataFrame, str, list]:
    """Committed estimate, plus up to ``max_live_days`` completed UTC days after it when ``live``
    (today's partial day is never used)."""
    csv = _read_extra(IV_PREFIX, data_dir)
    live_df, errors = None, []
    if live:
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        first = (csv.index.max() + pd.Timedelta(days=1)) if not csv.empty else today - pd.Timedelta(days=max_live_days)
        first = max(first, today - pd.Timedelta(days=max_live_days))
        days = list(pd.date_range(first, today - pd.Timedelta(days=1)))
        if days:
            live_df, errors = fetch_iv1w(days, get=get)
    df, src = _merge_frames(live_df, csv)
    return df, src, errors


def updated_iv1w(data_dir: Path | None = None, get=None, refetch_days: int = 3,
                 backfill_from: str | None = None) -> pd.DataFrame:
    """The stored estimate with completed UTC days appended (re-fetching the last
    ``refetch_days``). Older stored days are kept as they are: Deribit's public
    history rolls off after about two years."""
    csv = _read_extra(IV_PREFIX, data_dir)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    if backfill_from:
        first = pd.Timestamp(backfill_from)
    elif csv.empty:
        raise RuntimeError("no stored IV estimate; pass backfill_from")
    else:
        first = csv.index.max() - pd.Timedelta(days=refetch_days - 1)
    days = list(pd.date_range(first, today - pd.Timedelta(days=1)))
    new, errors = fetch_iv1w(days, get=get)
    if errors and new.empty:
        raise RuntimeError("; ".join(errors[:5]))
    df, _ = _merge_frames(new, csv)
    out = df[["iv", "iv_max", "samples"]].copy()
    out["samples"] = out["samples"].astype(int)
    return out


def iv_frame(iv: pd.DataFrame, dvol: pd.Series | None = None, start=None) -> tuple[pd.DataFrame, dict]:
    df = iv[["iv", "iv_max"]].dropna(subset=["iv"]).sort_index().copy()
    if dvol is not None and len(dvol):
        df["dvol"] = pd.Series(dvol, dtype="float64").reindex(df.index)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    last = df.iloc[-1]
    pk = df["iv"].idxmax()
    st = {"date": df.index[-1], "iv": float(last["iv"]), "iv_max": float(last["iv_max"]),
          "peak_date": pk, "peak": float(df.loc[pk, "iv"]), "peak_max": float(df["iv_max"].max()),
          "peak_max_date": df["iv_max"].idxmax(), "first": df.index[0],
          "median": float(df["iv"].median())}
    if "dvol" in df and df["dvol"].notna().any():
        st["dvol"] = float(df["dvol"].dropna().iloc[-1])
    return df, st


# --------------------------------------------------------------------- maths
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI: the first average gain / loss is the simple mean of the first ``n``
    changes, then avg = (prev * (n - 1) + change) / n. The first ``n`` bars are NaN."""
    c = pd.Series(close, dtype="float64").dropna()
    out = pd.Series(np.nan, index=c.index, name="rsi")
    if len(c) <= n:
        return out
    d = np.diff(c.to_numpy())
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[:n].mean(), dn[:n].mean()
    vals = np.full(len(c), np.nan)

    def _r(au, ad):
        if ad == 0:
            return 100.0 if au > 0 else 50.0
        return 100 - 100 / (1 + au / ad)

    vals[n] = _r(au, ad)
    for i in range(n, len(d)):
        au = (au * (n - 1) + up[i]) / n
        ad = (ad * (n - 1) + dn[i]) / n
        vals[i + 1] = _r(au, ad)
    out[:] = vals
    return out


def range_frame(close: pd.Series, fast: int = 9, slow: int = 26, band: int = 52,
                start=None) -> tuple[pd.DataFrame, dict]:
    """Close, fast / slow simple averages and the rolling band-day closing high / low."""
    c = pd.Series(close, dtype="float64").dropna().sort_index()
    df = pd.DataFrame({"close": c})
    df["fast"] = c.rolling(fast, min_periods=fast).mean()
    df["slow"] = c.rolling(slow, min_periods=slow).mean()
    df["hi"] = c.rolling(band, min_periods=band).max()
    df["lo"] = c.rolling(band, min_periods=band).min()
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    last = df.iloc[-1]
    st = {"date": df.index[-1], "close": float(last["close"]), "fast": float(last["fast"]),
          "slow": float(last["slow"]), "hi": float(last["hi"]), "lo": float(last["lo"]),
          "fast_n": fast, "slow_n": slow, "band_n": band,
          "to_support": float(last["close"] / 58000 - 1) * 100}
    return df, st


def rsi_view(r: float, diff: float, lo: float = 30, hi: float = 70) -> str:
    """Label in the spirit of 10x's 'View' cell: oversold and turning up = bullish."""
    if not np.isfinite(r):
        return "n/a"
    if r <= lo:
        return "bullish" if diff > 0 else "oversold"
    if r >= hi:
        return "bearish" if diff < 0 else "overbought"
    return "neutral"


def rsi_frame(close: pd.Series, n: int = 14, ma: int = 5, lo: float = 30, hi: float = 70,
              start=None, gap_days: int = 20) -> tuple[pd.DataFrame, dict]:
    """Price, RSI, RSI moving average and buy-reversal markers.

    A buy reversal is the first day the RSI, while at or below ``lo``, crosses
    up through its own ``ma``-day average. Signals within ``gap_days`` of the
    previous one are dropped so one washout gives one arrow.
    """
    c = pd.Series(close, dtype="float64").dropna().sort_index()
    df = pd.DataFrame({"close": c, "rsi": rsi(c, n)})
    df["ma"] = df["rsi"].rolling(ma, min_periods=ma).mean()
    cross = (df["rsi"] > df["ma"]) & (df["rsi"].shift(1) <= df["ma"].shift(1))
    raw = cross & (df["rsi"] <= lo)
    sig, last = [], None
    for d in df.index[raw.fillna(False).to_numpy()]:
        if last is None or (d - last).days > gap_days:
            sig.append(d)
            last = d
    df["signal"] = df.index.isin(sig)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    df = df.dropna(subset=["rsi"])
    if df.empty:
        return df, {}
    last_row = df.iloc[-1]
    diff = float(last_row["rsi"] - last_row["ma"]) if np.isfinite(last_row["ma"]) else float("nan")
    stats = {"date": df.index[-1], "level": float(last_row["close"]), "rsi": float(last_row["rsi"]),
             "ma": float(last_row["ma"]), "diff": diff, "view": rsi_view(float(last_row["rsi"]), diff, lo, hi),
             "n": n, "ma_n": ma, "lo": lo, "hi": hi, "signals": list(df.index[df["signal"]])}
    return df, stats


def relative_return(a: pd.Series, b: pd.Series, days: int = 365) -> pd.Series:
    """a's trailing ``days``-calendar-day return minus b's, in percent, on a's dates.

    Each leg uses the last close on or before (date - days); a date whose
    look-back has no close yet is NaN, not filled.
    """
    a = pd.Series(a, dtype="float64").dropna().sort_index()
    b = pd.Series(b, dtype="float64").dropna().sort_index()

    def trailing(s: pd.Series, on: pd.DatetimeIndex) -> pd.Series:
        now = s.reindex(s.index.union(on)).ffill().reindex(on)  # close on/before each date (same-day for a)
        past_idx = on - pd.Timedelta(days=days)
        past = s.reindex(s.index.union(past_idx)).ffill().reindex(past_idx)
        past.index = on
        past[past_idx < s.index[0]] = np.nan
        return now / past - 1

    if a.empty or b.empty:
        return pd.Series(dtype=float)
    on = a.index
    out = (trailing(a, on) - trailing(b, on)) * 100
    return out.rename("relative")


@dataclass
class Channel:
    start: pd.Timestamp
    end: pd.Timestamp
    slope_per_day: float
    mid0: float          # midline value at ``start``
    upper_off: float
    lower_off: float

    def at(self, d, which: str = "mid") -> float:
        t = (pd.Timestamp(d) - self.start).days
        base = self.mid0 + self.slope_per_day * t
        return base + {"mid": 0.0, "upper": self.upper_off, "lower": self.lower_off}[which]

    def position(self, d, price: float) -> float:
        """0 = on the lower line, 1 = on the upper line."""
        lo, hi = self.at(d, "lower"), self.at(d, "upper")
        return (price - lo) / (hi - lo) if hi != lo else float("nan")


def fit_channel(close: pd.Series, start=None, lookback_days: int = 400) -> Channel | None:
    """Least-squares trend channel from ``start`` (default: the highest close in the last
    ``lookback_days``) to the latest close, with parallel lines through the largest
    residual above and below the trend."""
    c = pd.Series(close, dtype="float64").dropna().sort_index()
    if c.empty:
        return None
    if start is None:
        recent = c[c.index >= c.index[-1] - pd.Timedelta(days=lookback_days)]
        start = recent.idxmax()
    seg = c[c.index >= pd.Timestamp(start)]
    if len(seg) < 20:
        return None
    t = np.asarray((seg.index - seg.index[0]).days, dtype=float)
    slope, icpt = np.polyfit(t, seg.to_numpy(), 1)
    resid = seg.to_numpy() - (icpt + slope * t)
    return Channel(seg.index[0], seg.index[-1], float(slope), float(icpt),
                   float(resid.max()), float(resid.min()))



def channel_frame(close: pd.Series, fast: int = 13, slow: int = 21, start=None,
                  channel_start="2025-10-01") -> tuple[pd.DataFrame, dict]:
    """Close with fast / slow simple averages and our least-squares down-channel.

    The channel is fitted from the highest close on or after channel_start (our own fit,
    not a copy of anyone's hand-drawn lines)."""
    c = pd.Series(close, dtype="float64").dropna().sort_index()
    df = pd.DataFrame({"close": c})
    df["fast"] = c.rolling(fast, min_periods=fast).mean()
    df["slow"] = c.rolling(slow, min_periods=slow).mean()
    seg = c[c.index >= pd.Timestamp(channel_start)]
    ch = fit_channel(c, start=seg.idxmax()) if len(seg) else None
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    last = df.iloc[-1]
    st = {"date": df.index[-1], "close": float(last["close"]), "fast": float(last["fast"]),
          "slow": float(last["slow"]), "fast_n": fast, "slow_n": slow, "channel": ch}
    if ch is not None:
        st["chan_lower"] = ch.at(df.index[-1], "lower")
        st["chan_upper"] = ch.at(df.index[-1], "upper")
        st["chan_pos"] = ch.position(df.index[-1], st["close"])
    return df, st


def gold_frame(gold: pd.Series, btc: pd.Series, start=None, rel_days: int = 365,
               ma_fast: int = 7, ma_slow: int = 30) -> tuple[pd.DataFrame, dict]:
    g = pd.Series(gold, dtype="float64").dropna().sort_index()
    df = pd.DataFrame({"gold": g})
    df["ma_fast"] = g.rolling(ma_fast, min_periods=ma_fast).mean()
    df["ma_slow"] = g.rolling(ma_slow, min_periods=ma_slow).mean()
    df["relative"] = relative_return(g, btc, rel_days)
    ch = fit_channel(g)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    last = df.iloc[-1]
    stats = {"date": df.index[-1], "gold": float(last["gold"]), "ma_fast": float(last["ma_fast"]),
             "ma_slow": float(last["ma_slow"]), "relative": float(last["relative"]),
             "channel": ch, "ma_fast_n": ma_fast, "ma_slow_n": ma_slow, "rel_days": rel_days}
    if ch is not None:
        stats["chan_lower"] = ch.at(df.index[-1], "lower")
        stats["chan_upper"] = ch.at(df.index[-1], "upper")
        stats["chan_pos"] = ch.position(df.index[-1], float(last["gold"]))
    return df, stats


def pair_frame(btc: pd.Series, other: pd.Series, start=None, corr_days: int = 90,
               chg_days: int = 90) -> tuple[pd.DataFrame, dict]:
    """BTC and another asset on the other asset's trading dates (BTC trades every day;
    an equity does not), with their trailing return correlation and % changes."""
    o = pd.Series(other, dtype="float64").dropna().sort_index()
    b = pd.Series(btc, dtype="float64").dropna().sort_index()
    df = pd.DataFrame({"other": o, "btc": b.reindex(o.index)}).dropna()
    full = df.copy()
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    rets = np.log(full).diff().dropna()
    rets = rets[rets.index > rets.index[-1] - pd.Timedelta(days=corr_days)]
    end = df.index[-1]
    ref = full[full.index <= end - pd.Timedelta(days=chg_days)]
    stats = {"date": end, "btc": float(df["btc"].iloc[-1]), "other": float(df["other"].iloc[-1]),
             "corr": float(rets["btc"].corr(rets["other"])) if len(rets) > 5 else float("nan"),
             "corr_days": corr_days, "chg_days": chg_days}
    if len(ref):
        stats["btc_chg"] = float(df["btc"].iloc[-1] / ref["btc"].iloc[-1] - 1) * 100
        stats["other_chg"] = float(df["other"].iloc[-1] / ref["other"].iloc[-1] - 1) * 100
    return df, stats

# ------------------------------------------ CoinMarketCap crypto totals
CRYPTO_COLS = ("cap", "vol")


def parse_cmc_global(payload: dict) -> pd.DataFrame:
    """CMC global-metrics historical JSON -> (cap, vol) in USD by UTC snapshot date.
    Points missing either value are dropped, not filled."""
    quotes = ((payload or {}).get("data") or {}).get("quotes") or []
    rows = {}
    for q in quotes:
        usd = next((u for u in (q.get("quote") or []) if u.get("name") == "USD"), None)
        if not usd or not q.get("timestamp"):
            continue
        cap, vol = usd.get("totalMarketCap"), usd.get("totalVolume24H")
        if cap is None or vol is None:
            continue
        t = pd.Timestamp(q["timestamp"])
        d = (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).normalize()
        rows[d] = (float(cap), float(vol))
    df = pd.DataFrame.from_dict(rows, orient="index", columns=list(CRYPTO_COLS)).sort_index()
    df = df[(df > 0).all(axis=1)]
    df.index.name = "date"
    return df


def fetch_cmc_global(start: str = CRYPTO_START, get=None, timeout: float = 20) -> pd.DataFrame:
    import requests
    get = get or requests.get
    params = {"format": "chart", "interval": "1d",
              "timeStart": int(pd.Timestamp(start, tz="UTC").timestamp()),
              "timeEnd": int(time.time()) + 86400}
    r = get(CMC_GLOBAL_URL, params=params, headers=UA, timeout=timeout)
    r.raise_for_status()
    return parse_cmc_global(r.json())


def load_crypto_global(get=None, data_dir: Path | None = None, live: bool = True) -> tuple[pd.DataFrame, str, list]:
    """Committed CRYPTO_ columns of tenx_prices.csv, topped up live from CoinMarketCap when ``live``
    (live rows win on a shared date). On a failed fetch the committed rows are kept."""
    csv = _read_extra(CRYPTO_PREFIX, data_dir)
    live_df, errors = None, []
    if live:
        try:
            live_df = fetch_cmc_global(get=get)
        except Exception as ex:   # noqa: BLE001 - the CSV still draws the chart
            errors.append(f"CoinMarketCap global metrics: {type(ex).__name__}")
    df, src = _merge_frames(live_df, csv)
    return df, src, errors


def crypto_frame(cg: pd.DataFrame, start: str | None = CRYPTO_START, spike_gap_days: int = 25,
                 n_spikes: int = 6) -> tuple[pd.DataFrame, dict]:
    """Market cap (USD tn) and volume (USD bn) from ``start``, with the market-cap peak and the
    largest volume spikes (each at least ``spike_gap_days`` from the others)."""
    if cg is None or cg.empty or not set(CRYPTO_COLS) <= set(cg.columns):
        return pd.DataFrame(), {}
    df = cg[list(CRYPTO_COLS)].dropna().sort_index().astype(float)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    df = pd.DataFrame({"cap": df["cap"] / 1e12, "vol": df["vol"] / 1e9})
    spikes = []
    for d in df["vol"].sort_values(ascending=False).index:
        if all(abs((d - s).days) >= spike_gap_days for s in spikes):
            spikes.append(d)
        if len(spikes) >= n_spikes:
            break
    pk = df["cap"].idxmax()
    last = df.iloc[-1]
    st = {"date": df.index[-1], "cap": float(last["cap"]), "vol": float(last["vol"]),
          "peak_date": pk, "peak": float(df.loc[pk, "cap"]),
          "from_peak": float(last["cap"] / df.loc[pk, "cap"] - 1) * 100,
          "spikes": sorted(spikes),
          "vol_median_30": float(df["vol"].iloc[-30:].median())}
    return df, st


def etf_cum_frame(flows: pd.DataFrame, btc: pd.Series, start: str = "2024-01-01") -> tuple[pd.DataFrame, dict]:
    """Cumulative US spot Bitcoin ETF net flow (USD bn, from the first flow day) with BTC closes.

    flows has date and flow columns (USD million per day, Farside). BTC is shown on flow
    days only (US trading days)."""
    if flows is None or flows.empty or btc is None or btc.empty:
        return pd.DataFrame(), {}
    f = flows[["date", "flow"]].dropna().copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f.drop_duplicates("date", keep="last").set_index("date").sort_index()
    f = f[f.index >= pd.Timestamp(start)]
    if f.empty:
        return pd.DataFrame(), {}
    cum = f["flow"].astype(float).cumsum() / 1000.0
    b = btc.copy()
    b.index = pd.to_datetime(b.index)
    df = pd.DataFrame({"cum": cum, "btc": b.reindex(cum.index)})
    pk = df["cum"].idxmax()
    last = df.iloc[-1]
    btc_last = df["btc"].dropna()
    st = {"date": df.index[-1], "cum": float(last["cum"]), "peak_date": pk, "peak": float(df.loc[pk, "cum"]),
          "from_peak": float(last["cum"] - df.loc[pk, "cum"]),
          "btc": float(btc_last.iloc[-1]) if len(btc_last) else float("nan")}
    return df, st


# ------------------------------------------ Crypto MA breadth (Yahoo basket)
def compute_crypto_breadth(closes: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """Share (%) of tokens with daily close above their fast-day and slow-day simple
    moving averages, plus n (count of tokens with a valid slow-day MA on that date)."""
    if closes is None or closes.empty:
        return pd.DataFrame(columns=list(BREADTH_COLS)).rename_axis("date")
    df = closes.apply(pd.to_numeric, errors="coerce").sort_index()
    ma_f = df.rolling(fast, min_periods=fast).mean()
    ma_s = df.rolling(slow, min_periods=slow).mean()
    ok_f = df.notna() & ma_f.notna()
    ok_s = df.notna() & ma_s.notna()
    n_f = ok_f.sum(axis=1).replace(0, np.nan)
    n_s = ok_s.sum(axis=1).replace(0, np.nan)
    pct50 = ((df > ma_f) & ok_f).sum(axis=1) / n_f * 100.0
    pct200 = ((df > ma_s) & ok_s).sum(axis=1) / n_s * 100.0
    out = pd.DataFrame({"pct50": pct50, "pct200": pct200, "n": n_s})
    out = out.dropna(subset=["pct50", "pct200", "n"])
    out.index.name = "date"
    return out


def fetch_crypto_breadth(symbols=BREADTH_SYMBOLS, get=None, timeout: float = 20,
                         min_symbols: int = 20) -> pd.DataFrame:
    got, _errs = data_hub.yahoo_many(list(symbols), range_="2y", get=get, timeout=timeout)
    if len(got) < min_symbols:
        raise RuntimeError(f"only {len(got)}/{len(symbols)} symbols returned")
    closes = pd.DataFrame(got).sort_index()
    return compute_crypto_breadth(closes)


def load_crypto_breadth(get=None, data_dir: Path | None = None, live: bool = True) -> tuple[pd.DataFrame, str, list]:
    """Committed BREADTH_ columns of tenx_prices.csv, topped up live from Yahoo when live
    (live rows win on a shared date). On a failed fetch the committed rows are kept."""
    csv = _read_extra(BREADTH_PREFIX, data_dir)
    live_df, errors = None, []
    if live:
        try:
            live_df = fetch_crypto_breadth(get=get)
        except Exception as ex:   # noqa: BLE001 - the CSV still draws the chart
            errors.append(f"Crypto breadth: {type(ex).__name__}")
    df, src = _merge_frames(live_df, csv)
    return df, src, errors


def breadth_frame(br: pd.DataFrame, start: str | None = BREADTH_START,
                  freq: str = "W-SUN") -> tuple[pd.DataFrame, dict]:
    """Weekly (or daily if freq is None) crypto breadth and 50D-vs-200D crossover signals.

    A buy crossover is the first period where pct50 moves above pct200 after being
    at or below it; a sell crossover is the reverse.
    """
    if br is None or br.empty or not {"pct50", "pct200"} <= set(br.columns):
        return pd.DataFrame(), {}
    df = br[[c for c in BREADTH_COLS if c in br.columns]].dropna(subset=["pct50", "pct200"]).sort_index().astype(float)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if df.empty:
        return df, {}
    if freq:
        df = df.resample(freq).last().dropna(subset=["pct50", "pct200"])
    if df.empty:
        return df, {}
    diff = df["pct50"] - df["pct200"]
    prev = diff.shift(1)
    df["buy"] = (diff > 0) & (prev <= 0)
    df["sell"] = (diff < 0) & (prev >= 0)
    buys = list(df.index[df["buy"]])
    sells = list(df.index[df["sell"]])
    last = df.iloc[-1]
    events = sorted([(d, "buy") for d in buys] + [(d, "sell") for d in sells])
    st = {
        "date": df.index[-1],
        "pct50": float(last["pct50"]),
        "pct200": float(last["pct200"]),
        "n": int(round(float(last["n"]))) if "n" in df and np.isfinite(last["n"]) else len(BREADTH_SYMBOLS),
        "buys": buys,
        "sells": sells,
        "last_signal": events[-1][1] if events else None,
        "last_signal_date": events[-1][0] if events else None,
    }
    return df, st
