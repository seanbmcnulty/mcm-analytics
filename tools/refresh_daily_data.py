"""Refresh the committed CSVs that the Daily Shot, 10x Research, Macro Vitals,
Ecoinometrics, Bitcoin On-Chain, Plan B, Regime Identifier and IBIT/ETF pages draw first
(before their live top-up).

Usage:
  python tools/refresh_daily_data.py [--datasets all|dailyshot|tenx|macrovitals|ces_revisions|census_country|deribit_btc|btc_onchain|ndx_long|regime_ohlcv|plan_b|eco_dxy|etf_short_interest[,...]]

Writes (real fetched values only; a dataset whose fetch fails is left as it was):
  dailyshot          -> data/dailyshot_prices.csv, data/dailyshot_fred.csv, data/dailyshot_yields.csv
  tenx               -> data/tenx_prices.csv
  macrovitals        -> data/macrovitals_fred.csv
  ces_revisions      -> data/bls_ces_revisions.csv (BLS payroll revisions table)
  census_country     -> data/census_country_goods_imports.csv (Census goods imports by partner)
  deribit_btc        -> data/deribit_btc_daily.csv
  btc_onchain        -> data/btc_onchain_coinmetrics.csv (CoinMetrics Community only; never BGeometrics)
  ndx_long           -> data/ndx_long.csv (Yahoo ^NDX daily closes since 2005)
  regime_ohlcv       -> data/regime_btc_ohlcv.csv, data/regime_eth_ohlcv.csv (Deribit daily perp OHLCV)
  plan_b             -> data/plan_b_cross_asset.csv (Yahoo weekly cross-asset closes)
  eco_dxy            -> data/eco_dxy_daily.csv (Yahoo DX-Y.NYB daily closes)
  etf_short_interest -> data/btc_etf_short_interest.csv (FINRA short interest + Yahoo closes)

Used by .github/workflows/update_daily_data.yml. Exit 0 when at least one
requested dataset succeeds, 1 when every requested dataset fails.
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASETS = (
    "dailyshot", "tenx", "macrovitals", "ces_revisions", "census_country", "deribit_btc",
    "btc_onchain", "ndx_long", "regime_ohlcv", "plan_b", "eco_dxy", "etf_short_interest",
)


def _dailyshot() -> str:
    from lib import dailyshot
    sizes = dailyshot.write_fallbacks()
    return ", ".join(f"{k} ({v:,} bytes)" for k, v in sizes.items())


def _tenx() -> str:
    from lib import tenx
    return str(tenx.write_prices_csv())


def _macrovitals() -> str:
    import build_macro_vitals_cache
    if build_macro_vitals_cache.main() != 0:
        raise RuntimeError("FRED fetch incomplete")
    return "data/macrovitals_fred.csv"


def _ces_revisions() -> str:
    import build_ces_revisions_cache
    if build_ces_revisions_cache.main() != 0:
        raise RuntimeError("BLS revisions fetch failed")
    return "data/bls_ces_revisions.csv"


def _census_country() -> str:
    import build_census_country_cache
    if build_census_country_cache.main() != 0:
        raise RuntimeError("Census country trade fetch failed")
    return "data/census_country_goods_imports.csv"


def _deribit_btc() -> str:
    from lib import eco_refresh
    result = eco_refresh.build_deribit_btc(log=print)
    if not result.ok:
        raise RuntimeError(result.message)
    return result.message


def _btc_onchain() -> str:
    from lib import btc_onchain
    info = btc_onchain.write_coinmetrics_csv()
    return f"{info['file']} ({info['rows']} rows to {info['last']:%Y-%m-%d})"


def _ndx_long() -> str:
    from lib import eco_macro_btc
    res = eco_macro_btc.fetch_ndx_long_result(live=True)
    if not res.ok or res.source != "live" or res.df.empty:
        raise RuntimeError(res.message)
    out = res.df[["date", "close"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out_path = eco_macro_btc.DATA_DIR / eco_macro_btc.NDX_CSV
    out.to_csv(out_path, index=False, float_format="%.6g")
    return f"{out_path} ({len(out)} rows to {out['date'].iloc[-1]})"


def _regime_ohlcv() -> str:
    from lib import regime
    parts = []
    for asset in ("BTC", "ETH"):
        df, _src = regime.load_perp_ohlcv(asset, days_back=3650)
        if df.empty:
            raise RuntimeError(f"Empty OHLCV for {asset}")
        out = df[["open", "high", "low", "close", "volume"]].copy()
        out.index = out.index.strftime("%Y-%m-%d %H:%M:%S")
        out.index.name = "timestamp"
        out_path = regime.ohlcv_csv_path(asset)
        out.to_csv(out_path)
        parts.append(f"{out_path.name} ({len(out)} rows to {out.index[-1][:10]})")
    return ", ".join(parts)


def _plan_b() -> str:
    from lib import plan_b
    info = plan_b.write_cross_csv()
    return f"{info['file']} ({info['rows']} rows to {info['last']:%Y-%m-%d})"


def _eco_dxy() -> str:
    from lib import ecoinometrics as eco
    live = eco.fetch_dxy_live()
    merged = eco.merge_dxy(eco.read_dxy_csv(), live)
    if merged.empty:
        raise RuntimeError("Merged DXY series is empty")
    out = merged.rename("dxy").to_frame()
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "date"
    out_path = eco.DATA_DIR / eco.DXY_CSV
    out.to_csv(out_path, float_format="%.6g")
    return f"{out_path} ({len(out)} rows to {out.index[-1]})"


def _etf_short_interest() -> str:
    from lib import etf_short_interest
    info = etf_short_interest.write_csv()
    return f"{info['file']} ({info['rows']} rows to {info['last']:%Y-%m-%d})"


RUNNERS = {
    "dailyshot": _dailyshot,
    "tenx": _tenx,
    "macrovitals": _macrovitals,
    "ces_revisions": _ces_revisions,
    "census_country": _census_country,
    "deribit_btc": _deribit_btc,
    "btc_onchain": _btc_onchain,
    "ndx_long": _ndx_long,
    "regime_ohlcv": _regime_ohlcv,
    "plan_b": _plan_b,
    "eco_dxy": _eco_dxy,
    "etf_short_interest": _etf_short_interest,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", default=os.environ.get("DAILY_DATASETS", "all"))
    args = parser.parse_args(argv)
    wanted = list(DATASETS) if args.datasets.strip() in ("", "all") else \
        [d.strip() for d in args.datasets.split(",") if d.strip()]
    unknown = [d for d in wanted if d not in RUNNERS]
    if unknown:
        parser.error(f"unknown dataset(s): {', '.join(unknown)}; choose from all, {', '.join(DATASETS)}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))   # tools/ for build_macro_vitals_cache
    failed = 0
    for name in wanted:
        try:
            print(f"ok {name}: {RUNNERS[name]()}")
        except Exception as ex:   # keep going: one dead source must not block the others
            failed += 1
            print(f"fail {name}: {type(ex).__name__}: {ex}")
            traceback.print_exc(limit=2)
    from lib import data_hub
    st = data_hub.fred_api_stats()
    print(f"FRED source: {'official API (key set)' if data_hub.fred_api_key() else 'keyless fredgraph.csv (no key)'}; "
          f"API requests ok={st['ok']} failed={st['failed']}")
    return 1 if failed == len(wanted) else 0


if __name__ == "__main__":
    sys.exit(main())
