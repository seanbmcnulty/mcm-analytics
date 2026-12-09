"""Refresh the committed CSVs that the Daily Shot, 10x Research, Macro Vitals and
Ecoinometrics pages draw first (before their live top-up).

Usage:
  python tools/refresh_daily_data.py [--datasets all|dailyshot|tenx|macrovitals|ces_revisions|census_country|deribit_btc[,...]]

Writes (real fetched values only; a dataset whose fetch fails is left as it was):
  dailyshot   -> data/dailyshot_prices.csv, data/dailyshot_fred.csv, data/dailyshot_yields.csv
  tenx        -> data/tenx_prices.csv
  macrovitals -> data/macrovitals_fred.csv
  ces_revisions -> data/bls_ces_revisions.csv (BLS payroll revisions table)
  census_country -> data/census_country_goods_imports.csv (Census goods imports by partner)
  deribit_btc -> data/deribit_btc_daily.csv

Used by .github/workflows/update_daily_data.yml. Exit 0 when at least one
requested dataset succeeds, 1 when every requested dataset fails.
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASETS = ("dailyshot", "tenx", "macrovitals", "ces_revisions", "census_country", "deribit_btc")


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


RUNNERS = {"dailyshot": _dailyshot, "tenx": _tenx, "macrovitals": _macrovitals,
           "ces_revisions": _ces_revisions, "census_country": _census_country,
           "deribit_btc": _deribit_btc}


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
