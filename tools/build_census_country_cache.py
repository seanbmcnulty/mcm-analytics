"""Refresh data/census_country_goods_imports.csv: monthly US goods imports by partner and area
(Census Bureau country.xlsx, Census basis, not seasonally adjusted, millions of dollars, from 2020)
for the Macro Vitals chart of the two-year change in imports by country. Real fetched values only;
a failed fetch leaves the committed CSV as it was.

Usage: python3 tools/build_census_country_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import data_hub


def main() -> int:
    try:
        df = data_hub.fetch_census_country_imports(timeout=60)
    except Exception as ex:
        print(f"Census fetch failed: {type(ex).__name__}: {ex}")
        return 1
    df = df.loc[data_hub.CENSUS_COUNTRY_START:]
    if len(df) < 36 or df.shape[1] < 150:
        print(f"Census country file looks short ({len(df)} months x {df.shape[1]} partners); not written")
        return 1
    out = data_hub.DATA_DIR / data_hub.CENSUS_COUNTRY_CSV
    df.to_csv(out, date_format="%Y-%m-%d")
    print(f"wrote {out} ({len(df)} months x {df.shape[1]} partners, to {df.index[-1]:%Y-%m})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
