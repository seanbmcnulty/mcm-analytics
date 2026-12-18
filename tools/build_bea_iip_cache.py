"""Refresh data/bea_iip_positions.csv: US international investment position at quarter end (BEA IIP table 1.1,
millions of dollars, not seasonally adjusted): U.S. assets, U.S. liabilities and the net position, quarterly
from Q4 2005. Used by the Macro Vitals "Dollar & global" chart of US assets and liabilities abroad as a share
of GDP. Real fetched values only; a failed or short fetch leaves the committed CSV as it was.

Usage: python3 tools/build_bea_iip_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import data_hub


def main() -> int:
    try:
        df = data_hub.fetch_bea_iip(timeout=60)
    except Exception as ex:
        print(f"BEA IIP fetch failed: {type(ex).__name__}: {ex}")
        return 1
    if len(df) < 60 or df.shape[1] != 3:
        print(f"BEA IIP table looks short ({len(df)} quarters x {df.shape[1]} columns); not written")
        return 1
    out = data_hub.DATA_DIR / data_hub.BEA_IIP_CSV
    df.to_csv(out, date_format="%Y-%m-%d")
    print(f"wrote {out} ({len(df)} quarters, {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
