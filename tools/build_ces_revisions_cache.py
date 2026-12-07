"""Refresh data/bls_ces_revisions.csv: the BLS CES revisions table (1st, 2nd and 3rd estimates of the
monthly change in total nonfarm payrolls, seasonally adjusted, since 1979) for the Macro Vitals payroll
revision charts. Real fetched values only; a failed fetch leaves the committed CSV as it was.

Usage: python3 tools/build_ces_revisions_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import data_hub


def main() -> int:
    try:
        df = data_hub.fetch_ces_revisions(timeout=40)
    except Exception as ex:
        print(f"BLS fetch failed: {type(ex).__name__}: {ex}")
        return 1
    if len(df) < 500 or df.index[0] > data_hub.pd.Timestamp("1979-01-01"):
        print(f"BLS table looks short ({len(df)} months from {df.index[0]:%Y-%m}); not written")
        return 1
    out = data_hub.DATA_DIR / data_hub.CES_REV_CSV
    df.to_csv(out, date_format="%Y-%m-%d", float_format="%g")
    print(f"wrote {out} ({len(df)} months, {df.index[0]:%Y-%m} to {df.dropna(how='all').index[-1]:%Y-%m})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
