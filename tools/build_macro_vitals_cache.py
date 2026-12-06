"""Refresh data/macrovitals_fred.csv: real FRED values for every Macro Vitals series.

The page reads this when Streamlit Cloud cannot reach FRED (it often times out).
Real fetched values only; a series FRED does not return aborts the run.

Usage: python3 tools/build_macro_vitals_cache.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import data_hub, macro_vitals as mv


def main() -> int:
    ids = mv.fred_ids()
    got, errors = data_hub.fetch_fred_many(ids, timeout=40)
    if errors or len(got) != len(ids):
        print("FRED fetch incomplete:", errors or sorted(set(ids) - set(got)))
        return 1
    import pandas as pd
    df = pd.DataFrame({sid: got[sid] for sid in ids}).sort_index()   # stable column order
    # Rows before CSV_START keep only the FULL_HISTORY series (long-history charts); the rest start at CSV_START.
    early = df.index < mv.CSV_START
    df.loc[early, [c for c in df.columns if c not in mv.FULL_HISTORY]] = float("nan")
    df = df[~early | df.notna().any(axis=1)]
    df.index.name = "date"
    out = data_hub.DATA_DIR / mv.FRED_CSV
    df.to_csv(out, date_format="%Y-%m-%d")
    print(f"wrote {out} ({len(df)} rows x {len(df.columns)} series, to {df.index[-1]:%Y-%m-%d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
