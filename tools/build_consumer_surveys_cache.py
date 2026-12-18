"""Refresh the household survey CSVs used by the Macro Vitals consumer sentiment / inflation
expectation charts.

  data/consumer_surveys_monthly.csv   monthly, real published values:
    UMICH_ICS    University of Michigan Surveys of Consumers, Index of Consumer Sentiment
    UMICH_ICC    ... Index of Current Economic Conditions
    UMICH_ICE    ... Index of Consumer Expectations
    UMICH_PX1    ... median expected price change over the next year (%)
    UMICH_PX5    ... median expected price change over the next 5 to 10 years (%)
                 from the free tables at https://www.sca.isr.umich.edu/tables.html
                 (tbmics.csv, tbmiccice.csv, tbmpx1px5.csv). FRED carries UMCSENT and MICH only,
                 and posts them about two months late; these tables are current.
    NYFED_SCE_1Y New York Fed Survey of Consumer Expectations, median one-year-ahead expected
    NYFED_SCE_5Y ... median five-year-ahead expected inflation rate (%)
                 inflation rate, from the free workbook
                 https://www.newyorkfed.org/medialibrary/interactives/sce/sce/downloads/data/frbny-sce-data.xlsx
                 (sheet "Inflation expectations"). The five-year question starts in 2022.

Real fetched values only. A source that does not answer leaves its columns in the committed CSV
as they were.

Usage: python3 tools/build_consumer_surveys_cache.py
"""
import io
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = ROOT / "data" / "consumer_surveys_monthly.csv"
UA = {"User-Agent": "mcm-analytics/1.0"}

UMICH = "https://www.sca.isr.umich.edu/files/"
UMICH_TABLES = {"tbmics.csv": {"ICS_ALL": "UMICH_ICS"},
                "tbmiccice.csv": {"ICC": "UMICH_ICC", "ICE": "UMICH_ICE"},
                "tbmpx1px5.csv": {"PX_MD": "UMICH_PX1", "PX5_MD": "UMICH_PX5"}}
UMICH_COLS = ("UMICH_ICS", "UMICH_ICC", "UMICH_ICE", "UMICH_PX1", "UMICH_PX5")

SCE_URL = "https://www.newyorkfed.org/medialibrary/interactives/sce/sce/downloads/data/frbny-sce-data.xlsx"
SCE_COLS = {"Median one-year ahead expected inflation rate": "NYFED_SCE_1Y",
            "Median five-year ahead expected inflation rate": "NYFED_SCE_5Y"}
ALL_COLS = UMICH_COLS + tuple(SCE_COLS.values())
START = "1978-01-01"

_MONTHS = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"])}


def parse_umich_table(text: str, cols: dict) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    if not {"Month", "YYYY"} <= set(df.columns) or not set(cols) <= set(df.columns):
        raise ValueError(f"UMich table columns changed: {list(df.columns)}")
    idx = [pd.Timestamp(int(y), _MONTHS[str(m).strip()], 1) for m, y in zip(df["Month"], df["YYYY"])]
    out = df[list(cols)].apply(pd.to_numeric, errors="coerce")
    out.index = pd.DatetimeIndex(idx, name="date")
    return out.rename(columns=cols).sort_index()


def fetch_umich(timeout: float = 60) -> pd.DataFrame:
    parts = []
    for name, cols in UMICH_TABLES.items():
        r = requests.get(UMICH + name, timeout=timeout, headers=UA)
        r.raise_for_status()
        parts.append(parse_umich_table(r.text, cols))
    out = pd.concat(parts, axis=1, sort=True).sort_index()
    return out.loc[START:, list(UMICH_COLS)]


def parse_sce(content: bytes) -> pd.DataFrame:
    raw = pd.read_excel(io.BytesIO(content), sheet_name="Inflation expectations", header=3)
    raw = raw.rename(columns={raw.columns[0]: "ym"})
    if not set(SCE_COLS) <= set(raw.columns):
        raise ValueError(f"SCE sheet columns changed: {list(raw.columns)}")
    ym = pd.to_numeric(raw["ym"], errors="coerce")
    raw = raw[ym.notna()].copy()
    ym = ym[ym.notna()].astype(int)
    raw.index = pd.DatetimeIndex([pd.Timestamp(v // 100, v % 100, 1) for v in ym], name="date")
    out = raw[list(SCE_COLS)].apply(pd.to_numeric, errors="coerce").rename(columns=SCE_COLS)
    return out.sort_index().round(2)


def fetch_sce(timeout: float = 90) -> pd.DataFrame:
    r = requests.get(SCE_URL, timeout=timeout, headers=UA)
    r.raise_for_status()
    return parse_sce(r.content)


def main() -> int:
    old = pd.read_csv(OUT_CSV, parse_dates=["date"]).set_index("date") if OUT_CSV.exists() else pd.DataFrame()
    new = old.copy()
    ok = 0
    for label, fn, cols in (("UMich", fetch_umich, UMICH_COLS), ("NY Fed SCE", fetch_sce, tuple(SCE_COLS.values()))):
        try:
            got = fn()
            new = new.drop(columns=[c for c in cols if c in new.columns]).join(got, how="outer")
            print(f"{label}: to {got.dropna(how='all').index[-1]:%Y-%m}")
            ok += 1
        except Exception as ex:
            print(f"{label} not refreshed ({type(ex).__name__}: {ex}); kept committed columns")
    if ok:
        new = new.reindex(columns=list(ALL_COLS)).sort_index()
        new.index.name = "date"
        new.to_csv(OUT_CSV, date_format="%Y-%m-%d")
        print(f"wrote {OUT_CSV} ({len(new)} rows)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
