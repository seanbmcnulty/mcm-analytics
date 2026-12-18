"""Refresh the grocery CPI vs scanner-data CSVs used by two Macro Vitals inflation charts.

  data/reset_grocery_cpi_emulating.csv  RESET Demonstration Project (UMich / U Maryland / Circana)
                                        "RESET CPI-Emulating" food-at-home price indices, monthly,
                                        https://reset.isr.umich.edu/reset_dp_data.csv
  data/bls_grocery_cpi.csv              BLS CPI-U, not seasonally adjusted, for the same grocery items
                                        (BLS public API v2, no key)

Real fetched values only. A source that does not answer leaves its committed CSV as it was.
The RESET site sits behind a Cloudflare check that may refuse plain HTTP clients; then the
committed copy stays and the file can be refreshed by hand from the same URL.

Usage: python3 tools/build_grocery_scanner_cache.py
"""
import io
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RESET_URL = "https://reset.isr.umich.edu/reset_dp_data.csv"
RESET_CSV = ROOT / "data" / "reset_grocery_cpi_emulating.csv"
RESET_FORMULA = "RESET CPI-Emulating"
RESET_ITEMS = ("F11", "FL021", "FL031", "FC011", "FC021", "FC031", "FC041", "FR021")

BLS_API = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
BLS_CSV = ROOT / "data" / "bls_grocery_cpi.csv"
BLS_ITEMS = ("CUUR0000SAF11", "CUUR0000SEFL02", "CUUR0000SEFL03", "CUUR0000SEFC01",
             "CUUR0000SEFC02", "CUUR0000SEFC03", "CUUR0000SEFC04", "CUUR0000SEFR02")
START = "2020-01-01"


def parse_reset(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    need = {"Item", "Date", "Index Formula", "Index Value (100 in January 2021)"}
    if not need <= set(df.columns):
        raise ValueError(f"RESET CSV columns changed: {list(df.columns)}")
    df = df[(df["Index Formula"] == RESET_FORMULA) & df["Item"].isin(RESET_ITEMS)].copy()
    df["date"] = pd.to_datetime(df["Date"])
    df["value"] = pd.to_numeric(df["Index Value (100 in January 2021)"], errors="coerce")
    wide = df.pivot_table(index="date", columns="Item", values="value", aggfunc="last")
    missing = [i for i in RESET_ITEMS if i not in wide.columns]
    if missing:
        raise ValueError(f"RESET CSV missing items {missing}")
    wide = wide[list(RESET_ITEMS)].sort_index()
    wide.index.name = "date"
    return wide.loc[START:]


def fetch_reset(timeout: float = 60) -> pd.DataFrame:
    r = requests.get(RESET_URL, timeout=timeout, headers={"User-Agent": "mcm-analytics/1.0"})
    r.raise_for_status()
    if "Index Formula" not in r.text[:500]:
        raise ValueError("RESET did not return the CSV (bot check page?)")
    return parse_reset(r.text)


def fetch_bls(start_year: int = 2020, end_year: int | None = None, timeout: float = 60) -> pd.DataFrame:
    end_year = end_year or pd.Timestamp.today().year
    cols = {}
    years = list(range(start_year, end_year + 1))
    for i in range(0, len(years), 10):          # v2 without a key: 10 years per request
        chunk = years[i:i + 10]
        r = requests.post(BLS_API, json={"seriesid": list(BLS_ITEMS), "startyear": str(chunk[0]),
                                         "endyear": str(chunk[-1])}, timeout=timeout)
        r.raise_for_status()
        d = r.json()
        if d.get("status") != "REQUEST_SUCCEEDED":
            raise ValueError(f"BLS API: {d.get('status')} {d.get('message')}")
        for s in d["Results"]["series"]:
            for x in s["data"]:
                if not x["period"].startswith("M") or x["period"] == "M13":
                    continue
                v = pd.to_numeric(x["value"], errors="coerce")
                cols.setdefault(s["seriesID"], {})[pd.Timestamp(f"{x['year']}-{x['period'][1:]}-01")] = v
    missing = [i for i in BLS_ITEMS if i not in cols]
    if missing:
        raise ValueError(f"BLS API missing series {missing}")
    out = pd.DataFrame({k: pd.Series(v) for k, v in cols.items()})[list(BLS_ITEMS)].sort_index()
    out.index.name = "date"
    return out.loc[START:]


def main() -> int:
    ok = 0
    try:
        reset = fetch_reset()
        reset.to_csv(RESET_CSV, date_format="%Y-%m-%d")
        print(f"wrote {RESET_CSV} ({len(reset)} rows, to {reset.index[-1]:%Y-%m})")
        ok += 1
    except Exception as ex:
        print(f"RESET not refreshed ({type(ex).__name__}: {ex}); kept {RESET_CSV.name}")
    try:
        bls = fetch_bls()
        bls.to_csv(BLS_CSV, date_format="%Y-%m-%d")
        print(f"wrote {BLS_CSV} ({len(bls)} rows, to {bls.index[-1]:%Y-%m})")
        ok += 1
    except Exception as ex:
        print(f"BLS not refreshed ({type(ex).__name__}: {ex}); kept {BLS_CSV.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
