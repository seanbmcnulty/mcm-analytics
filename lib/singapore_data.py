"""Singapore data from free official sources: SingStat merchandise trade and MAS SGS benchmark yields.

Real published values only; nothing is filled or invented.
* SingStat Table Builder M451001 "Merchandise Trade By Commodity Section, (At Current Prices), Monthly",
  seasonally adjusted, thousand S$: row 3 = total merchandise exports, row 2 = total merchandise imports.
  Converted to US$ with the FRED monthly average Singapore dollars per US dollar (EXSIUS).
* MAS "SGS Prices and Yields - Benchmark Issues": monthly average 10-year SGS benchmark bond yield (% p.a.).
"""
from __future__ import annotations

import io

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; mcm-analytics)"}
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}
SINGSTAT_URL = "https://tablebuilder.singstat.gov.sg/api/table/tabledata/M451001"
SINGSTAT_ROWS = {"3": "SG_EXPORTS_SGD", "2": "SG_IMPORTS_SGD"}
MAS_URL = "https://eservices.mas.gov.sg/statistics/fdanet/BenchmarkPricesAndYields.aspx"
SGS10Y = "SGS10Y"
FX = "EXSIUS"


def parse_singstat_trade(payload: dict) -> pd.Series:
    """One SingStat row -> monthly Series (million S$), stamped on the first of the month."""
    row = payload["Data"]["row"][0]
    out = {}
    for c in row["columns"]:
        try:
            y, m = c["key"].split()
            v = float(c["value"])
        except (ValueError, AttributeError):
            continue
        if m in MONTHS:
            out[pd.Timestamp(int(y), MONTHS[m], 1)] = v / 1000.0
    return pd.Series(out, dtype=float).sort_index().rename_axis("date")


def fetch_singstat_trade(get=None, timeout: float = 40) -> dict[str, pd.Series]:
    get = get or requests.get
    out = {}
    for sno, name in SINGSTAT_ROWS.items():
        r = get(SINGSTAT_URL, params={"seriesNoORrowNo": sno, "limit": 5000, "sortBy": "key desc"},
                headers=UA, timeout=timeout)
        r.raise_for_status()
        s = parse_singstat_trade(r.json())
        if s.empty:
            raise ValueError(f"SingStat {name}: no values")
        out[name] = s
    return out


def parse_mas_monthly(text: str) -> pd.Series:
    """MAS monthly CSV (Year,Mon,value with the year only on January rows) -> monthly Series."""
    import csv
    out, year = {}, None
    for p in csv.reader(io.StringIO(text.lstrip("\ufeff"))):
        if len(p) < 3:
            continue
        y = p[0].strip()
        if y.isdigit():
            year = int(y)
        mon = p[1].strip()
        try:
            v = float(p[2])
        except ValueError:
            continue
        if year is not None and mon in MONTHS:
            out[pd.Timestamp(year, MONTHS[mon], 1)] = v
    return pd.Series(out, dtype=float).sort_index().rename_axis("date")


def fetch_mas_sgs_10y(session=None, timeout: float = 40, start_year: int = 2000) -> pd.Series:
    """Monthly average 10-year SGS benchmark yield, from the MAS statistics download (ASP.NET form post)."""
    from bs4 import BeautifulSoup
    s = session or requests.Session()
    s.headers.update(UA)
    soup = BeautifulSoup(s.get(MAS_URL, timeout=timeout).text, "html.parser")
    data = {i.get("name"): i.get("value", "") for i in soup.find_all("input") if i.get("type") == "hidden"}
    p = "ctl00$ContentPlaceHolder1$"
    data.update({p + "StartYearDropDownList": str(start_year), p + "StartMonthDropDownList": "1",
                 p + "EndYearDropDownList": str(pd.Timestamp.now().year), p + "EndMonthDropDownList": "12",
                 p + "FrequencyDropDownList": "M", p + "TenYearBondYieldCheckBox": "on",
                 p + "DownloadButton": "Download"})
    r = s.post(MAS_URL, data=data, timeout=timeout)
    r.raise_for_status()
    out = parse_mas_monthly(r.content.decode("utf-8-sig", "ignore"))
    if out.empty:
        raise ValueError("MAS 10-year SGS yield: no values")
    return out.rename(SGS10Y)


def to_usd(sgd_m: pd.Series, fx: pd.Series) -> pd.Series:
    """Million S$ -> million US$ at the monthly average S$ per US$ (months without an FX rate are dropped)."""
    f = fx.dropna()
    return (sgd_m.dropna() / f.reindex(sgd_m.dropna().index)).dropna()
