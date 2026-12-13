"""FOMC dot plot: how many participants see each year-end federal funds rate (13 Dec 2026).

Source: the Fed's "Projection Materials" page for the latest FOMC meeting that has a Summary of
Economic Projections (federalreserve.gov/monetarypolicy/fomcprojtabl<YYYYMMDD>.htm). Its Figure 2
is the dot plot as a table: one row per rate (midpoint of the target range, percent) and one
column per projection horizon, each cell the number of participants at that rate. Public Fed
data. The committed ``data/fomc_dots.csv`` holds the latest meeting we fetched (long format:
meeting, horizon, rate, count) for when the live fetch fails.
"""
from __future__ import annotations

import io
import re
from datetime import date
from pathlib import Path

import pandas as pd
import requests

FED = "https://www.federalreserve.gov"
CALENDAR_URL = FED + "/monetarypolicy/fomccalendars.htm"
PROJ_URL = FED + "/monetarypolicy/fomcprojtabl{ymd}.htm"
UA = {"User-Agent": "mcm-analytics/1.0 (seanbmcnulty@gmail.com)"}
CSV = Path(__file__).resolve().parent.parent / "data" / "fomc_dots.csv"
COLS = ["meeting", "horizon", "rate", "count"]


def projection_dates(calendar_html: str) -> list[str]:
    """Meeting dates (YYYYMMDD) that have projection tables, oldest first."""
    return sorted(set(re.findall(r"fomcprojtabl(\d{8})", calendar_html)))


def parse_dots(page_html: str) -> pd.DataFrame:
    """Figure 2 of a projection-materials page -> long DataFrame [horizon, rate, count] (count > 0 only)."""
    i = page_html.find("Figure 2.")
    if i < 0:
        raise ValueError("Figure 2 (the dot plot table) not found")
    a = page_html.find("<table", i)
    b = page_html.find("</table>", a)
    if a < 0 or b < 0:
        raise ValueError("Figure 2 has no table")
    tab = pd.read_html(io.StringIO(page_html[a:b + 8]))[0]
    tab = tab.rename(columns={tab.columns[0]: "rate"})
    long = tab.melt(id_vars="rate", var_name="horizon", value_name="count")
    long["rate"] = pd.to_numeric(long["rate"], errors="coerce")
    long["count"] = pd.to_numeric(long["count"], errors="coerce")
    long = long.dropna(subset=["rate", "count"])
    long = long[long["count"] > 0].copy()
    long["count"] = long["count"].astype(int)
    long["horizon"] = long["horizon"].astype(str)
    if long.empty:
        raise ValueError("Figure 2 had no participant counts")
    order = {h: n for n, h in enumerate(dict.fromkeys(tab.columns[1:].astype(str)))}
    long["_o"] = long["horizon"].map(order)
    return long.sort_values(["_o", "rate"]).drop(columns="_o").reset_index(drop=True)


def median_rate(dots: pd.DataFrame, horizon: str) -> float | None:
    """Median participant's rate for a horizon (mean of the two middle ones if the count is even)."""
    d = dots[dots["horizon"] == horizon].sort_values("rate")
    if d.empty:
        return None
    vals = d["rate"].repeat(d["count"]).to_numpy()
    n = len(vals)
    return float(vals[n // 2]) if n % 2 else float((vals[n // 2 - 1] + vals[n // 2]) / 2)


def participants(dots: pd.DataFrame, horizon: str) -> int:
    return int(dots.loc[dots["horizon"] == horizon, "count"].sum())


def fetch_latest(get=None, timeout: float = 8, today: date | None = None) -> tuple[pd.DataFrame, str]:
    """(dots, meeting 'YYYY-MM-DD') for the latest projection meeting on or before ``today``."""
    get = get or requests.get
    today = today or date.today()
    cal = get(CALENDAR_URL, timeout=timeout, headers=UA)
    cal.raise_for_status()
    ymds = [d for d in projection_dates(cal.text) if d <= today.strftime("%Y%m%d")]
    if not ymds:
        raise RuntimeError("no projection materials listed on the FOMC calendar")
    last_err = None
    for ymd in reversed(ymds[-3:]):
        try:
            r = get(PROJ_URL.format(ymd=ymd), timeout=timeout, headers=UA)
            r.raise_for_status()
            return parse_dots(r.text), f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
        except Exception as ex:   # noqa: BLE001 - try the previous meeting
            last_err = ex
    raise RuntimeError(f"projection page failed: {last_err}")


def read_csv(path: Path = CSV) -> tuple[pd.DataFrame, str]:
    d = pd.read_csv(path)
    meeting = str(d["meeting"].iloc[0])
    return d[["horizon", "rate", "count"]].astype({"horizon": str}), meeting


def load_dots(live: bool = True, get=None, path: Path = CSV) -> tuple[pd.DataFrame, str, str, str | None]:
    """(dots, meeting, source 'live' or 'csv', error). Live first, the committed CSV if it fails."""
    err = None
    if live:
        try:
            dots, meeting = fetch_latest(get=get)
            return dots, meeting, "live", None
        except Exception as ex:   # noqa: BLE001
            err = f"{type(ex).__name__}: {ex}"
    dots, meeting = read_csv(path)
    return dots, meeting, "csv", err


def write_csv(dots: pd.DataFrame, meeting: str, path: Path = CSV) -> None:
    out = dots.copy()
    out.insert(0, "meeting", meeting)
    out[COLS].to_csv(path, index=False)
