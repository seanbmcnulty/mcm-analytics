"""Refresh data/oecd_epop_compare.csv: employment-population ratios, United States vs other advanced economies.

Source: OECD Labour Force Statistics, "Employment and unemployment by five-year age group and sex - levels"
(OECD Data Explorer dataflow OECD.ELS.SAE:DSD_LFS@DF_LFS), annual, persons. Free, public, no key.

For each year and each of the 24 other advanced OECD economies (the OECD members other than the US and the
emerging/transition members Chile, Colombia, Costa Rica, Czechia, Estonia, Hungary, Latvia, Lithuania, Mexico,
Poland, Slovakia, Slovenia and Türkiye):

* women aged 25-54: the employment rate of women in each five-year band (25-29 ... 50-54) is reweighted with the
  US female population shares of those bands (a direct standardisation to the US age mix). If a country reports
  the 25-54 group but not the five-year bands, its 25-54 rate is used as it is.
* ages 15 and over: employment rates by sex and age band (15-24, 25-34, 35-44, 45-54, 55-64, 65-74, 75+) are
  reweighted with the US population shares of those sex-by-age cells. Countries whose survey does not cover
  people aged 75+ (their 65+ group equals 65-74) use 65+ in place of both older cells. Where a country-year
  lacks the sex or older-age detail, the coarser bands 15-24, 25-54, 55-64 and 65+ (both sexes) are used.

The 24 country rates are averaged with weights equal to each country's population of the same group (women
25-54, or everyone 15+). From 1994 every one of the 24 reports (with the coarser bands where needed); before that the average
covers the countries reporting, chain-linked backwards on the countries reporting in consecutive years so that
countries joining the data do not cause jumps.

Output columns (one row per year): us_w2554, oae_w2554, n_w2554, us_15plus, oae_15plus, n_15plus.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "oecd_epop_compare.csv"
ADV = ("AUS AUT BEL CAN DNK FIN FRA DEU GRC ISL IRL ISR ITA JPN KOR LUX NLD NZL NOR PRT ESP SWE CHE GBR").split()
URL = ("https://sdmx.oecd.org/public/rest/data/OECD.ELS.SAE,DSD_LFS@DF_LFS,1.1/"
       + "+".join(ADV + ["USA"]) + "..........?startPeriod=1970&format=csvfile")
W_BANDS = ("Y25T29", "Y30T34", "Y35T39", "Y40T44", "Y45T49", "Y50T54")
TEN = ("Y15T24", "Y25T34", "Y35T44", "Y45T54", "Y55T64", "Y65T74", "Y_GE75")
START = 1972


class LFS:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["v"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
        self.lut = {(r.REF_AREA, r.SEX, r.AGE, r.LABOUR_FORCE_STATUS, str(r.TIME_PERIOD)): r.v
                    for r in df.itertuples()}
        self.last_year = int(pd.to_numeric(df["TIME_PERIOD"], errors="coerce").max())

    def cell(self, c, sex, age, st, y):
        return self.lut.get((c, sex, age, st, str(y)), np.nan)

    def get(self, c, sex, age, st, y):
        """Value, deriving a composite age band from its parts (or from a larger band) when not reported."""
        v = self.cell(c, sex, age, st, y)
        if not np.isnan(v):
            return v
        if age == "T15":
            return self.get(c, sex, "Y15T64", st, y) + self.get(c, sex, "Y_GE65", st, y)
        if age == "Y_GE75":
            a, b = self.cell(c, sex, "Y75T79", st, y), self.cell(c, sex, "Y80T99", st, y)
            if not np.isnan(a + b):
                return a + b
            return self.cell(c, sex, "Y_GE65", st, y) - self.cell(c, sex, "Y65T74", st, y)
        if age == "Y65T74":
            a, b = self.cell(c, sex, "Y65T69", st, y), self.cell(c, sex, "Y70T74", st, y)
            if not np.isnan(a + b):
                return a + b
            return self.cell(c, sex, "Y_GE65", st, y) - self.get(c, sex, "Y_GE75", st, y)
        return np.nan


def us_women(L: LFS, y) -> float:
    return 100 * L.get("USA", "F", "Y25T54", "EMP", y) / L.get("USA", "F", "Y25T54", "POP", y)


def us_15plus(L: LFS, y) -> float:
    return 100 * L.get("USA", "_T", "_T", "EMP", y) / L.get("USA", "_T", "_T", "POP", y)


def adj_women(L: LFS, c, y) -> float:
    num = den = 0.0
    for a in W_BANDS:
        w = L.get("USA", "F", a, "POP", y)
        e, p = L.get(c, "F", a, "EMP", y), L.get(c, "F", a, "POP", y)
        if np.isnan(w + e + p) or p <= 0:
            e, p = L.get(c, "F", "Y25T54", "EMP", y), L.get(c, "F", "Y25T54", "POP", y)
            return 100 * e / p if p > 0 else np.nan
        num += w * e / p
        den += w
    return 100 * num / den


def adj_15plus(L: LFS, c, y) -> float:
    cells = []   # (sex, band, us weight band)
    for s in ("F", "M"):
        p65, p6574 = L.get(c, s, "Y_GE65", "POP", y), L.get(c, s, "Y65T74", "POP", y)
        truncated = (not np.isnan(p65 + p6574)) and abs(p65 - p6574) < 1e-6
        for a in TEN[:5]:
            cells.append((s, a, a))
        if truncated:
            cells.append((s, "Y_GE65", "Y_GE65"))
        else:
            cells += [(s, "Y65T74", "Y65T74"), (s, "Y_GE75", "Y_GE75")]
    num = den = 0.0
    for s, a, uw in cells:
        w = L.get("USA", s, uw, "POP", y)
        e, p = L.get(c, s, a, "EMP", y), L.get(c, s, a, "POP", y)
        if np.isnan(w + e + p) or p <= 0:
            return np.nan
        num += w * e / p
        den += w
    return 100 * num / den


def coarse_15plus(L: LFS, c, y) -> float:
    num = den = 0.0
    for a in ("Y15T24", "Y25T54", "Y55T64", "Y_GE65"):
        w = L.get("USA", "_T", a, "POP", y)
        e, p = L.get(c, "_T", a, "EMP", y), L.get(c, "_T", a, "POP", y)
        if np.isnan(w + e + p) or p <= 0:
            return np.nan
        num += w * e / p
        den += w
    return 100 * num / den


def adj_15plus_best(L: LFS, c, y) -> float:
    v = adj_15plus(L, c, y)
    return v if not np.isnan(v) else coarse_15plus(L, c, y)


def pop_women(L, c, y):
    return L.get(c, "F", "Y25T54", "POP", y)


def pop_15(L, c, y):
    p = L.get(c, "_T", "_T", "POP", y)
    return p if not np.isnan(p) else L.get(c, "_T", "T15", "POP", y)


def aggregate(S: dict, P: dict, years, base: int):
    """Population-weighted average over reporting countries; chain-linked backwards before ``base``."""
    rep = {y: [c for c in ADV if not np.isnan(S[c].get(y, np.nan)) and not np.isnan(P[c].get(y, np.nan))]
           for y in years}

    def avg(y, cs):
        return sum(S[c][y] * P[c][y] for c in cs) / sum(P[c][y] for c in cs)

    out = {y: (avg(y, rep[y]) if rep[y] else np.nan) for y in years if y >= base}
    for y in range(base - 1, min(years) - 1, -1):
        common = [c for c in rep[y] if c in rep.get(y + 1, [])]
        out[y] = out[y + 1] * avg(y, common) / avg(y + 1, common) if common and not np.isnan(out.get(y + 1, np.nan)) else np.nan
    n = {y: len(rep[y]) for y in years}
    return pd.Series(out).sort_index(), pd.Series(n).sort_index()


def build(df: pd.DataFrame) -> pd.DataFrame:
    L = LFS(df)
    years = list(range(START, L.last_year + 1))
    Sw = {c: {y: adj_women(L, c, y) for y in years} for c in ADV}
    Pw = {c: {y: pop_women(L, c, y) for y in years} for c in ADV}
    Sa = {c: {y: adj_15plus_best(L, c, y) for y in years} for c in ADV}
    Pa = {c: {y: pop_15(L, c, y) for y in years} for c in ADV}
    ow, nw = aggregate(Sw, Pw, years, 1994)
    oa, na = aggregate(Sa, Pa, years, 1994)
    out = pd.DataFrame({
        "year": years,
        "us_w2554": [us_women(L, y) for y in years],
        "oae_w2554": [ow.get(y, np.nan) for y in years],
        "n_w2554": [int(nw.get(y, 0)) for y in years],
        "us_15plus": [us_15plus(L, y) for y in years],
        "oae_15plus": [oa.get(y, np.nan) for y in years],
        "n_15plus": [int(na.get(y, 0)) for y in years],
    })
    # drop trailing years where the US figure is not yet published
    out = out.dropna(subset=["us_w2554", "us_15plus"], how="all")
    for col in ("us_w2554", "oae_w2554", "us_15plus", "oae_15plus"):
        out[col] = out[col].round(3)
    return out


def fetch() -> pd.DataFrame:
    r = requests.get(URL, timeout=180, headers={"User-Agent": "mcm-analytics"})
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), dtype=str)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-file", help="use a downloaded CSV instead of fetching")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    df = pd.read_csv(a.from_file, dtype=str) if a.from_file else fetch()
    out = build(df)
    if len(out) < 40 or out[["us_w2554", "oae_w2554"]].iloc[-1].isna().any():
        print("OECD LFS data incomplete; leaving the committed CSV as it was", file=sys.stderr)
        return 1
    out.to_csv(a.out, index=False)
    print(out.tail(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
