#!/usr/bin/env python3
"""Incrementally update data/macro_events_calendar.csv with new FOMC / CPI YoY /
NFP releases since the last row on file.

This is this app's own builder, NOT a port of exodus-analytics's
tools/build_macro_calendar.py -- that script targets a different schema (CPI
m/m, midpoint-of-range FOMC actual, NY Fed SPD + Cleveland Fed nowcast
consensus tiers) for a file this app doesn't use. This app's CSV
(``date,event,actual,consensus,prior,currency``) uses:

  FOMC Rate Decision   actual = UPPER BOUND of the new target range (e.g. a
                        cut to 4.00-4.25% is recorded as 4.25), not the
                        midpoint. This matches every row hand-curated into
                        the file before this script existed.
  CPI YoY               actual = the headline (all-items) 12-month percent
                        change, not seasonally adjusted, as BLS states it
                        in the first paragraph of the release ("Over the
                        last 12 months, the all items index increased X
                        percent"). NOT the month-over-month figure.
  NFP                   actual = change in total nonfarm payrolls, in
                        thousands, as first reported.

Consensus: new rows leave the consensus cell blank rather than inventing
a random-walk (prior actual) or setting FOMC consensus equal to the actual.
Historical rows already in the file keep their researched survey medians.
The Macro Event Impact page tops up upcoming consensus live from a public
economic calendar (see lib/macro_calendar.py) and labels the source and
as-of time. This script still fills *prior* from the previous first print.

Only appends rows strictly after the latest date already in the CSV, so
re-running this is always safe and cheap.

Usage:
    tools/build_macro_calendar.py                  # update data/macro_events_calendar.csv in place
    tools/build_macro_calendar.py --dry-run         # print what would be added, write nothing
    tools/build_macro_calendar.py --csv other.csv   # target a different file
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from datetime import date, datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_CSV = REPO_ROOT / "data" / "macro_events_calendar.csv"


def ensure_pandas() -> None:
    """The weekly Actions job only installed ``requests`` (see
    ``.github/workflows/update_macro_calendar.yml``). Since 3 Dec 2026 the
    script imports ``lib.macro_calendar``, which needs pandas, so a missing
    install would crash the job before any calendar update. Install pandas
    here when it is absent so the job works even before the workflow file
    is updated (the box token cannot edit workflow yml)."""
    try:
        import pandas  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "pandas"],
    )


ensure_pandas()
from lib import macro_calendar as _mc  # canonical schedule + live actual helpers

WEB_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
BLS_UA = "mcm-analytics/1.0 (macro events calendar updater; personal analytics dashboard)"

FOMC_CALENDARS = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_HISTORICAL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
FOMC_STATEMENT = "https://www.federalreserve.gov/newsevents/pressreleases/monetary{stamp}a.htm"
BLS_SCHEDULE = "https://www.bls.gov/schedule/{year}/home.htm"
BLS_CPI_ARCHIVE = "https://www.bls.gov/news.release/archives/cpi_{stamp}.htm"
BLS_EMPSIT_ARCHIVE = "https://www.bls.gov/news.release/archives/empsit_{stamp}.htm"

EVENT_FOMC = "FOMC Rate Decision"
EVENT_CPI = "CPI YoY"
EVENT_NFP = "NFP"
FIELDS = ["date", "event", "actual", "consensus", "prior", "currency"]

# Scheduled (not-yet-occurred) FOMC decision/announcement dates -- the 2nd
# day of each 2-day meeting, per federalreserve.gov/monetarypolicy/
# fomccalendars.htm. Unlike CPI/NFP (see bls_schedule() below, which scrapes
# BLS's own full-year schedule table), there is no scrapable *future*-dated
# FOMC statement URL to discover these from (collect_fomc() only finds
# meetings that already happened, by searching for press-release links that
# only exist after the fact) -- so this list is hand-maintained. The Fed
# itself calls meetings this far out "tentative until confirmed at the
# meeting immediately preceding it," so re-check this list once a year
# against the calendar page above.
FOMC_UPCOMING = _mc.FOMC_UPCOMING

_FRACTION = r"\d+(?:-\d+/\d+)?|\d+/\d+"
_DECISION_RE = re.compile(
    r"(?:maintain|lower|rais|keep|increas|reduc)\w*\s+the\s+target\s+range\s+for\s+the\s+federal\s+funds\s+rate",
    re.I,
)
_RANGE_AFTER_RE = re.compile(
    r"target range for the federal funds rate[^.]{0,120}?(" + _FRACTION + r")\s+to\s+(" + _FRACTION + r")\s+percent",
    re.I,
)
_CPI_12MO_RE = re.compile(
    r"[Oo]ver the last 12 months,?\s+the all items index\s+"
    r"(increased|rose|declined|fell|decreased|was unchanged|remained unchanged)"
    r"(?:\s+([\d.]+)\s+percent)?",
    re.I,
)
_NFP_ANCHOR_RE = re.compile(r"[Tt]otal nonfarm payroll employment", re.S)
_NFP_PAREN_RE = re.compile(r"\(([+\-−])\s?([\d,]+)\)")
_NFP_VERB_RE = re.compile(
    r"\b(increased|rose|grew|gained|added|declined|fell|decreased|dropped|edged up|edged down)\b"
    r"\s+(?:by\s+)?([\d,]+(?:\.\d+)?)\s*(million|thousand)?",
    re.I,
)
_NEGATIVE = {"declined", "fell", "decreased", "dropped", "edged down"}

_session = None


def fetch(url: str, *, ua: str = WEB_UA, tries: int = 4, timeout: int = 45) -> Optional[str]:
    """GET with retries. Returns None on a 404 or after exhausting retries."""
    global _session
    import requests

    if _session is None:
        _session = requests.Session()
    last = None
    for attempt in range(tries):
        try:
            resp = _session.get(url, headers={"User-Agent": ua}, timeout=timeout)
            if resp.status_code == 404:
                return None
            if resp.status_code in (401, 403):
                # Deterministic block (bls.gov does this) - retrying only burns minutes.
                print(f"warning: {resp.status_code} from {url}", file=sys.stderr)
                return None
            resp.raise_for_status()
            resp.encoding = "utf-8"
            return resp.text
        except Exception as exc:  # noqa: BLE001 - retry anything transient
            last = exc
            time.sleep(2 * (attempt + 1))
    print(f"warning: giving up on {url}: {type(last).__name__}: {last}", file=sys.stderr)
    return None


def visible_text(html: str) -> str:
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = txt.replace("&nbsp;", " ").replace("&amp;", "&")
    return re.sub(r"\s+", " ", txt)


def parse_fraction(token: str) -> float:
    token = token.strip()
    if "-" in token:
        whole, frac = token.split("-", 1)
        num, den = frac.split("/")
        return int(whole) + int(num) / int(den)
    if "/" in token:
        num, den = token.split("/")
        return int(num) / int(den)
    return float(token)


def round_half_up(value: float, places: int) -> float:
    quant = Decimal(1).scaleb(-places)
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------------------
# FOMC
# ---------------------------------------------------------------------------
def fomc_statement_dates(start_year: int) -> List[str]:
    stamps: set[str] = set()
    pages = [FOMC_CALENDARS] + [FOMC_HISTORICAL.format(year=y) for y in range(start_year, date.today().year + 1)]
    for url in pages:
        html = fetch(url)
        if not html:
            continue
        stamps.update(re.findall(r"monetary(\d{8})a\.htm", html))
    return sorted(s for s in stamps if int(s[:4]) >= start_year)


def collect_fomc(start_year: int) -> List[dict]:
    rows = []
    for stamp in fomc_statement_dates(start_year):
        html = fetch(FOMC_STATEMENT.format(stamp=stamp))
        if not html:
            continue
        text = visible_text(html).replace("‑", "-").replace("–", "-").replace("—", "-")
        if not _DECISION_RE.search(text):
            continue
        range_m = _RANGE_AFTER_RE.search(text)
        if not range_m:
            print(f"warning: no target range parsed from FOMC statement {stamp}", file=sys.stderr)
            continue
        upper = parse_fraction(range_m.group(2))
        rows.append({
            "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}",
            "event": EVENT_FOMC,
            "actual": round_half_up(upper, 2),
        })
    return rows


# ---------------------------------------------------------------------------
# BLS: schedule, then the first print out of the archived release
# ---------------------------------------------------------------------------
_SCHED_DATE_RE = re.compile(r"^[A-Z][a-z]+day, [A-Z][a-z]+ \d{1,2}, \d{4}$")
_SCHED_TIME_RE = re.compile(r"^(\d{1,2}:\d{2} [AP]M)$")
WANTED_RELEASES = {"Employment Situation", "Consumer Price Index"}


# bls.gov answers 403 to scripted requests from many networks (including GitHub
# runners and this dev machine), which silently starved this script of every
# CPI/NFP row. Two fallbacks keep it working without bls.gov:
#   * release dates: BLS_FALLBACK_SCHEDULE below (BLS publishes the full-year
#     schedule in advance; re-check yearly at bls.gov/schedule/<year>/home.htm)
#   * values: FRED's keyless CSV endpoint (CPIAUCNS -> YoY, PAYEMS -> m/m diff).
#     FRED PAYEMS is the *current vintage*, so a release picked up weeks late
#     carries revised rather than first-print payrolls; the weekly run normally
#     catches each release within days, i.e. first print.
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
BLS_FALLBACK_SCHEDULE = _mc.BLS_FALLBACK_SCHEDULE
_fred_cache: Dict[str, Dict[str, float]] = {}


FRED_API = "https://api.stlouisfed.org/fred/series/observations"


def _fred_api_monthly(sid: str, key: str, start: str) -> Dict[str, float]:
    """{'YYYY-MM': value} from the FRED API; {} on any failure (message scrubbed of the key)."""
    import requests

    try:
        r = requests.get(FRED_API, params={"series_id": sid, "api_key": key, "file_type": "json",
                                           "observation_start": start}, timeout=30)
        r.raise_for_status()
        out: Dict[str, float] = {}
        for o in r.json().get("observations", []):
            try:
                out[o["date"][:7]] = float(o["value"])      # "." (missing) -> ValueError -> skipped
            except (ValueError, KeyError, TypeError):
                pass
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"warning: FRED API failed for {sid}: {type(exc).__name__}: "
              f"{str(exc).replace(key, '***')[:120]}".replace(key, "***"), file=sys.stderr)
        return {}


def fred_series(sid: str) -> Dict[str, float]:
    """{'YYYY-MM': value} from FRED's keyless CSV endpoint (empty on failure)."""
    if sid in _fred_cache:
        return _fred_cache[sid]
    out: Dict[str, float] = {}
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:   # official API (works from GitHub runners); the key is never printed
        out = _fred_api_monthly(sid, key, "2023-01-01")
        if out:
            _fred_cache[sid] = out
            return out
    # FRED stalls requests that spoof a browser UA; an honest UA answers in <1s.
    text = fetch(FRED_CSV.format(sid=sid, start="2023-01-01"), ua=BLS_UA, tries=3, timeout=20)
    for line in (text or "").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) == 2:
            try:
                out[parts[0][:7]] = float(parts[1])
            except ValueError:
                pass
    _fred_cache[sid] = out
    return out


def _prev_month(d: date, back: int = 1) -> str:
    y, m = d.year, d.month - back
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y:04d}-{m:02d}"


def fred_actual(when: date, is_cpi: bool) -> Optional[float]:
    """Reference month = the month before the release. CPI: headline NSA 12-month
    % change (1dp, half-up, as BLS prints it). NFP: PAYEMS change, thousands."""
    ref = _prev_month(when)
    if is_cpi:
        s = fred_series("CPIAUCNS")
        base = f"{int(ref[:4]) - 1:04d}-{ref[5:]}"
        if ref not in s or base not in s:
            return None
        yoy = (s[ref] / s[base] - 1.0) * 100.0
        return float(Decimal(str(yoy)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    s = fred_series("PAYEMS")
    prev = _prev_month(when, 2)
    if ref not in s or prev not in s:
        return None
    return float(round(s[ref] - s[prev]))


def bls_schedule(year: int) -> List[Tuple[date, str]]:
    html = fetch(BLS_SCHEDULE.format(year=year), ua=BLS_UA)
    if not html:
        fb = sorted((datetime.strptime(d, "%Y-%m-%d").date(), n) for d, n in BLS_FALLBACK_SCHEDULE if d.startswith(str(year)))
        print(f"warning: bls.gov schedule unreachable for {year}; using BLS_FALLBACK_SCHEDULE ({len(fb)} dates)", file=sys.stderr)
        return fb
    packed = re.sub(r"<[^>]+>", "|", html)
    packed = re.sub(r"[|\s]*\|[|\s]*", "|", packed)
    cells = [c.strip() for c in packed.split("|")]

    out = []
    current: Optional[date] = None
    for i, cell in enumerate(cells):
        if _SCHED_DATE_RE.match(cell):
            current = datetime.strptime(cell, "%A, %B %d, %Y").date()
            continue
        if not _SCHED_TIME_RE.match(cell) or current is None or i + 1 >= len(cells):
            continue
        name = cells[i + 1]
        if name in WANTED_RELEASES:
            out.append((current, name))
    return sorted(set(out))


def parse_cpi_yoy(text: str) -> Optional[float]:
    """Headline (all-items) 12-month percent change, not seasonally adjusted."""
    m = _CPI_12MO_RE.search(text)
    if not m:
        return None
    verb = m.group(1).lower()
    if "unchanged" in verb:
        return 0.0
    if m.group(2) is None:
        return None
    value = float(m.group(2))
    return -value if verb in _NEGATIVE else value


def parse_nfp_actual(text: str) -> Optional[float]:
    anchor = _NFP_ANCHOR_RE.search(text)
    if not anchor:
        return None
    clause = text[anchor.end():anchor.end() + 160]
    paren = _NFP_PAREN_RE.search(clause)
    verb_m = _NFP_VERB_RE.search(clause)
    if paren and (not verb_m or paren.start() < verb_m.start()):
        value = int(paren.group(2).replace(",", "")) / 1000.0
        return -value if paren.group(1) in "-−" else value
    if not verb_m:
        return None
    value = float(verb_m.group(2).replace(",", ""))
    scale = (verb_m.group(3) or "").lower()
    if scale == "million":
        value *= 1000.0
    elif scale != "thousand":
        value /= 1000.0
    return -value if verb_m.group(1).lower() in _NEGATIVE else value


def collect_bls(start_year: int, end_year: int) -> List[dict]:
    rows = []
    today = date.today()
    for year in range(start_year, end_year + 1):
        for when, name in bls_schedule(year):
            if when > today:
                continue
            is_cpi = name == "Consumer Price Index"
            event = EVENT_CPI if is_cpi else EVENT_NFP
            stamp = when.strftime("%m%d%Y")
            url = (BLS_CPI_ARCHIVE if is_cpi else BLS_EMPSIT_ARCHIVE).format(stamp=stamp)
            html = fetch(url, ua=BLS_UA)
            if html:
                text = visible_text(html)
                actual = parse_cpi_yoy(text) if is_cpi else parse_nfp_actual(text)
            else:
                # Archive page unavailable: BLS blocks us (403), or the release
                # is too recent to be archived (it lives at cpi.nr0.htm /
                # empsit.nr0.htm until the next one), or it was never published
                # (e.g. Oct 2025 CPI, cancelled in the shutdown). FRED has the
                # figure iff the release really happened; otherwise skip.
                actual = fred_actual(when, is_cpi)
                if actual is not None:
                    print(f"note: {event} {when} taken from FRED (bls.gov archive unavailable)", file=sys.stderr)
            if actual is None:
                print(f"warning: no actual parsed for {event} {when}", file=sys.stderr)
                continue
            rows.append({"date": when.isoformat(), "event": event, "actual": actual})
    return rows


def collect_upcoming(start_year: int, end_year: int, max_per_event: int = 4) -> List[dict]:
    """Scheduled-but-not-yet-occurred FOMC/CPI/NFP rows, so pages/10's
    "Upcoming events" panel (which just filters the CSV for
    release_time_utc > now) has real forward dates to show -- it has no
    other data source. actual/consensus/prior are left blank; the next
    normal run of this script fills them in for real once BLS/the Fed
    publish the actual, the same as any other row (see main()).

    Capped at ``max_per_event`` per event type so the file doesn't fill up
    with placeholders a year in advance -- these are refreshed (dropped and
    recomputed) on every run, they are never treated as accumulated history.
    """
    today = date.today()
    rows: List[dict] = []

    for d in FOMC_UPCOMING:
        dt = datetime.strptime(d, "%Y-%m-%d").date()
        if dt >= today:
            rows.append({"date": d, "event": EVENT_FOMC})

    # bls_schedule() already returns the *full* published year schedule
    # (collect_bls() above just throws away everything <= today) -- reuse it
    # rather than re-scraping.
    for year in range(start_year, end_year + 1):
        for when, name in bls_schedule(year):
            if when < today:
                continue
            event = EVENT_CPI if name == "Consumer Price Index" else EVENT_NFP
            rows.append({"date": when.isoformat(), "event": event})

    by_event: Dict[str, List[dict]] = {}
    for r in sorted(rows, key=lambda r: r["date"]):
        by_event.setdefault(r["event"], []).append(r)
    capped = [r for rs in by_event.values() for r in rs[:max_per_event]]

    for r in capped:
        r["actual"] = ""
        r["consensus"] = ""
        r["prior"] = ""
        r["currency"] = "USD"
    return capped


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def load_existing(csv_path: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def attach_consensus_and_prior(new_rows: List[dict], last_actual: Dict[str, float]) -> None:
    """Fill consensus/prior in place, using the running last-actual-by-event
    map (seeded from the existing CSV, updated as new rows are processed in
    date order)."""
    for row in sorted(new_rows, key=lambda r: (r["date"], r["event"])):
        event = row["event"]
        prior = last_actual.get(event)
        row["prior"] = "" if prior is None else f"{prior:g}"
        # Do not invent a consensus. Historical rows already in the CSV keep
        # their researched survey medians. New rows leave consensus blank
        # unless a live public calendar already filled it; the page tops up
        # upcoming consensus on load (lib/macro_calendar.py). Setting
        # consensus = prior (a random walk) or consensus = actual (FOMC)
        # silently mislabels the base case and the surprise.
        if not (row.get("consensus") or "").strip():
            row["consensus"] = ""
        row["currency"] = "USD"
        row["actual"] = f"{row['actual']:g}"
        last_actual[event] = float(row["actual"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--start", type=int, default=2024, help="first calendar year to scan (kept small; only rows after the CSV's last date are ever written)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-upcoming", action="store_true", help="skip refreshing the forward-looking placeholder rows (actual/consensus blank) that pages/10's Upcoming events panel reads")
    parser.add_argument("--upcoming-per-event", type=int, default=4, help="how many future placeholder rows to keep per event type")
    args = parser.parse_args()

    existing = load_existing(args.csv)
    if not existing:
        print(f"error: {args.csv} has no existing rows to anchor off; run the full exodus-style backfill first", file=sys.stderr)
        return 1

    # Placeholder rows (blank actual) from a previous run's upcoming-events
    # pass carry no history worth keeping -- drop them and recompute fresh
    # below, anchoring the real incremental-append logic only off rows that
    # have a real actual (otherwise a future-dated placeholder would become
    # `last_date` and permanently block real actuals older than it from ever
    # being appended).
    actual_existing = [r for r in existing if (r.get("actual") or "").strip() != ""]
    if not actual_existing:
        print(f"error: {args.csv} has no rows with an actual value to anchor off", file=sys.stderr)
        return 1

    # Anchor per event type: a single global max let e.g. the Sep 16 FOMC row
    # permanently block the Sep 11 CPI row from ever being appended.
    last_date_by_event: Dict[str, str] = {}
    for r in actual_existing:
        if r["date"] > last_date_by_event.get(r["event"], ""):
            last_date_by_event[r["event"]] = r["date"]
    last_date = max(last_date_by_event.values())
    last_actual: Dict[str, float] = {}
    for r in sorted(actual_existing, key=lambda r: r["date"]):
        try:
            last_actual[r["event"]] = float(r["actual"])
        except (KeyError, ValueError):
            pass

    today_year = date.today().year
    print(f"fetching FOMC statements since {args.start} ...", file=sys.stderr)
    fomc_rows = collect_fomc(args.start)
    print(f"fetching BLS CPI/NFP releases since {args.start} ...", file=sys.stderr)
    bls_rows = collect_bls(args.start, today_year)

    all_rows = fomc_rows + bls_rows
    new_rows = [r for r in all_rows if r["date"] > last_date_by_event.get(r["event"], "")]
    attach_consensus_and_prior(new_rows, last_actual)
    new_rows_out = [{k: r.get(k, "") for k in FIELDS} for r in new_rows]
    # Keep a survey consensus already stored on a blank placeholder row
    # (e.g. the 4 Dec 2026 NFP row had consensus 90 before the actual arrived).
    prior_consensus = {
        (r["date"], r["event"]): r.get("consensus", "")
        for r in existing
        if (r.get("consensus") or "").strip()
    }
    for r in new_rows_out:
        if not (r.get("consensus") or "").strip() and (r["date"], r["event"]) in prior_consensus:
            r["consensus"] = prior_consensus[(r["date"], r["event"])]

    upcoming_rows: List[dict] = []
    if not args.no_upcoming:
        upcoming_rows = collect_upcoming(args.start, today_year + 1, max_per_event=args.upcoming_per_event)
    have = {(r["date"], r["event"]) for r in new_rows}
    upcoming_rows_out = [{k: r.get(k, "") for k in FIELDS} for r in upcoming_rows
                         if (r["date"], r["event"]) not in have]
    # Carry the last known actual as `prior` on future placeholders, as the
    # committed file already did (e.g. Dec 2026 FOMC prior 4, CPI prior 3.7).
    for r in upcoming_rows_out:
        if not (r.get("prior") or "").strip() and r["event"] in last_actual:
            r["prior"] = f"{last_actual[r['event']]:g}"

    if not new_rows and not upcoming_rows:
        print(f"no new rows after {last_date} and no upcoming rows to refresh; nothing to do")
        return 0

    # Past scheduled dates with no actual yet (FRED/BLS fetch failed, or a
    # known unpublished figure) must stay on file as blank rows. Dropping
    # them when the upcoming-placeholder window expires is what hid the
    # 6 Nov 2026 (October-reference) NFP and the 14 Oct 2026 CPI print.
    have = {(r["date"], r["event"]) for r in actual_existing + new_rows_out + upcoming_rows_out}
    pending_rows: List[dict] = []
    today = date.today()
    from lib.macro_calendar import scheduled_events
    last_by_event = {ev: last_actual.get(ev) for ev in last_actual}
    for iso, event in scheduled_events(today, include_past=True, include_future=False):
        if (iso, event) in have:
            continue
        if date.fromisoformat(iso) > today:
            continue
        prior = last_by_event.get(event)
        pending_rows.append({
            "date": iso, "event": event, "actual": "", "consensus": "",
            "prior": "" if prior is None else f"{prior:g}", "currency": "USD",
        })
        have.add((iso, event))
    if pending_rows:
        print(f"{len(pending_rows)} past scheduled row(s) kept pending (no official actual yet):", file=sys.stderr)
        for r in pending_rows:
            print(f"  {r['date']} {r['event']}", file=sys.stderr)

    combined = actual_existing + new_rows_out + pending_rows + upcoming_rows_out
    combined.sort(key=lambda r: (r["date"], r["event"]))

    if new_rows:
        print(f"{len(new_rows)} new actual row(s) after {last_date}:", file=sys.stderr)
        for r in sorted(new_rows, key=lambda r: r["date"]):
            print(f"  {r['date']} {r['event']:20s} actual={r['actual']} consensus={r['consensus']} prior={r['prior']}", file=sys.stderr)
    if upcoming_rows:
        print(f"{len(upcoming_rows)} upcoming placeholder row(s):", file=sys.stderr)
        for r in sorted(upcoming_rows, key=lambda r: r["date"]):
            print(f"  {r['date']} {r['event']}", file=sys.stderr)

    if args.dry_run:
        print("dry run - not writing", file=sys.stderr)
        return 0

    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)
    print(f"wrote {len(combined)} total rows to {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
