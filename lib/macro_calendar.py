"""Live top-up for the Macro Event Impact calendar.

The bundled CSV (``data/macro_events_calendar.csv``) is first-print history
plus scheduled upcoming dates. It is a fallback, not the only source.

On page load (and in the weekly builder) we:

1. Keep every existing *actual* — never overwrite a first print with a
   later FRED vintage (PAYEMS revisions would otherwise rewrite history).
2. Fill missing past actuals from FRED (PAYEMS month-on-month change in
   thousands for NFP; CPIAUCNS 12-month percent change, 1 decimal, for
   CPI YoY) when the official figure exists.
3. Refresh upcoming scheduled dates from the BLS / FOMC schedule so a
   print that has not been released yet still appears, and is filled
   automatically once FRED carries the new observation.
4. Overlay a live survey consensus on upcoming (and any blank) rows, from
   a public economic calendar, labelled with the source and as-of time.
5. Attach a *reference month* — the month the print is for, which for
   CPI and NFP is the month before the release date. The date column stays
   the release date.

Known official gap: BLS did not publish a 12-month CPI change for October
2026 (released 10 Nov 2026) because the October 2025 index was not
collected during the 2025 shutdown. That release stays visible with a
blank actual; we do not invent a YoY figure.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

EVENT_FOMC = "FOMC Rate Decision"
EVENT_CPI = "CPI YoY"
EVENT_NFP = "NFP"
FIELDS = ["date", "event", "actual", "consensus", "prior", "currency"]

# Scheduled (not-yet-occurred) FOMC announcement dates — the 2nd day of
# each two-day meeting, per federalreserve.gov/monetarypolicy/fomccalendars.htm.
# Re-check this list once a year against that page.
FOMC_UPCOMING = [
    "2026-09-16",
    "2026-10-28",
    "2026-12-09",
]

# Used when bls.gov returns 403 (common from GitHub runners and some
# networks). Re-check yearly at bls.gov/schedule/<year>/home.htm.
# NFP dates through Nov 2027 are from the official BLS Employment Situation
# schedule (bls.gov/schedule/news_release/empsit.htm, fetched 3 Dec 2026).
# CPI dates are only those confirmed on the 2026 BLS monthly calendars —
# we do not invent 2027 CPI dates.
BLS_FALLBACK_SCHEDULE: list[tuple[str, str]] = [
    ("2026-09-04", "Employment Situation"),
    ("2026-09-11", "Consumer Price Index"),
    ("2026-10-02", "Employment Situation"),
    ("2026-10-14", "Consumer Price Index"),
    ("2026-11-06", "Employment Situation"),
    ("2026-11-10", "Consumer Price Index"),
    ("2026-12-04", "Employment Situation"),
    ("2026-12-10", "Consumer Price Index"),
    ("2027-01-08", "Employment Situation"),
    ("2027-02-05", "Employment Situation"),
    ("2027-03-05", "Employment Situation"),
    ("2027-04-02", "Employment Situation"),
    ("2027-05-07", "Employment Situation"),
    ("2027-06-04", "Employment Situation"),
    ("2027-07-02", "Employment Situation"),
    ("2027-08-06", "Employment Situation"),
    ("2027-09-03", "Employment Situation"),
    ("2027-10-08", "Employment Situation"),
    ("2027-11-05", "Employment Situation"),
    ("2027-12-03", "Employment Situation"),
]

# (release date ISO, event) pairs where the official figure we track was
# not published. October 2026 CPI YoY: BLS FAQ and the 10 Nov 2026 release.
KNOWN_UNPUBLISHED = {
    ("2026-11-10", EVENT_CPI),
}

UNPUBLISHED_NOTES = {
    ("2026-11-10", EVENT_CPI): (
        "BLS did not publish a 12-month CPI change for October 2026 "
        "because the October 2025 index was not collected during the 2025 shutdown."
    ),
}

SHOWMYTRADES_URL = "https://showmytrades.com/api/public/calendar/v1"
FOREXFACTORY_WEEK_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
WEB_UA = "mcm-analytics/1.0 (macro events calendar; personal analytics dashboard)"

# Title matchers for the public calendars we read consensus from.
_SMT_TITLE = {
    "Nonfarm Payrolls": EVENT_NFP,
    "Consumer Price Index YoY": EVENT_CPI,
    "Fed Interest Rate Decision": EVENT_FOMC,
}
_FF_TITLE = {
    "Non-Farm Employment Change": EVENT_NFP,
    "CPI y/y": EVENT_CPI,
    "CPI YoY": EVENT_CPI,
    "Federal Funds Rate": EVENT_FOMC,
    "Fed Interest Rate Decision": EVENT_FOMC,
}


def prev_month(d: date, back: int = 1) -> str:
    """YYYY-MM of the calendar month ``back`` months before ``d``."""
    y, m = d.year, d.month - back
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y:04d}-{m:02d}"


def reference_month_label(release, event: str) -> Optional[str]:
    """Month the print is *for* (CPI/NFP: the month before the release date).

    FOMC is a decision date, not a reference-period print, so this is None.
    """
    if event not in (EVENT_NFP, EVENT_CPI):
        return None
    if hasattr(release, "date") and callable(release.date):
        try:
            release = release.date()
        except Exception:
            pass
    if isinstance(release, datetime):
        release = release.date()
    if isinstance(release, str):
        release = date.fromisoformat(str(release)[:10])
    if not isinstance(release, date):
        return None
    ym = prev_month(release, 1)
    dt = date.fromisoformat(ym + "-01")
    return dt.strftime("%b %Y")


def parse_forecast_token(text) -> Optional[float]:
    """'90K' -> 90, '4.25%' -> 4.25, '3.7' -> 3.7. None if empty/unparsed."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    s = str(text).strip()
    if not s or s in {".", "-", "—", "n/a", "N/A"}:
        return None
    s = s.replace(",", "").replace(" ", "")
    mult = 1.0
    if s.upper().endswith("K"):
        s = s[:-1]
        # calendars already quote NFP in thousands ('90K' = 90)
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def fred_actual_from_maps(when: date, event: str, payems: dict, cpi: dict) -> Optional[float]:
    """Official figure for a release date from monthly FRED maps {YYYY-MM: value}.

    NFP: PAYEMS change vs the previous month, rounded to a whole thousand.
    CPI YoY: NSA 12-month percent change, 1 decimal, half-up, as BLS prints it.
    Returns None when the official figure cannot be formed (including the
    October 2026 CPI YoY gap, where the year-ago index is missing).
    """
    ref = prev_month(when, 1)
    if event == EVENT_NFP:
        prev = prev_month(when, 2)
        if ref not in payems or prev not in payems:
            return None
        if payems[ref] is None or payems[prev] is None:
            return None
        return float(round(payems[ref] - payems[prev]))
    if event == EVENT_CPI:
        base = f"{int(ref[:4]) - 1:04d}-{ref[5:]}"
        if ref not in cpi or base not in cpi:
            return None
        if cpi[ref] is None or cpi[base] is None:
            return None
        yoy = (cpi[ref] / cpi[base] - 1.0) * 100.0
        return float(Decimal(str(yoy)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return None


def _monthly_map(series: pd.Series | None) -> dict:
    out: dict[str, float] = {}
    if series is None or len(series) == 0:
        return out
    for idx, val in series.items():
        try:
            if pd.isna(val):
                continue
            if hasattr(idx, "strftime"):
                key = idx.strftime("%Y-%m")
            else:
                key = str(idx)[:7]
            out[key] = float(val)
        except (TypeError, ValueError):
            continue
    return out


def fetch_fred_maps(get=None) -> tuple[dict, dict, list[str]]:
    """({PAYEMS YYYY-MM: val}, {CPIAUCNS YYYY-MM: val}, error messages)."""
    errors: list[str] = []
    try:
        from lib import data_hub
        got, errs = data_hub.fetch_fred_many(["PAYEMS", "CPIAUCNS"], get=get, start="2023-01-01")
        errors.extend(str(e) for e in (errs or []) if e)
        payems = _monthly_map(got.get("PAYEMS") if isinstance(got, dict) else None)
        cpi = _monthly_map(got.get("CPIAUCNS") if isinstance(got, dict) else None)
        if not payems:
            errors.append("FRED PAYEMS returned no observations")
        if not cpi:
            errors.append("FRED CPIAUCNS returned no observations")
        return payems, cpi, errors
    except Exception as exc:  # noqa: BLE001
        return {}, {}, [f"FRED fetch failed: {type(exc).__name__}"]


def _forecast_from_smt_event(event: dict) -> Optional[dict]:
    title = (event.get("title") or "").strip()
    mapped = _SMT_TITLE.get(title)
    if not mapped:
        return None
    value = parse_forecast_token(event.get("forecast"))
    if value is None:
        return None
    when = (event.get("time") or "")[:10]
    if len(when) < 10:
        return None
    return {
        "date": when,
        "event": mapped,
        "consensus": value,
        "source": "ShowMyTrades",
        "as_of": event.get("generated_at") or None,
        "period": event.get("period") or None,
    }


def fetch_showmytrades_forecasts(get=None, days: int = 21) -> tuple[list[dict], Optional[str], list[str]]:
    """Upcoming USD consensus rows from the public ShowMyTrades calendar."""
    get = get or requests.get
    errors: list[str] = []
    try:
        r = get(
            SHOWMYTRADES_URL,
            params={"currency": "USD", "impact": "high,medium", "days": days},
            headers={"User-Agent": WEB_UA},
            timeout=20,
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as exc:  # noqa: BLE001
        return [], None, [f"ShowMyTrades failed: {type(exc).__name__}"]
    as_of = payload.get("generated_at") or payload.get("server_time_iso")
    rows = []
    for ev in payload.get("events") or []:
        parsed = _forecast_from_smt_event(ev)
        if parsed:
            if not parsed.get("as_of"):
                parsed["as_of"] = as_of
            rows.append(parsed)
    if not rows:
        errors.append("ShowMyTrades returned no matching forecasts")
    return rows, as_of, errors


def fetch_forexfactory_forecasts(get=None) -> tuple[list[dict], Optional[str], list[str]]:
    """This-week USD consensus from the public Forex Factory JSON export."""
    get = get or requests.get
    try:
        r = get(FOREXFACTORY_WEEK_URL, headers={"User-Agent": WEB_UA}, timeout=20)
        r.raise_for_status()
        items = r.json()
        last_mod = r.headers.get("Last-Modified")
    except Exception as exc:  # noqa: BLE001
        return [], None, [f"Forex Factory failed: {type(exc).__name__}"]
    if not isinstance(items, list):
        return [], None, ["Forex Factory returned a non-list payload"]
    rows = []
    for ev in items:
        if (ev.get("country") or ev.get("currency") or "") not in {"USD", "US"}:
            continue
        title = (ev.get("title") or ev.get("name") or "").strip()
        mapped = _FF_TITLE.get(title)
        if not mapped:
            continue
        value = parse_forecast_token(ev.get("forecast"))
        if value is None:
            continue
        raw = ev.get("date") or ev.get("time") or ""
        try:
            when = pd.to_datetime(raw).strftime("%Y-%m-%d")
        except Exception:
            continue
        rows.append({
            "date": when,
            "event": mapped,
            "consensus": value,
            "source": "Forex Factory",
            "as_of": last_mod,
        })
    return rows, last_mod, ([] if rows else ["Forex Factory returned no matching forecasts"])


def fetch_consensus(get=None) -> tuple[list[dict], Optional[str], Optional[str], list[str]]:
    """Prefer ShowMyTrades (agrees with Reuters/FactSet/Bloomberg medians
    on recent NFP prints); fall back to the Forex Factory weekly export."""
    rows, as_of, errors = fetch_showmytrades_forecasts(get=get)
    if rows:
        return rows, "ShowMyTrades", as_of, errors
    ff_rows, ff_as_of, ff_errors = fetch_forexfactory_forecasts(get=get)
    return ff_rows, ("Forex Factory" if ff_rows else None), ff_as_of, errors + ff_errors


def scheduled_events(today: date, include_past: bool = True, include_future: bool = True) -> list[tuple[str, str]]:
    """(ISO date, event name) from the BLS fallback + FOMC upcoming lists."""
    out: list[tuple[str, str]] = []
    for iso, name in BLS_FALLBACK_SCHEDULE:
        event = EVENT_CPI if name == "Consumer Price Index" else EVENT_NFP
        d = date.fromisoformat(iso)
        if include_past and d <= today:
            out.append((iso, event))
        if include_future and d >= today:
            out.append((iso, event))
    for iso in FOMC_UPCOMING:
        d = date.fromisoformat(iso)
        if include_future and d >= today:
            out.append((iso, EVENT_FOMC))
        if include_past and d <= today:
            out.append((iso, EVENT_FOMC))
    # unique, stable order
    seen = set()
    uniq = []
    for item in sorted(out):
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


def missing_released_actuals(df: pd.DataFrame, today: date) -> list[dict]:
    """Scheduled releases on or before ``today`` that still have no actual,
    excluding known official gaps. Used as a stale-print guard."""
    have = {}
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["actual_num"] = pd.to_numeric(work.get("actual"), errors="coerce")
    for _, row in work.dropna(subset=["date"]).iterrows():
        key = (row["date"].strftime("%Y-%m-%d"), str(row["event"]))
        have[key] = row["actual_num"]
    missing = []
    for iso, event in scheduled_events(today, include_past=True, include_future=False):
        if date.fromisoformat(iso) > today:
            continue
        if (iso, event) in KNOWN_UNPUBLISHED:
            continue
        # FOMC past dates in FOMC_UPCOMING that already have actuals are fine;
        # past FOMC not yet in the fallback list are only flagged if scheduled today or earlier
        # and we expect an actual (meetings that already occurred).
        if event == EVENT_FOMC and date.fromisoformat(iso) < today:
            # Only flag if the row exists with a blank actual, or is missing
            # after the meeting date — the upcoming list includes future *and*
            # recently-passed dates. A missing historical FOMC from years
            # before this list is not our problem; FOMC_UPCOMING starts 2026-09.
            pass
        val = have.get((iso, event))
        if val is None or (isinstance(val, float) and pd.isna(val)):
            missing.append({
                "date": iso,
                "event": event,
                "reference_month": reference_month_label(date.fromisoformat(iso), event),
            })
    return missing


def _blank(val) -> bool:
    if val is None:
        return True
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    return str(val).strip() == ""


def _iso(d) -> str:
    if hasattr(d, "strftime"):
        return pd.Timestamp(d).strftime("%Y-%m-%d")
    return str(d)[:10]


def _format_cell(val, event: str) -> str:
    if _blank(val):
        return ""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if event == EVENT_NFP:
        return f"{num:g}"
    if event == EVENT_FOMC:
        return f"{num:g}"
    return f"{num:g}"


def _last_actuals(df: pd.DataFrame) -> dict[str, float]:
    last: dict[str, float] = {}
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["actual_num"] = pd.to_numeric(work.get("actual"), errors="coerce")
    work = work.dropna(subset=["date", "actual_num"]).sort_values("date")
    for _, row in work.iterrows():
        last[str(row["event"])] = float(row["actual_num"])
    return last


def _consensus_index(forecasts: Iterable[dict]) -> dict[tuple[str, str], dict]:
    out = {}
    for row in forecasts or []:
        key = (_iso(row["date"]), row["event"])
        out[key] = row
    return out


def refresh_calendar(
    csv_path_or_df,
    *,
    today: Optional[date] = None,
    now_utc: Optional[datetime] = None,
    payems: Optional[dict] = None,
    cpi: Optional[dict] = None,
    forecasts: Optional[list] = None,
    get=None,
    fetch_live: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Merge the bundled CSV with live FRED actuals, the release schedule,
    and a public consensus feed. Returns ``(calendar, meta)``.

    Pass ``payems`` / ``cpi`` / ``forecasts`` to skip the network (tests).
    Existing actuals in the CSV are never overwritten.
    """
    today = today or date.today()
    now_utc = now_utc or datetime.now(timezone.utc)
    errors: list[str] = []
    added_actuals: list[dict] = []
    added_schedule: list[tuple[str, str]] = []
    consensus_source = None
    consensus_as_of = None

    if isinstance(csv_path_or_df, (str, Path)):
        path = Path(csv_path_or_df)
        if not path.exists():
            raise FileNotFoundError(path)
        base = pd.read_csv(path)
    else:
        base = pd.DataFrame(csv_path_or_df).copy()

    required = {"date", "event", "actual", "consensus", "prior", "currency"}
    if not required.issubset(set(base.columns)):
        raise ValueError(f"calendar is missing columns {required - set(base.columns)}")

    base["date"] = pd.to_datetime(base["date"], errors="coerce")
    base = base.dropna(subset=["date", "event"])
    rows = {}
    for _, row in base.iterrows():
        key = (_iso(row["date"]), str(row["event"]))
        rows[key] = {col: row[col] if col in row.index else "" for col in FIELDS}
        rows[key]["date"] = key[0]
        rows[key]["event"] = key[1]
        rows[key]["currency"] = rows[key].get("currency") or "USD"

    if payems is None or cpi is None:
        if fetch_live:
            live_payems, live_cpi, fred_errors = fetch_fred_maps(get=get)
            errors.extend(fred_errors)
            payems = payems if payems is not None else live_payems
            cpi = cpi if cpi is not None else live_cpi
        else:
            payems = payems or {}
            cpi = cpi or {}
    payems = payems or {}
    cpi = cpi or {}

    if forecasts is None and fetch_live:
        forecasts, consensus_source, consensus_as_of, cons_errors = fetch_consensus(get=get)
        errors.extend(cons_errors)
    elif forecasts:
        # caller-supplied; source tag if present
        if forecasts:
            consensus_source = forecasts[0].get("source")
            consensus_as_of = forecasts[0].get("as_of")
    forecasts = forecasts or []
    cons_map = _consensus_index(forecasts)

    # Ensure every scheduled *past* date has a row, plus a short window of
    # upcoming dates (capped per event type so 2027 placeholders don't flood
    # the Upcoming events table).
    future_added: dict[str, int] = {}
    max_future = 4
    for iso, event in scheduled_events(today, include_past=True, include_future=True):
        key = (iso, event)
        if key in rows:
            continue
        rel = date.fromisoformat(iso)
        if rel > today:
            if future_added.get(event, 0) >= max_future:
                continue
            future_added[event] = future_added.get(event, 0) + 1
        rows[key] = {
            "date": iso,
            "event": event,
            "actual": "",
            "consensus": "",
            "prior": "",
            "currency": "USD",
        }
        added_schedule.append(key)

    # Fill missing past actuals from FRED. Never overwrite a first print.
    for iso, event in list(rows):
        rel = date.fromisoformat(iso)
        if rel > today:
            continue
        if (iso, event) in KNOWN_UNPUBLISHED:
            continue
        if event not in (EVENT_NFP, EVENT_CPI):
            continue
        if not _blank(rows[(iso, event)].get("actual")):
            continue
        actual = fred_actual_from_maps(rel, event, payems, cpi)
        if actual is None:
            continue
        rows[(iso, event)]["actual"] = _format_cell(actual, event)
        added_actuals.append({
            "date": iso,
            "event": event,
            "actual": actual,
            "reference_month": reference_month_label(rel, event),
        })

    # Prior: last earlier actual of the same event type (first prints).
    last_actual: dict[str, float] = {}
    # Recompute prior in date order for rows that have no prior yet, or that
    # we just added. Do not rewrite a prior the CSV already recorded.
    by_event_history: dict[str, list[tuple[str, float]]] = {}
    for iso, event in sorted(rows):
        actual = parse_forecast_token(rows[(iso, event)].get("actual"))
        if actual is None:
            # still set prior from the running last actual if the cell is blank
            if _blank(rows[(iso, event)].get("prior")) and event in last_actual:
                rows[(iso, event)]["prior"] = _format_cell(last_actual[event], event)
            continue
        hist = by_event_history.setdefault(event, [])
        if _blank(rows[(iso, event)].get("prior")) and hist:
            rows[(iso, event)]["prior"] = _format_cell(hist[-1][1], event)
        hist.append((iso, actual))
        last_actual[event] = actual

    # Consensus: fill blank cells from the live feed; never overwrite a
    # researched or previously captured survey median.
    filled_consensus = []
    for (iso, event), fc in cons_map.items():
        if (iso, event) not in rows:
            continue
        if not _blank(rows[(iso, event)].get("consensus")):
            continue
        value = fc.get("consensus")
        if value is None:
            continue
        rows[(iso, event)]["consensus"] = _format_cell(value, event)
        filled_consensus.append({
            "date": iso,
            "event": event,
            "consensus": value,
            "source": fc.get("source") or consensus_source,
        })

    out = pd.DataFrame(list(rows.values()), columns=FIELDS)
    # notes / reference month (computed; not part of the committed CSV schema)
    out["reference_month"] = [
        reference_month_label(date.fromisoformat(_iso(d)), e) for d, e in zip(out["date"], out["event"])
    ]
    out["note"] = [
        UNPUBLISHED_NOTES.get((_iso(d), e), "") for d, e in zip(out["date"], out["event"])
    ]
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.sort_values(["date", "event"]).reset_index(drop=True)

    stale = missing_released_actuals(out, today)
    meta = {
        "as_of": now_utc,
        "actuals_source": "FRED PAYEMS / CPIAUCNS" if (payems or cpi) else "csv only",
        "consensus_source": consensus_source,
        "consensus_as_of": consensus_as_of,
        "added_actuals": added_actuals,
        "added_schedule": added_schedule,
        "filled_consensus": filled_consensus,
        "unpublished": [
            {"date": iso, "event": ev, "note": UNPUBLISHED_NOTES[(iso, ev)]}
            for iso, ev in KNOWN_UNPUBLISHED
            if (iso, ev) in rows
        ],
        "stale": stale,
        "errors": errors,
    }
    return out, meta


def scenario_anchor(upcoming_row, hist_events: pd.DataFrame) -> dict:
    """Pick the base-case number for the next release.

    Prefers a real consensus on the upcoming row; otherwise falls back to
    the last actual print and says so. Never invents a forecast.
    """
    cons = upcoming_row.get("consensus_num", upcoming_row.get("consensus"))
    try:
        cons_val = float(cons) if not _blank(cons) else None
        if cons_val is not None and not pd.isna(cons_val):
            src = upcoming_row.get("consensus_source") or "consensus"
            return {
                "value": cons_val,
                "basis": "consensus",
                "source": src,
                "as_of": upcoming_row.get("consensus_as_of"),
            }
    except (TypeError, ValueError):
        pass
    if hist_events is None or hist_events.empty:
        return {"value": None, "basis": "unavailable", "source": None, "as_of": None}
    work = hist_events.copy()
    if "actual_num" not in work.columns:
        work["actual_num"] = pd.to_numeric(work.get("actual"), errors="coerce")
    work = work.dropna(subset=["actual_num"]).sort_values("date", ascending=False)
    if work.empty:
        return {"value": None, "basis": "unavailable", "source": None, "as_of": None}
    last = work.iloc[0]
    return {
        "value": float(last["actual_num"]),
        "basis": "last print",
        "source": None,
        "as_of": _iso(last["date"]) if "date" in last.index else None,
    }


def to_csv_rows(df: pd.DataFrame) -> list[dict]:
    """Serialize back to the committed CSV schema (no computed columns)."""
    rows = []
    for _, row in df.sort_values(["date", "event"]).iterrows():
        event = str(row["event"])
        rows.append({
            "date": _iso(row["date"]),
            "event": event,
            "actual": "" if _blank(row.get("actual")) else _format_cell(row.get("actual"), event),
            "consensus": "" if _blank(row.get("consensus")) else _format_cell(row.get("consensus"), event),
            "prior": "" if _blank(row.get("prior")) else _format_cell(row.get("prior"), event),
            "currency": row.get("currency") or "USD",
        })
    return rows
