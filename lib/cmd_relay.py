"""
Command relay: MCM Bot reports that need live Deribit, recorded where Deribit
is reachable and served to the app when it is not.

Since about 5 Dec 2026 Cloudflare in front of Deribit answers HTTP 403 (a bot
check) to Streamlit Cloud's servers, including ``/public/auth``. The option
reports already fall back to the recorder's per-expiry IV snapshots, but five
reports read Deribit endpoints the snapshots never carried (futures book,
perp/future candles, funding history, option trades):

    basis_run, intraday_basis, plot_funding_rates, rv_plot, block_trades_summary

The "Record vol snapshots" GitHub Action (every 15 min, where Deribit works)
runs exactly those report functions on real Deribit data and publishes the
results to the ``snapshots`` branch as ``relay_{ASSET}.json`` next to
market.csv. When the app cannot reach Deribit, ``lib.commands.run_command``
serves the newest relay result for that report and marks it as snapshot data,
so the page shows its single "Snapshot data · as of HH:MM SGT" note. Nothing is
recomputed or synthesized here: the figure, table and header text are the ones
the same code produced from Deribit at the recorded time.

Extras (``rec["extras"]``) carry small Deribit-side inputs other pages need:
``venue_metrics`` is the per-expiry Deribit IV metrics table (ATM / RR / fly,
``lib.ibit.expiry_metrics``) for the Block Trades – OKX "Deribit vs OKX" panel.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

RELAY_COMMANDS = ("basis_run", "intraday_basis", "plot_funding_rates",
                  "rv_plot", "block_trades_summary")
# Commands whose result depends on the chosen expiry (keyed by option DTE).
KEYED = {"intraday_basis"}
FORMAT_VERSION = 1
MAX_AGE_H = 6.0          # older relay files are not served (recorder down)
_TTL = 240.0             # re-read the published file at most every 4 min
_MISS_TTL = 60.0
_TIMEOUT = 8.0

_lock = threading.Lock()
_cache: dict[str, tuple[float, dict | None]] = {}
_last_error: dict[str, str] = {}


def filename(asset: str) -> str:
    return f"relay_{asset}.json"


# ---------------------------------------------------------------------------
# Serialisation (recorder side and tests)
# ---------------------------------------------------------------------------

def _fig_to_json(fig) -> dict | None:
    if fig is None:
        return None
    d = json.loads(fig.to_json())
    # The page re-themes every figure; drop the bulky template (~10 KB each).
    (d.get("layout") or {}).pop("template", None)
    return d


def _fig_from_json(d):
    if d is None:
        return None
    import plotly.graph_objects as go
    from lib.fx_style import TEMPLATE
    fig = go.Figure(d)
    fig.update_layout(template=TEMPLATE)
    return fig


def pack(fig, df, text) -> dict:
    """One report result -> JSON-safe dict."""
    figs = fig if isinstance(fig, list) else ([fig] if fig is not None else [])
    out = {"figs": [_fig_to_json(f) for f in figs], "list": isinstance(fig, list),
           "df": None, "text": text}
    if df is not None and isinstance(df, pd.DataFrame):
        out["df"] = json.loads(df.to_json(orient="split", date_format="iso"))
    return out


def unpack(p: dict):
    figs = [_fig_from_json(d) for d in (p.get("figs") or [])]
    figs = [f for f in figs if f is not None]
    fig = figs if p.get("list") else (figs[0] if figs else None)
    df = None
    if p.get("df") is not None:
        d = p["df"]
        df = pd.DataFrame(d.get("data") or [], columns=d.get("columns") or [])
    return fig, df, p.get("text")


def has_content(fig, df) -> bool:
    nfig = len(fig) if isinstance(fig, list) else (1 if fig is not None else 0)
    return bool(nfig) or (df is not None and not getattr(df, "empty", True))


def build(asset: str, handlers: dict | None = None, deadline: float | None = None,
          now: datetime | None = None) -> dict:
    """Run every relay command for ``asset`` on live Deribit (recorder side).

    Only results that actually have a chart or table are kept, so a Deribit
    hiccup in Actions never replaces a good published result with an empty
    one (``merge`` keeps the previous entry). Never raises."""
    from lib import commands, surface
    handlers = handlers or commands.HANDLERS
    now = now or datetime.now(timezone.utc)
    rec = {"version": FORMAT_VERSION, "asset": asset, "timestamp": now.isoformat(),
           "commands": {}, "errors": {}}
    for cn in RELAY_COMMANDS:
        if deadline is not None and time.time() > deadline:
            rec["errors"][cn] = "skipped: recorder time budget used up"
            continue
        try:
            if cn in KEYED:
                try:
                    dtes = surface.listed_expiries(asset)
                except Exception:  # noqa: BLE001
                    dtes = []
                keys, payloads = {}, {}
                for dte in dtes:
                    if deadline is not None and time.time() > deadline:
                        break
                    fig, df, text = handlers[cn](asset, dte=int(dte))
                    if not has_content(fig, df):
                        continue
                    p = pack(fig, df, text)
                    pid = hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]
                    payloads[pid] = p
                    keys[str(int(dte))] = pid
                if keys:
                    rec["commands"][cn] = {"at": now.isoformat(), "keys": keys,
                                           "payloads": payloads}
                else:
                    rec["errors"][cn] = "no chart for any listed expiry"
            else:
                fig, df, text = handlers[cn](asset)
                if has_content(fig, df):
                    rec["commands"][cn] = {"at": now.isoformat(), "result": pack(fig, df, text)}
                else:
                    rec["errors"][cn] = str(text or "empty result")[:200]
        except Exception as exc:  # noqa: BLE001
            rec["errors"][cn] = f"{type(exc).__name__}: {str(exc)[:160]}"
    rec["extras"] = {}
    for name, fn in EXTRAS.items():
        if deadline is not None and time.time() > deadline:
            rec["errors"][name] = "skipped: recorder time budget used up"
            continue
        try:
            val = fn(asset, now)
            if val is not None:
                rec["extras"][name] = {"at": now.isoformat(), "value": val}
        except Exception as exc:  # noqa: BLE001
            rec["errors"][name] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return rec


def _venue_metrics(asset: str, now: datetime):
    """Deribit per-expiry IV metrics + chain meta for the Deribit vs OKX panel."""
    from lib import ibit, venue_vol
    if asset not in venue_vol.ASSETS:
        return None
    d, meta = venue_vol.deribit_chain(asset, now)
    dm = ibit.expiry_metrics(d)
    if dm is None or dm.empty:
        return None
    return {"dm": json.loads(dm.to_json(orient="split", date_format="iso")),
            "meta": {k: float(v) for k, v in meta.items()}}


EXTRAS = {"venue_metrics": _venue_metrics}


def merge(old: dict | None, new: dict, now: datetime | None = None) -> dict:
    """Keep the previous result for any command this run could not produce,
    as long as it is younger than MAX_AGE_H."""
    if not old or old.get("version") != FORMAT_VERSION:
        return new
    now = now or datetime.now(timezone.utc)
    out = dict(new)
    out["commands"] = dict(new.get("commands") or {})
    for cn, entry in (old.get("commands") or {}).items():
        if cn in out["commands"] or cn not in RELAY_COMMANDS:
            continue
        try:
            at = pd.Timestamp(entry["at"])
        except Exception:  # noqa: BLE001
            continue
        if (pd.Timestamp(now) - at) <= pd.Timedelta(hours=MAX_AGE_H):
            out["commands"][cn] = entry
    out["extras"] = dict(new.get("extras") or {})
    for name, entry in (old.get("extras") or {}).items():
        if name in out["extras"] or name not in EXTRAS:
            continue
        try:
            at = pd.Timestamp(entry["at"])
        except Exception:  # noqa: BLE001
            continue
        if (pd.Timestamp(now) - at) <= pd.Timedelta(hours=MAX_AGE_H):
            out["extras"][name] = entry
    return out


def write(assets, out_dirs, handlers=None, deadline=None, now=None) -> dict[str, str]:
    """Build and write ``relay_{ASSET}.json`` into every dir in ``out_dirs``.
    Returns a short status per asset. Never raises."""
    status = {}
    dirs = [Path(d) for d in out_dirs if d]
    for asset in assets:
        try:
            new = build(asset, handlers=handlers, deadline=deadline, now=now)
            old = None
            for d in dirs:
                p = d / filename(asset)
                if p.exists():
                    try:
                        old = json.loads(p.read_text())
                        break
                    except Exception:  # noqa: BLE001
                        pass
            rec = merge(old, new, now=now)
            body = json.dumps(rec, separators=(",", ":"), allow_nan=False, default=str)
            for d in dirs:
                d.mkdir(parents=True, exist_ok=True)
                (d / filename(asset)).write_text(body)
            ok = sorted(new["commands"])
            status[asset] = (f"{len(ok)}/{len(RELAY_COMMANDS)} live"
                             + (f"; kept/failed: {new['errors']}" if new["errors"] else "")
                             + f"; {len(body) // 1024} KB")
        except Exception as exc:  # noqa: BLE001
            status[asset] = f"error: {type(exc).__name__}: {str(exc)[:160]}"
    return status


# ---------------------------------------------------------------------------
# App side
# ---------------------------------------------------------------------------

def _fetch(asset: str, get=None) -> dict | None:
    from lib import history
    get = get or (lambda url: requests.get(url, timeout=_TIMEOUT))
    url = f"{history._REMOTE_SNAPSHOT_BASE}/{filename(asset)}"
    try:
        resp = get(url)
        if resp.status_code != 200 or not resp.text:
            _last_error[asset] = f"relay file HTTP {resp.status_code}"
            return None
        rec = resp.json()
        if not isinstance(rec, dict) or rec.get("version") != FORMAT_VERSION:
            _last_error[asset] = "relay file has an unknown format"
            return None
        return rec
    except Exception as exc:  # noqa: BLE001
        _last_error[asset] = f"relay file unreachable ({type(exc).__name__})"
        return None


def load(asset: str, get=None) -> dict | None:
    with _lock:
        hit = _cache.get(asset)
        if hit and time.time() - hit[0] < (_TTL if hit[1] is not None else _MISS_TTL):
            return hit[1]
    rec = _fetch(asset, get=get)
    with _lock:
        _cache[asset] = (time.time(), rec)
    return rec


def lookup(asset: str, command: str, dte: int | None = None,
           now: datetime | None = None, get=None):
    """``(fig, df, text, at)`` from the newest relay result, or None."""
    rec = load(asset, get=get)
    if not rec:
        return None
    entry = (rec.get("commands") or {}).get(command)
    if not entry:
        err = (rec.get("errors") or {}).get(command)
        if err:
            _last_error[asset] = f"recorder: {err}"
        return None
    try:
        at = pd.Timestamp(entry["at"])
    except Exception:  # noqa: BLE001
        return None
    now = now or datetime.now(timezone.utc)
    if (pd.Timestamp(now) - at) > pd.Timedelta(hours=MAX_AGE_H):
        _last_error[asset] = f"newest relay result is from {at:%d %b %H:%M} UTC"
        return None
    if command in KEYED:
        keys = entry.get("keys") or {}
        if not keys:
            return None
        want = int(dte) if dte is not None else 30
        # The page's DTE was counted today; the recorder's maybe a few hours
        # earlier. Nearest key = same expiry choice as the live code.
        best = min(keys, key=lambda k: (abs(int(k) - want), int(k)))
        payload = (entry.get("payloads") or {}).get(keys[best])
    else:
        payload = entry.get("result")
    if not payload:
        return None
    fig, df, text = unpack(payload)
    if not has_content(fig, df):
        return None
    return fig, df, text, at


def lookup_extra(asset: str, name: str, now: datetime | None = None, get=None):
    """``(value, at)`` for a recent relay extra, or None."""
    rec = load(asset, get=get)
    entry = ((rec or {}).get("extras") or {}).get(name)
    if not entry:
        err = ((rec or {}).get("errors") or {}).get(name)
        if err:
            _last_error[asset] = f"recorder: {err}"
        elif rec is not None:
            _last_error[asset] = f"relay file has no {name}"
        return None
    try:
        at = pd.Timestamp(entry["at"])
    except Exception:  # noqa: BLE001
        return None
    now = now or datetime.now(timezone.utc)
    if (pd.Timestamp(now) - at) > pd.Timedelta(hours=MAX_AGE_H):
        _last_error[asset] = f"newest relay {name} is from {at:%d %b %H:%M} UTC"
        return None
    return entry.get("value"), at


def venue_metrics(asset: str, now: datetime | None = None, get=None):
    """``(dm, meta, at)`` Deribit per-expiry IV metrics from the relay, with
    ``dte`` recomputed to ``now`` from each 08:00 UTC expiry; or None."""
    hit = lookup_extra(asset, "venue_metrics", now=now, get=get)
    if hit is None or not hit[0]:
        return None
    val, at = hit
    d = val.get("dm") or {}
    dm = pd.DataFrame(d.get("data") or [], columns=d.get("columns") or [])
    if dm.empty or "expiry" not in dm:
        return None
    dm["expiry"] = pd.to_datetime(dm["expiry"], utc=True, format="ISO8601")
    now = now or datetime.now(timezone.utc)
    dm["dte"] = (dm["expiry"] - pd.Timestamp(now)).dt.total_seconds() / 86400.0
    dm = dm[dm["dte"] >= 1.0].reset_index(drop=True)   # expiry_metrics min_dte
    if dm.empty:
        return None
    meta = dict(val.get("meta") or {})
    for k in ("n_contracts", "n_expiries"):
        if k in meta:
            meta[k] = int(meta[k])
    return dm, meta, at


def last_error(asset: str) -> str:
    return _last_error.get(asset, "")


def reset_cache() -> None:
    with _lock:
        _cache.clear()
    _last_error.clear()
