"""Reload stale ``lib.*`` modules before a page uses them.

Streamlit Cloud pulls a new commit into the running process: page scripts
rerun with the new source, but modules already in ``sys.modules`` keep their
old code. A page that calls a function added in the same commit then fails
with AttributeError (29 Nov 2026: ``data_hub.topup`` after #50).

``ensure([(module, ("attr", ...)), ...])`` walks the modules in dependency
order (a module after the ones it imports) and reloads one when it lacks a
required attribute, when its file changed since this process last looked, or
(first look) when its file is newer than the process. Once one module reloads,
every later module reloads too, so dependents pick up the new code.
``importlib.reload`` updates modules in place, so names the caller imported
stay valid; ``lib.data_hub`` keeps its fetch store and top-up jobs across a
reload (``globals().setdefault``).

Keep this file small and its signature stable: a future change to it would
itself be stale in a running process.
"""
from __future__ import annotations

import importlib
import logging
import os
import time

_log = logging.getLogger("mcm.module_guard")


def _process_start() -> float | None:
    try:
        with open("/proc/stat") as fh:
            btime = next(float(ln.split()[1]) for ln in fh if ln.startswith("btime"))
        with open("/proc/self/stat") as fh:
            ticks = float(fh.read().rsplit(")", 1)[1].split()[19])
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return None


def ensure(spec) -> list[str]:
    """Reload stale modules in ``spec`` (see module docstring); return their names."""
    started = _process_start()
    reloaded: list[str] = []
    stale = False
    for mod, attrs in spec:
        path = getattr(mod, "__file__", None)
        try:
            mtime = os.path.getmtime(path) if path else None
        except OSError:
            mtime = None
        seen = getattr(mod, "_mcm_guard_mtime", None)
        changed = mtime is not None and (
            (seen is not None and mtime != seen)
            or (seen is None and started is not None and mtime > started + 5))
        missing = [a for a in attrs if not hasattr(mod, a)]
        if stale or changed or missing:
            stale = True
            try:
                importlib.reload(mod)
                reloaded.append(mod.__name__)
            except Exception:
                _log.exception("reload %s failed", getattr(mod, "__name__", mod))
        mod._mcm_guard_mtime = mtime
    still = [f"{m.__name__}.{a}" for m, attrs in spec for a in attrs if not hasattr(m, a)]
    if still:
        _log.error("still missing after reload: %s", ", ".join(still))
    return reloaded


# The shared fetch layer, in dependency order, with the names pages rely on.
def hub_spec():
    from lib import deribit, data_hub, snapfallback, spot_fallback
    return [
        (spot_fallback, ("ohlc", "fetch_hourly", "to_bars", "fetch_candles", "res_seconds", "warmup", "FALLBACK_VERSION")),
        (snapfallback, ("dvol_daily", "market_frame")),
        (deribit, ("dvol_history", "get_dvol_page", "POOL_MAXSIZE", "diagnostics")),
        (data_hub, ("topup", "autorefresh_when_ready", "as_of_text", "clear_jobs", "job_info", "store_clear",
                    "fred_many", "fred_frame", "yahoo_many", "treasury_years", "dvol_daily",
                    "fetch_kalshi_fed_events", "parse_treasury_raw", "PROBE_TIMEOUT")),
    ]
