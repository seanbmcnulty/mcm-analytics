"""Exercise offline unit checks, then every bot command against the synthetic feed."""
import atexit
import inspect
import os
import sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# This runner does not use pytest fixtures, so isolate any box-level Deribit
# credentials (never print them) and leave the synthetic feed unauthenticated.
_saved_deribit_env = {k: os.environ.pop(k) for k in
                      ("DERIBIT_CLIENT_ID", "DERIBIT_CLIENT_SECRET", "FRED_API_KEY") if k in os.environ}
atexit.register(lambda: os.environ.update(_saved_deribit_env))

# --- lightweight unit regressions (no Deribit / no plotly needed) ---
_unit_failures = []
for _mod_name in ("tests.test_telegram_caption", "tests.test_requirements_pins",
                  "tests.test_snapshot_tools", "tests.test_snapshot_tenors", "tests.test_vol_term_structure",
                  "tests.test_ecoinometrics", "tests.test_eco_charts",
                  "tests.test_eco_refresh", "tests.test_ibit_flow",
                  "tests.test_eco_new_charts", "tests.test_eco_more", "tests.test_eco_macro_btc", "tests.test_eco_recovery", "tests.test_blast", "tests.test_fear_greed_signal",
                  "tests.test_own_trades", "tests.test_vol_lead", "tests.test_tenx", "tests.test_dailyshot",
                  "tests.test_macro_vitals", "tests.test_macro_event_calendar", "tests.test_base_effect"):
    try:
        _mod = __import__(_mod_name, fromlist=["*"])
        for _attr in dir(_mod):
            if _attr.startswith("test_"):
                _fn = getattr(_mod, _attr)
                if inspect.signature(_fn).parameters:
                    continue   # needs pytest fixtures: covered by `pytest tests/test_*.py`
                _fn()
        print(f"ok  unit {_mod_name}")
    except Exception:
        _unit_failures.append((_mod_name, traceback.format_exc()))
        print(f"ERR unit {_mod_name}")
        print(traceback.format_exc())

if _unit_failures:
    print(f"\n{len(_unit_failures)} unit test module(s) failed.")
    sys.exit(1)

from tests import fake_deribit
from lib import deribit
deribit.reset_auth()

for name in dir(fake_deribit):
    if name.startswith("__"):
        continue
    if hasattr(deribit, name) and callable(getattr(fake_deribit, name, None)):
        setattr(deribit, name, getattr(fake_deribit, name))

from lib import commands as cmdreg   # noqa: E402

ASSETS = sys.argv[1:] or ["BTC", "SOL"]
failures = []
for asset in ASSETS:
    for cn in cmdreg.COMMAND_NAMES:
        dte = 30 if cn in cmdreg.EXPIRY_COMMANDS else None
        try:
            fig, df, text = cmdreg.run_command(asset, "/" + cn, expiry_target_days=dte)
        except Exception:
            failures.append((asset, cn, "RAISED\n" + traceback.format_exc()))
            continue
        nfigs = len(fig) if isinstance(fig, list) else (1 if fig is not None else 0)
        nrows = 0 if df is None else len(df)
        is_err = nfigs == 0 and nrows == 0 and bool(text)
        status = "ERR " if is_err else "ok  "
        detail = (text or "")[:90] if is_err else f"figs={nfigs} rows={nrows}"
        print(f"{status}{asset:5s} /{cn:34s} {detail}")
        if is_err:
            failures.append((asset, cn, text))

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} command(s) returned no output:")
    for a, c, t in failures:
        print(f"  - {a} /{c}: {str(t)[:200]}")
    sys.exit(1)
print("All commands produced output.")
