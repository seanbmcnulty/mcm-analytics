"""Rebuild the Ecoinometrics CSVs that the page falls back to.

Usage:
  python tools/refresh_ecoinometrics_data.py [--datasets all|etf_flows|fred|fed_tone|strategy|deribit_btc]

Used by ``.github/workflows/update_ecoinometrics_data.yml``. Exit 0 when at
least one requested dataset succeeds, 1 when every requested dataset fails.
Files are written only for the datasets that succeeded, so a later ``git add``
can commit a partial refresh.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import ecoinometrics as eco
from lib import eco_more
from lib.eco_refresh import (DISPATCH_DATASETS, build_deribit_btc, build_etf_flows, build_fed_tone,
                             build_fred_cache, build_strategy_funding)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default=os.environ.get("ECO_DATASETS", "all"),
        choices=DISPATCH_DATASETS,
    )
    parser.add_argument("--fed-from", type=int, default=eco.FED_TONE_START_YEAR)
    args = parser.parse_args(argv)
    selected = ["etf_flows", "fred", "fed_tone", "strategy", "deribit_btc"] if args.datasets == "all" else [args.datasets]
    failed = 0
    for name in selected:
        if name == "etf_flows":
            result = build_etf_flows(log=print)
            ok = result.ok
        elif name == "fred":
            results = build_fred_cache(log=print)
            ok = any(item.ok for item in results.values())
            if not ok:
                print("FRED: every series failed")
            # Treasury curve fallback for the yield-curve tab (FRED, then home.treasury.gov).
            curve = eco_more.build_yield_curve_csv(log=print)
            ok = ok or curve.ok
        elif name == "strategy":
            result = build_strategy_funding(log=print)
            ok = result.ok
        elif name == "deribit_btc":
            # data/deribit_btc_daily.csv: the page draws it first, then tops up live.
            result = build_deribit_btc(log=print)
            ok = result.ok
        else:
            result = build_fed_tone(args.fed_from, log=print)
            ok = result.ok
            print(result.message)
        if not ok:
            failed += 1
            print(f"fail {name}")
        else:
            print(f"ok {name}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        stage_refreshed_data()
    return 1 if failed == len(selected) else 0


def stage_refreshed_data(run=None, repo=None) -> list[str]:
    """``git add`` every tracked file under data/ that this run rewrote.

    The workflow's commit step names its CSVs one by one. When a new tracked
    output is added here (data/fred_DFEDTARU.csv, 5 Dec 2026) but not to that
    list, the file is left modified and unstaged, and the step's
    ``git pull --rebase`` refuses to run ("You have unstaged changes"), so the
    whole refresh fails to push (6 Dec 2026). Staging tracked data files here
    keeps the job working without a workflow edit. Only tracked, modified
    files under data/ are staged (``git add -u``); nothing new is added.
    """
    import subprocess
    run = run or subprocess.run
    cwd = str(repo or Path(__file__).resolve().parent.parent)
    out = run(["git", "diff", "--name-only", "--", "data"], cwd=cwd,
              capture_output=True, text=True, check=False)
    changed = [ln for ln in (out.stdout or "").splitlines() if ln.strip()]
    if changed:
        run(["git", "add", "-u", "--", "data"], cwd=cwd, check=False)
        print(f"staged {len(changed)} refreshed data file(s): {' '.join(changed)}")
    return changed


if __name__ == "__main__":
    sys.exit(main())
