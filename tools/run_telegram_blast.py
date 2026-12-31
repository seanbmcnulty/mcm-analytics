#!/usr/bin/env python3
"""Off-Streamlit Telegram chart blast (7 AM / 7 PM SGT).

Runs the Home chart blast's page code in this Python process through
Streamlit's AppTest harness: no Streamlit server, no browser / Playwright,
and nothing runs on Streamlit Community Cloud, so the Kaleido PNG exports
(~300-450 MB) no longer land on the cloud app's ~1 GB memory budget.

Default stages (25 Dec 2026, Sean): MCM Bot and Spot Vol Correlation, BTC and
ETH, every report the Home selector ticks by default for those pages.
Block Trades and Time Based Realized Vol are not part of this blast.

    python3 tools/run_telegram_blast.py                 # send
    python3 tools/run_telegram_blast.py --dry-run       # build + export, send nothing
    python3 tools/run_telegram_blast.py --dry-run --limit 2
    python3 tools/run_telegram_blast.py --check-credentials

Guards: an exclusive file lock (no overlapping runs) and a cooldown (default
60 min) after the last live run that sent something. Dry runs skip the
cooldown and never record a run.

Exit codes: 0 ok, 1 failed, 2 refused (lock held or cooldown).
Prints one JSON summary on stdout.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
import tempfile
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STAGE_ALIASES = {
    "mcm": "mcm", "mcm_bot": "mcm", "mcm-bot": "mcm",
    "spot_vol": "spot_vol", "spot_vol_corr": "spot_vol", "spot-vol-corr": "spot_vol",
}
DEFAULT_STAGES = ("mcm", "spot_vol")
DEFAULT_ASSETS = ("BTC", "ETH")
STATE_DIR = Path(os.environ.get("MCM_BLAST_STATE_DIR", "/workspace/mcm_runs"))
SECRETS_FALLBACK = Path.home() / ".secrets" / "mcm_streamlit_secrets.toml"
EXIT_OK, EXIT_FAIL, EXIT_REFUSED = 0, 1, 2


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_stages(names) -> list[str]:
    out = []
    for n in names or DEFAULT_STAGES:
        key = STAGE_ALIASES.get(str(n).strip().lower())
        if key is None:
            raise ValueError(f"unknown stage {n!r}; allowed: mcm_bot, spot_vol_corr")
        if key not in out:
            out.append(key)
    order = ["mcm", "spot_vol"]
    return [s for s in order if s in out]


def stage_items(stages) -> set[str]:
    from lib import blast
    want = set(stages) & set(blast.STANDARD_PAGES)
    return {it.key for it in blast.ITEMS if it.default and it.page in want}


# ---------------------------------------------------------------------------
# Credentials (never printed)
# ---------------------------------------------------------------------------

def load_credentials() -> tuple[str, str, str]:
    """(token, chat_id, source). Order: env TELEGRAM_*, env MCM_REPORTS_BOT_TOKEN
    (+ chat id from a secrets file), ~/.config/mcm-analytics/secrets.toml,
    the box secrets file ~/.secrets/mcm_streamlit_secrets.toml."""
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if tok and chat:
        return tok, chat, "env TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID"
    file_tg: dict = {}
    for path in (Path.home() / ".config" / "mcm-analytics" / "secrets.toml", SECRETS_FALLBACK):
        try:
            if path.exists():
                tg = tomllib.loads(path.read_text()).get("telegram", {})
                if tg.get("chat_id") and not file_tg.get("chat_id"):
                    file_tg["chat_id"] = str(tg["chat_id"]).strip()
                if tg.get("bot_token") and not file_tg.get("bot_token"):
                    file_tg["bot_token"] = str(tg["bot_token"]).strip()
                    file_tg["path"] = str(path)
                file_tg.setdefault("chat_path", str(path) if tg.get("chat_id") else "")
        except Exception:
            pass
    tok = tok or os.environ.get("MCM_REPORTS_BOT_TOKEN", "").strip() or file_tg.get("bot_token", "")
    chat = chat or file_tg.get("chat_id", "")
    src = "token: env MCM_REPORTS_BOT_TOKEN or secrets file; chat id: " + (file_tg.get("chat_path") or "not found")
    if "YOUR_" in tok:
        tok = ""
    return tok, chat, src


def check_credentials() -> dict:
    """Non-sending check: getMe for the token, getChat for the chat id."""
    import requests
    tok, chat, src = load_credentials()
    res: dict = {"token_present": bool(tok), "chat_id_present": bool(chat), "source": src}
    if tok:
        try:
            r = requests.get(f"https://api.telegram.org/bot{tok}/getMe", timeout=20).json()
            res["getMe_ok"] = bool(r.get("ok"))
        except Exception as e:  # noqa: BLE001
            res["getMe_ok"] = False
            res["getMe_error"] = type(e).__name__
    if tok and chat:
        try:
            r = requests.get(f"https://api.telegram.org/bot{tok}/getChat", params={"chat_id": chat}, timeout=20).json()
            res["getChat_ok"] = bool(r.get("ok"))
            res["chat_type"] = (r.get("result") or {}).get("type")
        except Exception as e:  # noqa: BLE001
            res["getChat_ok"] = False
            res["getChat_error"] = type(e).__name__
    res["ok"] = bool(res.get("getMe_ok") and res.get("getChat_ok"))
    return res


# ---------------------------------------------------------------------------
# Lock + cooldown
# ---------------------------------------------------------------------------

class Guard:
    def __init__(self, state_dir: Path, cooldown_min: float):
        self.dir = state_dir
        self.lock_path = state_dir / "telegram_blast_cli.lock"
        self.state_path = state_dir / "telegram_blast_cli.json"
        self.cooldown = cooldown_min * 60
        self.fh = None

    def acquire(self) -> str | None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.lock_path, "a+")
        try:
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.fh.close()
            self.fh = None
            return "another blast run holds the lock"
        return None

    def cooldown_left(self) -> float:
        try:
            last = json.loads(self.state_path.read_text()).get("last_live_run_epoch")
        except Exception:
            return 0.0
        if not last:
            return 0.0
        return max(0.0, self.cooldown - (time.time() - float(last)))

    def record(self, summary: dict) -> None:
        self.state_path.write_text(json.dumps({"last_live_run_epoch": time.time(),
                                               "last_live_run": _now_iso(),
                                               "sent": summary.get("sent"),
                                               "failed": summary.get("failed")}))

    def release(self) -> None:
        if self.fh is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            finally:
                self.fh.close()
                self.fh = None


# ---------------------------------------------------------------------------
# Telegram interception (dry run records; live run counts failures)
# ---------------------------------------------------------------------------

def _plain(s: str) -> str:
    return re.sub(r"<[^>]+>", "", str(s or "")).strip()


class Recorder:
    def __init__(self, dry_run: bool, out_dir: Path | None, limit: int | None):
        self.dry_run = dry_run
        self.out_dir = out_dir
        self.limit = limit
        self.calls: list[dict] = []
        self.current_step: str | None = None
        self.pngs: list[str] = []
        self.exported = 0

    def _record(self, call: dict, tg) -> None:
        if not call["ok"]:
            fn = getattr(tg, "last_send_error", None)
            error = fn() if callable(fn) else None
            if error:
                call["error"] = error
        self.calls.append(call)

    def full(self) -> bool:
        return self.limit is not None and self.exported >= self.limit

    def install(self):
        import lib.telegram as tg
        self._orig = (tg.send_photo, tg.send_message, tg.is_configured)
        rec = self

        def clear_error():
            fn = getattr(tg, "clear_send_error", None)
            if callable(fn):
                fn()

        def send_photo(png, caption="", parse_mode="HTML"):
            if rec.full():
                return True
            clear_error()
            ok_png = bool(png) and bytes(png[:8]) == b"\x89PNG\r\n\x1a\n"
            path = None
            if rec.dry_run:
                if ok_png and rec.out_dir is not None:
                    rec.out_dir.mkdir(parents=True, exist_ok=True)
                    name = re.sub(r"[^A-Za-z0-9]+", "_", _plain(caption))[:80].strip("_") or "chart"
                    path = rec.out_dir / f"{len(rec.pngs) + 1:03d}_{name}.png"
                    path.write_bytes(png)
                    rec.pngs.append(str(path))
                ok = ok_png
            else:
                ok = bool(rec._orig[0](png, caption, parse_mode)) if ok_png else False
            rec.exported += 1
            call = {"kind": "photo", "caption": _plain(caption), "ok": ok,
                    "png": str(path) if path else None, "step": rec.current_step}
            rec._record(call, tg)
            return ok

        def send_message(text, parse_mode="HTML"):
            if rec.full():
                return True
            clear_error()
            ok = True if rec.dry_run else bool(rec._orig[1](text, parse_mode))
            rec.exported += 1
            rec._record({"kind": "message", "caption": _plain(text).split("\n")[0], "ok": ok,
                         "step": rec.current_step}, tg)
            return ok

        tg.send_photo = send_photo
        tg.send_message = send_message
        if self.dry_run:
            tg.is_configured = lambda: True
        # Spot Vol Correlation does `from lib.telegram import send_message, send_photo, is_configured`
        # at import; AppTest executes the page afresh, so it picks up these patched attributes.

    def uninstall(self):
        import lib.telegram as tg
        tg.send_photo, tg.send_message, tg.is_configured = self._orig


# ---------------------------------------------------------------------------
# Run the plan through AppTest
# ---------------------------------------------------------------------------

def run_plan(stages, assets, recorder: Recorder, timeout: int = 900) -> dict:
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from lib import blast

    # AppTest has no page registry, so st.switch_page (the hand-off to the next
    # blast page) would raise. finish() stores the next step before switching;
    # stop here instead and run the next page below with that session state.
    def _handoff(page, **kw):
        st.stop()
    st.switch_page = _handoff

    items = stage_items(stages)
    steps, skipped = blast.build_plan(items, list(assets))
    result: dict = {"steps": steps, "skipped": skipped, "log": [], "errors": []}
    if not steps:
        result["errors"].append("nothing to run")
        return result
    os.environ["MCM_BLAST_SELECTION_PATH"] = str(Path(tempfile.mkdtemp()) / "sel.json")
    state = {
        blast.PLAN: {"steps": steps, "items": sorted(items), "assets": list(assets),
                     "skipped": skipped, "log": [], "started": _now_iso()},
        blast.FLAG: steps[0],
        blast.STARTED: datetime.now(timezone.utc),
    }
    page = steps[0].split(":")[0]
    hops = 0
    summary = None
    while page is not None and hops < 4 * len(steps) + 4:
        hops += 1
        recorder.current_step = str(state.get(blast.FLAG))
        at = AppTest.from_file(str(ROOT / blast.PAGES[page].path), default_timeout=timeout)
        for k, v in state.items():
            at.session_state[k] = v
        at.run()
        for e in at.exception:
            result["errors"].append(f"{page}: {e.value}")
        ss = at.session_state
        flag = ss[blast.FLAG] if blast.FLAG in ss else None
        if blast.SUMMARY in ss and ss[blast.SUMMARY]:
            summary = ss[blast.SUMMARY]
        if recorder.full():
            result["limited"] = True
            break
        if flag is None:
            break
        plan = ss[blast.PLAN] if blast.PLAN in ss else None
        if plan:
            state[blast.PLAN] = plan
        state[blast.FLAG] = flag
        state[blast.STARTED] = datetime.now(timezone.utc)
        page = flag.split(":")[0]
    result["log"] = (summary or {}).get("log", [])
    if summary is None and not result.get("limited"):
        result["errors"].append("blast did not reach its summary")
    result["hops"] = hops
    return result


def _is_unlabelled_send_failure(step: str, failure: str, call: dict) -> bool:
    """Pages that report a different identifier from the Telegram caption."""
    page = step.split(":", 1)[0]
    if page == "mcm":
        if call["kind"] == "photo":
            return bool(re.search(r"(?:chart \d+/\d+: failed to \*\*send\*\*|: table image failed to \*\*send\*\*)$", failure))
        return failure.endswith(": status text failed to **send**")
    if page == "spot_vol":
        if call["kind"] == "message":
            return failure.endswith(" - summary message") or failure.endswith("notice failed to send)")
    return False


def collect_failures(log: list[dict], calls: list[dict]) -> list[str]:
    """Merge page-reported failures and recorder failures, counting each once.

    MCM Bot reports a command label while the recorder stores the chart
    caption, so matching on caption text alone counted the same failure twice.
    Match one-to-one within the same step, preserving any failure that only one
    of the two sources reported.
    """
    entries = [{"step": e.get("step"), "text": str(f), "used": False}
               for e in log for f in e.get("failed", [])]
    pending = []

    def compatible(e, c):
        return not c.get("step") or not e["step"] or e["step"] == c["step"]

    def mark(e, c):
        e["used"] = True
        caption = c.get("caption", "")
        title = caption.split("\n", 1)[0]
        if title and caption not in e["text"] and title not in e["text"]:
            e["text"] += f" — {title}"

    # First pair failures whose captions or names match.
    for c in calls:
        if c.get("ok"):
            continue
        caption = c.get("caption", "")
        match = None
        if caption:
            for exact in (True, False):
                for e in entries:
                    if e["used"] or not compatible(e, c):
                        continue
                    text = e["text"]
                    if "failed to **render**" in text:
                        continue
                    page_mcm = str(e["step"] or "").split(":", 1)[0] == "mcm"
                    if page_mcm and not exact:
                        # Table images and status messages are captioned with the
                        # command itself; don't attach them to a sibling chart.
                        label = text.split(": ", 1)[0]
                        if text.endswith(": table image failed to **send**") or text.endswith(": status text failed to **send**"):
                            if caption.split("\n", 1)[0] == label:
                                match = e
                                break
                            continue
                        if re.fullmatch(r"[A-Z]+ /[A-Za-z0-9_]+", caption) and " chart " in text:
                            if caption == text.split(" chart ", 1)[0]:
                                continue
                    if (text == caption if exact else
                            (caption in text or text == f"{caption} (send)")):
                        match = e
                        break
                if match is not None:
                    break
        if match is not None:
            mark(match, c)
        else:
            pending.append(c)

    extra = []
    for c in pending:
        match = None
        for e in entries:
            if e["used"] or not compatible(e, c):
                continue
            if _is_unlabelled_send_failure(str(e["step"] or ""), e["text"], c):
                match = e
                break
        if match is not None:
            mark(match, c)
        else:
            extra.append(c.get("caption", ""))
    return [e["text"] for e in entries] + extra


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=None, help="default: mcm_bot spot_vol_corr")
    ap.add_argument("--assets", nargs="+", default=list(DEFAULT_ASSETS))
    ap.add_argument("--dry-run", action="store_true", help="build and export, send nothing to Telegram")
    ap.add_argument("--limit", type=int, default=None, help="stop after N Telegram items (for dry-run samples)")
    ap.add_argument("--out-dir", default=None, help="dry-run PNG folder (default /tmp/mcm_blast_dryrun_<time>)")
    ap.add_argument("--cooldown-min", type=float, default=60.0)
    ap.add_argument("--force", action="store_true", help="ignore the cooldown (never the lock)")
    ap.add_argument("--state-dir", default=str(STATE_DIR))
    ap.add_argument("--check-credentials", action="store_true", help="check token + chat id without sending")
    a = ap.parse_args(argv)

    if a.check_credentials:
        res = check_credentials()
        print(json.dumps(res, indent=2))
        return EXIT_OK if res["ok"] else EXIT_FAIL

    started = time.time()
    summary: dict = {"mode": "dry-run" if a.dry_run else "send", "started": _now_iso()}
    try:
        stages = resolve_stages(a.stages)
    except ValueError as e:
        summary.update(ok=False, error=str(e))
        print(json.dumps(summary, indent=2))
        return EXIT_FAIL
    assets = [x.upper() for x in a.assets]
    summary["stages"] = [{"mcm": "MCM Bot", "spot_vol": "Spot Vol Correlation"}[s] for s in stages]
    summary["assets"] = assets

    guard = Guard(Path(a.state_dir), a.cooldown_min)
    why = guard.acquire()
    if why:
        summary.update(ok=False, refused=why)
        print(json.dumps(summary, indent=2))
        return EXIT_REFUSED
    rec = None
    res: dict = {"log": [], "errors": []}
    code = EXIT_FAIL
    try:
        if not a.dry_run and not a.force:
            left = guard.cooldown_left()
            if left > 0:
                summary.update(ok=False, refused=f"last live blast was under {a.cooldown_min:g} min ago "
                                                 f"({left / 60:.1f} min of cooldown left)")
                print(json.dumps(summary, indent=2))
                return EXIT_REFUSED
        if not a.dry_run:
            tok, chat, src = load_credentials()
            if not (tok and chat):
                summary.update(ok=False, error="Telegram credentials missing (token or chat id)",
                               token_present=bool(tok), chat_id_present=bool(chat))
                print(json.dumps(summary, indent=2))
                return EXIT_FAIL
            os.environ["TELEGRAM_BOT_TOKEN"] = tok
            os.environ["TELEGRAM_CHAT_ID"] = chat
            summary["credentials_source"] = src

        out_dir = None
        if a.dry_run:
            out_dir = Path(a.out_dir or f"/tmp/mcm_blast_dryrun_{datetime.now():%Y%m%d_%H%M%S}")
        rec = Recorder(a.dry_run, out_dir, a.limit)
        rec.install()
        try:
            res = run_plan(stages, assets, rec)
        except Exception as e:  # noqa: BLE001
            res = {"log": [], "errors": [f"{type(e).__name__}: {e}"]}
        finally:
            rec.uninstall()

        log = res["log"]
        failed_names = collect_failures(log, rec.calls)
        sent = sum(1 for c in rec.calls if c["ok"]) if a.dry_run else sum(e["sent"] for e in log)
        summary.update({
            "ok": not res["errors"] and not failed_names,
            "sent": sent,
            "failed": len(failed_names),
            "failed_charts": failed_names,
            "steps": [{"step": e["step"], "title": e["title"], "sent": e["sent"], "failed": e["failed"]}
                      for e in log],
            "telegram_calls": len(rec.calls),
            "send_errors": [{"step": c.get("step"), "caption": c["caption"].split("\n", 1)[0],
                             "error": c["error"]}
                            for c in rec.calls if not c["ok"] and c.get("error")],
            "errors": res["errors"],
            "seconds": round(time.time() - started, 1),
            "finished": _now_iso(),
        })
        if a.dry_run:
            summary["dry_run_pngs"] = rec.pngs
            summary["dry_run_dir"] = str(out_dir)
            summary["items"] = [c["caption"] for c in rec.calls]
            if res.get("limited"):
                summary["limited"] = a.limit
                summary["ok"] = not failed_names
        elif sent > 0:
            guard.record(summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        code = EXIT_OK if summary["ok"] else EXIT_FAIL
    finally:
        guard.release()
    return code


if __name__ == "__main__":
    sys.exit(main())
