"""Off-Streamlit Telegram blast runner, page memory reclamation, and the
Macro Vitals lazy section selector (25 Dec 2026 memory work)."""
from __future__ import annotations

import ast
import fcntl
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lib import blast, macro_vitals as mv  # noqa: E402

RUNNER = ROOT / "tools" / "run_telegram_blast.py"


def _runner():
    spec = importlib.util.spec_from_file_location("run_telegram_blast", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ blast stages
def test_cli_default_stages_are_mcm_bot_and_spot_vol_only():
    r = _runner()
    assert r.resolve_stages(None) == ["mcm", "spot_vol"]
    items = r.stage_items(r.resolve_stages(None))
    pages = {blast.ITEM_BY_KEY[k].page for k in items}
    assert pages == {"mcm", "spot_vol"}
    assert not any(k.startswith(("bt.", "tbrv.")) for k in items)
    steps, skipped = blast.build_plan(items, ["BTC", "ETH"])
    assert steps == ["mcm", "spot_vol"] and skipped == []
    assert r.resolve_stages(["spot_vol_corr", "mcm_bot"]) == ["mcm", "spot_vol"]
    for bad in ("block_trades", "tbrv", "time_based_realized_vol"):
        with pytest.raises(ValueError):
            r.resolve_stages([bad])


def test_home_standard_selection_is_mcm_bot_and_spot_vol_only():
    pages = {blast.ITEM_BY_KEY[k].page for k in blast.default_items()}
    assert pages == {"mcm", "spot_vol"}
    assert blast.build_plan(blast.default_items(), blast.DEFAULT_ASSETS)[0] == ["mcm", "spot_vol"]
    legacy = {blast.ITEM_BY_KEY[k].page for k in blast.legacy_default_items()}
    assert {"bt", "tbrv"} <= legacy
    src = (ROOT / "Home.py").read_text()
    assert "legacy_default_items()" in src


def test_dry_run_never_calls_telegram(monkeypatch, tmp_path):
    r = _runner()
    import lib.telegram as tg

    def boom(*a, **k):
        raise AssertionError("dry run must not send to Telegram")

    monkeypatch.setattr(tg, "send_photo", boom)
    monkeypatch.setattr(tg, "send_message", boom)
    rec = r.Recorder(True, tmp_path, None)
    rec.install()
    try:
        assert tg.send_photo(b"\x89PNG\r\n\x1a\nrest", "<b>BTC</b> test") is True
        assert tg.send_message("hello") is True
        assert tg.is_configured() is True
    finally:
        rec.uninstall()
    assert tg.send_photo is boom
    assert [p.name for p in tmp_path.glob("*.png")] == ["001_BTC_test.png"]
    assert len(rec.calls) == 2


def test_lock_refuses_overlapping_run(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    held = open(tmp_path / "telegram_blast_cli.lock", "a+")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        out = subprocess.run([sys.executable, str(RUNNER), "--dry-run", "--limit", "1",
                              "--state-dir", str(tmp_path)], capture_output=True, text=True, timeout=120)
    finally:
        fcntl.flock(held.fileno(), fcntl.LOCK_UN)
        held.close()
    assert out.returncode == 2, out.stdout + out.stderr
    assert "lock" in json.loads(out.stdout)["refused"]


def test_cooldown_refuses_recent_live_run(tmp_path):
    r = _runner()
    (tmp_path / "telegram_blast_cli.json").write_text(json.dumps({"last_live_run_epoch": time.time() - 600}))
    g = r.Guard(tmp_path, 60)
    assert 2900 < g.cooldown_left() <= 3000
    out = subprocess.run([sys.executable, str(RUNNER), "--state-dir", str(tmp_path)],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "cooldown" in json.loads(out.stdout)["refused"]
    # older than the cooldown: allowed
    (tmp_path / "telegram_blast_cli.json").write_text(json.dumps({"last_live_run_epoch": time.time() - 3700}))
    assert r.Guard(tmp_path, 60).cooldown_left() == 0.0


def test_dry_run_cli_limit_two_writes_pngs_and_records_no_cooldown(tmp_path):
    out_dir = tmp_path / "png"
    out = subprocess.run([sys.executable, str(RUNNER), "--dry-run", "--limit", "2",
                          "--state-dir", str(tmp_path / "state"), "--out-dir", str(out_dir)],
                         capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    res = json.loads(out.stdout)
    assert res["mode"] == "dry-run" and res["stages"] == ["MCM Bot", "Spot Vol Correlation"]
    assert res["sent"] == 2 and res["failed"] == 0
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 2 and all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in pngs)
    assert not (tmp_path / "state" / "telegram_blast_cli.json").exists()


# ------------------------------------------------------------------ memory reclamation
RECLAIM_PAGES = [
    "Home.py",
    "pages/01_MCM_Bot.py",
    "pages/02_Block_Trades_-_Deribit.py",
    "pages/02_Block_Trades_-_Binance.py",
    "pages/02_Block_Trades_-_Bullish.py",
    "pages/02_Block_Trades_-_Bybit.py",
    "pages/02_Block_Trades_-_Derive.py",
    "pages/02_Block_Trades_-_OKX.py",
    "pages/02_Block_Trades_-_Paradex.py",
    "pages/06_Time_Based_Realized_Vol.py",
    "pages/07_Regime_Identifier.py",
    "pages/08_Spot_Vol_Correlation.py",
    "pages/10_Macro_Event_Impact.py",
    "pages/11_Fear_Greed_Signal.py",
    "pages/12_IBIT.py",
    "pages/13_Macro_Vitals.py",
    "pages/14_VIX_vs_DVOL.py",
    "pages/15_Base_Effect.py",
    "pages/16_Daily_Shot.py",
    "pages/17_Ecoinometrics.py",
    "pages/18_Bitcoin_On_Chain.py",
    "pages/19_10x_Research.py",
    "pages/20_Plan_B.py",
]


def _finally_reclaims(src: str) -> bool:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            body = "\n".join(ast.unparse(n) for n in node.finalbody)
            if "reclaim_memory()" in body:
                return True
    return False


@pytest.mark.parametrize("rel", RECLAIM_PAGES)
def test_every_page_reclaims_memory_in_finally(rel):
    assert _finally_reclaims((ROOT / rel).read_text()), rel


def test_every_cache_decorator_has_max_entries_and_ttl():
    missing = []
    for p in sorted(ROOT.rglob("*.py")):
        rel = str(p.relative_to(ROOT))
        if rel.startswith(("tests/", "tools/", "relay/")):
            continue
        src = p.read_text(errors="replace")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    d = ast.get_source_segment(src, dec) or ""
                    if ("cache_data" in d or "cache_resource" in d) and ("max_entries" not in d or "ttl" not in d):
                        missing.append(f"{rel}:{node.lineno}")
    assert missing == [], missing


def test_no_unconditional_importlib_reload_in_pages():
    """Every importlib.reload outside lib/freshness.py sits inside a staleness check."""
    for p in [ROOT / "Home.py", *sorted((ROOT / "pages").glob("*.py")), *sorted((ROOT / "page_sections").glob("*.py"))]:
        tree = ast.parse(p.read_text())
        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                for sub in ast.walk(node):
                    guarded.add(id(sub))
            if isinstance(node, ast.For):
                for sub in ast.walk(node):
                    guarded.add(id(sub))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "importlib.reload":
                assert id(node) in guarded, f"unconditional importlib.reload in {p.name}:{node.lineno}"


# ------------------------------------------------------------------ Macro Vitals lazy sections
def test_macro_vitals_uses_lazy_selector_not_tabs():
    src = (ROOT / "page_sections" / "macro_vitals.py").read_text()
    assert "st.segmented_control(" in src
    assert "st.tabs(" not in src
    assert "for sec, charts in groups:" not in src


def _mv_charts_by_section():
    from streamlit.testing.v1 import AppTest
    groups = mv.sections()
    assert len(groups) == 7
    counts = {}
    keys = []
    at = AppTest.from_file(str(ROOT / "pages" / "13_Macro_Vitals.py"), default_timeout=600).run()
    for i, (sec, charts) in enumerate(groups):
        if i:
            at.segmented_control(key="mv_section").set_value(sec).run()
        assert not at.exception, (sec, [e.value for e in at.exception])
        assert [h.value for h in at.header if h.value in dict(groups)] == [sec]
        rendered = {c.key for c in at.get("plotly_chart")}
        assert rendered <= {f"mv_{c.key}" for c in charts}, (sec, rendered)
        counts[sec] = len(rendered)
        keys += [c.key for c in charts]
    return counts, keys


def test_macro_vitals_all_sections_and_charts_reachable_one_section_at_a_time():
    counts, keys = _mv_charts_by_section()
    assert len(keys) == len(set(keys)) == len(mv.CHARTS) == 86
    assert counts["Inflation"] == 21 and counts["Growth"] == 26
    assert max(counts.values()) <= 26          # one render builds at most one section
    assert sum(counts.values()) >= 84          # Fed path odds draws once Kalshi answers


def test_macro_vitals_query_param_opens_section():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages" / "13_Macro_Vitals.py"), default_timeout=600)
    at.query_params["section"] = "mv-labor"
    at.run()
    assert not at.exception
    assert at.session_state["mv_section"] == "Labor"
    assert len(at.get("plotly_chart")) == 16
