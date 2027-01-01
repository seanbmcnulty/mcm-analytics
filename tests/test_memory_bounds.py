"""Memory-bound and Kaleido lifecycle regression tests.

Guards against recurring Streamlit Community Cloud (~1 GB container RAM)
outages caused by unbounded caches and long-lived Kaleido Chromium trees.
"""
from __future__ import annotations

import ast
import pathlib
import time

import pandas as pd
import plotly.graph_objects as go

from lib import blast, data_hub, deribit, fx_style, history, spot_fallback

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_every_streamlit_cache_decorator_has_max_entries():
    """Every @st.cache_data / @st.cache_resource in the app must set max_entries."""
    unbounded = []
    for p in sorted(REPO_ROOT.rglob("*.py")):
        rel = str(p.relative_to(REPO_ROOT))
        if rel.startswith(("tests/", "tools/")):
            continue
        src = p.read_text(errors="replace")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    dec_src = ast.get_source_segment(src, dec) or ""
                    if ("cache_data" in dec_src or "cache_resource" in dec_src) and "max_entries" not in dec_src:
                        unbounded.append(f"{rel}:{node.lineno} {node.name}")
    assert unbounded == [], f"Unbounded Streamlit caches found: {unbounded}"


def test_kaleido_periodic_recycle_counter(monkeypatch):
    """record_kaleido_render triggers release_image_engine every KALEIDO_RECYCLE_EVERY calls."""
    calls = []
    monkeypatch.setattr(fx_style, "release_image_engine", lambda: calls.append(1))
    monkeypatch.setattr(fx_style, "KALEIDO_RECYCLE_EVERY", 4)
    fx_style._kaleido_renders = 0

    results = [fx_style.record_kaleido_render() for _ in range(9)]
    assert results == [False, False, False, True, False, False, False, True, False]
    assert len(calls) == 2
    assert fx_style._kaleido_renders == 1


def test_blast_reclaim_memory_clears_idle_hub_state():
    """reclaim_memory_for_blast clears idle data_hub store & jobs without raising."""
    data_hub._store_put(("test_reclaim",), pd.Series([1.0, 2.0]))
    with data_hub._JOBS_LOCK:
        data_hub._JOBS["test_reclaim_job"] = {"running": False, "value": pd.DataFrame({"a": [1]}), "ok_at": time.time()}
    blast.reclaim_memory_for_blast()
    assert ("test_reclaim",) not in data_hub._STORE
    assert "test_reclaim_job" not in data_hub._JOBS


def test_blast_send_figs_always_releases_image_engine(monkeypatch):
    """blast.send_figs releases Kaleido in finally even when telegram fails."""
    released = []
    monkeypatch.setattr(blast, "release_image_engine", lambda: released.append(True))
    monkeypatch.setattr(fx_style, "fig_to_png", lambda fig, **kw: b"\x89PNG\r\n\x1a\nfake")
    from lib import telegram
    monkeypatch.setattr(telegram, "send_photo", lambda png, cap: False)

    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    sent, failed = blast.send_figs([(fig, "test chart")], light_theme=True)
    assert sent == 0
    assert len(failed) == 1
    assert released == [True]


def test_deribit_cache_is_bounded_at_200():
    """lib.deribit._cache must stay bounded at <= 200 entries."""
    deribit.clear_cache()
    for i in range(250):
        deribit._cache_set(f"test_key_{i}", {"i": i})
    assert len(deribit._cache) <= 200
    deribit.clear_cache()


def test_data_hub_store_and_jobs_are_bounded():
    """lib.data_hub._STORE stays <= _STORE_MAX_ENTRIES and stale jobs drop payloads."""
    data_hub.store_clear()
    for i in range(data_hub._STORE_MAX_ENTRIES + 40):
        data_hub._store_put(("bound_test", i), i)
    assert len(data_hub._STORE) <= data_hub._STORE_MAX_ENTRIES
    data_hub.store_clear()

    data_hub.clear_jobs()
    old_ts = time.time() - (3 * data_hub.TTL)
    with data_hub._JOBS_LOCK:
        data_hub._JOBS["stale_job"] = {"running": False, "value": {"big": [1, 2, 3]}, "ok_at": old_ts}
        data_hub._JOBS["fresh_job"] = {"running": False, "value": {"keep": True}, "ok_at": time.time()}
        data_hub._prune_stale_jobs_locked(time.time())
        assert data_hub._JOBS["stale_job"]["value"] is None
        assert data_hub._JOBS["fresh_job"]["value"] == {"keep": True}
    data_hub.clear_jobs()


def test_fig_to_png_preserves_input_figure_and_returns_valid_png():
    """fig_to_png does not mutate input data/layout and outputs valid PNG bytes."""
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[10.5, 20.25, 15.75], name="series"))
    fig.update_layout(title="Unchanged Title", paper_bgcolor="rgb(14,17,23)")
    orig_y = list(fig.data[0].y)
    orig_bg = fig.layout.paper_bgcolor

    png = fx_style.fig_to_png(fig, width=400, height=300)
    fx_style.release_image_engine()

    assert png is not None and png.startswith(b"\x89PNG\r\n\x1a\n")
    assert list(fig.data[0].y) == orig_y
    assert fig.layout.paper_bgcolor == orig_bg


def test_data_hub_reclaim_memory_safe():
    """reclaim_memory runs GC + best-effort malloc_trim without raising."""
    res = data_hub.reclaim_memory()
    assert isinstance(res, bool)


def test_data_hub_jobs_lru_live_payload_cap():
    """Idle job payloads are capped at _JOBS_MAX_LIVE_PAYLOADS by last_used."""
    data_hub.clear_jobs()
    now = time.time()
    cap = data_hub._JOBS_MAX_LIVE_PAYLOADS
    with data_hub._JOBS_LOCK:
        for i in range(cap + 2):
            data_hub._JOBS[f"lru_job_{i}"] = {
                "running": False,
                "value": {"idx": i},
                "ok_at": now - (100 - i * 10),
                "last_used": now - (100 - i * 10),
            }
        # Touch the oldest job via last_used so job_0 stays hot and job_1/job_2 evict.
        data_hub._JOBS["lru_job_0"]["last_used"] = now + 5
        data_hub._prune_stale_jobs_locked(now)
        kept = [k for k, v in data_hub._JOBS.items() if v.get("value") is not None]
        assert len(kept) == cap
        assert "lru_job_0" in kept
        assert "lru_job_1" not in kept
        assert "lru_job_2" not in kept
    data_hub.clear_jobs()


def test_page_sections_avoid_unconditional_importlib_reload():
    """Split page_sections scripts must not call top-level unconditional importlib.reload."""
    for name in ("tenx.py", "daily_shot.py", "macro_vitals.py", "btc_onchain.py", "plan_b.py"):
        src = (REPO_ROOT / "page_sections" / name).read_text(errors="replace")
        assert "importlib.reload(" not in src, f"Unconditional importlib.reload in page_sections/{name}"
        assert "freshness.reload_if_changed(" in src, f"Missing freshness.reload_if_changed in page_sections/{name}"


def test_split_page_wrappers_reclaim_memory_in_finally():
    """All 6 split macro/crypto page wrappers must call data_hub.reclaim_memory() in finally."""
    wrappers = (
        "13_Macro_Vitals.py",
        "16_Daily_Shot.py",
        "17_Ecoinometrics.py",
        "18_Bitcoin_On_Chain.py",
        "19_10x_Research.py",
        "20_Plan_B.py",
    )
    for name in wrappers:
        src = (REPO_ROOT / "pages" / name).read_text(errors="replace")
        assert "finally:" in src and "data_hub.reclaim_memory(_g if _g is not None else globals())" in src, f"Missing reclaim_memory in pages/{name}"
