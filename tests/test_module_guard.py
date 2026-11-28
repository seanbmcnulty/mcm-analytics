"""lib/module_guard.py: a module missing a name the page needs is reloaded, and the
modules after it in the list are reloaded too (stale-module guard, 29 Nov 2026)."""
import importlib
import sys
import types

from lib import module_guard


def test_missing_attr_reloads_and_cascades(tmp_path, monkeypatch):
    (tmp_path / "gmod_a.py").write_text("def new():\n    return 1\n")
    (tmp_path / "gmod_b.py").write_text("X = 2\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    a = importlib.import_module("gmod_a")
    b = importlib.import_module("gmod_b")
    module_guard.ensure([(a, ("new",)), (b, ())])        # first look: nothing missing
    del a.new                                            # simulate the stale pre-deploy module
    b.X = 99
    got = module_guard.ensure([(a, ("new",)), (b, ())])
    assert got == ["gmod_a", "gmod_b"] and a.new() == 1 and b.X == 2
    assert module_guard.ensure([(a, ("new",)), (b, ())]) == []
    for m in ("gmod_a", "gmod_b"):
        sys.modules.pop(m, None)


def test_hub_spec_names_exist():
    for mod, attrs in module_guard.hub_spec():
        assert all(hasattr(mod, a) for a in attrs), mod.__name__


def test_data_hub_reload_keeps_store_and_jobs():
    from lib import data_hub
    data_hub._store_put(("t", 1), 5)
    importlib.reload(data_hub)
    assert data_hub._store_get(("t", 1), 60) == 5
    data_hub.store_clear()
