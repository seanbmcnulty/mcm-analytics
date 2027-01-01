import ast
import math
import pathlib
import runpy

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from lib import data_hub

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_releases_page_data_and_keeps_code_and_config():
    def fn():
        return 1

    class Thing:
        pass

    fig = go.Figure()
    df = pd.DataFrame({"a": [1, 2]})
    series = pd.Series([1, 2])
    index = pd.Index([1, 2])
    arr = np.array([1, 2])
    remove = {
        "fig_one": fig,
        "df": df,
        "series": series,
        "index": index,
        "arr": arr,
        "figures": [fig, go.Figure()],
        "mapping": {"data": df},
        "tuple_data": ("label", arr),
        "_private_data": df,
    }
    keep = {
        "__name__": "page",
        "__hidden__": df,
        "fn": fn,
        "module": math,
        "pandas": pd,
        "Thing": Thing,
        "text": "BTC",
        "integer": 3,
        "floating": 1.5,
        "flag": True,
        "none": None,
        "config": {"a": 1, "b": "x"},
        "list_config": [1, 2, 3],
        "tuple_config": (1, 2),
        "empty": [],
    }
    ns = {**remove, **keep}
    assert isinstance(data_hub.reclaim_memory(ns), bool)
    assert set(ns) == set(keep)
    for key, value in keep.items():
        assert ns[key] is value


def test_reclaim_does_not_raise_on_odd_values(monkeypatch):
    class Meta(type):
        def __getattribute__(cls, name):
            if name == "__module__":
                raise RuntimeError("odd class")
            return super().__getattribute__(name)

    class OddMeta(type):
        def __instancecheck__(cls, instance):
            raise RuntimeError("odd")

    class Odd:
        @property
        def __class__(self):
            raise RuntimeError("odd value")

    class BrokenDict(dict):
        def __delitem__(self, key):
            raise RuntimeError("cannot delete")

        def __iter__(self):
            raise RuntimeError("cannot iterate")

    cyclic = []
    cyclic.append(cyclic)
    ns = {
        1: pd.DataFrame(),
        None: "none",
        "cyclic": cyclic,
        "odd": Odd(),
        "meta_class": Meta("X", (), {}),
        "bytes": b"abc",
        "set": {"a"},
        "after": pd.DataFrame(),
    }
    for bad in (None, 42, "text", [], [1, 2], object()):
        assert isinstance(data_hub.reclaim_memory(bad), bool)
    assert isinstance(data_hub.reclaim_memory(ns), bool)
    assert "after" not in ns
    assert "cyclic" in ns
    assert isinstance(data_hub.reclaim_memory(BrokenDict(a=pd.DataFrame())), bool)

    calls = []

    def fail(_):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(data_hub, "_release_page_data", fail)
    monkeypatch.setattr(data_hub.gc, "collect", lambda: calls.append(True))
    assert isinstance(data_hub.reclaim_memory({}), bool)
    assert calls == [True]


def test_runpy_releases_original_namespace_but_not_imported_modules(tmp_path):
    folder = tmp_path / "page_sections"
    folder.mkdir()
    script = folder / "section.py"
    script.write_text(
        "import pandas as pd\n"
        "from pandas import DataFrame\n"
        "df = pd.DataFrame({'a': [1]})\n"
        "def load():\n"
        "    return 1\n"
    )
    result = runpy.run_path(str(script), run_name="mcm_test_section")
    original = result["load"].__globals__
    data_hub.reclaim_memory(result)
    assert "df" not in result
    assert "df" not in original
    assert result["load"]() == 1
    assert original["pd"] is pd
    assert isinstance(pd.DataFrame({"a": [1]}), pd.DataFrame)


@pytest.mark.parametrize("path", [ROOT / "Home.py", *sorted((ROOT / "pages").glob("*.py"))],
                         ids=lambda p: p.name)
def test_every_page_releases_globals_in_final_block(path):
    tree = ast.parse(path.read_text())
    matches = []
    for node in tree.body:
        if isinstance(node, ast.Try):
            for item in node.finalbody:
                if (isinstance(item, ast.Expr) and isinstance(item.value, ast.Call)
                        and isinstance(item.value.func, ast.Attribute)
                        and item.value.func.attr == "reclaim_memory"):
                    matches.append((node, item.value))
    assert len(matches) == 1, path
    node, call = matches[0]
    assert tree.body[-1] is node, f"Code follows cleanup in {path}"
    assert len(call.args) == 1, path
    arg = ast.unparse(call.args[0])
    runs = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and ast.unparse(n.func) == "runpy.run_path"]
    if not runs:
        assert arg == "globals()", path
        return
    assert len(runs) == 1
    assert arg == "_g if _g is not None else globals()", path
    assert any(
        isinstance(n, ast.Assign) and n.value is runs[0]
        and len(n.targets) == 1 and ast.unparse(n.targets[0]) == "_g"
        for n in node.body
    ), path
    before = ast.unparse(tree.body[tree.body.index(node) - 1])
    assert before == "_g = None", path
