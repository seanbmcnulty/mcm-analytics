"""Report relay: recorder-side build/merge and app-side fallback in run_command."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import cmd_relay, commands, deribit, snapfallback  # noqa: E402

NOW = datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)


def _fig(title="BTC Basis (1Y APR) by Expiry"):
    f = go.Figure(go.Bar(x=["PERPETUAL", "27-Mar-2027"], y=[-0.035, 2.91]))
    f.update_layout(title=title, template="plotly_white")
    return f


def _handlers(calls=None):
    calls = calls if calls is not None else []

    def basis(asset, **k):
        calls.append("basis_run")
        return _fig(), pd.DataFrame({"Expiry": ["PERPETUAL"], "Basis % (1Y APR)": [-0.035]}), "**BTC SPOT** $46,449"

    def intraday(asset, dte=None, **k):
        calls.append(("intraday_basis", dte))
        # 7 and 9 DTE resolve to the same future -> identical payload
        title = "BTC 11-Dec-2026 Basis" if dte < 20 else "BTC 25-Dec-2026 Basis"
        return _fig(title), None, None

    def empty(asset, **k):
        calls.append("empty")
        return None, None, "No funding rate data from Deribit."

    def rv(asset, **k):
        return _fig("BTC Realized Vol"), None, None

    def blocks(asset, **k):
        return None, pd.DataFrame({"Expiry": ["Total"], "Delta": [1.0]}), "**BTC 24h OPTION FLOW**"

    return {"basis_run": basis, "intraday_basis": intraday, "plot_funding_rates": empty,
            "rv_plot": rv, "block_trades_summary": blocks}


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    cmd_relay.reset_cache()
    monkeypatch.setattr("lib.surface.listed_expiries", lambda asset: [7, 9, 21])
    yield
    cmd_relay.reset_cache()


def test_pack_unpack_round_trip_keeps_figure_table_and_header():
    p = cmd_relay.pack(_fig(), pd.DataFrame({"a": [1.5, None]}), "hdr")
    assert "template" not in p["figs"][0]["layout"]
    fig, df, text = cmd_relay.unpack(json.loads(json.dumps(p)))
    assert isinstance(fig, go.Figure) and fig.layout.title.text == "BTC Basis (1Y APR) by Expiry"
    assert list(fig.data[0].y) == [-0.035, 2.91]
    assert df["a"].iloc[0] == 1.5 and pd.isna(df["a"].iloc[1])
    assert text == "hdr"


def test_build_keeps_only_real_results_and_dedupes_expiries():
    rec = cmd_relay.build("BTC", handlers=_handlers(), now=NOW)
    assert set(rec["commands"]) == {"basis_run", "intraday_basis", "rv_plot", "block_trades_summary"}
    assert "plot_funding_rates" in rec["errors"]
    ib = rec["commands"]["intraday_basis"]
    assert set(ib["keys"]) == {"7", "9", "21"}
    assert ib["keys"]["7"] == ib["keys"]["9"] != ib["keys"]["21"]
    assert len(ib["payloads"]) == 2


def test_merge_keeps_a_recent_previous_result_but_not_an_old_one():
    old = cmd_relay.build("BTC", handlers=_handlers(), now=NOW - timedelta(minutes=15))
    old["commands"]["plot_funding_rates"] = {"at": (NOW - timedelta(minutes=15)).isoformat(),
                                             "result": cmd_relay.pack(_fig("funding"), None, None)}
    new = cmd_relay.build("BTC", handlers=_handlers(), now=NOW)
    assert "plot_funding_rates" in cmd_relay.merge(old, new, now=NOW)["commands"]
    old["commands"]["plot_funding_rates"]["at"] = (NOW - timedelta(hours=7)).isoformat()
    assert "plot_funding_rates" not in cmd_relay.merge(old, new, now=NOW)["commands"]


def _serve(monkeypatch, rec):
    monkeypatch.setattr(cmd_relay, "_fetch", lambda asset, get=None: rec)


def _block(monkeypatch, blocked=True):
    monkeypatch.setattr(deribit, "cloudflare_blocked", lambda: blocked)
    monkeypatch.setattr(snapfallback, "deribit_blocked", lambda: blocked)


def test_blocked_deribit_serves_the_relay_and_marks_snapshot_data(monkeypatch):
    rec = cmd_relay.build("BTC", handlers=_handlers(), now=datetime.now(timezone.utc))
    _serve(monkeypatch, rec)
    _block(monkeypatch)
    live = []
    monkeypatch.setitem(commands.HANDLERS, "basis_run", lambda a, **k: live.append(1) or (None, None, "x"))
    fig, df, text = commands.run_command("BTC", "/basis_run")
    assert fig.layout.title.text == "BTC Basis (1Y APR) by Expiry"
    assert text == "**BTC SPOT** $46,449" and not live
    assert snapfallback.used() is not None


def test_intraday_basis_relay_picks_the_nearest_expiry(monkeypatch):
    rec = cmd_relay.build("BTC", handlers=_handlers(), now=datetime.now(timezone.utc))
    _serve(monkeypatch, rec)
    _block(monkeypatch)
    fig, _, _ = commands.run_command("BTC", "/intraday_basis", expiry_target_days=22)
    assert fig.layout.title.text == "BTC 25-Dec-2026 Basis"
    fig, _, _ = commands.run_command("BTC", "/intraday_basis", expiry_target_days=8)
    assert fig.layout.title.text == "BTC 11-Dec-2026 Basis"


def test_live_deribit_is_used_when_reachable(monkeypatch):
    rec = cmd_relay.build("BTC", handlers=_handlers(), now=datetime.now(timezone.utc))
    _serve(monkeypatch, rec)
    _block(monkeypatch, blocked=False)
    monkeypatch.setitem(commands.HANDLERS, "basis_run", lambda a, **k: (_fig("LIVE"), None, "live"))
    fig, _, text = commands.run_command("BTC", "/basis_run")
    assert fig.layout.title.text == "LIVE" and text == "live"


def test_stale_relay_is_not_served_and_the_tile_says_why(monkeypatch):
    rec = cmd_relay.build("BTC", handlers=_handlers(), now=datetime.now(timezone.utc) - timedelta(hours=7))
    _serve(monkeypatch, rec)
    _block(monkeypatch)
    monkeypatch.setattr(deribit, "diagnostics", lambda: "last call: HTTP 403 · Cloudflare challenge")
    monkeypatch.setitem(commands.HANDLERS, "basis_run", lambda a, **k: (None, None, "No basis data available."))
    fig, df, text = commands.run_command("BTC", "/basis_run")
    assert fig is None
    assert "HTTP 403" in text and "newest relay result is from" in text


def test_relay_file_with_unknown_format_or_404_is_ignored():
    class R:
        def __init__(self, code, body):
            self.status_code, self._body, self.text = code, body, json.dumps(body)

        def json(self):
            return self._body
    assert cmd_relay._fetch("BTC", get=lambda url: R(200, {"version": 999})) is None
    assert cmd_relay._fetch("BTC", get=lambda url: R(404, {})) is None
    assert "404" in cmd_relay.last_error("BTC")
    assert cmd_relay._fetch("BTC", get=lambda url: R(200, {"version": cmd_relay.FORMAT_VERSION}))


def test_write_puts_the_file_in_every_dir_and_keeps_good_results(tmp_path):
    a, b = tmp_path / "cand", tmp_path / "pub"
    st = cmd_relay.write(["BTC"], [a, b], handlers=_handlers(), now=NOW)
    assert "4/5 live" in st["BTC"]
    for d in (a, b):
        rec = json.loads((d / "relay_BTC.json").read_text())
        assert rec["version"] == cmd_relay.FORMAT_VERSION


def test_recorder_writes_relay_into_the_published_worktree(monkeypatch, tmp_path):
    import record_snapshot as rs
    monkeypatch.setenv("PUB", str(tmp_path / "pub"))
    dirs = rs.relay_dirs()
    assert dirs[-1] == tmp_path / "pub" / "data" / "snapshots"
    monkeypatch.delenv("PUB")
    assert len(rs.relay_dirs()) == 1


def test_recorder_installs_plotly_only_when_missing():
    import record_snapshot as rs
    ran = []
    assert rs.ensure_packages((("json", "json"),), run=lambda *a, **k: ran.append(a)) == []
    assert not ran
    out = rs.ensure_packages((("no_such_mod_xyz", "no-such-mod-xyz"),), run=lambda *a, **k: ran.append(a))
    assert out == ["no-such-mod-xyz"] and ran
