"""Expiry-axis labels must stay unique when two expiries share a day and month.

Deribit lists both 31DEC26 and 31DEC27. A year-less ``%d-%b`` label collapses
them onto one categorical x position, and Plotly draws each line back from
the last expiry to the earlier ``31-Dec``.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from lib import cmd_vol, history, surface


# Listed BTC expiries on 28 Dec 2026, as days to expiry.
# Charts date expiries from the UTC day, which can still be 27 Dec while it is
# already 28 Dec in Singapore.
_NOW = datetime.now(timezone.utc)
_TODAY = _NOW.date()
_EXPIRIES = [
    date(2026, 12, 28), date(2026, 12, 29), date(2026, 12, 30), date(2026, 12, 31),
    date(2027, 1, 1), date(2027, 1, 8), date(2027, 1, 15), date(2027, 1, 29),
    date(2027, 2, 26), date(2027, 3, 26), date(2027, 6, 25), date(2027, 9, 24),
    date(2027, 12, 31),
]
_DTES = [(d - _TODAY).days for d in _EXPIRIES]


def test_colliding_day_month_gets_a_year_and_stays_unique():
    labels = surface.expiry_axis_labels(_EXPIRIES)
    assert len(labels) == len(set(labels)), labels
    assert labels[3] == "31-Dec-26"
    assert labels[-1] == "31-Dec-27"
    # Non-colliding expiries keep the short label.
    assert labels[0] == "28-Dec"
    assert labels[-2] == "24-Sep"


def test_no_collision_keeps_short_labels():
    dates = [date(2026, 12, 28), date(2027, 1, 1), date(2027, 9, 24)]
    assert surface.expiry_axis_labels(dates) == ["28-Dec", "01-Jan", "24-Sep"]


def _live():
    return {float(d): 0.55 + i * 0.001 for i, d in enumerate(_DTES)}


def _render_term_charts():
    live = _live()
    vols = {k: dict(live) for k in
            ("atm", "call10", "put10", "call25", "put25", "call35", "put35")}
    vols["put25"] = {d: v + 0.02 for d, v in live.items()}
    vols["put10"] = {d: v + 0.04 for d, v in live.items()}

    def surface_history(*_a, **_k):
        return None, True, "none"

    def expiry_snapshot_near(*_a, **_k):
        return None

    with patch.object(cmd_vol, "_now", lambda: _NOW), \
         patch.object(surface, "listed_expiries", lambda a: list(_DTES)), \
         patch.object(surface, "iv_by_dte_for_delta", lambda a, k: dict(live)), \
         patch.object(surface, "option_vols_by_dte", lambda a: vols), \
         patch.object(history, "surface_history", surface_history), \
         patch.object(history, "expiry_snapshot_near", expiry_snapshot_near):
        vol, _, vt = cmd_vol.cmd_vol_term_structure("BTC")
        skew, _, st = cmd_vol.cmd_skew_term_structure("BTC")
        fly, _, ft = cmd_vol.cmd_butterfly_term_structure("BTC")
        fwd, _, fwt = cmd_vol.cmd_forward_vols("BTC")
        carry, _, ct = cmd_vol.cmd_forward_vol_steepness("BTC")
    return {"vol": (vol, vt), "skew": (skew, st), "butterfly": (fly, ft),
            "forward": (fwd, fwt), "carry": (carry, ct)}


def test_term_structure_charts_do_not_loop_back_on_repeated_expiry_labels():
    charts = _render_term_charts()
    for name in ("vol", "skew", "butterfly", "forward"):
        fig, text = charts[name]
        assert fig is not None, (name, text)
        for tr in fig.data:
            xs = [str(x) for x in tr.x]
            if len(xs) < 2:
                continue
            assert len(xs) == len(set(xs)), (name, tr.name, xs)
            assert "31-Dec-26" in xs and "31-Dec-27" in xs, (name, tr.name, xs)
            assert xs.index("31-Dec-26") < xs.index("24-Sep") < xs.index("31-Dec-27"), (
                name, tr.name, xs)


def test_carry_pairs_distinguish_the_two_december_expiries():
    fig, text = _render_term_charts()["carry"]
    assert fig is not None, text
    labels = [str(x) for x in fig.data[0].x]
    assert len(labels) == len(set(labels)), labels
    assert any("31-Dec-27" in l for l in labels), labels
    assert not any(l.endswith("→31-Dec") for l in labels), labels
