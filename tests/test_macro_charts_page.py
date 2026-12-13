"""MCM Macro Charts: the combined page (30 Nov 2026) and the charts added with it."""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lib import blast, eco_more, eco_more_charts, macro_vitals as mv

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "pages" / "13_MCM_Macro_Charts.py"


def test_old_pages_are_gone_and_sections_exist():
    for old in ("13_Ecoinometrics_Charts.py", "15_10x_Research.py", "17_Macro_Vitals.py", "16_Daily_Shot.py"):
        assert not (ROOT / "pages" / old).exists(), old
    src = PAGE.read_text(encoding="utf-8")
    ast.parse(src)
    for script in ("macro_vitals.py", "daily_shot.py", "ecoinometrics.py", "btc_onchain.py", "tenx.py"):
        assert (ROOT / "page_sections" / script).is_file()
        assert f'"{script}"' in src
        sec = (ROOT / "page_sections" / script).read_text(encoding="utf-8")
        assert "st.set_page_config(" not in sec, script      # only the combined page sets it
    # Macro Vitals first: it draws from the committed CSV at once (fast first chart).
    assert (src.index('"macro_vitals.py"') < src.index('"daily_shot.py"') < src.index('"ecoinometrics.py"')
            < src.index('"btc_onchain.py"') < src.index('"tenx.py"'))
    assert not list((ROOT / "pages").glob("*Daily_Shot*"))   # one macro page only
    assert src.count("st.set_page_config(") == 1


def test_no_reference_to_removed_pages():
    pat = re.compile(r"13_Ecoinometrics_Charts|15_10x_Research|17_Macro_Vitals|16_Daily_Shot")
    paths = list(ROOT.glob("*.py"))
    for folder in ("lib", "pages", "page_sections", "tools", "scripts"):
        paths += list((ROOT / folder).glob("*.py"))
    for path in paths:
        assert not pat.search(path.read_text(encoding="utf-8")), path


def test_blast_eco_step_targets_combined_page():
    assert blast.PAGES["eco"].path == "pages/13_MCM_Macro_Charts.py"
    assert (ROOT / blast.PAGES["eco"].path).is_file()
    shorts = {it.short for it in blast.ITEMS if it.page == "eco"}
    assert "inflation" not in shorts and "etf_backtest" in shorts


def test_widget_keys_do_not_collide_across_sections():
    keys = []
    for script in ("macro_vitals.py", "daily_shot.py", "ecoinometrics.py", "btc_onchain.py", "tenx.py"):
        keys += re.findall(r'key="([^"]+)"', (ROOT / "page_sections" / script).read_text(encoding="utf-8"))
    assert len(keys) == len(set(keys))


def test_inflation_duplicate_lives_only_in_macro_vitals():
    assert {"cpi", "yields"} <= {c.key for c in mv.CHARTS}
    from lib import ecoinometrics as eco
    assert "CPIAUCSL" not in eco.FRED_SERIES and "DGS10" not in eco.FRED_SERIES
    assert not (ROOT / "data" / "fred_CPIAUCSL.csv").exists()
    assert not (ROOT / "data" / "fred_DGS10.csv").exists()


def test_pce_chart_has_core_services_and_csv_column():
    pce = next(c for c in mv.CHARTS if c.key == "pce")
    assert "IA001260M" in pce.ids
    head = (ROOT / "data" / mv.FRED_CSV).read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "IA001260M" in head


def test_backtest_as_of_steps_back_early_in_month():
    assert eco_more.backtest_as_of(pd.bdate_range("2026-09-01", "2026-11-27")) == pd.Timestamp("2026-10-30")
    # only 2 sessions into December: still compare November against end-October
    assert eco_more.backtest_as_of(pd.bdate_range("2026-09-01", "2026-12-02")) == pd.Timestamp("2026-10-30")


def _flows(n=330, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-11-27", periods=n)
    return pd.DataFrame({"date": dates, "flow": rng.normal(-200, 1500, n)})


def test_flow_scenario_backtest_has_no_lookahead():
    f = _flows()
    bt = eco_more.flow_scenario_backtest(f, n_paths=500)
    assert bt.as_of == pd.Timestamp("2026-10-30")
    assert bt.scenarios.fit_to == bt.as_of
    assert bt.scenarios.actual["date"].max() == bt.as_of
    assert (bt.after["date"] > bt.as_of).all() and len(bt.after) == 20
    g = f.copy()
    g.loc[g["date"] > bt.as_of, "flow"] = -50_000     # flows after the fit date must not move the fit
    bt2 = eco_more.flow_scenario_backtest(g, n_paths=500)
    assert bt2.scenarios.finals == bt.scenarios.finals
    assert bt2.closest == "downside" and bt2.gaps["downside"] < 0
    roll = f.set_index("date")["flow"].rolling(30).sum()
    assert np.isclose(bt.after["roll"].iloc[-1], roll.iloc[-1])


def test_backtest_figure_says_where_actual_sits():
    g = _flows()
    g.loc[g["date"] > "2026-10-30", "flow"] = -50_000
    fig = eco_more_charts.figure_flow_scenario_backtest(eco_more.flow_scenario_backtest(g, n_paths=500))
    texts = " ".join(a.text or "" for a in fig.layout.annotations) + str(fig.layout.title.text)
    assert "Month-Start Scenarios" in texts and "below even the downside band" in texts
    assert any(t.name and t.name.startswith("Actual since") for t in fig.data)


def _fred_sig(series, transform=None):
    return frozenset((sid, transform or "level") for sid, _ in series)


def test_daily_shot_has_no_duplicates_of_other_parts():
    """No Daily Shot chart repeats a Macro Vitals series + transform (Sean, 30 Nov 2026)."""
    from lib import dailyshot as ds
    keys = {c.key for c in ds.CHARTS}
    assert not keys & set(ds.DUPLICATES), keys & set(ds.DUPLICATES)
    assert len(ds.DUPLICATES) == 16
    mv_sigs = []
    for c in mv.CHARTS:
        t = "yoy" if c.kind == "yoy" else ("diff" if c.args.get("mode") == "diff" else "level")
        mv_sigs.append({(i, t) for i in c.ids})
    for c in ds.CHARTS:
        if c.kind != "fred":
            continue
        sig = _fred_sig(c.args["series"], c.args.get("transform"))
        # every series of this chart (same transform) already drawn on one Macro Vitals chart
        # is a duplicate; a pairing Macro Vitals never draws together (Fed target vs 2-year) is kept
        assert not any(sig <= m for m in mv_sigs), (c.key, sorted(sig))
    # Bitcoin vs 200-day average, BTC-Nasdaq correlation and the Treasury curve live in Ecoinometrics
    kinds = {c.kind for c in ds.CHARTS}
    assert not kinds & {"curve", "yields", "yspread", "corr"}
    assert not any(c.args.get("syms") == [("BTC-USD", "Bitcoin")] for c in ds.CHARTS)


def test_breakevens_carry_the_10_year_and_csv_column():
    be = next(c for c in mv.CHARTS if c.key == "breakevens")
    assert be.ids == ("T5YIE", "T10YIE", "T5YIFR")
    head = (ROOT / "data" / mv.FRED_CSV).read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "T10YIE" in head

