"""MCM Macro Charts: split on 17 Dec 2026 into five sidebar pages, one per section
(13 Macro Vitals, 16 Daily Shot, 17 Ecoinometrics, 18 Bitcoin On-Chain, 19 10x Research),
and the charts added to them."""
import ast
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from lib import blast, eco_more, eco_more_charts, macro_vitals as mv

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "pages"
# (page file, section script, heading, URL slug)
MACRO_PAGES = (
    ("13_Macro_Vitals.py", "macro_vitals.py", "🩺 Macro Vitals", "Macro_Vitals"),
    ("16_Daily_Shot.py", "daily_shot.py", "🌍 Daily Shot", "Daily_Shot"),
    ("17_Ecoinometrics.py", "ecoinometrics.py", "📰 Ecoinometrics", "Ecoinometrics"),
    ("18_Bitcoin_On_Chain.py", "btc_onchain.py", "⛓️ Bitcoin On-Chain", "Bitcoin_On_Chain"),
    ("19_10x_Research.py", "tenx.py", "🔟 10x Research", "10x_Research"),
)
SECTIONS = tuple(s for _p, s, _h, _u in MACRO_PAGES)


def test_combined_page_is_gone_and_five_section_pages_exist():
    for old in ("13_MCM_Macro_Charts.py", "13_Ecoinometrics_Charts.py", "15_10x_Research.py",
                "17_Macro_Vitals.py"):
        assert not (PAGES_DIR / old).exists(), old
    for page, script, heading, _slug in MACRO_PAGES:
        src = (PAGES_DIR / page).read_text(encoding="utf-8")
        ast.parse(src)
        assert (ROOT / "page_sections" / script).is_file()
        assert src.count(f'"{script}"') == 1, page
        assert src.count("st.set_page_config(") == 1, page
        assert f'st.title("{heading}")' in src, page
        assert 'layout="wide"' in src and 'initial_sidebar_state="expanded"' in src, page
        # only its own section: no other section script is run from this page
        for other in SECTIONS:
            if other != script:
                assert f'"{other}"' not in src, (page, other)
        sec = (ROOT / "page_sections" / script).read_text(encoding="utf-8")
        assert "st.set_page_config(" not in sec, script      # only the page sets it
    # every other page is untouched in name (their URLs stay the same)
    names = {p.name for p in PAGES_DIR.glob("*.py")}
    assert {"14_VIX_vs_DVOL.py", "15_Base_Effect.py", "12_IBIT.py"} <= names
    assert names == {p for p, *_ in MACRO_PAGES} | (names - {p for p, *_ in MACRO_PAGES})


def test_page_url_slugs():
    from streamlit.source_util import page_icon_and_name
    for page, _script, _heading, slug in MACRO_PAGES:
        assert page_icon_and_name(PAGES_DIR / page)[1] == slug, page


def test_no_reference_to_removed_pages():
    pat = re.compile(r"13_Ecoinometrics_Charts|15_10x_Research|17_Macro_Vitals|13_MCM_Macro_Charts")
    paths = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md"))
    for folder in ("lib", "pages", "page_sections", "tools", "scripts", "tests"):
        paths += list((ROOT / folder).glob("*.py"))
    for path in paths:
        if path.suffix == ".md" or path.name == "test_macro_charts_page.py":
            continue   # docs keep the history; this file asserts the old files are gone
        text = path.read_text(encoding="utf-8")
        assert not pat.search(text), path


def test_blast_eco_step_targets_ecoinometrics_page():
    assert blast.PAGES["eco"].path == "pages/17_Ecoinometrics.py"
    assert (ROOT / blast.PAGES["eco"].path).is_file()
    shorts = {it.short for it in blast.ITEMS if it.page == "eco"}
    assert "inflation" not in shorts and "etf_backtest" in shorts


def test_widget_keys_do_not_collide_across_sections():
    keys = []
    for script in SECTIONS:
        keys += re.findall(r'key="([^"]+)"', (ROOT / "page_sections" / script).read_text(encoding="utf-8"))
    assert len(keys) == len(set(keys))


def _figure_key(spec: str) -> str:
    """Chart identity: the figure without volatile 'as of' timestamps."""
    fig = json.loads(spec)
    title = (fig.get("layout", {}).get("title") or {}).get("text", "")
    return json.dumps({"t": title, "d": fig.get("data")}, sort_keys=True)


def test_each_macro_page_renders_cleanly_and_no_chart_repeats():
    from streamlit.testing.v1 import AppTest
    total = 0
    seen: Counter = Counter()
    buttons = set()
    for page, _script, heading, _slug in MACRO_PAGES:
        charts, buttons_here = [], set()
        at = AppTest.from_file(str(PAGES_DIR / page), default_timeout=600)
        at.run()
        todo = [None]
        sec_key = None
        if page == "13_Macro_Vitals.py":
            sec_key = "mv_section"
            todo += [sec for sec, _charts in mv.sections()[1:]]
        elif page == "16_Daily_Shot.py":
            from lib import dailyshot
            sec_key = "ds_section"
            todo += [sec for sec, _charts in dailyshot.sections()[1:]]
        elif page == "17_Ecoinometrics.py":
            sec_key = "eco_section"
            todo += list(at.segmented_control(key=sec_key).options)[1:]
        for sec in todo:
            if sec is not None:
                at.segmented_control(key=sec_key).set_value(sec).run()
            assert not at.exception, (page, [e.value for e in at.exception])
            errs = [e.value for e in at.error if "could not be drawn" in e.value or "Could not draw" in e.value]
            assert not errs, (page, errs)
            assert [t.value for t in at.title] == [heading], (page, [t.value for t in at.title])
            charts += list(at.get("plotly_chart"))
            buttons_here |= {b.key for b in at.button}
        assert charts or page == "18_Bitcoin_On_Chain.py", page
        total += len(charts)
        seen.update(_figure_key(c.proto.spec) for c in charts)
        buttons |= buttons_here
    assert total >= 150, total          # 152 on the combined page on 17 Dec 2026
    dupes = [k[:120] for k, n in seen.items() if n > 1]
    assert not dupes, dupes
    assert {"mv_refresh", "ds_refresh", "eco_clear_all", "tenx_clear_all"} <= buttons, buttons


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

