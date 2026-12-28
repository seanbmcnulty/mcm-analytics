"""Spot Bitcoin ETF short interest on the Ecoinometrics page (lib/etf_short_interest.py,
lib/etf_short_interest_charts.py, data/btc_etf_short_interest.csv). Every HTTP call is a stub."""
import json
from pathlib import Path

import pandas as pd
import pytest

from lib import etf_short_interest as si
from lib import etf_short_interest_charts as sic

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("test tried a real HTTP request")
    monkeypatch.setattr(si.requests, "post", boom)
    monkeypatch.setattr(si.requests, "get", boom)


def _row(sym, name, date, cur, prev=0, dtc=1.0, adv=1000):
    return {"symbolCode": sym, "issueName": name, "settlementDate": date, "currentShortPositionQuantity": cur,
            "previousShortPositionQuantity": prev, "daysToCoverQuantity": dtc, "averageDailyVolumeQuantity": adv}


def test_parse_finra_drops_reused_tickers_and_pre_launch_rows():
    payload = [
        _row("IBIT", "ETF Series Solutions Defiance", "2023-04-28", 449),
        _row("IBIT", "iShares Bitcoin Trust", "2024-01-31", 936561),
        _row("IBIT", "iShares Bitcoin Trust ETF Shar", "2026-11-30", 51303332, 35376662, 1.0),
        _row("FBTC", "Fidelity Wise Origin Bitcoin F", "2026-11-30", 1),
    ]
    d = si.parse_finra(payload, "IBIT")
    assert list(d["settlement_date"].dt.strftime("%Y-%m-%d")) == ["2024-01-31", "2026-11-30"]
    assert d["shares_short"].tolist() == [936561, 51303332]
    assert d["prev_shares_short"].iloc[-1] == 35376662
    btc = si.parse_finra([_row("BTC", "ClearShares Piton Intermediate", "2021-04-30", 5),
                          _row("BTC", "Grayscale Bitcoin Mini Trust E", "2024-07-31", 773225)], "BTC")
    assert btc["shares_short"].tolist() == [773225]
    gbtc = si.parse_finra([_row("GBTC", "Grayscale Bitcoin Trust (BTC)", "2023-12-29", 10),
                           _row("GBTC", "Grayscale Bitcoin Trust (BTC)", "2024-01-12", 2588808)], "GBTC")
    assert len(gbtc) == 1


def test_parse_finra_rejects_error_payload():
    with pytest.raises(ValueError):
        si.parse_finra({"statusCode": 400}, "IBIT")


def test_fetch_finra_posts_symbol_filter():
    seen = {}

    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return [_row("IBIT", "iShares Bitcoin Trust", "2024-01-31", 936561)]

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, body=json)
        return R()

    d = si.fetch_finra("IBIT", post=post)
    assert seen["url"] == si.FINRA_URL and "consolidatedShortInterest" in seen["url"]
    assert seen["body"]["compareFilters"][0]["fieldValue"] == "IBIT"
    assert len(d) == 1


def _yahoo(ts, closes, splits=None):
    return {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": ts,
                                  "indicators": {"quote": [{"close": closes}]},
                                  "events": {"splits": splits or {}}}]}}


def test_yahoo_split_adjustment_is_undone_for_usd_value():
    # HODL 4-for-1 on 14 Feb 2025: Yahoo shows ~27 both sides; as traded it was ~110 before.
    ts = [int(pd.Timestamp(d, tz="America/New_York").timestamp()) + 14 * 3600
          for d in ("2025-01-31", "2025-02-13", "2025-02-14", "2025-02-18")]
    px, splits = si.parse_yahoo(_yahoo(ts, [28.705, 27.237, 27.55, 26.64],
                                       {"1": {"date": int(pd.Timestamp("2025-02-14 14:30", tz="UTC").timestamp()),
                                              "numerator": 4, "denominator": 1}}), "HODL")
    assert splits == [(pd.Timestamp("2025-02-14"), 4.0)]
    at = si.as_traded(px, splits)
    assert at.loc["2025-01-31"] == pytest.approx(28.705 * 4)
    assert at.loc["2025-02-14"] == pytest.approx(27.55)
    # reverse split 1-for-5 (BTC mini, Nov 2024): pre-split as-traded price is a fifth of the adjusted one
    rev = si.as_traded(px, [(pd.Timestamp("2025-02-14"), 0.2)])
    assert rev.loc["2025-01-31"] == pytest.approx(28.705 * 0.2)


def test_usd_short_interest_uses_close_on_or_before_settlement():
    px = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-02"]))
    frame = pd.DataFrame({"settlement_date": pd.to_datetime(["2024-01-31", "2024-02-04", "2024-03-15"]),
                          "ticker": "IBIT", "shares_short": [100, 200, 300], "prev_shares_short": [0, 100, 200],
                          "avg_daily_volume": 1, "days_to_cover": 1.0})
    out = si.add_prices(frame, {"IBIT": px})
    assert out["close"].iloc[0] == 11.0 and out["usd_short"].iloc[0] == 1100
    assert out["close"].iloc[1] == 12.0 and out["close_date"].iloc[1] == pd.Timestamp("2024-02-02")
    assert pd.isna(out["usd_short"].iloc[2])          # no close within a week: left blank, never invented


def test_committed_csv_loads_and_is_consistent():
    df = si.read_csv()
    assert df is not None and len(df) > 700
    assert set(df["ticker"]) == set(si.TICKERS)
    assert df["settlement_date"].min() >= pd.Timestamp("2024-01-11")
    assert df["settlement_date"].max() >= pd.Timestamp("2026-11-30")
    ok = df.dropna(subset=["close"])
    assert ((ok["usd_short"] - ok["shares_short"] * ok["close"]).abs() <= 1e-4 * ok["usd_short"] + 1).all()   # CSV keeps 6 significant digits
    assert not df.duplicated(["settlement_date", "ticker"]).any()
    ib = si.ibit_view(df)
    assert ib.index.max() == df["settlement_date"].max()
    # IBIT has had no split, so its stored close is the plain close
    assert 20 < ib["close"].iloc[-1] < 80


def test_merge_prefers_live_and_keeps_csv_close_when_live_price_missing():
    csv = si.read_csv()
    live = csv.tail(11).copy()
    live["shares_short"] = live["shares_short"] + 1
    live["close"] = float("nan")
    new = live.iloc[[0]].copy()
    new["settlement_date"] = csv["settlement_date"].max() + pd.Timedelta(days=15)
    new["close"] = 30.0
    m = si.merge(csv, pd.concat([live, new]))
    last_csv = csv["settlement_date"].max()
    row = m[(m["settlement_date"] == last_csv) & (m["ticker"] == "IBIT")].iloc[0]
    old = csv[(csv["settlement_date"] == last_csv) & (csv["ticker"] == "IBIT")].iloc[0]
    assert row["shares_short"] == old["shares_short"] + 1
    assert row["close"] == pytest.approx(old["close"])
    assert row["usd_short"] == pytest.approx(row["shares_short"] * old["close"])
    assert m["settlement_date"].max() > last_csv
    assert si.merge(csv, None).equals(csv.reset_index(drop=True))
    assert si.merge(None, None) is None


def test_usd_panel_total_and_ibit_share():
    df = si.read_csv()
    w = si.usd_panel(df)
    last = w.iloc[-1]
    assert last["total"] == pytest.approx(sum(float(last[t]) for t in si.TICKERS if pd.notna(last[t])))
    assert last["ibit_share"] == pytest.approx(last["IBIT"] / last["total"])
    assert w.iloc[:-1]["complete"].all()  # all prior settlements have every ETF; newest FINRA release may lag one ticker


def test_figures_build_in_eco_style_with_latest_values():
    df = si.read_csv()
    fig, sub = sic.figure_ibit_short_interest(df, si.read_float_inputs())
    assert "IBIT" in fig.layout.title.text and "short interest" in fig.layout.title.text
    snap = si.ibit_snapshot(df, si.read_float_inputs())
    assert f"{snap['settlement']:%d %b %Y}" in sub and f"{int(round(snap['shares'])):,} IBIT shares" in sub
    assert [t.name for t in fig.data] == ["IBIT shares sold short"]
    fig2, sub2 = sic.figure_all_etf_short_interest(df)
    assert "Short Interest Across" in fig2.layout.title.text
    assert "days of its average daily volume" in sub2 and "11 US spot Bitcoin ETFs" in sub2
    assert fig2.layout.barmode == "stack"
    assert {t.name for t in fig2.data} >= {"IBIT", "FBTC", "GBTC", "BITB", "ARKB", "BTC", "IBIT days to cover"}
    # no bare "$" pairs that Plotly would read as math in visible text
    for f in (fig, fig2):
        for a in f.layout.annotations:
            assert (a.text or "").count("$") < 2
    e1, s1 = sic.figure_ibit_short_interest(None)
    e2, s2 = sic.figure_all_etf_short_interest(pd.DataFrame())
    assert s1 == s2 == "No short-interest data."


def test_page_lists_both_charts_in_bitcoin_etf_section():
    src = (ROOT / "page_sections" / "ecoinometrics.py").read_text(encoding="utf-8")
    sec = src.split("ECO_SECTIONS = [", 1)[1].split("]", 1)[0]
    assert '"ibit_short_interest", "etf_short_interest"' in sec
    assert 'topup("btc_etf_short_interest"' in src


def test_no_duplicate_chart_titles_across_the_six_chart_pages():
    from streamlit.testing.v1 import AppTest
    seen, seen_data = {}, {}
    for page in ("13_Macro_Vitals.py", "16_Daily_Shot.py", "17_Ecoinometrics.py",
                 "18_Bitcoin_On_Chain.py", "19_10x_Research.py", "20_Plan_B.py"):
        at = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        titles = []
        for el in at.get("plotly_chart"):
            spec = json.loads(el.proto.spec)
            t = ((spec.get("layout") or {}).get("title") or {}).get("text") or ""
            titles.append(t.replace("<b>", "").replace("</b>", "").strip().lower())
            data_key = json.dumps(spec.get("data"), sort_keys=True)
            assert data_key not in seen_data or seen_data[data_key] == page, (t, page)
            seen_data[data_key] = page
        titles = [t for t in titles if t]
        for t in titles:
            assert t not in seen, (t, page, seen.get(t))
            seen[t] = page
    eco_titles = [t for t, p in seen.items() if p == "17_Ecoinometrics.py"]
    assert sum("short interest" in t for t in eco_titles) == 2   # IBIT bars + all-ETF stack
    assert not any("short interest" in t for t, p in seen.items() if p != "17_Ecoinometrics.py")


# ------------------------------------------------------------------ IBIT reference chart (23 Dec 2026)
def _ibit_df(rows, base=pd.Timestamp("2026-08-31")):
    """rows: [(settlement date, shares_short, avg_daily_volume)] -> frame in the committed CSV layout."""
    out = []
    for d, sh, adv in rows:
        out.append({"settlement_date": pd.Timestamp(d), "ticker": "IBIT", "shares_short": sh, "prev_shares_short": 0,
                    "avg_daily_volume": adv, "days_to_cover": 1.0, "close": 30.0, "close_date": pd.Timestamp(d),
                    "usd_short": sh * 30.0})
    return pd.DataFrame(out, columns=si.COLUMNS)


REF_FLOAT = pd.DataFrame({"as_of_date": [pd.Timestamp("2026-11-30")], "public_float_shares": [1376360000.0],
                          "source": ["Test float source"]})


def test_nov_30_reference_matches_the_committed_finra_series_and_inputs():
    df = si.read_csv()
    df = df[df["settlement_date"] <= "2026-11-30"].reset_index(drop=True)
    d = df[df["ticker"] == "IBIT"].set_index("settlement_date")
    assert d.loc["2026-11-30", "shares_short"] == 51303332
    assert d.loc["2026-11-13", "shares_short"] == 35376662
    assert d.loc["2026-11-30", "avg_daily_volume"] == 65639466           # FINRA averageDailyVolumeQuantity
    snap = si.ibit_snapshot(df, si.read_float_inputs())
    assert snap["settlement"] == pd.Timestamp("2026-11-30") and snap["prior_date"] == pd.Timestamp("2026-11-13")
    assert snap["change"] * 100 == pytest.approx(45.02, abs=0.005)
    assert snap["float_shares"] == 1376360000 and snap["float_as_of"] == pd.Timestamp("2026-11-30")
    assert round(snap["pct_float"] * 100, 2) == 3.73
    assert round(snap["avg_volume"] / 1e6, 2) == 65.64
    assert round(snap["days_to_cover"], 2) == 0.78 and round(snap["days_to_cover"]) == 1
    assert snap["finra_days_to_cover"] == 1.0
    cards = {lab: (val, det) for lab, val, det in sic.ibit_summary_fields(snap)}
    assert cards["SETTLEMENT DATE"][0] == "30 Nov 2026"
    assert cards["SHARES SOLD SHORT"] == ("51.3M", "+45.0% vs 13 Nov (35.4M)")
    assert cards["PERCENT OF PUBLIC FLOAT"][0] == "3.73%" and "1.376B" in cards["PERCENT OF PUBLIC FLOAT"][1]
    assert cards["DAYS TO COVER"] == ("0.78 days", "at 65.64M average daily volume")


def test_latest_values_recalculate_when_a_newer_settlement_is_appended():
    base = si.read_csv()
    base = base[base["settlement_date"] <= "2026-11-30"].reset_index(drop=True)
    new = _ibit_df([("2026-12-15", 40000000, 50000000)])
    floats = pd.concat([si.read_float_inputs(), pd.DataFrame({
        "as_of_date": [pd.Timestamp("2026-12-15")], "public_float_shares": [1250000000.0], "source": ["Newer float"]})],
        ignore_index=True)
    snap = si.ibit_snapshot(pd.concat([base, new], ignore_index=True), floats)
    assert snap["settlement"] == pd.Timestamp("2026-12-15") and snap["prior_date"] == pd.Timestamp("2026-11-30")
    assert snap["change"] == pytest.approx(40000000 / 51303332 - 1)
    assert snap["pct_float"] == pytest.approx(40000000 / 1250000000) and snap["float_source"] == "Newer float"
    assert snap["days_to_cover"] == pytest.approx(0.8)
    fig, sub = sic.figure_ibit_short_interest(pd.concat([base, new], ignore_index=True), floats)
    assert "dropped" in fig.layout.title.text and "15 Dec" in fig.layout.title.text
    assert "15 Dec 2026" in sub and "3.20% of the public float" in sub and "0.80 days" in sub
    assert "45%" not in fig.layout.title.text and "Nov 30" in list(fig.data[0].x)
    # without the Dec float input the Nov 30 one is 15 days away: still used, and labelled with its own date
    old_float = si.ibit_snapshot(pd.concat([base, new], ignore_index=True), si.read_float_inputs())
    assert old_float["float_as_of"] == pd.Timestamp("2026-11-30") and old_float["pct_float"] == pytest.approx(
        40000000 / 1376360000)


def test_float_input_too_far_from_the_settlement_is_not_used():
    df = _ibit_df([("2026-10-15", 30000000, 40000000), ("2027-02-15", 45000000, 50000000)])
    snap = si.ibit_snapshot(df, REF_FLOAT)
    assert snap["float_shares"] is None and snap["pct_float"] is None
    assert snap["days_to_cover"] == pytest.approx(0.9) and snap["change"] == pytest.approx(0.5)
    fields = {lab: (v, det) for lab, v, det in sic.ibit_summary_fields(snap)}
    assert fields["PERCENT OF PUBLIC FLOAT"][0] == "N/A" and "no float input within 45 days" in fields[
        "PERCENT OF PUBLIC FLOAT"][1]
    assert any("float percentage is N/A" in s for s in sic.ibit_source_lines(snap))


@pytest.mark.parametrize("floats", [None, pd.DataFrame(), "bad"])
def test_missing_float_gives_na_not_a_crash_or_a_hardcoded_number(floats, tmp_path):
    if isinstance(floats, str):
        (tmp_path / si.FLOAT_CSV).write_text("not,a,float,file\n1,2,3,4\n")
        floats = si.read_float_inputs(tmp_path)
        assert floats is None
    df = si.read_csv()
    snap = si.ibit_snapshot(df, floats)
    assert snap["pct_float"] is None and snap["float_shares"] is None
    fig, sub = sic.figure_ibit_short_interest(df, floats)
    assert len(fig.data) == 1 and "public float" not in sub
    assert dict((l, v) for l, v, _ in sic.ibit_summary_fields(snap))["PERCENT OF PUBLIC FLOAT"] == "N/A"
    assert "3.73" not in " ".join(a.text or "" for a in fig.layout.annotations)


@pytest.mark.parametrize("adv", [0, float("nan"), None, -5])
def test_zero_or_missing_average_volume_gives_na_days_to_cover(adv):
    df = _ibit_df([("2026-10-30", 30000000, 40000000), ("2026-11-13", 33000000, adv)])
    snap = si.ibit_snapshot(df, REF_FLOAT)
    assert snap["avg_volume"] is None and snap["days_to_cover"] is None
    fig, sub = sic.figure_ibit_short_interest(df, REF_FLOAT)
    cards = {lab: (v, det) for lab, v, det in sic.ibit_summary_fields(snap)}
    assert cards["DAYS TO COVER"][0] == "N/A" and "days to cover" not in sub
    assert any("days to cover is N/A" in s for s in sic.ibit_source_lines(snap))


def test_single_settlement_has_no_change_and_no_crash():
    df = _ibit_df([("2026-11-30", 51303332, 65639466)])
    snap = si.ibit_snapshot(df, si.read_float_inputs())
    assert snap["prior_date"] is None and snap["change"] is None
    fig, sub = sic.figure_ibit_short_interest(df, si.read_float_inputs())
    assert fig.layout.title.text.count("jumped") == 0 and "short interest" in fig.layout.title.text.lower()
    assert "up " not in sub and "down " not in sub and "3.73%" in sub
    cards = {lab: (v, det) for lab, v, det in sic.ibit_summary_fields(snap)}
    assert cards["SHARES SOLD SHORT"] == ("51.3M", "no prior settlement to compare")
    # zero / NaN prior is also "no change", never a division by zero
    for bad in (0, float("nan")):
        d2 = _ibit_df([("2026-11-13", 1, 1), ("2026-11-30", 51303332, 65639466)])
        d2.loc[0, "shares_short"] = bad
        assert si.ibit_snapshot(d2, REF_FLOAT)["change"] is None


def test_ibit_chart_has_one_bar_per_settlement_with_the_latest_highlighted():
    df = si.read_csv()
    df = df[df["settlement_date"] <= "2026-11-30"].reset_index(drop=True)
    fig, _ = sic.figure_ibit_short_interest(df, si.read_float_inputs())
    bar = fig.data[0]
    assert bar.type == "bar" and len(bar.x) == si.IBIT_BARS == 7
    assert list(bar.x) == ["Aug 31", "Sep 15", "Sep 30", "Oct 15", "Oct 30", "Nov 13", "Nov 30"]
    assert list(bar.text)[:-1] == ["45.9", "38.4", "33.1", "37.0", "23.0", "35.4"] and bar.text[-1] == "<b>51.3</b>"
    colours = list(bar.marker.color)
    assert len(set(colours[:-1])) == 1 and colours[-1] != colours[0] and colours[-1] == sic.TEAL_DEEP
    assert fig.layout.yaxis.title.text == "Shares short (millions)"
    assert "<b>Nov 30</b>" in fig.layout.xaxis.ticktext
    text = " ".join(a.text or "" for a in fig.layout.annotations)
    assert "not an ETF squeeze trigger" in text and "FINRA" in text and "ChartExchange" in text
    assert "daily short-sale volume" in text and "average daily volume" in text
    assert "$" not in text
    # fewer settlements than the window: draws what exists
    short = sic.figure_ibit_short_interest(_ibit_df([("2026-10-30", 3, 9), ("2026-11-13", 4, 9)]), REF_FLOAT)[0]
    assert len(short.data[0].x) == 2


def test_ibit_chart_with_no_data_is_the_empty_figure():
    for bad in (None, pd.DataFrame(columns=si.COLUMNS), _ibit_df([("2026-11-30", 0, 5)])):
        fig, sub = sic.figure_ibit_short_interest(bad, REF_FLOAT)
        assert sub == "No short-interest data." and len(fig.data) == 0
    assert si.ibit_snapshot(None) is None


def test_float_inputs_file_is_dated_and_sourced():
    f = si.read_float_inputs()
    assert f is not None and f["source"].str.len().gt(10).all() and f["as_of_date"].notna().all()
    assert f["public_float_shares"].gt(0).all()


def test_page_reloads_stale_short_interest_modules_after_a_deploy():
    src = (ROOT / "page_sections" / "ecoinometrics.py").read_text(encoding="utf-8")
    assert 'hasattr(etf_si, "read_float_inputs")' in src and "importlib.reload(etf_si_charts)" in src
    import importlib
    # a reload keeps the module object and its API, so the page's existing references stay valid
    assert importlib.reload(si) is si and callable(si.read_float_inputs)
    assert importlib.reload(sic) is sic and callable(sic.ibit_summary_fields)


def test_ibit_layout_cards_notes_and_watermark_do_not_overlap():
    fig, _ = sic.figure_ibit_short_interest(si.read_csv(), si.read_float_inputs())
    h = fig.layout.height
    plot_h = h - fig.layout.margin.t - fig.layout.margin.b

    def px(y):        # paper y -> pixels below the top of the figure
        return fig.layout.margin.t + (1 - y) * plot_h
    anns = {a.text: a for a in fig.layout.annotations}
    mark = anns["MCM Analytics"]
    notes = next(a for a in fig.layout.annotations if (a.text or "").startswith("Short interest: FINRA"))
    n_lines = notes.text.count("<br>") + 1
    assert mark.xanchor == "right" and mark.x == 1.0
    assert px(mark.y) >= px(notes.y) + 12 * n_lines + 8                 # watermark starts below the last source line
    assert px(mark.y) + 24 <= h                                           # and still inside the figure
    assert max(len(line) for line in notes.text.replace("<br>", "\n").splitlines()) <= 62
    # four cards in a 2 x 2 grid, no overlap, every one inside the plot width
    rects = sorted((s for s in fig.layout.shapes if s.type == "rect"), key=lambda s: (-s.y1, s.x0))
    assert len(rects) == 4
    for r in rects:
        assert 0 <= r.x0 < r.x1 <= 1
    assert rects[0].x1 < rects[1].x0 and rects[2].x1 < rects[3].x0         # gap between columns
    assert px(rects[0].y0) < px(rects[2].y1)                               # gap between rows
    assert px(rects[2].y0) < fig.layout.margin.t - 5                       # cards end above the plot
    assert all(len(l) <= 26 for l in sic._wrap_detail("float 1.376B, as of 30 Nov 2026").split("<br>"))
    # the text of every card is still the verified summary
    texts = " ".join(a.text or "" for a in fig.layout.annotations)
    for lab, val, det in sic.ibit_summary_fields(si.ibit_snapshot(si.read_csv(), si.read_float_inputs())):
        assert lab in texts and val in texts
    snap = si.ibit_snapshot(si.read_csv(), si.read_float_inputs())
    assert f"{snap['settlement']:%d %b %Y}" in texts
    assert "not an ETF squeeze trigger" in texts.replace("<br>", " ")


def test_page_reloads_short_interest_modules_only_when_their_files_changed():
    src = (ROOT / "page_sections" / "ecoinometrics.py").read_text(encoding="utf-8")
    assert "freshness.reload_if_changed(etf_si, etf_si_charts)" in src


def test_ibit_days_to_cover_is_shares_over_finra_average_volume_not_floored():
    df = si.read_csv()
    dtc = si.ibit_days_to_cover(df)
    ib = si.ibit_view(df)
    expected = ib["shares_short"] / ib["avg_daily_volume"].where(ib["avg_daily_volume"] > 0)
    pd.testing.assert_series_equal(dtc, expected.rename("ibit_days_to_cover"), check_freq=False)
    # FINRA's published daysToCoverQuantity is floored at 1, so the computed series must go below 1.
    assert (ib["days_to_cover"] >= 1).all()
    assert (dtc < 1).sum() > len(dtc) / 2
    last = dtc.index.max()
    assert dtc.loc[last] == pytest.approx(ib.loc[last, "shares_short"] / ib.loc[last, "avg_daily_volume"])
    w = si.usd_panel(df)
    pd.testing.assert_series_equal(w["ibit_days_to_cover"], dtc.reindex(w.index), check_names=False, check_freq=False)


def test_all_etf_lower_panel_is_ibit_days_to_cover_with_median():
    df = si.read_csv()
    fig, sub = sic.figure_all_etf_short_interest(df)
    names = [t.name for t in fig.data]
    assert "IBIT days to cover" in names and "IBIT share of the total" not in names
    trace = next(t for t in fig.data if t.name == "IBIT days to cover")
    dtc = si.ibit_days_to_cover(df)
    dtc = dtc[dtc.index >= pd.Timestamp("2024-01-31")]
    assert list(trace.y) == pytest.approx(list(dtc))
    notes = " ".join((a.text or "") for a in fig.layout.annotations)
    assert "Lower panel: IBIT days to cover" in notes
    assert "share of the total" not in notes
    assert any((a.text or "").startswith("median ") for a in fig.layout.annotations)
    assert f"{dtc.iloc[-1]:.2f} days" in sub
    assert fig.layout.yaxis2.title.text == "IBIT days to cover"


def test_days_to_cover_missing_or_zero_average_volume_is_nan():
    df = si.read_csv().copy()
    ibit = df.index[df["ticker"] == "IBIT"]
    df.loc[ibit[-1], "avg_daily_volume"] = 0
    df.loc[ibit[-2], "avg_daily_volume"] = float("nan")
    dtc = si.ibit_days_to_cover(df)
    assert pd.isna(dtc.iloc[-1]) and pd.isna(dtc.iloc[-2])
    fig, sub = sic.figure_all_etf_short_interest(df)
    assert "IBIT days to cover" in [t.name for t in fig.data]
