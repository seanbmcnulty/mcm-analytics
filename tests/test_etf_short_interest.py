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
    assert last["total"] == pytest.approx(sum(last[t] for t in si.TICKERS))
    assert last["ibit_share"] == pytest.approx(last["IBIT"] / last["total"])
    assert w["complete"].all()


def test_figures_build_in_eco_style_with_latest_values():
    df = si.read_csv()
    fig, sub = sic.figure_ibit_short_interest(df)
    assert "Short Interest in" in fig.layout.title.text and "IBIT" in fig.layout.title.text
    assert "30 Nov 2026" in sub and "51.3 million IBIT shares" in sub
    names = [t.name for t in fig.data]
    assert "IBIT short interest (US$)" in names and "Days to cover (right)" in names
    fig2, sub2 = sic.figure_all_etf_short_interest(df)
    assert "Short Interest Across" in fig2.layout.title.text
    assert "IBIT alone held" in sub2 and "11 US spot Bitcoin ETFs" in sub2
    assert fig2.layout.barmode == "stack"
    assert {t.name for t in fig2.data} >= {"IBIT", "FBTC", "GBTC", "BITB", "ARKB", "BTC", "IBIT share of the total"}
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
    assert sum("short interest" in t for t in eco_titles) == 2
    assert not any("short interest" in t for t, p in seen.items() if p != "17_Ecoinometrics.py")
