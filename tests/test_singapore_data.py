"""Parsers for the Singapore sources (SingStat merchandise trade, MAS SGS 10-year yield)."""
import pandas as pd

from lib import singapore_data as sg


def test_parse_singstat_trade_keys_and_units():
    payload = {"Data": {"row": [{"columns": [{"key": "2026 Sep", "value": "94419416"},
                                             {"key": "2026 Oct", "value": "109178640"},
                                             {"key": "2026 Nov", "value": "na"}]}]}}
    s = sg.parse_singstat_trade(payload)
    assert list(s.index) == [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
    assert s.iloc[-1] == 109178.64                      # thousand S$ -> million S$


def test_parse_mas_monthly_year_carried_and_footnotes_ignored():
    text = ("SGS Prices and Yields\n\nJan 2025 to Dec 2026 (Monthly)\n\n,,Average 10-Year Bond Yield\n"
            "2025,Nov,2.12\n,Dec,2.22\n2026,Jan,2.07\n,Nov,2.17\n\n\"* Yield is quoted as % p.a.\"\n")
    s = sg.parse_mas_monthly(text)
    assert list(s.index) == [pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-01"), pd.Timestamp("2026-01-01"),
                             pd.Timestamp("2026-11-01")]
    assert s.iloc[-1] == 2.17


def test_to_usd_divides_by_sgd_per_usd_and_drops_missing_fx():
    idx = pd.date_range("2026-01-01", periods=3, freq="MS")
    sgd = pd.Series([128.0, 130.0, 127.0], index=idx)
    fx = pd.Series([1.28, 1.30], index=idx[:2])
    usd = sg.to_usd(sgd, fx)
    assert list(usd.round(6)) == [100.0, 100.0] and len(usd) == 2
