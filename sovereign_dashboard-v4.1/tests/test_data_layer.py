import pandas as pd
import pytest
import streamlit as st
import yfinance as yf

import yf_data
from engines import expectations_engine, quality_engine, valuation_engine


def test_one_implementation_across_engines():
    assert valuation_engine._find_revenue_row is yf_data.find_revenue_row
    assert quality_engine._find_revenue_row is yf_data.find_revenue_row
    assert expectations_engine.find_revenue_row is yf_data.find_revenue_row
    assert valuation_engine._safe_get_df is yf_data.get_statement is quality_engine._safe_get_statement
    assert valuation_engine._first_present is yf_data.first_present is quality_engine._first_present


@pytest.mark.parametrize("label", ["Total Revenue", "TotalRevenue", "total_revenues", "Net Sales", "Operating Revenue"])
def test_revenue_row_label_variants(label):
    df = pd.DataFrame({"2025": [100.0, 5.0], "2024": [90.0, 4.0]}, index=[label, "Cost Of Revenue"])
    assert yf_data.find_revenue_row(df) == label


def test_revenue_row_rejects_lone_component_and_picks_largest_total():
    only_component = pd.DataFrame({"2025": [10.0]}, index=["Product Revenue"])
    assert yf_data.find_revenue_row(only_component) is None
    df = pd.DataFrame({"2025": [50.0, 400.0]}, index=["Total Segment Revenue A", "Total Segment Revenue B"])
    assert yf_data.find_revenue_row(df) == "Total Segment Revenue B"


def test_one_ticker_object_per_symbol_until_cleared(monkeypatch):
    made = []
    monkeypatch.setattr(yf, "Ticker", lambda s: made.append(s) or object())
    yf_data.clear_all()
    a, b = yf_data.get_ticker("aapl"), yf_data.get_ticker("AAPL ")
    assert a is b and made == ["AAPL"]
    yf_data.clear_all()
    assert yf_data.get_ticker("AAPL") is not a and len(made) == 2


def test_statement_aliases_and_error_capture():
    class S:
        @property
        def income_stmt(self):
            return pd.DataFrame({"2025": [1.0]}, index=["Total Revenue"])

        @property
        def balance_sheet(self):
            raise RuntimeError("429 Too Many Requests")
    s = S()
    assert not yf_data.get_statement(s, "financials").empty          # falls through to the alias
    errs = {}
    assert yf_data.get_statement(s, "balance_sheet", errs).empty
    assert "429" in errs["balance_sheet"]


def test_clear_all_clears_engine_caches():
    calls = []

    @st.cache_data
    def f(x):
        calls.append(x)
        return x
    f(1); f(1)
    assert calls == [1]
    yf_data.clear_all()
    f(1)
    assert calls == [1, 1]
