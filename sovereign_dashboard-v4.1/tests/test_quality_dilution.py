import numpy as np
import pandas as pd

from engines import quality_engine as qe

COLS = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])


def frame(label, vals):
    return pd.DataFrame([vals], index=[label], columns=COLS)


class NoHistory:
    def get_shares_full(self, **kw):
        raise RuntimeError("blocked")


def test_normal_two_year_case():
    inc = frame("Diluted Average Shares", [105, 100, 98, 95])
    rate, now, prior, src = qe.get_dilution(NoHistory(), inc, pd.DataFrame())
    assert abs(rate - 0.05) < 1e-9 and src == "income statement"


def test_latest_year_blank_skips_to_next_two_points():
    inc = frame("Diluted Average Shares", [np.nan, 100, 98, 95])
    rate, *_ = qe.get_dilution(NoHistory(), inc, pd.DataFrame())
    assert abs(rate - (100 / 98 - 1)) < 1e-9


def test_two_year_gap_is_annualised():
    inc = frame("Diluted Average Shares", [121, np.nan, 100, np.nan])
    rate, *_ = qe.get_dilution(NoHistory(), inc, pd.DataFrame())
    assert abs(rate - 0.10) < 0.002


def test_falls_back_to_basic_then_balance_sheet():
    inc = frame("Basic Average Shares", [102, 100, np.nan, np.nan])
    assert abs(qe.get_dilution(NoHistory(), inc, pd.DataFrame())[0] - 0.02) < 1e-9
    bal = frame("Ordinary Shares Number", [90, 100, 100, 100])
    rate, _, _, src = qe.get_dilution(NoHistory(), pd.DataFrame(), bal)
    assert abs(rate + 0.10) < 1e-9 and src == "balance sheet"  # buyback -> negative dilution


def test_falls_back_to_share_history():
    class Hist:
        def get_shares_full(self, **kw):
            idx = pd.to_datetime(["2025-01-01", "2025-06-01", "2026-01-01"])
            return pd.Series([100.0, 103.0, 110.0], index=idx)

    rate, now, prior, src = qe.get_dilution(Hist(), pd.DataFrame(), pd.DataFrame())
    assert src == "share history" and abs(rate - 0.10) < 1e-9


def test_unavailable_returns_nan():
    rate, *_, src = qe.get_dilution(NoHistory(), pd.DataFrame(), pd.DataFrame())
    assert np.isnan(rate) and src == "unavailable"


def test_quality_page_renders_with_text_and_nan_raw_components(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    metrics = {"roic": .8, "gross_margin": .5, "fcf_margin": .3, "net_debt_to_ebitda": .3,
               "dilution_rate": np.nan, "_revenue": 4.7e11, "_shares_now": np.nan,
               "_dilution_source": "unavailable", "_share_rows_seen": "no share-count rows returned by Yahoo"}
    monkeypatch.setattr(qe, "get_quality_data", lambda t: (metrics, None))
    page = str(Path(__file__).resolve().parent.parent / "pages" / "4_Quality_Engine.py")
    at = AppTest.from_file(page, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
