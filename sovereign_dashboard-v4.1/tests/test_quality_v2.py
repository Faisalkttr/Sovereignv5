import numpy as np
import pandas as pd

from engines import quality_engine as qe

COLS = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])


def df(rows):
    return pd.DataFrame(rows, index=list(rows), columns=COLS) if False else pd.DataFrame(
        list(rows.values()), index=list(rows.keys()), columns=COLS)


def full_metrics(**kw):
    m = dict(roic=0.25, gross_margin=0.6, fcf_margin=0.25, net_debt_to_ebitda=0.0,
             dilution_rate=-0.01, dilution_multi_year=-0.01, roic_median=0.25, fcf_margin_median=0.25,
             fcf_positive_share=1.0, gross_margin_median=0.6, gross_margin_stdev=0.01, leverage_trend=-1.5,
             _ebitda_state="positive", _net_debt=-10.0, years_used=4)
    m.update(kw)
    return m


def test_full_data_strong_company_is_high_confidence_and_fortress():
    r = qe.compute_quality_score("XYZ", full_metrics())
    assert r["quality_score"] >= 95 and r["confidence_label"] == "High"
    assert r["classification"].startswith("🟢") and np.isnan(r["deployment_cap"])
    assert r["profile"] == "standard"


def test_thin_data_no_longer_masquerades_as_a_clean_100():
    """Company A (3 metrics, all perfect) vs Company B (all metrics, strong): A must carry low confidence and a cap."""
    thin = {"roic": 0.30, "gross_margin": 0.7, "fcf_margin": 0.3}
    a = qe.compute_quality_score("A", thin)
    b = qe.compute_quality_score("B", full_metrics(roic=0.22, fcf_margin=0.18))
    assert a["quality_score"] == 100 and a["data_confidence"] < 0.5
    assert a["confidence_label"] == "Insufficient" and a["classification"] == "⚪ Insufficient Data"
    assert a["deployment_cap"] == 0.0
    assert b["confidence_label"] == "High" and b["deployment_cap"] != b["deployment_cap"]


def test_confidence_band_edges():
    assert qe._confidence_label(0.95) == "High" and qe._confidence_label(0.80) == "Moderate"
    assert qe._confidence_label(0.60) == "Low" and qe._confidence_label(0.30) == "Insufficient"


def test_negative_ebitda_vs_missing_ebitda():
    base = dict(net_debt_to_ebitda=np.nan)
    levered = qe.compute_quality_score("X", full_metrics(_ebitda_state="non_positive", _net_debt=50.0, **base))
    netcash = qe.compute_quality_score("X", full_metrics(_ebitda_state="non_positive", _net_debt=-50.0, **base))
    missing = qe.compute_quality_score("X", full_metrics(_ebitda_state="unavailable", **base))
    assert levered["component_scores"]["net_debt_to_ebitda"] == 0.0
    assert netcash["component_scores"]["net_debt_to_ebitda"] == 40.0
    assert np.isnan(missing["component_scores"]["net_debt_to_ebitda"])
    assert missing["data_confidence"] < levered["data_confidence"]  # missing costs confidence, negative does not


def test_cap_precedence_most_restrictive_wins():
    assert qe.compute_deployment_cap(60, "High")[0] != qe.compute_deployment_cap(60, "High")[0]  # nan = no cap
    assert qe.compute_deployment_cap(45, "High")[0] == 0.75
    assert qe.compute_deployment_cap(20, "High")[0] == 0.50
    assert qe.compute_deployment_cap(45, "Low")[0] == 0.50
    assert qe.compute_deployment_cap(90, "Insufficient")[0] == 0.0
    cap, reasons = qe.compute_deployment_cap(20, "Insufficient")
    assert cap == 0.0 and len(reasons) == 2


def test_profile_routing():
    assert qe.resolve_profile("FNV") == "royalty"
    assert qe.resolve_profile("JPM", "Financial Services", "Banks - Diversified") == "financial"
    assert qe.resolve_profile("O", "Real Estate", "REIT - Retail") == "reit"
    assert qe.resolve_profile("NEE", "Utilities", "Utilities - Regulated Electric") == "utility"
    assert qe.resolve_profile("NVDA", "Technology", "Semiconductors") == "semiconductor"
    assert qe.resolve_profile("AAPL", "Technology", "Consumer Electronics") == "standard"


def test_bank_scored_on_roe_roa_not_leverage_and_flagged_for_review():
    m = dict(roe=0.14, roe_median=0.13, roa=0.011, equity_ratio=0.09, dilution_multi_year=0.0,
             dilution_rate=0.0, net_debt_to_ebitda=9.9, _sector="Financial Services",
             _industry="Banks - Regional", years_used=4)
    r = qe.compute_quality_score("BNK", m)
    assert r["profile"] == "financial" and r["manual_review"] is True
    assert "net_debt_to_ebitda" not in r["component_scores"] or r["component_scores"].get("roic") is None
    assert r["quality_score"] > 60 and r["confidence_label"] == "High"
    assert any("Manual review" in x for x in r["cap_reasons"])
    assert np.isnan(r["deployment_cap"])  # manual review is a flag, not a numeric cap


def test_reit_and_utility_use_relaxed_leverage():
    m = full_metrics(net_debt_to_ebitda=5.0)
    std = qe.compute_quality_score("Z", m, profile="standard")["component_scores"]["net_debt_to_ebitda"]
    util = qe.compute_quality_score("Z", m, profile="utility")["component_scores"]["net_debt_to_ebitda"]
    reit = qe.compute_quality_score("Z", dict(m, ocf_margin=0.5, ocf_margin_median=0.5), profile="reit")
    assert util > std
    assert reit["component_scores"]["net_debt_to_ebitda"] == 80.0


def test_semiconductor_weights_durability_more():
    m = full_metrics(roic=0.05, roic_median=0.30, fcf_margin_median=0.3, fcf_positive_share=1.0)
    std = qe.compute_quality_score("S", m, profile="standard")["quality_score"]
    semi = qe.compute_quality_score("S", m, profile="semiconductor")["quality_score"]
    assert semi != std


def test_multi_year_extraction_median_and_positive_years():
    inc = df({"Total Revenue": [1000, 900, 800, 700], "Gross Profit": [600, 540, 480, 350],
              "EBIT": [250, 200, 150, 60], "Tax Provision": [50, 40, 30, 10], "Pretax Income": [250, 200, 150, 60],
              "Net Income": [200, 160, 120, 50]})
    bal = df({"Total Debt": [100, 100, 100, 100], "Stockholders Equity": [900, 800, 700, 600],
              "Cash And Cash Equivalents": [200, 150, 100, 50], "Total Assets": [1500, 1400, 1300, 1200]})
    cf = df({"Operating Cash Flow": [300, 250, 200, 80], "Capital Expenditure": [-50, -50, -50, -100],
             "Depreciation And Amortization": [40, 40, 40, 40]})
    out = qe._multi_year_metrics(inc, bal, cf)
    assert out["years_used"] == 4
    assert abs(out["fcf_margin_median"] - np.median([0.25, 200 / 900, 150 / 800, -20 / 700])) < 1e-9
    assert abs(out["fcf_positive_share"] - 0.75) < 1e-9
    assert abs(out["gross_margin_stdev"] - np.std([0.6, 0.6, 0.6, 0.5])) < 1e-9
    assert out["roe"] == 200 / 900


def test_multi_year_dilution_annualised_over_window():
    inc = df({"Diluted Average Shares": [133.1, 121, 110, 100]})
    rate, n = qe._multi_year_dilution((inc,), qe._SHARE_ROWS_INCOME)
    assert n == 4 and abs(rate - 0.10) < 1e-3


def test_v1_keys_still_present():
    r = qe.compute_quality_score("AAPL", full_metrics())
    for k in ("quality_score", "classification", "component_scores", "available_weight", "sector_caveat",
              "deployment_cap", "cap_reasons", "data_confidence", "strength_score", "durability_score",
              "discipline_score", "profile", "manual_review", "years_used"):
        assert k in r


def test_quality_page_renders_v2_result(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    metrics = full_metrics(_sector="Financial Services", _industry="Banks - Regional", roe=0.14, roe_median=0.13,
                           roa=0.011, equity_ratio=0.09, _series={"roic": {2025: 0.2, 2024: 0.1}},
                           _dilution_source="income statement")
    monkeypatch.setattr(qe, "get_quality_data", lambda t: (metrics, None))
    page = str(Path(__file__).resolve().parent.parent / "pages" / "4_Quality_Engine.py")
    at = AppTest.from_file(page, default_timeout=60)
    at.run()
    at.sidebar.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Financial Strength" in m.label for m in at.metric)


def test_financial_sector_operating_businesses_use_standard_profile():
    from engines import quality_engine as qe
    for t in ("FDS", "RIOT", "3350.T", "riot"):
        assert qe.resolve_profile(t, "Financial Services", "Capital Markets") == "standard"
    assert qe.resolve_profile("JPM", "Financial Services", "Banks - Diversified") == "financial"
    assert qe.resolve_profile("FNV", "Basic Materials", "Gold") == "royalty"
