import numpy as np
import pandas as pd
import pytest
import yfinance as yf

from engines.expectations_engine import SovereignExpectationsEngine as Eng


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(yf, "Ticker", lambda t: object())
    import yf_data
    yf_data.clear_all()


def frame(rev_growth=0.10, years=5, mcap_mult=10.0, ps_shape=None, source="shared_valuation_dataset", conf="high"):
    idx = pd.date_range("2020-01-01", periods=years * 365, freq="D")
    n = len(idx)
    rev = 100.0 * (1 + rev_growth) ** (np.arange(n) / 365.0)
    # step revenue quarterly so "distinct observations" exist
    rev = pd.Series(rev, index=idx).resample("QS").first().reindex(idx, method="ffill")
    ps = np.full(n, mcap_mult) if ps_shape is None else ps_shape(n)
    df = pd.DataFrame({"Revenue_TTM": rev.values, "Market_Cap": ps * rev.values}, index=idx)
    df["PS_Ratio"] = df["Market_Cap"] / df["Revenue_TTM"]
    df.attrs.update(revenue_cadence="quarterly", market_cap_confidence=conf, market_cap_source=source)
    return df


def engine(monkeypatch, analyst=None, is_core=False):
    e = Eng("TEST", is_core=is_core)
    base = {"forward_revenue": np.nan, "source": "none"} if analyst is None else analyst
    monkeypatch.setattr(e, "fetch_analyst_revenue_estimate", lambda: base)
    return e


def analyst(df, g=0.15, lo=0.05, hi=0.25, n=10):
    cur = df["Revenue_TTM"].iloc[-1]
    return {"forward_revenue": cur * (1 + g), "source": "test", "low": cur * (1 + lo), "high": cur * (1 + hi),
            "n_analysts": n}


def test_core_status_does_not_change_the_calculation(monkeypatch):
    df = frame(ps_shape=lambda n: np.linspace(5, 12, n))
    a = engine(monkeypatch, analyst(df), is_core=True).execute(df)
    b = engine(monkeypatch, analyst(df), is_core=False).execute(df)
    assert a["Expectations Burden Score"] == b["Expectations Burden Score"]
    assert a["Target Multiple Value"] == b["Target Multiple Value"]
    assert a["Core Status Used In Calculation"] is False


def test_historical_pe_percentile_no_longer_drives_burden(monkeypatch):
    """Same explicit terminal multiple, same revenue, same current market cap: a very different P/S HISTORY
    must give the same burden (v2.1 scored the percentile directly)."""
    flat = frame(ps_shape=lambda n: np.full(n, 10.0))
    spike = frame(ps_shape=lambda n: np.r_[np.full(n - 1, 4.0), 10.0])
    a = engine(monkeypatch, analyst(flat)).execute(flat, terminal_ps=6.0)
    b = engine(monkeypatch, analyst(spike)).execute(spike, terminal_ps=6.0)
    assert a["Expectations Burden Score"] == pytest.approx(b["Expectations Burden Score"])


def test_required_cagr_uses_explicit_horizon(monkeypatch):
    df = frame(mcap_mult=12.0)
    for H in (3, 5, 10):
        m = engine(monkeypatch, analyst(df)).execute(df, terminal_ps=6.0, horizon_years=H)
        assert m["Required Revenue CAGR"] == pytest.approx(2.0 ** (1.0 / H) - 1.0)   # 12/6 = 2x revenue needed
        assert m["Horizon Years"] == H


def test_faded_cagr_properties():
    f = Eng.faded_cagr
    assert f(0.10, 0.10, 5) == pytest.approx(0.10)
    assert 0.03 < f(0.20, 0.03, 5) < 0.20
    assert np.isnan(f(np.nan, 0.03, 5)) and f(0.07, 0.03, 1) == 0.07


def test_scenarios_ordered_and_gap_responds(monkeypatch):
    df = frame(mcap_mult=14.0)
    m = engine(monkeypatch, analyst(df)).execute(df, terminal_ps=6.0)
    assert m["Expected CAGR Conservative"] < m["Expected CAGR Base"] < m["Expected CAGR Optimistic"]
    assert m["Execution Gap Conservative"] > m["Execution Gap Base"] > m["Execution Gap Optimistic"]
    cheap = frame(mcap_mult=6.0)
    c = engine(monkeypatch, analyst(cheap)).execute(cheap, terminal_ps=6.0)
    assert c["Expectations Burden Score"] < m["Expectations Burden Score"]


def test_missing_forecast_is_not_zero_growth(monkeypatch):
    # no analyst, and a flat frame with too little history for a trend -> no forward evidence
    idx = pd.date_range("2025-06-01", periods=40)
    df = pd.DataFrame({"Revenue_TTM": 100.0, "Market_Cap": 1000.0}, index=idx)
    df["PS_Ratio"] = 10.0
    df.attrs.update(revenue_cadence="annual", market_cap_confidence="high", market_cap_source="shared_valuation_dataset")
    m = engine(monkeypatch).execute(df)
    assert m["Forward Confidence"] == "None" and np.isnan(m["First-Year Growth Base"])
    assert m["Expectations Confidence"] == "Insufficient" and np.isnan(m["Expectations Burden Score"])
    assert m["Expectations Classification"] == "⚪ Insufficient Evidence" and m["Expectations Cap"] == 0.50


def test_historical_fallback_is_low_confidence_with_volatility_scenarios(monkeypatch):
    df = frame(rev_growth=0.12, mcap_mult=10.0)
    m = engine(monkeypatch).execute(df)
    assert m["Forward Confidence"] == "Low" and not np.isnan(m["First-Year Growth Base"])
    assert any("realised-trend" in n for n in m["Confidence Notes"])
    assert m["Expectations Confidence"] != "High"


def test_catchup_status_no_infinity(monkeypatch):
    df = frame(rev_growth=-0.05, mcap_mult=12.0)
    m = engine(monkeypatch, {"forward_revenue": df["Revenue_TTM"].iloc[-1] * 0.95, "source": "t"}).execute(df, terminal_ps=6.0)
    assert m["Catch-Up Status"] == "NO_POSITIVE_CATCHUP"
    assert np.isnan(m["Constant-Market-Cap Revenue Catch-Up Horizon (Years)"])
    assert not any(isinstance(v, float) and np.isinf(v) for v in m.values())
    ok = frame(mcap_mult=12.0)
    assert engine(monkeypatch, analyst(ok)).execute(ok, terminal_ps=6.0)["Catch-Up Status"] == "OK"
    assert engine(monkeypatch, analyst(ok)).execute(ok, terminal_ps=50.0)["Catch-Up Status"] == "ALREADY_NORMALISED"


def test_own_reconstruction_downgrades_confidence(monkeypatch):
    shared = frame()
    own = frame(source="own_current_shares")
    a = engine(monkeypatch, analyst(shared)).execute(shared)
    b = engine(monkeypatch, analyst(own)).execute(own)
    order = ["Insufficient", "Low", "Moderate", "High"]
    assert order.index(b["Expectations Confidence"]) < order.index(a["Expectations Confidence"])
    assert any("current share count" in n for n in b["Confidence Notes"])


def test_shared_frame_adoption():
    idx = pd.date_range("2022-01-01", periods=300)
    val = pd.DataFrame({"Market_Cap": 500.0, "Revenue_TTM": 100.0, "Valuation_Ratio": 5.0}, index=idx)
    val.attrs["data_quality_notes"] = []
    f = Eng.shared_frame(val, "quarterly")
    assert f.attrs["market_cap_source"] == "shared_valuation_dataset" and f.attrs["market_cap_confidence"] == "high"
    assert (f["PS_Ratio"] == 5.0).all()
    val.attrs["data_quality_notes"] = ["a single current share count was applied"]
    assert Eng.shared_frame(val, "quarterly").attrs["market_cap_confidence"] == "low"
    assert Eng.shared_frame(val.drop(columns="Revenue_TTM"), "quarterly") is None   # EV-based sector -> fall back
    assert Eng.shared_frame(None) is None


def test_caps_follow_burden_tiers(monkeypatch):
    df = frame(mcap_mult=60.0, rev_growth=0.02)
    m = engine(monkeypatch, analyst(df, g=0.02, lo=0.0, hi=0.04)).execute(df, terminal_ps=6.0)
    assert m["Expectations Burden Score"] >= 75 and m["Expectations Cap"] == 0.50
    easy = frame(mcap_mult=6.0)
    assert np.isnan(engine(monkeypatch, analyst(easy)).execute(easy, terminal_ps=6.0)["Expectations Cap"])


def test_v21_reference_still_available():
    assert callable(Eng.execute_v21)
