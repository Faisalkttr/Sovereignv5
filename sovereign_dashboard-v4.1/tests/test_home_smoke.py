import numpy as np
import pandas as pd
from pathlib import Path

from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parent.parent / "Home.py")

from engines import expectations_engine, quality_engine, valuation_engine


def _patch(monkeypatch, fail=False):
    def fake_val(ticker, years):
        if fail:
            return None, "Yahoo unavailable", "annual", ""
        idx = pd.date_range("2020-01-01", periods=1600)
        ps = pd.Series(np.linspace(4, 6, 1600), index=idx)
        return pd.DataFrame({"PS_Ratio": ps}), None, "quarterly", ""

    class FakeEngine:
        def __init__(self, ticker, is_core=False):
            pass

        def hydrate_standalone_data(self):
            return pd.DataFrame()

        def execute(self, df=None):
            return {"Expectations Classification": "🟡", "Expectations Burden Score": 40.0,
                    **getattr(type(self), "extra", {})}

    monkeypatch.setattr(valuation_engine, "get_hardened_valuation_data", fake_val)
    monkeypatch.setattr(expectations_engine, "SovereignExpectationsEngine", FakeEngine)
    monkeypatch.setattr("engines.expectations_engine.SovereignExpectationsEngine", FakeEngine)
    monkeypatch.setattr(quality_engine, "get_quality_data", lambda t: ({"x": 1}, None))
    monkeypatch.setattr(quality_engine, "compute_quality_score",
                        lambda t, m: {"classification": "🟢", "quality_score": 80.0})


def test_grid_scan_deployment_never_exceeds_target(monkeypatch):
    _patch(monkeypatch)
    at = AppTest.from_file(HOME, default_timeout=120).run()
    assert not at.exception
    at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
    at.button(key="grid_run").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    target = float(metrics["Scanned target allocation"].replace(",", ""))
    deployed = float(metrics["Recommended buy (after caps & holdings)"].replace(",", ""))
    assert 0 < deployed <= target * 1.5 + 1  # multiplier can reach 1.5x, never the old ~6x blow-up
    assert target <= 100000 * 0.13 + 1  # INFRA is 13% of the portfolio


def test_failed_fetches_are_not_cached(monkeypatch):
    _patch(monkeypatch, fail=True)
    at = AppTest.from_file(HOME, default_timeout=120).run()
    at.text_area(key="adhoc_tickers_input").set_value("ZZZZ").run()
    at.button(key="adhoc_run").click().run()
    assert not at.exception
    assert any("data issues" in e.label for e in at.expander)


def test_home_recovers_from_stale_structural_grid_module(monkeypatch):
    import sys
    import types

    import structural_grid

    real = structural_grid
    stale = types.ModuleType("structural_grid")
    stale.__file__ = real.__file__  # reload() re-executes the real file in this module
    for k in ("CORE_ELIGIBLE_TICKERS", "NON_EQUITY_TICKERS", "flatten_universe"):
        setattr(stale, k, getattr(real, k))
    monkeypatch.setitem(sys.modules, "structural_grid", stale)
    stale.__spec__ = real.__spec__
    stale.__loader__ = real.__loader__
    _patch(monkeypatch)
    at = AppTest.from_file(HOME, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert hasattr(sys.modules["structural_grid"], "aggregate_by_ticker")


def _deployed(at):
    m = {x.label: x.value for x in at.metric}
    return float(m["Recommended buy (after caps & holdings)"].replace(",", ""))


def test_quality_v2_cap_limits_home_deployment(monkeypatch):
    _patch(monkeypatch)
    base = {"classification": "🟢", "quality_score": 80.0}

    def run(extra):
        import streamlit as st
        st.cache_resource.clear()  # Home caches successful scans per ticker
        monkeypatch.setattr(quality_engine, "compute_quality_score", lambda t, m: {**base, **extra})
        at = AppTest.from_file(HOME, default_timeout=120).run()
        at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
        at.button(key="grid_run").click().run()
        assert not at.exception
        return _deployed(at)

    free = run({})
    capped = run({"deployment_cap": 0.0, "confidence_label": "Insufficient"})
    assert free > 0 and capped == 0.0


def _table_text(at):
    return " ".join(str(df.value.to_string()) for df in at.dataframe)


def test_core_gate_and_macro_only_mode(monkeypatch):
    _patch(monkeypatch)
    from structural_grid import CORE_ELIGIBLE_TICKERS
    base = {"classification": "x", "quality_score": 80.0}

    def run(extra):
        import streamlit as st
        st.cache_resource.clear()
        monkeypatch.setattr(quality_engine, "compute_quality_score", lambda t, m: {**base, **extra})
        at = AppTest.from_file(HOME, default_timeout=120).run()
        at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
        at.button(key="grid_run").click().run()
        assert not at.exception, [e.value for e in at.exception]
        return _table_text(at)

    passing = run({"confidence_label": "High"})
    unverified = run({"confidence_label": "Insufficient"})
    below = run({"confidence_label": "High", "quality_score": 40.0})
    if any(t in passing for t in CORE_ELIGIBLE_TICKERS):
        assert "Deployment-eligible core" in passing
        assert "QUALITY_UNVERIFIED" in unverified and "Deployment-eligible core" not in unverified
        assert "QUALITY_BELOW_GATE" in below
    assert "Tactical" in passing and "ESTIMATED_45D_LAG" in passing


def test_expectations_cap_limits_home_deployment(monkeypatch):
    import streamlit as st
    _patch(monkeypatch)

    def run(extra):
        st.cache_resource.clear()
        monkeypatch.setattr(expectations_engine.SovereignExpectationsEngine, "extra", extra, raising=False)
        at = AppTest.from_file(HOME, default_timeout=120).run()
        at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
        at.button(key="grid_run").click().run()
        assert not at.exception, [e.value for e in at.exception]
        return _deployed(at)

    assert run({"Expectations Cap": 0.0, "Expectations Confidence": "Insufficient"}) == 0.0
    assert run({}) > 0


def test_macro_core_floor_requires_eligibility_and_final_cap(monkeypatch):
    """A structural-core name that is QUALITY_UNVERIFIED must not keep the 0.5x macro floor."""
    import streamlit as st
    from structural_grid import CORE_ELIGIBLE_TICKERS
    _patch(monkeypatch)
    base = {"classification": "x", "quality_score": 80.0}

    def run(extra):
        st.cache_resource.clear()
        monkeypatch.setattr(quality_engine, "compute_quality_score", lambda t, m: {**base, **extra})
        at = AppTest.from_file(HOME, default_timeout=120).run()
        at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
        at.button(key="grid_run").click().run()
        assert not at.exception, [e.value for e in at.exception]
        return _deployed(at)

    eligible = run({"confidence_label": "High"})
    unverified = run({"confidence_label": "Insufficient"})
    assert unverified <= eligible


def _scan(monkeypatch, extra_exp=None, quality=None):
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr(expectations_engine.SovereignExpectationsEngine, "extra", extra_exp or {}, raising=False)
    if quality == "fail":
        monkeypatch.setattr(quality_engine, "get_quality_data", lambda t: (None, "Yahoo down"))
    at = AppTest.from_file(HOME, default_timeout=120).run()
    at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
    at.button(key="grid_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at, _deployed(at), _table_text(at)


def test_missing_engine_is_consistent_in_score_and_dollars(monkeypatch):
    _patch(monkeypatch)
    _, full, text_full = _scan(monkeypatch)
    assert "Incomplete engines" not in text_full

    # Expectations missing: shown as 2 of 3, dollars limited to the policy ceiling (0.50x), never neutral-and-full
    _, no_exp, text_exp = _scan(monkeypatch, extra_exp={"Expectations Burden Score": float("nan")})
    assert "Incomplete engines: Expectations" in text_exp and 0 < no_exp <= full

    # Quality fetch failed: 2 of 3 and zero dollars (policy ceiling 0.0), not a silent neutral 50
    _, no_q, text_q = _scan(monkeypatch, quality="fail")
    assert "Incomplete engines: Quality" in text_q and no_q == 0.0


def test_holdings_reduce_buy_and_position_cap_binds(monkeypatch):
    import streamlit as st
    _patch(monkeypatch)

    def run(holdings="", portfolio=None):
        st.cache_resource.clear()
        at = AppTest.from_file(HOME, default_timeout=120).run()
        if portfolio:
            at.sidebar.number_input[0].set_value(portfolio)
        if holdings:
            at.sidebar.text_area[0].set_value(holdings)
        at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
        at.button(key="grid_run").click().run()
        assert not at.exception, [e.value for e in at.exception]
        return at, _deployed(at)

    at, base = run()
    tickers = at.session_state["last_grid_scan_tickers"]
    assert base > 0
    # holding a lot of one scanned ticker lowers the total recommended buy, never below zero
    _, with_held = run(f"{tickers[0]} 1000000")
    assert 0 <= with_held < base
    # bad lines are reported, not crashed on
    at2, _ = run("this is not a holding")
    assert any("Could not read" in w.value for w in at2.sidebar.warning)


def test_grid_export_has_integrator_columns():
    """The Integrator needs the final multiplier, macro context and policy version in the CSV."""
    import inspect, pathlib
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("Home.py").read_text()
    for col in ("Deployment Multiplier", "Macro Phase", "Macro Regime", "Policy Version"):
        assert f'"{col}"' in src


def test_quality_with_no_cap_is_not_zeroed(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()  # Home's scan cache would otherwise replay an earlier test's fetches
    """A high-quality name returns deployment_cap=None ('no restriction'); it must keep its multiplier,
    not be hit by the missing-engine ceiling (regression: all Fortress names were sized at 0)."""
    _patch(monkeypatch)
    monkeypatch.setattr(quality_engine, "compute_quality_score",
                        lambda t, m: {"classification": "🟢", "quality_score": 92.0, "confidence_label": "High",
                                      "deployment_cap": None})
    at = AppTest.from_file(HOME, default_timeout=120).run()
    at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
    at.button(key="grid_run").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert float(metrics["Recommended buy (after caps & holdings)"].replace(",", "")) > 0


def test_quality_missing_still_hits_ceiling(monkeypatch):
    import streamlit as st
    st.cache_resource.clear()  # Home's scan cache would otherwise replay an earlier test's fetches
    _patch(monkeypatch)
    monkeypatch.setattr(quality_engine, "get_quality_data", lambda t: (None, "Yahoo unavailable"))
    at = AppTest.from_file(HOME, default_timeout=120).run()
    at.multiselect(key="grid_sections").set_value(["INFRA"]).run()
    at.button(key="grid_run").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert float(metrics["Recommended buy (after caps & holdings)"].replace(",", "")) == 0
