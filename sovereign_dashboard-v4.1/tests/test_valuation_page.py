import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from engines import valuation_engine


def _run(monkeypatch, fund_status, click=True):
    idx = pd.date_range("2020-01-01", periods=1600)
    rng = np.random.default_rng(3)
    ps = pd.Series(np.linspace(8.0, 1.0, 1600) + rng.normal(0, 0.05, 1600), index=idx)
    ps.iloc[-1] = 0.9
    df = pd.DataFrame({"PS_Ratio": ps})
    df.attrs.update({"sector": "CONSUMER CYCLICAL", "valuation_model": "PS"})
    monkeypatch.setattr(valuation_engine, "get_hardened_valuation_data_v2",
                        lambda t, y: (df, None, "quarterly", "", "CONSUMER CYCLICAL", "PS"))
    monkeypatch.setattr(valuation_engine, "get_fundamental_cross_check",
                        lambda t: {"status": fund_status, "warnings": ["revenue shrinking"], "points": 4,
                                   "revenue_cagr": -0.021, "operating_margin_latest": 0.08,
                                   "operating_margin_median": 0.11, "fcf_margin_latest": 0.03})
    at = AppTest.from_file("../pages/2_Valuation_Engine.py", default_timeout=60)
    at.run()
    if click:
        at.button(key="val_run_btn").click().run()
    return at


def test_v5_first_and_legacy_collapsed(monkeypatch):
    at = _run(monkeypatch, "Supported")
    assert not at.exception
    heads = [m.value for m in at.markdown]
    assert any("v5.0 Consensus Decision" in h for h in heads)
    assert any("legacy, NOT used by Home.py" in e.label for e in at.expander)
    # the v5 badge is rendered outside the legacy expander
    assert any("Normal Range" in i.value for i in at.info)
    assert any("revenue CAGR -2.1%" in c.value and "FCF margin 3.0%" in c.value for c in at.caption)


def test_trap_badge_is_warning(monkeypatch):
    at = _run(monkeypatch, "Deteriorating")
    assert not at.exception
    assert any("Fundamentals Deteriorating" in w.value for w in at.warning)


def test_nothing_loads_until_run_is_clicked(monkeypatch):
    calls = []
    at = _run(monkeypatch, "Supported", click=False)
    assert not at.exception
    assert not any("v5.0 Consensus Decision" in m.value for m in at.markdown)
    assert any("Run analysis" in i.value for i in at.info)
    at.button(key="val_run_btn").click().run()
    assert any("v5.0 Consensus Decision" in m.value for m in at.markdown)
    # editing the symbol afterwards needs a new click
    at.text_input[0].set_value("NKE").run()
    assert not any("v5.0 Consensus Decision" in m.value for m in at.markdown)


def test_basis_comparison_table_is_shown(monkeypatch):
    at = _run(monkeypatch, "Supported")
    assert not at.exception
    assert any("raw (active)" in str(t.value.values) for t in at.table)
    sel = [x for x in at.sidebar.selectbox if x.label.startswith("Z-score basis")][0]
    sel.set_value("log").run()
    assert not at.exception
    assert any("log (active)" in str(t.value.values) for t in at.table)


def test_pro_forma_ps_is_shown_but_never_changes_the_verdict(monkeypatch):
    idx = pd.date_range("2020-01-01", periods=1600)
    rng = np.random.default_rng(5)
    ps = pd.Series(8.0 + rng.normal(0, 0.3, 1600), index=idx)
    df = pd.DataFrame({"PS_Ratio": ps, "Market_Cap": 8.0 * 1.0e9 * np.ones(1600), "Revenue_TTM": 1.0e9 * np.ones(1600)})
    df.attrs.update({"sector": "TECHNOLOGY", "valuation_model": "PS"})
    monkeypatch.setattr(valuation_engine, "get_hardened_valuation_data_v2",
                        lambda t, y: (df, None, "quarterly", "", "TECHNOLOGY", "PS"))
    at = AppTest.from_file("../pages/2_Valuation_Engine.py", default_timeout=60)
    at.run()
    at.button(key="val_run_btn").click().run()
    assert not at.exception
    before = [(i.value) for i in at.info] + [(w.value) for w in at.warning] + [(e.value) for e in at.error]
    at.number_input(key="val_proforma_revenue").set_value(1.25e9).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Pro forma P/S (estimate)" in labels and "Reported P/S (drives the verdict)" in labels
    after = [(i.value) for i in at.info] + [(w.value) for w in at.warning] + [(e.value) for e in at.error]
    assert before == after          # the badge and every verdict-bearing message is unchanged
    pf = [m for m in at.metric if m.label == "Pro forma P/S (estimate)"][0]
    assert pf.value == "6.40x"
