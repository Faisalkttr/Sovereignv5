import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import macro_harness as mh  # noqa: E402

from engines import macro_engine  # noqa: E402

# Values produced by the ORIGINAL inline page code (before extraction) on the same synthetic data.
PAGE_BASELINE = {
    "a": ((0, 0.0), 0.72, 0.9, "STRONG EXPANSION"),
    "b": ((7, -0.6), 0.6, 0.6, "NEUTRAL"),
    "c": ((3, 0.5), 0.64, 0.8, "EXPANSION"),
}


@pytest.mark.parametrize("name", list(PAGE_BASELINE))
def test_module_reproduces_original_page_reading(monkeypatch, name):
    (shift, drift), governed, target, phase = PAGE_BASELINE[name]
    monkeypatch.setattr(requests, "get", mh.fake_get_factory(shift, drift))
    macro_engine.load_fred_data.clear()
    reading, err = macro_engine.get_macro_reading("k", 0.5)
    assert err is None
    assert reading["governed_target"] == pytest.approx(governed) and reading["allocation_target"] == pytest.approx(target)
    assert reading["phase"] == phase
    assert reading["regime_three_state"] in ("Expansion", "Transition", "Crunch")


def test_failed_fetch_is_reported_not_cached(monkeypatch):
    def boom(*a, **k):
        raise requests.exceptions.ConnectionError("down")
    monkeypatch.setattr(requests, "get", boom)
    macro_engine.load_fred_data.clear()
    reading, err = macro_engine.get_macro_reading("k", 0.5)
    assert reading is None and "down" in err
    monkeypatch.setattr(requests, "get", mh.fake_get_factory())
    reading, err = macro_engine.get_macro_reading("k", 0.5)   # next call retries (failure was not cached)
    assert err is None and reading is not None


def test_current_allocation_changes_governor_not_policy(monkeypatch):
    monkeypatch.setattr(requests, "get", mh.fake_get_factory(0, 0.0))
    macro_engine.load_fred_data.clear()
    low, _ = macro_engine.get_macro_reading("k", 0.9)
    high, _ = macro_engine.get_macro_reading("k", 0.1)
    assert low["allocation_target"] == high["allocation_target"]


def test_macro_page_still_publishes_reading(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(requests, "get", mh.fake_get_factory())
    macro_engine.load_fred_data.clear()
    page = str(Path(__file__).resolve().parent.parent / "pages" / "3_Macro_Engine.py")
    at = AppTest.from_file(page, default_timeout=120)
    at.secrets["FRED_API_KEY"] = "x"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "governed_target" in at.session_state["macro_reading"]


def test_home_calls_macro_engine_directly(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import test_home_smoke as hs
    hs._patch(monkeypatch)
    monkeypatch.setattr(requests, "get", mh.fake_get_factory(7, -0.6))
    macro_engine.load_fred_data.clear()
    at = AppTest.from_file(hs.HOME, default_timeout=120)
    at.secrets["FRED_API_KEY"] = "x"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["macro_reading"]["phase"] == "NEUTRAL"      # Home produced it without the Macro page
    assert any("Live Macro Engine" in c.value for c in at.sidebar.caption)
