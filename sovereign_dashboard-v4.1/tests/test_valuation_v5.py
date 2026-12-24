import pytest
import itertools

import numpy as np
import pandas as pd

from engines import valuation_engine as ve

FLOORS = {"crunch": 0.10, "transition": 0.25, "expansion": 0.35}
MODES = {"crunch": "🔴 Forced System Crunch", "transition": "🟡 Transition", "expansion": "🟢 Expansion Mode"}


def series(n_days=1600, start="2020-01-01", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days)
    return pd.Series(5 + rng.normal(0, 0.5, n_days).cumsum() * 0.02 + rng.normal(0, 0.3, n_days), index=idx)


def test_consensus_review_example_is_conflicting_not_deep_value():
    # review: z=-2.2, robust z=+0.5, percentile 97
    v = ve.classify_valuation_consensus(-2.2, 0.5, 97, 2.0)
    assert v["signal"] == "CONFLICTING"
    # legacy engine calls the same inputs Deep Value (documents the v4 behaviour being replaced)
    legacy = ve.sovereign_allocation_engine("X", True, -2.2, 0.5, 2.0, 97, 0.0, "Expansion", FLOORS)
    assert "Value Zone" in legacy[0]


def test_two_votes_needed():
    assert ve.classify_valuation_consensus(-2.5, -2.3, 50, 2.0)["signal"] == "DEEP_VALUE"
    assert ve.classify_valuation_consensus(-2.5, 0.0, 50, 2.0)["signal"] == "NORMAL"      # lone vote unconfirmed
    assert ve.classify_valuation_consensus(2.5, 2.3, 50, 2.0)["signal"] == "PRESSURE"
    assert ve.classify_valuation_consensus(0.0, 0.0, 97, 2.0)["signal"] == "PREMIUM"      # lone expensive vote: cautious
    assert ve.classify_valuation_consensus(0.0, 0.0, 50, 2.0)["signal"] == "NORMAL"
    assert ve.classify_valuation_consensus(-2.5, -2.5, 85, 2.0)["signal"] == "CONFLICTING"  # cheap vs premium band


def test_insufficient_history_is_not_neutral():
    assert ve.classify_valuation_consensus(0, 0, 50, 2.0, history_sufficient=False)["signal"] == \
        "INSUFFICIENT_VALUATION_HISTORY"
    s = series(20)
    d = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS)
    assert d["signal"] == "INSUFFICIENT_VALUATION_HISTORY" and d["multiplier"] == 0.25
    t = ve.valuation_decision(s, s.iloc[-1], False, 2.0, MODES["expansion"], FLOORS)
    assert t["multiplier"] == 0.0 and "Insufficient" in t["status"]


def test_independent_observations_not_daily_count():
    s = series(1600)  # ~4.4 years
    q = ve.assess_valuation_history(s, "quarterly")
    a = ve.assess_valuation_history(s, "annual (latest FFO anchor)")
    short = ve.assess_valuation_history(series(1000), "annual (latest FFO anchor)")   # ~2.7y: 2.7 periods
    assert q["confidence_label"] == "High" and a["confidence_label"] == "Low"        # ~4.4y annual: 4 periods
    assert short["confidence_label"] == "Insufficient"
    assert q["independent_obs"] > 0.99 * 4 * a["independent_obs"]
    assert q["pit_basis"] == "estimated"
    assert ve.assess_valuation_history(series(25), "quarterly")["confidence_label"] == "Insufficient"


def test_matrix_matches_v4_reference_for_unambiguous_states():
    cases = {"DEEP_VALUE": (-3, -3, 5), "PRESSURE": (3, 3, 97), "PREMIUM": (1.5, 0.0, 50), "NORMAL": (0, 0, 50)}
    for (state, (z, rz, pct)), core, regime in itertools.product(cases.items(), (True, False), MODES):
        _, legacy, _, _ = ve.sovereign_allocation_engine("X", core, z, rz, 2.0, pct, 0.0, MODES[regime], FLOORS)
        assert ve._state_multiplier(state, core, regime, FLOORS) == legacy, (state, core, regime)


def test_conflicting_gets_half_of_normal(monkeypatch):
    s = series()
    monkeypatch.setattr(ve, "classify_valuation_consensus",
                        lambda *a, **k: {"signal": "CONFLICTING", "under_votes": ["Z"], "over_votes": ["Pct"]})
    d = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS)
    assert d["status"] == "🟣 Conflicting Signals" and d["multiplier"] == 0.5


def test_fundamentals_assessment():
    cols = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"])
    inc = pd.DataFrame({"Total Revenue": [700, 800, 900, 1000], "EBIT": [20, 80, 150, 200]},
                       index=cols).T
    cf = pd.DataFrame({"Operating Cash Flow": [10, 60, 100, 150], "Capital Expenditure": [-40, -40, -40, -40]},
                      index=cols).T
    bad = ve.assess_fundamentals(inc, cf)
    assert bad["status"] == "Deteriorating" and len(bad["warnings"]) == 3
    good_inc = pd.DataFrame({"Total Revenue": [1100, 1000, 900, 800], "EBIT": [220, 200, 180, 160]}, index=cols).T
    good_cf = pd.DataFrame({"Operating Cash Flow": [250, 220, 190, 160], "Capital Expenditure": [-40] * 4},
                           index=cols).T
    assert ve.assess_fundamentals(good_inc, good_cf)["status"] == "Supported"
    assert ve.assess_fundamentals(pd.DataFrame(), pd.DataFrame())["status"] == "Unavailable"


def _cheap_series():
    s = series(1700, seed=3)
    s.iloc[-1] = s.min() - 3.0 * s.std()   # today far below its history
    return s


def test_value_trap_downgrades_deep_value_to_normal_multiplier():
    s = _cheap_series()
    base = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS)
    assert base["signal"] == "DEEP_VALUE" and base["multiplier"] == 1.5
    trap = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS,
                                 fundamentals={"status": "Deteriorating", "warnings": ["revenue shrinking"]})
    assert "Fundamentals Deteriorating" in trap["status"] and trap["multiplier"] == 1.0
    ok = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS,
                               fundamentals={"status": "Supported", "warnings": []})
    assert ok["multiplier"] == 1.5


def test_regime_neutral_vs_legacy_tiers():
    s = _cheap_series()
    neutral = ve.valuation_decision(s, s.iloc[-1], False, 2.0, MODES["expansion"], FLOORS)["multiplier"]
    crunch = ve.valuation_decision(s, s.iloc[-1], False, 2.0, MODES["crunch"], FLOORS)["multiplier"]
    assert neutral == 1.0 and crunch == 0.25


def test_decision_reports_estimated_point_in_time_basis():
    s = series()
    d = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS)
    assert any("not actual filing dates" in r for r in d["reasons"])


def test_history_meta_and_policy_module():
    import sovereign_policy as sp
    s = series()
    d = ve.valuation_decision(s, s.iloc[-1], True, 2.0, MODES["expansion"], FLOORS, fx_note="USD->SAR fixed peg",
                              data_quality_notes=["No historical share-count series was available; a single "
                                                  "current share count was applied"])
    m = d["history_meta"]
    assert d["history_integrity"] == "ESTIMATED_45D_LAG" == m["history_integrity"]
    assert m["reporting_lag_days"] == 45 and m["share_count_method"].startswith("CURRENT_SHARES_CONSTANT")
    assert m["fx_assumption"] == "USD->SAR fixed peg" and m["policy_version"] == sp.POLICY_VERSION
    assert ve.CONFLICT_FACTOR == sp.DEPLOYMENT_CAPS["conflict_factor"]


def test_macro_policy_formula():
    import sovereign_policy as sp
    f = lambda g: min(sp.MACRO["max_multiplier"], g / sp.MACRO["full_pace_target"])
    assert [round(f(g), 2) for g in (0.2, 0.4, 0.6, 0.8, 1.0)] == [0.25, 0.5, 0.75, 1.0, 1.0]


def test_single_core_definition():
    from structural_grid import CORE_ELIGIBLE_TICKERS
    assert set(ve.DEFAULT_CORE) == set(CORE_ELIGIBLE_TICKERS)


def _derating_series():
    """Secular de-rating (the LULU shape): lowest ever, but z-scores stay inside +/-2 sigma."""
    idx = pd.date_range("2020-01-01", periods=1600)
    rng = np.random.default_rng(3)
    return pd.Series(np.linspace(8.0, 1.0, 1600) + rng.normal(0, 0.05, 1600), index=idx)


def test_lone_vote_with_deteriorating_fundamentals_is_halved_and_flagged():
    s = _derating_series()
    cur = 0.9
    base = ve.valuation_decision(s, cur, False, 2.0, MODES["expansion"], FLOORS)
    assert base["signal"] == "NORMAL" and base["under_votes"] and len(base["under_votes"]) == 1
    assert ve.needs_fundamental_check(base)
    bad = ve.valuation_decision(s, cur, False, 2.0, MODES["expansion"], FLOORS,
                                fundamentals={"status": "Deteriorating", "warnings": ["revenue shrinking"]})
    assert "Fundamentals Deteriorating" in bad["status"]
    assert bad["multiplier"] == base["multiplier"] * ve.LONE_VOTE_TRAP_FACTOR
    ok = ve.valuation_decision(s, cur, False, 2.0, MODES["expansion"], FLOORS,
                               fundamentals={"status": "Supported", "warnings": []})
    assert ok["multiplier"] == base["multiplier"] and "Normal Range" in ok["status"]


def test_plain_normal_does_not_trigger_fundamental_fetch():
    s = series()
    cur = float(s.median())   # mid-range reading: no discount vote
    d = ve.valuation_decision(s, cur, False, 2.0, MODES["expansion"], FLOORS)
    assert d["signal"] == "NORMAL" and not ve.needs_fundamental_check(d)


def test_mixed_fundamentals_explain_which_test_failed_without_changing_multiplier():
    s = _derating_series()
    base = ve.valuation_decision(s, 0.9, False, 2.0, MODES["expansion"], FLOORS)
    mixed = ve.valuation_decision(s, 0.9, False, 2.0, MODES["expansion"], FLOORS,
                                  fundamentals={"status": "Mixed", "warnings": ["operating margin 8.0% vs median 11.0%"]})
    assert mixed["multiplier"] == base["multiplier"]
    assert any("operating margin 8.0%" in r for r in mixed["reasons"])
    assert mixed["fundamentals"]["status"] == "Mixed"


# ---- v5.1: log-basis Z shadow mode -------------------------------------------------------------
def _skewed_series():
    """Log-uniform between 3x and 20x: raw Z has a hard floor, log Z does not."""
    idx = pd.date_range("2019-01-01", periods=1600)
    rng = np.random.default_rng(11)
    vals = np.exp(rng.uniform(np.log(3), np.log(20), 1600))
    return pd.Series(vals, index=idx)


def test_raw_z_floor_is_unreachable_but_log_z_is_not():
    s = _skewed_series()
    cur = 2.0                                    # de-rated below everything seen
    z_raw, rz_raw = ve.compute_z_pair(s, cur, "raw")
    z_log, rz_log = ve.compute_z_pair(s, cur, "log")
    assert z_raw > -s.mean() / s.std() - 1e-9    # the -mean/std floor
    assert z_raw > -2.0 and z_log < -2.0 and rz_log < rz_raw


def test_log_is_taken_before_median_and_mad():
    s = _skewed_series()
    cur = 2.0
    logs = np.log(s)
    expected_rz, _, _ = ve.calculate_robust_z_score(logs, float(np.log(cur)))
    assert ve.compute_z_pair(s, cur, "log")[1] == expected_rz
    # and it is NOT the log of the raw robust z
    assert ve.compute_z_pair(s, cur, "log")[1] != ve.compute_z_pair(s, cur, "raw")[1]


def test_percentile_identical_under_log():
    s = _skewed_series()
    cur = 5.0
    p_raw = ve.calculate_distribution_diagnostics(s, cur)["percentile"]
    p_log = ve.calculate_distribution_diagnostics(np.log(s), float(np.log(cur)))["percentile"]
    assert p_raw == p_log


def test_log_basis_protects_against_non_positive_values():
    s = _skewed_series().copy()
    s.iloc[10] = 0.0
    s.iloc[20] = -1.0
    z, rz = ve.compute_z_pair(s, 5.0, "log")
    assert np.isfinite(z) and np.isfinite(rz)
    assert all(np.isnan(v) for v in ve.compute_z_pair(s, 0.0, "log"))
    assert all(np.isnan(v) for v in ve.compute_z_pair(s, -3.0, "log"))
    with pytest.raises(ValueError):
        ve.compute_z_pair(s, 5.0, "sqrt")


def test_decision_default_is_raw_and_shadow_shows_log():
    s = _skewed_series()
    d_raw = ve.valuation_decision(s, 2.0, True, 2.0, MODES["transition"], FLOORS)
    assert d_raw["z_basis"] == "raw" and ve.Z_BASIS_DEFAULT == "raw"
    d_log = ve.valuation_decision(s, 2.0, True, 2.0, MODES["transition"], FLOORS, z_basis="log")
    assert d_log["z_basis"] == "log"
    # raw: only the percentile can vote -> Normal; log: the Z vote joins the percentile -> Value Zone
    assert d_raw["signal"] == "NORMAL" and d_raw["shadow"]["signal"] == "DEEP_VALUE"
    assert d_log["signal"] == "DEEP_VALUE" and d_log["shadow"]["signal"] == "NORMAL"
    assert d_log["multiplier"] > d_raw["multiplier"]
    # raw values are always retained for reference
    assert d_log["z_raw"] == d_raw["z_score"] and d_raw["z_log"] == d_log["z_score"]
    # percentile is basis-independent
    assert d_raw["percentile"] == d_log["percentile"]


# ---- empty Yahoo profile must fail loudly, not default to Information Technology ----------------
class _FlakyStock:
    def __init__(self, infos):
        self._infos = list(infos)
        self.calls = 0

    @property
    def info(self):
        self.calls += 1
        return self._infos.pop(0) if len(self._infos) > 1 else self._infos[0]


def test_empty_info_is_retried_then_recovered(monkeypatch):
    monkeypatch.setattr(ve, "INFO_RETRY_DELAYS", (0.0, 0.0, 0.0))
    good = {"currency": "USD", "sector": "Healthcare", "financialCurrency": "DKK"}
    stock = _FlakyStock([{}, {}, good])
    assert ve._fetch_company_info(stock) == good
    assert stock.calls == 3


def test_persistently_empty_info_is_unusable_and_not_a_silent_default(monkeypatch):
    monkeypatch.setattr(ve, "INFO_RETRY_DELAYS", (0.0, 0.0))
    stock = _FlakyStock([{}])
    info = ve._fetch_company_info(stock)
    assert not ve._info_is_usable("ZZZZ", info)
    assert ve._info_is_usable("ZZZZ", {"currency": "USD"})             # sector missing is noted, not fatal
    assert not ve._info_is_usable("ZZZZ", {"sector": "Technology"})    # no currency: the FX check cannot run


def test_build_returns_error_and_error_is_not_cached(monkeypatch):
    monkeypatch.setattr(ve, "INFO_RETRY_DELAYS", (0.0,))
    stock = _FlakyStock([{}])
    monkeypatch.setattr(ve, "_get_ticker", lambda t: stock)
    res = ve.get_hardened_valuation_data_v2("ZZZZ", 5)
    assert res[0] is None and "no usable company profile" in res[1]
    assert "NOT cached" in res[1]
    # a second call must hit Yahoo again (failures are not cached)
    ve.get_hardened_valuation_data_v2("ZZZZ", 5)
    assert stock.calls >= 2


# ---- P/B history confidence: measured reports can raise, never lower, the estimate ---------------
def _five_year_series():
    idx = pd.date_range("2021-12-23", "2026-12-22", freq="D")
    return pd.Series(np.linspace(1.0, 2.0, len(idx)), index=idx)


def _three_year_series():
    idx = pd.date_range("2023-12-23", "2026-12-22", freq="D")
    return pd.Series(np.linspace(1.0, 2.0, len(idx)), index=idx)


def test_annual_label_with_mixed_quarterly_history_is_not_insufficient():
    s = _three_year_series()
    assumed = ve.assess_valuation_history(s, "annual (historical book-value series)")
    assert assumed["confidence_label"] == "Insufficient"          # 3y x 1/yr = 3 < 4
    five = ve.assess_valuation_history(_five_year_series(), "annual (historical book-value series)")
    assert five["confidence_label"] == "Low"                      # 5 annual points now score Low, not 0.0x
    measured = ve.assess_valuation_history(s, "annual (historical book-value series)", reports_observed=9)
    assert measured["confidence_label"] == "Low" and measured["sufficient"]
    assert measured["independent_obs"] == 9.0


def test_measured_count_never_lowers_the_estimate():
    s = _five_year_series()
    q = ve.assess_valuation_history(s, "quarterly (extended)")
    assert q["independent_obs"] >= 19
    same = ve.assess_valuation_history(s, "quarterly (extended)", reports_observed=7)
    assert same["independent_obs"] == q["independent_obs"]


def test_count_distinct_reports_reads_the_denominator_column():
    idx = pd.date_range("2024-01-01", periods=400)
    df = pd.DataFrame({"Book_Value_Historical": np.repeat([100.0, 101.0, 102.5, 104.0], 100)}, index=idx)
    assert ve.count_distinct_reports(df) == 4
    assert ve.count_distinct_reports(pd.DataFrame({"x": [1, 2]})) is None


def test_decision_uses_reports_observed_for_pb():
    s = _three_year_series()
    d0 = ve.valuation_decision(s, 1.5, False, 2.0, MODES["expansion"], FLOORS,
                               report_freq="annual (historical book-value series)")
    d1 = ve.valuation_decision(s, 1.5, False, 2.0, MODES["expansion"], FLOORS,
                               report_freq="annual (historical book-value series)", reports_observed=9)
    assert d0["signal"] == "INSUFFICIENT_VALUATION_HISTORY" and d0["multiplier"] == 0.0
    assert d1["signal"] != "INSUFFICIENT_VALUATION_HISTORY"


# ---- profile fallbacks: Yahoo rate-limits must not take the engine down or invent data -----------
class _FastInfoStock(_FlakyStock):
    def __init__(self, infos, currency="USD"):
        super().__init__(infos)
        self.fast_info = {"currency": currency}


def _fresh(monkeypatch):
    monkeypatch.setattr(ve, "INFO_RETRY_DELAYS", (0.0, 0.0))
    ve._PROFILE_CACHE.clear()


def test_live_profile_is_used_and_remembered(monkeypatch):
    _fresh(monkeypatch)
    good = {"currency": "USD", "sector": "Energy", "industry": "Oil & Gas Integrated", "financialCurrency": "USD"}
    info, src = ve.resolve_company_profile(_FastInfoStock([good]), "XOM")
    assert src == "live" and info["sector"] == "Energy"
    # later Yahoo fails: the remembered live profile is used
    info2, src2 = ve.resolve_company_profile(_FastInfoStock([{}]), "XOM")
    assert src2 == "cached live profile" and info2["sector"] == "Energy"


def test_static_fallback_keeps_nvo_fx_conversion(monkeypatch):
    _fresh(monkeypatch)
    info, src = ve.resolve_company_profile(_FastInfoStock([{}]), "NVO")
    assert src == "static fallback"
    assert info["currency"] == "USD" and info["financialCurrency"] == "DKK"
    assert ve._info_is_usable("NVO", info)
    assert ve.resolve_sector(info) != "INFORMATION TECHNOLOGY"


def test_static_fallback_gives_jpm_price_to_book(monkeypatch):
    _fresh(monkeypatch)
    info, _ = ve.resolve_company_profile(_FastInfoStock([{}]), "JPM")
    sector, model = ve.determine_valuation_model("JPM", info)
    assert sector == "FINANCIAL SERVICES" and model == "PB"


def test_unknown_symbol_with_nothing_at_all_is_unavailable(monkeypatch):
    _fresh(monkeypatch)
    stock = _FlakyStock([{}])                        # no fast_info, search returns nothing
    info, src = ve.resolve_company_profile(stock, "ZZZZ")
    assert src == "unavailable" and not ve._info_is_usable("ZZZZ", info)


def test_unknown_symbol_gets_partial_profile_from_fast_info_and_search(monkeypatch):
    _fresh(monkeypatch)

    class _Search:
        def __init__(self, *a, **k):
            self.quotes = [{"symbol": "PANW", "sector": "Technology", "industry": "Software - Infrastructure"}]
    monkeypatch.setattr(ve.yf, "Search", _Search, raising=False)
    info, src = ve.resolve_company_profile(_FastInfoStock([{}]), "PANW")
    assert src.startswith("partial profile")
    assert info == {"currency": "USD", "sector": "Technology", "industry": "Software - Infrastructure"}
    assert ve.determine_valuation_model("PANW", info)[1] == "PS"


def test_partial_profile_without_sector_defaults_to_ps_not_information_technology(monkeypatch):
    _fresh(monkeypatch)
    info, src = ve.resolve_company_profile(_FastInfoStock([{}]), "PANW")
    assert src.startswith("partial profile") and "sector" not in info
    sector, model = ve.determine_valuation_model("PANW", info)
    assert sector == "UNKNOWN" and model == "PS"


def test_live_fast_info_currency_overrides_static(monkeypatch):
    _fresh(monkeypatch)
    info, _ = ve.resolve_company_profile(_FastInfoStock([{}], currency="EUR"), "NVO")
    assert info["currency"] == "EUR"


# ---- share-count jump flag (informational only) --------------------------------------------------
def _shares(values_by_date):
    idx = pd.to_datetime(list(values_by_date))
    return pd.Series(list(values_by_date.values()), index=idx, dtype=float)


def test_share_jump_detected_after_stock_funded_acquisition():
    idx = pd.date_range("2025-06-01", "2026-12-01", freq="D")
    s = pd.Series(709.0, index=idx)
    s[s.index >= "2026-02-11"] = 821.0              # +15.8%, the PANW-shaped step
    j = ve.detect_share_count_jump(s)
    assert j and 0.15 < j["change"] < 0.17
    assert pd.Timestamp("2026-02-11") <= pd.Timestamp(j["end"]) <= pd.Timestamp("2026-05-15")


def test_steady_or_shrinking_share_count_is_not_flagged():
    idx = pd.date_range("2024-01-01", periods=900, freq="D")
    assert ve.detect_share_count_jump(pd.Series(np.linspace(1000, 900, 900), index=idx)) is None   # buybacks
    assert ve.detect_share_count_jump(pd.Series(np.linspace(1000, 1040, 900), index=idx)) is None  # slow creep
    assert ve.detect_share_count_jump(pd.Series([1000.0], index=idx[:1])) is None
    assert ve.detect_share_count_jump(pd.Series(dtype=float)) is None


def test_old_share_jump_is_ignored_but_recent_one_is_flagged():
    idx = pd.date_range("2021-01-01", "2026-12-01", freq="D")
    old = pd.Series(100.0, index=idx)
    old[old.index >= "2022-03-25"] = 126.0           # the RHHBY-shaped artefact, years ago
    assert ve.detect_share_count_jump(old) is None
    assert ve.detect_share_count_jump(old, max_age_days=None) is not None
    recent = pd.Series(100.0, index=idx)
    recent[recent.index >= "2026-02-11"] = 116.0
    assert ve.detect_share_count_jump(recent) is not None


def test_scan_shape_five_annual_periods_is_low_confidence_not_zero():
    """The 23 Dec scan: ~1254 daily points but ~5 annual periods used to read Insufficient (0.0x) for ~45 of 51 names."""
    s = _five_year_series()
    d = ve.valuation_decision(s, 1.5, False, 2.0, MODES["expansion"], FLOORS, report_freq="annual (trailing)")
    assert d["signal"] != "INSUFFICIENT_VALUATION_HISTORY"
    assert d["confidence_label"] == "Low" and d["multiplier"] > 0.0


def test_get_shares_full_returning_none_does_not_crash_the_build(monkeypatch):
    """ISDE.L (an ETF) failed with: 'NoneType' object has no attribute 'empty'."""
    idx = pd.date_range("2021-12-01", periods=1300, freq="B")

    class _Etf:
        ticker = "ISDE.L"
        info = {"currency": "GBP", "sector": "Industrials", "industry": "Aerospace", "quoteType": "ETF"}
        fast_info = {"currency": "GBP"}

        def history(self, **k):
            return pd.DataFrame({"Close": np.linspace(20, 30, 1300)}, index=idx)

        def get_shares_full(self, **k):
            return None

        def __getattr__(self, name):
            return None
    monkeypatch.setattr(ve, "_get_ticker", lambda t: _Etf())
    monkeypatch.setattr(ve, "INFO_RETRY_DELAYS", (0.0,))
    err = ve._build_valuation_v2("ISDE.L", 5)[1]
    assert "NoneType" not in str(err)


def test_stale_module_guard_detects_old_and_accepts_current():
    import types
    import sovereign_policy as sp
    from engines import valuation_engine as ve, quality_engine as qe, expectations_engine as ee
    assert sp.deployed_policy_version() == sp.POLICY_VERSION
    assert sp.stale_engine_modules([ve, qe, ee]) == []
    old = types.SimpleNamespace(__name__="old_engine", LOADED_POLICY_VERSION="2026.01-old")
    assert sp.stale_engine_modules([ve, old]) == ["old_engine"]


def test_japanese_adrs_have_jpy_static_profiles():
    from engines import valuation_engine as ve
    for t in ("FANUY", "SHECY"):
        p = ve.STATIC_PROFILES[t]
        assert p["currency"] == "USD" and p["financialCurrency"] == "JPY" and p["sector"]
