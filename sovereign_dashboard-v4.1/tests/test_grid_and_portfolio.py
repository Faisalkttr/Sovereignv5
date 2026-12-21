import pandas as pd

import structural_grid as g
from engines import portfolio_engine as pe


def test_section_targets_sum_to_100pct():
    assert abs(sum(s["target_pct"] for s in g.SECTIONS.values()) - 1.0) < 1e-9


def test_layer_weights_sum_to_1_within_each_section():
    for name, sec in g.SECTIONS.items():
        if "layers" in sec:
            assert abs(sum(l["weight"] for l in sec["layers"].values()) - 1.0) < 1e-9, name


def test_per_ticker_target_weights_sum_to_100pct():
    rows = g.flatten_universe()
    assert abs(sum(r["target_weight"] for r in rows) - 1.0) < 1e-9


def test_satellites_and_core_eligible_reference_real_tickers():
    for sec in g.SECTIONS.values():
        for layer in sec.get("layers", {}).values():
            for key in ("satellites", "core_eligible", "light_only"):
                assert set(layer.get(key, [])) <= set(layer["tickers"]), (key, layer["tickers"])


def test_no_known_dead_tickers():
    tickers = {r["ticker"] for r in g.flatten_universe()}
    assert not {"CEO", "CHL"} & tickers


def test_duplicate_ticker_weights_are_aggregated():
    rows = g.flatten_universe()
    agg = g.aggregate_by_ticker(rows)
    fanuy = sum(r["target_weight"] for r in rows if r["ticker"] == "FANUY")
    assert abs(agg["FANUY"]["target_weight"] - fanuy) < 1e-12
    assert abs(sum(a["target_weight"] for a in agg.values()) - 1.0) < 1e-9


def test_satellites_get_smaller_slice_than_core():
    rows = {r["ticker"]: r for r in g.flatten_universe() if r["layer"].startswith("Layer 2: Baseload")}
    assert rows["XOM"]["target_weight"] < rows["CCJ"]["target_weight"]


def test_concentration_clean_on_real_grid():
    res = pe.check_concentration(g.flatten_universe())
    assert res["weights_sum_ok"]
    assert res["position_breaches"] == []
    assert res["cash_buffer"]["sufficient"]


def test_concentration_flags_oversized_position_and_low_cash():
    rows = [
        {"ticker": "AAA", "section": "S", "layer": "L", "effective_weight": 0.9, "target_weight": 0.9},
        {"ticker": "CASH", "section": "CASH", "layer": "CASH", "effective_weight": 0.05, "target_weight": 0.05},
    ]
    res = pe.check_concentration(rows)
    assert [b["name"] for b in res["position_breaches"]] == ["AAA"]
    assert not res["cash_buffer"]["sufficient"]
    assert not res["weights_sum_ok"]


def test_correlation_clusters_merge_chains():
    corr = pd.DataFrame(
        [[1, .9, .1], [.9, 1, .85], [.1, .85, 1]], columns=list("ABC"), index=list("ABC"))
    pairs = pe.flag_correlated_pairs(corr, 0.8)
    assert len(pairs) == 2
    assert pe.cluster_correlated_groups(pairs) == [{"A", "B", "C"}]
