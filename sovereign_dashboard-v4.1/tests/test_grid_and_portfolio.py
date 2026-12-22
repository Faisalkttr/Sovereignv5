import pytest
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



# ---- deployment caps / holdings (audit item 4) ----
from engines.portfolio_engine import apply_deployment_caps, parse_holdings  # noqa: E402


def test_parse_holdings_formats_and_bad_lines():
    held, bad = parse_holdings("aapl 1200\nMSFT, 3,500.50\nnvda: $400\n# comment\nAAPL 300\nnonsense line here\n")
    assert held == {"AAPL": 1500.0, "MSFT": 3500.5, "NVDA": 400.0}
    assert bad == ["nonsense line here"]


def test_position_cap_and_holdings_net_buy():
    rows = [{"ticker": "AAA", "section": "S", "layer": "L1", "engine_target": 15000.0},
            {"ticker": "BBB", "section": "S", "layer": "L2", "engine_target": 4000.0}]
    out = apply_deployment_caps(rows, 100000.0, held={"AAA": 3000.0, "BBB": 9000.0})
    assert out["AAA"]["capped_target"] == 10000.0 and out["AAA"]["buy"] == 7000.0      # 10% position limit
    assert "position limit 10%" in out["AAA"]["reasons"][0]
    assert out["BBB"]["buy"] == 0.0 and out["BBB"]["held"] == 9000.0                    # already above target: no buy


def test_layer_and_section_caps_scale_pro_rata():
    rows = [{"ticker": t, "section": "S", "layer": "L", "engine_target": 9000.0} for t in ("A", "B", "C")]
    out = apply_deployment_caps(rows, 100000.0)          # 27,000 asked; layer limit 15,000
    assert sum(v["capped_target"] for v in out.values()) == pytest.approx(15000.0)
    assert all(v["capped_target"] == pytest.approx(5000.0) for v in out.values())
    assert any("layer limit" in r for r in out["A"]["reasons"])
    wide = [{"ticker": f"T{i}", "section": "S", "layer": f"L{i}", "engine_target": 9000.0} for i in range(4)]
    o2 = apply_deployment_caps(wide, 100000.0)           # layers fine (9k < 15k) but section total 36k > 25k
    assert sum(v["capped_target"] for v in o2.values()) == pytest.approx(25000.0)


def test_nan_target_stays_nan_and_never_exceeds_limits():
    out = apply_deployment_caps([{"ticker": "X", "section": "S", "layer": "L", "engine_target": float("nan")}], 1000.0)
    assert out["X"]["buy"] != out["X"]["buy"]
    assert apply_deployment_caps([], 0.0) == {}
