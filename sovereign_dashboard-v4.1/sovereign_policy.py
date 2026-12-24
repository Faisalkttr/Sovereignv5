"""
Sovereign policy constants (centralised, versioned).

Every number here is a STATED POLICY CHOICE. None has been backtested or
optimised; do not describe them as such. Groups are separate so each can be
sensitivity-tested without touching any financial calculation.

Bump POLICY_VERSION whenever a value changes, so results can be tied to the
policy that produced them.
"""
import numpy as np

POLICY_VERSION = "2026.12-v5.1"


def deployed_policy_version():
    """POLICY_VERSION as written in the file on disk right now (not the copy loaded in memory).
    Comparing it with what an engine loaded at import time exposes modules that Streamlit kept
    in memory across a redeploy."""
    import re
    from pathlib import Path
    try:
        m = re.search(r'^POLICY_VERSION\s*=\s*"([^"]+)"', Path(__file__).read_text(), re.M)
        return m.group(1) if m else None
    except Exception:
        return None


def stale_engine_modules(modules):
    """Names of engine modules whose loaded LOADED_POLICY_VERSION differs from the file on disk."""
    disk = deployed_policy_version()
    if not disk:
        return []
    return [getattr(m, "__name__", str(m)) for m in modules if getattr(m, "LOADED_POLICY_VERSION", None) != disk]

# 1. Statistical classification thresholds (Valuation Engine)
STATISTICAL = {
    "min_daily_observations": 30,
    "deep_value_percentile": 10,
    "pressure_percentile": 95,
    "premium_percentile": 80,
    "min_consensus_votes": 2,
    # Which series the Z-score and robust-Z votes are computed on: "raw" (the ratio, v5.0 behaviour)
    # or "log" (ln of the ratio, v5.1 validation). The percentile is identical under both.
    # "raw" stays the default until the log basis has been validated across tickers.
    # Flipping this changes classifications: bump POLICY_VERSION too, so the Integrator
    # suppresses conviction tripwires across the methodology change.
    "z_basis": "raw",
}

# 2. Data-confidence requirements
DATA_CONFIDENCE = {
    # (minimum independent reporting periods, label)
    # v5.1: the Low floor moved from 6 to 4. Yahoo supplies about five annual statements, so a 5-year
    # lookback on an annual-only name can never exceed ~5 independent periods; a floor of 6 made
    # roughly nine in ten names unscoreable (0.0x). Low keeps the 0.75 haircut below.
    "history_bands": [(16, "High"), (10, "Moderate"), (4, "Low"), (-np.inf, "Insufficient")],
    "low_confidence_factor": 0.75,
}

# 3. Deployment caps / multipliers for states outside the v4.2.1 matrix
DEPLOYMENT_CAPS = {
    "conflict_factor": 0.50,
    "insufficient_mult_core": 0.25,
    "insufficient_mult_tactical": 0.0,
}

# 4. Fundamental cross-check
FUNDAMENTAL_CHECK = {
    "min_points": 3,
    "margin_drop": 0.05,
    "deteriorating_points": 2,
}

# 5. Core eligibility (applied in Home.py)
# core_floor_eligible = structural_core AND quality_verified AND quality score >= min_quality_score
CORE_ELIGIBILITY = {
    "min_quality_score": 50,
    "verified_confidence": ("High", "Moderate"),
}

# 6. Macro normalisation (applied in Home.py)
# Assumes the Macro Engine's governed_target is a PORTFOLIO DEPLOYMENT FRACTION (0-1). If it is
# really a target risk exposure, this conversion must be reconsidered.
#   macro_multiplier = min(cap, governed_target / full_pace_target)
MACRO = {
    "full_pace_target": 0.80,   # governed_target that means 100% of the normal deployment pace
    "max_multiplier": 1.00,     # favourable macro restores full pace but never creates extra deployment
}

HISTORY_INTEGRITY = "ESTIMATED_45D_LAG"   # reconstructed valuation history, not point-in-time filings

# 7. Expectations Engine v3.0 (fixed-horizon reverse-revenue model)
# Burden 0 = low expectations burden, 100 = extreme. Thresholds are UNCALIBRATED: the burden's
# distribution differs from v2.1, so the old classification/cap cut-offs are carried over only provisionally.
EXPECTATIONS = {
    "horizon_years": 5,
    "long_run_growth": 0.03,          # annual growth that scenario growth fades toward by the horizon end
    "weights": {"vs_expected": 0.45, "vs_history": 0.30, "uncertainty": 0.25},
    "gap_full_score": 0.15,           # required-minus-expected CAGR (or minus historical) that scores 100
    "conservative_gap_full_score": 0.20,
    "volatility_full_score": 0.20,    # std-dev of YoY revenue growth that scores 100
    "min_growth_observations": 3,
    "classification_thresholds": [(75, "🔴 Priced-for-Perfection Risk"), (55, "🟠 High Execution Burden"),
                                  (35, "🟡 Execution-Dependent Premium"), (-np.inf, "✅ Forward Expectations Manageable")],
    "confidence_bands": [(0.90, "High"), (0.70, "Moderate"), (0.50, "Low"), (-np.inf, "Insufficient")],
    "caps": [(75, 0.50), (55, 0.75)],  # burden >= x -> multiplier ceiling (preserved from v2.1, uncalibrated)
    "insufficient_cap": 0.50,
}

# 8. Final deployment (applied in Home.py after every engine cap and the macro multiplier)
DEPLOYMENT = {
    "max_final_multiplier": 1.50,   # no combination of valuation x macro may exceed the valuation matrix maximum
    # Multiplier ceiling when an engine has NO usable result (failed fetch / insufficient evidence).
    # A missing engine is treated the same way in the score and in the dollars: the score is built from
    # the engines that did report (and says "n of 3"), and dollars are limited by these ceilings.
    "missing_engine_caps": {"valuation": 0.0, "expectations": 0.50, "quality": 0.0},
}
