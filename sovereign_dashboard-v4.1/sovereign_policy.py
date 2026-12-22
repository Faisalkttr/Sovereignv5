"""
Sovereign policy constants (centralised, versioned).

Every number here is a STATED POLICY CHOICE. None has been backtested or
optimised; do not describe them as such. Groups are separate so each can be
sensitivity-tested without touching any financial calculation.

Bump POLICY_VERSION whenever a value changes, so results can be tied to the
policy that produced them.
"""
import numpy as np

POLICY_VERSION = "2026.12-v5.0"

# 1. Statistical classification thresholds (Valuation Engine)
STATISTICAL = {
    "min_daily_observations": 30,
    "deep_value_percentile": 10,
    "pressure_percentile": 95,
    "premium_percentile": 80,
    "min_consensus_votes": 2,
}

# 2. Data-confidence requirements
DATA_CONFIDENCE = {
    # (minimum independent reporting periods, label)
    "history_bands": [(16, "High"), (10, "Moderate"), (6, "Low"), (-np.inf, "Insufficient")],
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
