"""
Sovereign Conviction Engine -- combined dashboard.

This is the real version of the "paste a CSV, get a ranked Top 10" idea --
wired to your actual Expectations, Valuation, and Quality engines (not fake
manual 0-100 inputs).

TWO WAYS TO USE IT
  1. Structural Grid Scan -- scoped to the tickers in your allocation grid
     (structural_grid.py). Sizing uses each ticker's real structural target
     weight, so "Pre-Portfolio-Risk $ Recommendation" reflects your actual portfolio plan.
  2. Ad-Hoc Ticker Scan -- run the exact same three engines + blended
     Conviction Score on ANY ticker, including ones outside your current
     universe. No structural weight exists for these, so sizing is optional
     and uses a hypothetical weight % you enter yourself -- useful for
     vetting a new idea before deciding whether it belongs in the grid at all.

WHAT IT DOESN'T DO
  It does NOT re-implement the Macro Engine's FRED pipeline here (that's
  a portfolio-wide regime call, not a per-ticker one, and duplicating a
  1,400-line pipeline into this page would be its own maintenance burden).
  Instead, run the Macro Engine page separately and enter its output
  as the "Macro overlay multiplier" in the sidebar -- same manual-input
  philosophy the Macro Engine itself already uses for your allocation %
  and positioning inputs.
"""

import concurrent.futures
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines.expectations_engine import SovereignExpectationsEngine
from engines import valuation_engine
from engines import quality_engine
from engines import macro_engine
from engines.portfolio_engine import DEFAULT_LIMITS, apply_deployment_caps, parse_holdings
import yf_data
from sovereign_policy import CORE_ELIGIBILITY, DEPLOYMENT, MACRO, POLICY_VERSION
import importlib

import structural_grid as _sg

# Streamlit keeps imported modules in memory across redeploys, so after an update an old
# structural_grid can still be loaded. Reload it once if it predates the current API.
if not hasattr(_sg, "aggregate_by_ticker"):
    _sg = importlib.reload(_sg)
CORE_ELIGIBLE_TICKERS = _sg.CORE_ELIGIBLE_TICKERS
NON_EQUITY_TICKERS = _sg.NON_EQUITY_TICKERS
aggregate_by_ticker = _sg.aggregate_by_ticker
flatten_universe = _sg.flatten_universe

st.set_page_config(page_title="Sovereign Conviction Engine", page_icon="🏆", layout="wide")

# Stale-module guard: Streamlit Cloud keeps imported modules in memory across redeploys, so the
# running engines can be older than the files on disk. Warn loudly rather than score silently.
try:
    import sovereign_policy as _sp
    _stale = _sp.stale_engine_modules([valuation_engine, quality_engine, sys.modules.get("engines.expectations_engine")])
    _disk = _sp.deployed_policy_version()
except Exception:  # an old sovereign_policy without the helper is itself the stale case
    _stale, _disk = ["sovereign_policy"], None
if _stale:
    st.error(
        f"⚠️ Stale code is running: {', '.join(_stale)} loaded an older policy than the deployed files"
        f"{f' ({_disk})' if _disk else ''}. Results below may use old rules. "
        "Reboot the app (Manage app → Reboot app) and run the scan again."
    )

st.title("🏆 Sovereign Conviction Engine")
st.caption(
    "Structural Grid + Valuation + Expectations + Quality engines -> ranked deployment table. "
    "Macro regime is a manual overlay -- run the Macro Engine page and enter its reading below."
)

UNIVERSE = flatten_universe()
UNIVERSE_DF = pd.DataFrame(UNIVERSE)
# One entry per unique ticker; a ticker listed in two layers (e.g. FANUY) gets both weights summed.
TICKER_INFO = aggregate_by_ticker(UNIVERSE)

# ----------------------------------------------------------------------
# Sidebar controls (shared by both tabs)
# ----------------------------------------------------------------------

st.sidebar.header("💵 Portfolio Sizing")
total_portfolio_value = st.sidebar.number_input(
    "Total portfolio value", min_value=0.0, value=100000.0, step=1000.0,
    help="Used with each ticker's target weight (structural, or hypothetical in the Ad-Hoc tab) "
         "to size suggested $ deployment.",
)
_holdings_text = st.sidebar.text_area(
    "Current holdings ($ per ticker, optional)", value="", height=110, placeholder="AAPL 1200\nMSFT 3500",
    help="One 'TICKER amount' per line. The buy amount is the engine target (after position, layer and "
         "section limits) minus what you already hold, never below zero.",
)
held_map, _held_bad = parse_holdings(_holdings_text)
if _held_bad:
    st.sidebar.warning(f"Could not read {len(_held_bad)} holdings line(s): " + "; ".join(l.strip() for l in _held_bad[:3]))

st.sidebar.header("🌐 Macro Regime")
MACRO_FULL_PACE_TARGET = MACRO["full_pace_target"]   # governed target treated as 1.0x pace (see sovereign_policy.py)
regime_owner = st.sidebar.radio(
    "Who applies the macro regime?",
    options=["Macro Engine only (recommended)", "Legacy: valuation tiers x macro overlay"],
    help="Recommended: the valuation engine runs regime-neutral and the Macro Engine multiplier is the "
         "only macro throttle. Legacy applies the valuation engine's own Expansion/Transition/Crunch tiers "
         "AND the macro overlay, which double-counts macro stress.",
)
macro_only = regime_owner.startswith("Macro Engine")
# Macro reading: called directly from the Macro Engine module when a FRED key is available (secrets or
# below); otherwise falls back to whatever the Macro page published in this session.
try:
    _fred_key = st.secrets.get("FRED_API_KEY")
except Exception:
    _fred_key = None
if not _fred_key:
    _fred_key = st.sidebar.text_input("FRED API key (optional -- enables live Macro Engine here)", type="password")
_home_current_alloc = st.sidebar.slider(
    "Your current deployed % (the Macro governor compares the model target with this)", 0, 100,
    int(round(st.session_state.get("macro_reading", {}).get("current_alloc_used", 0.5) * 100)), 1,
    help="Only used when Home calls the Macro Engine itself. The governor trims the target when it "
         "deviates strongly from what you actually hold.",
) / 100
_macro_reading, _macro_err = None, None
if _fred_key:
    _macro_reading, _macro_err = macro_engine.get_macro_reading(_fred_key, _home_current_alloc)
    if _macro_err:
        st.sidebar.warning(f"Macro Engine unavailable: {_macro_err}")
if _macro_reading is None:
    _macro_reading = st.session_state.get("macro_reading")
else:
    st.sidebar.caption(f"Live Macro Engine: {_macro_reading['phase']} / {_macro_reading['confidence']} "
                       f"(as of {_macro_reading['as_of']})")
    st.session_state["macro_reading"] = _macro_reading
_use_macro_auto = False
_auto = 1.0
if _macro_reading and _macro_reading.get("allocation_target"):
    if macro_only:
        _auto = min(max(_macro_reading["governed_target"] / MACRO_FULL_PACE_TARGET, 0.0), MACRO["max_multiplier"])
        _auto_help = (f"Governed target / {MACRO_FULL_PACE_TARGET:.2f} (Expansion/High policy target), capped at 1.0. "
                      "Includes every governor haircut. Assumes governed_target is a portfolio DEPLOYMENT FRACTION; "
                      "the 0.80 reference and the 1.0x cap are policy choices (sovereign_policy.py).")
    else:
        _auto = min(max(_macro_reading["governed_target"] / _macro_reading["allocation_target"], 0.0), 2.0)
        _auto_help = "Legacy: governed target / policy target (only reflects governor haircuts)."
    _use_macro_auto = st.sidebar.checkbox(
        f"Use Macro Engine reading ({_auto:.2f}x)", value=True,
        help=f"{_auto_help} {_macro_reading.get('note', '')}",
    )
macro_multiplier = st.sidebar.slider(
    "Macro regime multiplier", min_value=0.0, max_value=(MACRO["max_multiplier"] if macro_only else 2.0),
    value=float(min(round(_auto / 0.05) * 0.05, MACRO["max_multiplier"] if macro_only else 2.0)) if _use_macro_auto else 1.0, step=0.05,
    disabled=_use_macro_auto,
    help="Scales every suggested deployment. Read it off the Macro Engine page, or enter it here. "
         "1.0 = neutral / no macro adjustment.",
)
macro_mode_for_valuation = st.sidebar.selectbox(
    "Valuation regime tier (legacy mode only)",
    options=[
        "🟢 Expansion Mode (Unrestricted System Liquidity)",
        "🟡 Transition / K-Polarization (Contracting Liquidity)",
        "🔴 Forced System Crunch / Active Asset Stripping",
    ],
    index={"Expansion": 0, "Transition": 1, "Crunch": 2}.get((_macro_reading or {}).get("regime_three_state"), 1),
    disabled=macro_only,
    help="Defaults to the Macro Engine's three-state regime when a live reading is available.",
)
# What the valuation engine actually sees: regime-neutral when the Macro Engine owns regime policy.
valuation_regime_mode = "🟢 Expansion Mode (Unrestricted System Liquidity)" if macro_only else macro_mode_for_valuation

st.sidebar.header("📊 Valuation Engine Parameters")
lookback_years = st.sidebar.slider("Historical Lookback (Years)", 3, 10, 5)
z_threshold = st.sidebar.number_input("Z-Score Pressure Threshold (σ)", value=2.0, step=0.1)

st.sidebar.header("👑 Core Floor Settings")
core_crunch_floor = st.sidebar.number_input("Core Crunch Floor", value=0.10, min_value=0.0, max_value=1.0, step=0.05)
core_transition_floor = st.sidebar.number_input("Core Transition Floor", value=0.25, min_value=0.0, max_value=1.0, step=0.05)
core_expansion_floor = st.sidebar.number_input("Core Expansion Floor", value=0.35, min_value=0.0, max_value=1.0, step=0.05)
floors_cfg = {"crunch": core_crunch_floor, "transition": core_transition_floor, "expansion": core_expansion_floor}


# ----------------------------------------------------------------------
# Shared scoring function -- both tabs call this so the scoring logic
# lives in exactly one place, not duplicated per-tab.
# ----------------------------------------------------------------------

# Core eligibility gate policy (unvalidated): a structural-core name keeps valuation floors only if
CORE_MIN_QUALITY_SCORE = CORE_ELIGIBILITY["min_quality_score"]
CORE_OK_CONFIDENCE = CORE_ELIGIBILITY["verified_confidence"]

# Success-only cache. st.cache_data would also cache a failed fetch (rate limit, timeout) for the
# whole TTL, so one bad Yahoo response would stick a ticker at "N/A" for 30 minutes. Here a result
# is stored only if at least one engine produced a score.
_CACHE_TTL = 1800


@st.cache_resource
def _metric_cache() -> tuple:
    return {}, threading.Lock()


# Resolved on the main script thread (worker threads have no Streamlit script context).
_CACHE, _CACHE_LOCK = _metric_cache()


def _fetch_cache_clear():
    """Clear EVERYTHING: Home's scan cache, every engine's st.cache_data (valuation, quality, fundamentals,
    macro) and the shared Yahoo Ticker objects."""
    with _CACHE_LOCK:
        _CACHE.clear()
    yf_data.clear_all()


def _fetch_engine_metrics(*args) -> dict:
    import time as _t
    cache = _CACHE
    with _CACHE_LOCK:
        hit = cache.get(args)
        if hit and _t.time() - hit[0] < _CACHE_TTL:
            return dict(hit[1])
    row = _compute_engine_metrics(*args)
    if pd.notna(row.get("Conviction Score")):
        with _CACHE_LOCK:
            cache[args] = (_t.time(), row)
    return dict(row)


if st.sidebar.button("🔄 Clear cached scan data", help="Clears the scan cache, all engine caches (24h valuation/quality/macro data) and shared Yahoo objects, "
         "so the next scan fetches everything fresh."):
    _fetch_cache_clear()
    st.sidebar.success("Cache cleared.")


def _compute_engine_metrics(
    ticker: str,
    is_core: bool,
    lookback_years: int,
    z_threshold: float,
    valuation_regime_mode: str,
    floors_cfg: tuple,
) -> dict:
    """
    The expensive part of scan_ticker: the actual Valuation + Expectations
    + Quality engine calls, which hit Yahoo Finance via yfinance. Cached
    for 30 minutes per (ticker, is_core, lookback_years, z_threshold,
    macro_mode, floors) combination, so:
      - Re-running a scan with unchanged sidebar params doesn't refetch
        data from Yahoo for tickers already scanned.
      - Scanning the same ticker in both the Grid tab and the Ad-Hoc tab
        (with the same is_core flag) only fetches it once.
    Failed fetches are not cached (see _fetch_engine_metrics).
    Deliberately does NOT take macro_multiplier or total_portfolio_value
    as arguments -- those only affect the cheap blend step in
    scan_ticker(), so moving the macro slider or changing portfolio value
    never invalidates this cache / triggers a refetch.
    """
    row = {
        "Ticker": ticker,
        "Core": "Yes" if is_core else "No",
        "Valuation Status": "N/A",
        "Expectations Status": "N/A",
        "Quality Status": "N/A",
        "Valuation Multiplier": np.nan,
        "Valuation Confidence": "N/A",
        "Valuation Signal": "N/A",
        "Core Eligibility": "N/A",
        "Quality Verified": "N/A",
        "Core Floor Eligible": "N/A",
        "History Integrity": "N/A",
        "Expectations Burden": np.nan,
        "Expectations Confidence": "N/A",
        "Expectations Cap": np.nan,
        "Quality Score": np.nan,
        "Quality Confidence": "N/A",
        "Engines Complete": "0 of 3",
        "Quality Cap": np.nan,
        "Conviction Score": np.nan,
        "Deployment Multiplier": np.nan,
        "Notes": "",
    }

    # --- Expectations Engine (v3: fixed-horizon reverse-revenue model; core status is NOT an input) ---
    try:
        engine = SovereignExpectationsEngine(ticker, is_core=is_core)
        # Prefer the Valuation Engine's dataset (historical share counts, FX, reporting lag) so both
        # engines see one market-cap history; fall back to the engine's own reconstruction.
        exp_df = None
        try:
            _vdf, _verr, _vfreq, _vfx = valuation_engine.get_hardened_valuation_data(ticker, lookback_years)
            if not _verr and _vdf is not None:
                _shared = getattr(SovereignExpectationsEngine, "shared_frame", None)
                exp_df = _shared(_vdf, _vfreq) if _shared else None
        except Exception:
            exp_df = None
        if exp_df is None:
            exp_df = engine.hydrate_standalone_data()
        metrics = engine.execute(exp_df)
        row["Expectations Status"] = metrics["Expectations Classification"]
        row["Expectations Burden"] = metrics["Expectations Burden Score"]
        row["Expectations Confidence"] = metrics.get("Expectations Confidence", "N/A")
        _ecap = metrics.get("Expectations Cap")
        row["Expectations Cap"] = np.nan if _ecap is None else _ecap
    except Exception as e:
        row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + f"Expectations Engine exception: {e}"

    # --- Quality Engine ---
    try:
        q_metrics, q_error = quality_engine.get_quality_data(ticker)
        if q_error or q_metrics is None:
            row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + f"Quality Engine: {q_error or 'no data'}"
        else:
            q_result = quality_engine.compute_quality_score(ticker, q_metrics)
            row["Quality Status"] = q_result["classification"]
            row["Quality Score"] = q_result["quality_score"]
            row["Quality Confidence"] = q_result.get("confidence_label", "N/A")
            q_cap = q_result.get("deployment_cap")
            row["Quality Cap"] = np.nan if q_cap is None else q_cap
            if q_result.get("manual_review"):
                row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + \
                    f"Quality: {q_result.get('profile')} profile -- manual review"
    except Exception as e:
        row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + f"Quality Engine exception: {e}"

    # --- Core eligibility gate ---
    # structural_core is preserved as-is (row["Core"]); floor eligibility is separate:
    #   core_floor_eligible = structural_core AND quality_verified AND quality score >= minimum
    # Missing/insufficient Quality data is QUALITY_UNVERIFIED (not "tactical"): the name keeps its
    # structural allocation but loses preferential core-floor treatment until Quality can be verified.
    q_score_now = row["Quality Score"]
    quality_verified = (not np.isnan(q_score_now)) and row["Quality Confidence"] in CORE_OK_CONFIDENCE
    row["Quality Verified"] = "Yes" if quality_verified else "No"
    if not is_core:
        row["Core Eligibility"] = "Tactical"
    elif not quality_verified:
        row["Core Eligibility"] = "QUALITY_UNVERIFIED"
    elif q_score_now < CORE_MIN_QUALITY_SCORE:
        row["Core Eligibility"] = "QUALITY_BELOW_GATE"
    else:
        row["Core Eligibility"] = "Deployment-eligible core"
    core_for_valuation = row["Core Eligibility"] == "Deployment-eligible core"
    row["Core Floor Eligible"] = "Yes" if core_for_valuation else "No"

    # --- Valuation Engine (v5 consensus) ---
    try:
        df_data, error, report_freq, fx_note = valuation_engine.get_hardened_valuation_data(ticker, lookback_years)
        if error or df_data is None or df_data.empty:
            row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + f"Valuation Engine: {error or 'no data'}"
        else:
            ps = df_data["PS_Ratio"]
            current_ps = ps.iloc[-1]
            probe = valuation_engine.valuation_decision(
                ps, current_ps, core_for_valuation, z_threshold, valuation_regime_mode,
                dict(floors_cfg), report_freq=report_freq, fx_note=fx_note,
                reports_observed=df_data.attrs.get("reports_observed"),
                data_quality_notes=df_data.attrs.get("data_quality_notes"))
            fundamentals = None
            if valuation_engine.needs_fundamental_check(probe):   # extra Yahoo fetch only where it can change the outcome
                fundamentals = valuation_engine.get_fundamental_cross_check(ticker)
            dec = valuation_engine.valuation_decision(
                ps, current_ps, core_for_valuation, z_threshold, valuation_regime_mode,
                dict(floors_cfg), report_freq=report_freq, fundamentals=fundamentals, fx_note=fx_note,
                reports_observed=df_data.attrs.get("reports_observed"),
                data_quality_notes=df_data.attrs.get("data_quality_notes"))
            row["Valuation Status"] = dec["status"]
            row["Valuation Multiplier"] = dec["multiplier"]
            row["Valuation Confidence"] = dec["confidence_label"]
            row["Valuation Signal"] = dec["signal"]
            row["History Integrity"] = dec["history_integrity"]
            if dec["signal"] == "INSUFFICIENT_VALUATION_HISTORY":
                row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + dec["reasons"][0]
    except Exception as e:
        row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + f"Valuation Engine exception: {e}"

    # --- Blend into Conviction Score + deployment multiplier ---
    val_mult = row["Valuation Multiplier"]
    burden = row["Expectations Burden"]
    quality_score = row["Quality Score"]

    # Engine completeness: which engines produced a USABLE result (not a failure, not "insufficient evidence").
    val_ok = not np.isnan(val_mult) and row["Valuation Signal"] != "INSUFFICIENT_VALUATION_HISTORY"
    exp_ok = not np.isnan(burden)
    qual_ok = not np.isnan(quality_score) and row["Quality Confidence"] != "Insufficient"
    missing = [n for n, ok in (("Valuation", val_ok), ("Expectations", exp_ok), ("Quality", qual_ok)) if not ok]
    row["Engines Complete"] = f"{3 - len(missing)} of 3"
    if missing:
        row["Notes"] = (row["Notes"] + " | " if row["Notes"] else "") + "Incomplete engines: " + ", ".join(missing)

    have_any = not np.isnan(val_mult) or not np.isnan(burden) or not np.isnan(quality_score)
    if have_any:
        # Conviction is the mean of the engines that DID report. (v4 filled a missing engine with a neutral 50,
        # which let a missing engine look like an average one while the dollars treated it differently.)
        parts = []
        if val_ok:
            parts.append(min(max(val_mult, 0), 1.5) / 1.5 * 100)
        if exp_ok:
            parts.append(100 - burden)
        if qual_ok:
            parts.append(quality_score)
        row["Conviction Score"] = sum(parts) / len(parts) if parts else np.nan

        # Expectations and Quality both act as hard caps on deployment intensity, not just score inputs.
        effective_mult = val_mult if not np.isnan(val_mult) else 0.0
        miss = DEPLOYMENT["missing_engine_caps"]
        if not val_ok:
            effective_mult = min(effective_mult, miss["valuation"])
        # Expectations v3 supplies its own cap (burden tiers + insufficient-evidence cap); legacy tiers
        # only apply when the engine result carries no cap (e.g. a stubbed/older engine).
        e_cap = row["Expectations Cap"]
        if not np.isnan(e_cap):
            effective_mult = min(effective_mult, e_cap)
        elif not np.isnan(burden):
            if burden >= 75:
                effective_mult = min(effective_mult, 0.50)
            elif burden >= 55:
                effective_mult = min(effective_mult, 0.75)
        else:
            effective_mult = min(effective_mult, miss["expectations"])
        # Quality Engine v2 supplies its own cap (score tiers + data-confidence);
        # the most restrictive applies. Fall back to the v1 score tiers if absent.
        q_cap = row["Quality Cap"]
        if not np.isnan(q_cap):
            effective_mult = min(effective_mult, q_cap)
        elif row["Quality Confidence"] == "N/A" and not np.isnan(quality_score):
            if quality_score < 35:
                effective_mult = min(effective_mult, 0.50)
            elif quality_score < 50:
                effective_mult = min(effective_mult, 0.75)
        elif not qual_ok:
            # No usable Quality result (failed fetch / insufficient evidence): apply the missing-engine ceiling.
            effective_mult = min(effective_mult, miss["quality"])
        # else: Quality reported and carries no cap (NaN cap = "no restriction"): leave the multiplier alone.

        # Stored pre-macro so the (uncached) caller can apply the macro
        # overlay without needing to rerun the engines above.
        row["_effective_mult_premacro"] = effective_mult

    return row


def scan_ticker(ticker: str, is_core: bool) -> dict:
    """
    Cheap wrapper around the cached engine fetch: applies the macro
    overlay multiplier (which changes every time the sidebar slider
    moves, and shouldn't bust the Yahoo-data cache above) to produce the
    final Deployment Multiplier.
    """
    row = dict(_fetch_engine_metrics(
        ticker, is_core, lookback_years, z_threshold,
        valuation_regime_mode, tuple(sorted(floors_cfg.items())),
    ))
    effective_mult = row.pop("_effective_mult_premacro", None)
    if effective_mult is not None:
        # The macro floor for core names is a core privilege like the valuation floors, so it follows
        # core-floor ELIGIBILITY (quality-verified), not the structural-core flag.
        floor_ok = row.get("Core Floor Eligible") == "Yes"
        raw = effective_mult * (macro_multiplier if not floor_ok else max(macro_multiplier, 0.5))
        row["Deployment Multiplier"] = min(raw, DEPLOYMENT["max_final_multiplier"])
    else:
        row["Deployment Multiplier"] = np.nan
    return row


def format_results(df: pd.DataFrame) -> pd.DataFrame:
    """Shared display formatting for both tabs' result tables."""
    display_df = df.copy()
    if "Structural Weight" in display_df.columns:
        display_df["Structural Weight"] = display_df["Structural Weight"].map(lambda x: f"{x:.1%}")
    if "Hypothetical Weight" in display_df.columns:
        display_df["Hypothetical Weight"] = display_df["Hypothetical Weight"].map(
            lambda x: f"{x:.1%}" if pd.notna(x) and x > 0 else "-")
    display_df["Valuation Multiplier"] = display_df["Valuation Multiplier"].map(
        lambda x: f"{x:.2f}x" if pd.notna(x) else "-")
    display_df["Expectations Burden"] = display_df["Expectations Burden"].map(
        lambda x: f"{x:.1f}" if pd.notna(x) else "-")
    display_df["Quality Score"] = display_df["Quality Score"].map(
        lambda x: f"{x:.1f}" if pd.notna(x) else "-")
    display_df["Conviction Score"] = display_df["Conviction Score"].map(
        lambda x: f"{x:.1f}" if pd.notna(x) else "-")
    if "Deployment Multiplier" in display_df.columns:
        display_df["Deployment Multiplier"] = display_df["Deployment Multiplier"].map(
            lambda x: f"{x:.2f}x" if pd.notna(x) else "-")
    for _col in ("Pre-Portfolio-Risk $ Recommendation", "Engine Target $", "Capped Target $", "Held $",
                 "Recommended Buy $"):
        if _col in display_df.columns:
            display_df[_col] = display_df[_col].map(lambda x: f"{x:,.0f}" if pd.notna(x) else "-")
    return display_df


PRE_RISK_NOTICE = (
    "**Recommended Buy $** applies the Portfolio Engine's single-position, layer and section limits and nets out "
    "the holdings you entered, but **not** correlation limits or the cash buffer, so treat it as a recommendation, "
    f"not a final order. Policy version {POLICY_VERSION}; all thresholds are unbacktested policy choices. "
    "Valuation history is reconstructed with an estimated 45-day reporting lag (ESTIMATED_45D_LAG), not "
    "point-in-time filings."
)

BLEND_CAPTION = (
    "Conviction Score equal-weights three independent axes: Valuation richness (is now a good price, "
    "vs. this ticker's own trading history), Expectations burden (how much growth is already priced "
    "in), and Quality (is this a good business at all -- ROIC, margins, leverage, dilution). Data "
    "sourced from Yahoo Finance via yfinance; informational only, not investment advice."
)

tab_grid, tab_adhoc = st.tabs(["📋 Structural Grid Scan", "🔍 Ad-Hoc Ticker Scan"])

# ========================================================================
# TAB 1: Structural Grid Scan
# ========================================================================
with tab_grid:
    st.subheader("📋 Select tickers to scan")

    sections_available = sorted(UNIVERSE_DF["section"].unique())
    picked_sections = st.multiselect(
        "Sections", options=sections_available, default=["INFRA", "ENERGY & COMMODITY", "AI/SEMIS"],
        help="Each ticker triggers 3 engine data-fetches. Keep the list short while testing -- "
             "yfinance calls are the slow part.",
        key="grid_sections",
    )

    candidate_df = UNIVERSE_DF[UNIVERSE_DF["section"].isin(picked_sections)]
    candidate_tickers = sorted(t for t in candidate_df["ticker"].unique() if t not in NON_EQUITY_TICKERS)

    picked_tickers = st.multiselect(
        "Tickers (equity only -- BTC/GOLD/CASH are shown separately below as fixed sleeves)",
        options=candidate_tickers, default=candidate_tickers, key="grid_tickers",
    )

    grid_run_clicked = st.button("🚀 Run Conviction Scan", type="primary", key="grid_run")

    st.subheader("🪙 Fixed Sleeves (not scored -- structural allocation only)")
    fixed_rows = UNIVERSE_DF[UNIVERSE_DF["ticker"].isin(NON_EQUITY_TICKERS)]
    fixed_display = fixed_rows[["ticker", "target_weight"]].copy()
    fixed_display["Suggested $"] = fixed_display["target_weight"] * total_portfolio_value
    fixed_display.columns = ["Sleeve", "Target Weight", "Suggested $"]
    fixed_display["Target Weight"] = fixed_display["Target Weight"].map(lambda x: f"{x:.1%}")
    fixed_display["Suggested $"] = fixed_display["Suggested $"].map(lambda x: f"{x:,.0f}")
    st.dataframe(fixed_display, use_container_width=True, hide_index=True)

    st.divider()

    if not grid_run_clicked:
        st.info("Pick your sections/tickers above and click **Run Conviction Scan**.")
    elif not picked_tickers:
        st.warning("No tickers selected.")
    else:
        results = []
        total = len(picked_tickers)
        completed = 0
        progress = st.progress(0.0, text="Starting scan...")

        # scan_ticker() is network I/O-bound (yfinance calls to Yahoo), so
        # tickers are fetched concurrently rather than one at a time. This
        # is the main lever on wall-clock scan time; caching in
        # _fetch_engine_metrics() handles the "same ticker scanned again"
        # case. Tune max_workers down if you hit Yahoo rate-limiting.
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, total)) as executor:
            future_to_ticker = {
                executor.submit(scan_ticker, ticker, ticker in CORE_ELIGIBLE_TICKERS): ticker
                for ticker in picked_tickers
            }
            for future in concurrent.futures.as_completed(future_to_ticker):
                ticker = future_to_ticker[future]
                completed += 1
                progress.progress(completed / total, text=f"Scanned {ticker} ({completed}/{total})")

                info = TICKER_INFO[ticker]
                row = future.result()
                row["Section"] = info["section"]
                row["Layer"] = info["layer"]
                row["Structural Weight"] = info["target_weight"]

                deployment_mult = row.pop("Deployment Multiplier")
                row["Engine Target $"] = (
                    info["target_weight"] * total_portfolio_value * deployment_mult
                    if pd.notna(deployment_mult) else np.nan
                )
                row["Deployment Multiplier"] = deployment_mult
                row["Macro Phase"] = (_macro_reading or {}).get("phase", "N/A")
                row["Macro Regime"] = (_macro_reading or {}).get("regime_three_state", "N/A")
                row["Policy Version"] = POLICY_VERSION
                results.append(row)

        # Position / layer / section limits and current holdings (Portfolio Engine policy)
        _caps = apply_deployment_caps(
            [{"ticker": r["Ticker"], "section": r["Section"], "layer": r["Layer"], "engine_target": r["Engine Target $"]}
             for r in results], total_portfolio_value, DEFAULT_LIMITS, held_map)
        for r in results:
            c = _caps[r["Ticker"]]
            r["Capped Target $"] = c["capped_target"]
            r["Held $"] = c["held"]
            r["Recommended Buy $"] = c["buy"]
            r["Cap Applied"] = "; ".join(c["reasons"])

        progress.progress(1.0, text="Scan complete.")
        progress.empty()

        results_df = pd.DataFrame(results).sort_values("Conviction Score", ascending=False, na_position="last")
        col_order = ["Ticker", "Section", "Layer", "Structural Weight", "Core", "Valuation Status",
                     "Expectations Status", "Quality Status", "Valuation Multiplier", "Expectations Burden", "Expectations Confidence",
                     "Quality Score", "Quality Confidence", "Engines Complete", "Valuation Confidence", "Core Eligibility", "History Integrity", "Conviction Score", "Engine Target $", "Capped Target $", "Cap Applied", "Held $", "Recommended Buy $",
                     "Deployment Multiplier", "Macro Phase", "Macro Regime", "Policy Version", "Notes"]
        results_df = results_df[col_order]

        st.session_state["last_grid_scan_tickers"] = results_df["Ticker"].tolist()

        st.subheader("🏆 Ranked Conviction Output")
        st.dataframe(format_results(results_df), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download results (CSV)", results_df.to_csv(index=False).encode("utf-8"),
                           file_name="conviction_scan_grid.csv", mime="text/csv", key="dl_grid")

        st.warning(PRE_RISK_NOTICE)
        _deployed = results_df["Recommended Buy $"].sum()
        _target = results_df["Structural Weight"].sum() * total_portfolio_value
        c1, c2, c3 = st.columns(3)
        c1.metric("Scanned target allocation", f"{_target:,.0f}")
        c2.metric("Recommended buy (after caps & holdings)", f"{_deployed:,.0f}")
        c3.metric("Held back by engines and limits", f"{max(_target - results_df['Capped Target $'].sum(), 0):,.0f}")

        failed = results_df[results_df["Notes"] != ""]
        if not failed.empty:
            with st.expander(f"⚠️ {len(failed)} ticker(s) had data issues"):
                st.dataframe(failed[["Ticker", "Notes"]], use_container_width=True, hide_index=True)

        st.caption(
            BLEND_CAPTION + " Engine Target $ = structural target weight x portfolio value x deployment multiplier "
            "(valuation, capped by Expectations and Quality, x macro). Capped Target $ applies the Portfolio Engine's "
            "single-position, layer and section limits; Recommended Buy $ = Capped Target $ - Held $ (never below zero)."
        )
        st.info(
            "💡 Check these tickers for concentration and correlation risk on the "
            "**Portfolio Engine** page -- it picks up this scan's ticker list automatically."
        )

# ========================================================================
# TAB 2: Ad-Hoc Ticker Scan -- any ticker, outside the structural grid
# ========================================================================
with tab_adhoc:
    st.subheader("🔍 Scan any ticker(s) -- no structural grid membership required")
    st.caption(
        "For vetting an idea before deciding whether it belongs in structural_grid.py at all. "
        "Runs the exact same three engines and blend as the grid scan. Since there's no fixed "
        "structural weight here, sizing is optional and uses a hypothetical weight % you set below."
    )

    adhoc_text = st.text_area(
        "Ticker(s) -- comma, space, or newline separated",
        placeholder="e.g. NVDA, MSFT, 0700.HK",
        height=80, key="adhoc_tickers_input",
    )

    raw = adhoc_text.replace(",", " ").replace("\n", " ").split()
    adhoc_tickers = sorted(set(t.strip().upper() for t in raw if t.strip()))

    if adhoc_tickers:
        adhoc_core_tickers = st.multiselect(
            "Treat as core holdings? (affects Valuation Engine floor logic -- see Core Floor Settings "
            "in the sidebar)",
            options=adhoc_tickers, default=[], key="adhoc_core_select",
        )
    else:
        adhoc_core_tickers = []

    size_it = st.checkbox(
        "Size a suggested $ deployment using a hypothetical weight",
        value=False, key="adhoc_size_toggle",
        help="Off by default -- without a real structural weight from the grid, any $ figure here "
             "is purely illustrative (what deployment WOULD look like if this ticker got this weight).",
    )
    hypothetical_weight_pct = 0.0
    if size_it:
        hypothetical_weight_pct = st.number_input(
            "Hypothetical weight (% of total portfolio, applied to every ticker in this scan)",
            min_value=0.0, max_value=100.0, value=2.0, step=0.5, key="adhoc_weight_pct",
        ) / 100.0

    adhoc_run_clicked = st.button("🔍 Run Ad-Hoc Scan", type="primary", key="adhoc_run")

    st.divider()

    if not adhoc_run_clicked:
        st.info("Enter one or more tickers above and click **Run Ad-Hoc Scan**.")
    elif not adhoc_tickers:
        st.warning("Enter at least one ticker first.")
    else:
        results = []
        total = len(adhoc_tickers)
        completed = 0
        progress = st.progress(0.0, text="Starting scan...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, total)) as executor:
            future_to_ticker = {
                executor.submit(scan_ticker, ticker, ticker in adhoc_core_tickers): ticker
                for ticker in adhoc_tickers
            }
            for future in concurrent.futures.as_completed(future_to_ticker):
                ticker = future_to_ticker[future]
                completed += 1
                progress.progress(completed / total, text=f"Scanned {ticker} ({completed}/{total})")

                row = future.result()
                deployment_mult = row.pop("Deployment Multiplier")
                if size_it and pd.notna(deployment_mult):
                    row["Hypothetical Weight"] = hypothetical_weight_pct
                    row["Pre-Portfolio-Risk $ Recommendation"] = hypothetical_weight_pct * total_portfolio_value * deployment_mult
                else:
                    row["Hypothetical Weight"] = np.nan
                    row["Pre-Portfolio-Risk $ Recommendation"] = np.nan

                results.append(row)

        progress.progress(1.0, text="Scan complete.")
        progress.empty()

        results_df = pd.DataFrame(results).sort_values("Conviction Score", ascending=False, na_position="last")
        col_order = ["Ticker", "Core", "Valuation Status", "Expectations Status", "Quality Status",
                     "Valuation Multiplier", "Expectations Burden", "Expectations Confidence", "Quality Score", "Quality Confidence", "Engines Complete", "Valuation Confidence", "Core Eligibility", "History Integrity", "Conviction Score",
                     "Hypothetical Weight", "Pre-Portfolio-Risk $ Recommendation", "Notes"]
        results_df = results_df[col_order]

        st.subheader("🏆 Ranked Conviction Output (ad-hoc)")
        st.dataframe(format_results(results_df), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download results (CSV)", results_df.to_csv(index=False).encode("utf-8"),
                           file_name="conviction_scan_adhoc.csv", mime="text/csv", key="dl_adhoc")

        failed = results_df[results_df["Notes"] != ""]
        if not failed.empty:
            with st.expander(f"⚠️ {len(failed)} ticker(s) had data issues"):
                st.dataframe(failed[["Ticker", "Notes"]], use_container_width=True, hide_index=True)

        st.caption(
            BLEND_CAPTION + (
                " Pre-Portfolio-Risk $ Recommendation = hypothetical weight x portfolio value x valuation multiplier "
                "(capped further by high Expectations burden or low Quality) x macro overlay -- purely "
                "illustrative, not tied to any actual portfolio target."
                if size_it else
                " No $ sizing was requested for this scan -- check 'Size a suggested $ deployment' above "
                "to see an illustrative figure."
            )
        )

        if not results_df.empty and st.session_state.get("adhoc_run"):
            st.info(
                "💡 Liked what you see? Add promising tickers to `structural_grid.py` (with a real "
                "section/layer/target weight) to include them in the main Structural Grid Scan going forward."
            )
