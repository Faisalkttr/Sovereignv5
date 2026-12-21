"""
Sovereign Quality Engine v2.0
=============================
Answers: how strong and durable is this company's REPORTED FINANCIAL
QUALITY, independent of price (Valuation), priced-in growth (Expectations)
and timing (Macro)? It is a financial-quality classification, not a view on
moat, management or business-model durability.

STRUCTURE
  Financial Strength  (latest year): ROIC, FCF margin, net debt/EBITDA
  Financial Durability (multi-year): median ROIC, median FCF margin, share of
                        years with positive FCF, median gross margin and its
                        stability, leverage trend
  Shareholder Discipline: annualised share-count change over the longest
                        window available (~3-5y)
  Evidence Confidence:  share of the policy weight that was resolvable.
                        Reported separately -- a score built from 2 of 10
                        sub-scores is NOT the same as a score built from 10.

Business-model PROFILES (standard, financial, reit, utility, semiconductor,
royalty) re-weight or replace sub-scores; where the needed data (CET1, AFFO,
occupancy, reserves) is not in Yahoo statements the result is flagged
`manual_review` rather than scored.

Negative EBITDA is distinguished from unavailable EBITDA: leveraged with
non-positive EBITDA scores 0; net-cash with non-positive EBITDA gets a
modest score; unavailable EBITDA is simply excluded.

LIMITS: free Yahoo annual statements typically cover ~4 fiscal years, so
"multi-year" means 3-4 years, not a full cycle. Every threshold, weight,
confidence cut-off and cap is a stated, editable policy that has NOT been
backtested.
"""

import re

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

MODEL_VERSION = "v2.0"

QUALITY_STATUS_LEGEND = {
    "🟢 Fortress Quality": "High capital efficiency, strong margins, low leverage, minimal dilution -- and it has held up across years.",
    "✅ Strong Quality": "Solidly above-average financial quality across most metrics.",
    "🟡 Adequate Quality": "Middling quality -- no major red flags, no standout strengths either.",
    "🟠 Weak Quality": "Multiple metrics below healthy thresholds -- treat conviction cautiously.",
    "🔴 Fragile Quality": "Weak capital efficiency and/or high leverage and/or heavy dilution.",
    "⚪ Insufficient Data": "Not enough clean statement data (or too little of the scoring weight resolvable) to classify reliably.",
}

# v2.0 labels are FINANCIAL-quality classifications. They describe reported
# statement strength, not moat, management or business-model durability.

# ---------------------------------------------------------------------
# BUSINESS-MODEL PROFILES
# A generic ROIC/margin template misreads banks, REITs, utilities and
# royalty names. Each profile re-weights / replaces sub-scores. Profiles use
# only data Yahoo statements actually provide; metrics that need regulatory
# or property-level data (CET1, NPLs, AFFO, occupancy, reserves) cannot be
# scored, so those profiles set manual_review=True instead of pretending.
# ---------------------------------------------------------------------
PROFILE_TICKER_OVERRIDES = {"FNV": "royalty", "WPM": "royalty", "TPL": "royalty"}

# (sector-or-industry substring, profile) -- first match wins, lower-cased.
PROFILE_KEYWORDS = [
    ("reit", "reit"), ("real estate", "reit"),
    ("banks", "financial"), ("insurance", "financial"), ("credit services", "financial"),
    ("capital markets", "financial"), ("mortgage finance", "financial"), ("financial", "financial"),
    ("utilities", "utility"),
    ("semiconductor", "semiconductor"),
]

PROFILE_NOTES = {
    "standard": None,
    "financial": "Bank/financial profile: leverage, gross margin and invested-capital ROIC are not meaningful "
                 "for balance-sheet businesses, so ROE/ROA/equity-to-assets are scored instead. CET1, "
                 "credit losses, deposit mix and reserves are NOT available from Yahoo -- manual review required.",
    "reit": "REIT profile: ROIC and gross margin are replaced by operating-cash-flow margin and a "
            "REIT-appropriate leverage scale. AFFO, occupancy, lease maturity and debt maturity are NOT "
            "available from Yahoo -- manual review required.",
    "utility": "Utility profile: leverage and ROIC thresholds are relaxed for regulated, capital-intensive "
               "balance sheets. Regulatory-jurisdiction and rate-case risk are not scored.",
    "semiconductor": "Semiconductor profile: cyclical -- multi-year durability (median margins/ROIC, "
                     "stability) is weighted above the latest year.",
    "royalty": "Royalty/streaming profile: ROIC and margin templates built for operating companies are "
               "dropped; cash conversion, balance-sheet strength and dilution are scored. Reserve "
               "life, asset concentration and commodity exposure are NOT scored -- manual review required.",
}

# v1 name kept for compatibility: ticker-specific caveats (now mapped to the royalty profile note).
SECTOR_CAVEAT_TICKERS = {
    "FNV": PROFILE_NOTES["royalty"], "WPM": PROFILE_NOTES["royalty"],
    "TPL": "Land/royalty model -- unusually high margins are structural, not a quality signal in the "
           "normal operating-company sense. " + PROFILE_NOTES["royalty"],
}

PROFILE_MANUAL_REVIEW = {"financial", "reit", "royalty"}

# ---------------------------------------------------------------------
# EXPLICIT, EDITABLE THRESHOLD POLICY
# Each entry: list of (bound, score) pairs, evaluated top-down; first
# match wins. For higher_is_better the bound is a lower bound (value >=
# bound); otherwise an upper bound (value <= bound).
# ALL numbers here are stated policy, not discovered truth, and have NOT
# been backtested.
# ---------------------------------------------------------------------
QUALITY_THRESHOLDS = {
    "roic": {
        "higher_is_better": True,
        "bands": [(0.20, 100), (0.15, 80), (0.10, 60), (0.05, 40), (0.00, 20), (-np.inf, 0)],
    },
    "gross_margin": {
        "higher_is_better": True,
        "bands": [(0.60, 100), (0.40, 80), (0.25, 60), (0.10, 40), (0.00, 20), (-np.inf, 0)],
    },
    "fcf_margin": {
        "higher_is_better": True,
        "bands": [(0.20, 100), (0.10, 80), (0.05, 60), (0.00, 40), (-0.10, 20), (-np.inf, 0)],
    },
    "net_debt_to_ebitda": {
        "higher_is_better": False,
        # The top tier's upper bound must be a finite cutoff (0.0 = net cash),
        # not -inf: score_metric checks `value <= upper_bound`.
        "bands": [(0.0, 100), (1.0, 80), (2.0, 60), (3.5, 40), (5.0, 20), (np.inf, 0)],
    },
    "dilution_rate": {
        "higher_is_better": False,
        "bands": [(0.0, 100), (0.01, 80), (0.03, 60), (0.06, 40), (0.10, 20), (np.inf, 0)],
    },
    # ---- durability / stability metrics (v2.0) ----
    "fcf_positive_share": {   # share of available years with positive FCF
        "higher_is_better": True,
        "bands": [(1.0, 100), (0.80, 80), (0.60, 60), (0.40, 30), (-np.inf, 0)],
    },
    "gross_margin_stdev": {   # std-dev of annual gross margin (lower = more stable)
        "higher_is_better": False,
        "bands": [(0.02, 100), (0.04, 80), (0.07, 60), (0.12, 40), (0.20, 20), (np.inf, 0)],
    },
    "leverage_trend": {       # latest minus oldest ND/EBITDA (negative = deleveraging)
        "higher_is_better": False,
        "bands": [(-1.0, 100), (-0.25, 80), (0.25, 60), (1.0, 40), (2.0, 20), (np.inf, 0)],
    },
    # ---- financial-profile metrics ----
    "roe": {"higher_is_better": True,
            "bands": [(0.15, 100), (0.12, 80), (0.09, 60), (0.05, 40), (0.00, 20), (-np.inf, 0)]},
    "roa": {"higher_is_better": True,
            "bands": [(0.012, 100), (0.009, 80), (0.006, 60), (0.003, 40), (0.00, 20), (-np.inf, 0)]},
    "equity_ratio": {"higher_is_better": True,
                     "bands": [(0.10, 100), (0.08, 80), (0.06, 60), (0.04, 40), (0.02, 20), (-np.inf, 0)]},
    # ---- REIT / royalty cash conversion ----
    "ocf_margin": {"higher_is_better": True,
                   "bands": [(0.45, 100), (0.35, 80), (0.25, 60), (0.15, 40), (0.05, 20), (-np.inf, 0)]},
}

# Profile-specific replacement scales (same shape as above).
PROFILE_THRESHOLD_OVERRIDES = {
    "reit": {"net_debt_to_ebitda": {"higher_is_better": False,
                                    "bands": [(4.5, 100), (5.5, 80), (6.5, 60), (7.5, 40), (9.0, 20), (np.inf, 0)]},
             "leverage_trend": {"higher_is_better": False,
                                "bands": [(-1.0, 100), (-0.25, 80), (0.5, 60), (1.5, 40), (3.0, 20), (np.inf, 0)]}},
    "utility": {"net_debt_to_ebitda": {"higher_is_better": False,
                                       "bands": [(3.0, 100), (4.0, 80), (5.0, 60), (6.0, 40), (7.0, 20), (np.inf, 0)]},
                "roic": {"higher_is_better": True,
                         "bands": [(0.08, 100), (0.065, 80), (0.05, 60), (0.035, 40), (0.00, 20), (-np.inf, 0)]},
                "gross_margin": {"higher_is_better": True,
                                 "bands": [(0.40, 100), (0.30, 80), (0.20, 60), (0.10, 40), (0.00, 20), (-np.inf, 0)]}},
}

# Sub-score -> (raw metric key, threshold key, pillar, default weight).
# Pillars: strength = latest-year financial strength, durability = how it
# has held across years, discipline = shareholder dilution.
# Weights across all sub-scores sum to 1.0.
SUBSCORES = {
    "roic":               ("roic",               "roic",               "strength",   0.15),
    "fcf_margin":         ("fcf_margin",         "fcf_margin",         "strength",   0.15),
    "net_debt_to_ebitda": ("net_debt_to_ebitda", "net_debt_to_ebitda", "strength",   0.15),
    "roic_median":        ("roic_median",        "roic",               "durability", 0.10),
    "fcf_margin_median":  ("fcf_margin_median",  "fcf_margin",         "durability", 0.08),
    "fcf_positive_share": ("fcf_positive_share", "fcf_positive_share", "durability", 0.08),
    "gross_margin_median": ("gross_margin_median", "gross_margin",     "durability", 0.06),
    "gross_margin_stability": ("gross_margin_stdev", "gross_margin_stdev", "durability", 0.04),
    "leverage_trend":     ("leverage_trend",     "leverage_trend",     "durability", 0.04),
    "dilution_rate":      ("dilution_multi_year", "dilution_rate",     "discipline", 0.15),
}
# gross_margin (latest) is folded into the durability median; kept as a
# reported v1 key (below) for backward compatibility.
QUALITY_WEIGHTS = {k: v[3] for k, v in SUBSCORES.items()}

# Per-profile sub-score weights. A weight of 0 / omitted-from-dict means
# "not meaningful for this business model" and is EXCLUDED (not scored 0).
# Entries not present in SUBSCORES are profile-only sub-scores.
PROFILE_SUBSCORES = {
    "financial": {
        "roe":          ("roe", "roe", "strength", 0.25),
        "roa":          ("roa", "roa", "strength", 0.20),
        "equity_ratio": ("equity_ratio", "equity_ratio", "strength", 0.10),
        "roe_median":   ("roe_median", "roe", "durability", 0.20),
        "dilution_rate": ("dilution_multi_year", "dilution_rate", "discipline", 0.25),
    },
    "reit": {
        "ocf_margin":        ("ocf_margin", "ocf_margin", "strength", 0.25),
        "net_debt_to_ebitda": ("net_debt_to_ebitda", "net_debt_to_ebitda", "strength", 0.25),
        "ocf_margin_median": ("ocf_margin_median", "ocf_margin", "durability", 0.15),
        "leverage_trend":    ("leverage_trend", "leverage_trend", "durability", 0.10),
        "dilution_rate":     ("dilution_multi_year", "dilution_rate", "discipline", 0.25),
    },
    "royalty": {
        "ocf_margin":        ("ocf_margin", "ocf_margin", "strength", 0.20),
        "fcf_margin":        ("fcf_margin", "fcf_margin", "strength", 0.15),
        "net_debt_to_ebitda": ("net_debt_to_ebitda", "net_debt_to_ebitda", "strength", 0.15),
        "fcf_margin_median": ("fcf_margin_median", "fcf_margin", "durability", 0.10),
        "fcf_positive_share": ("fcf_positive_share", "fcf_positive_share", "durability", 0.15),
        "dilution_rate":     ("dilution_multi_year", "dilution_rate", "discipline", 0.25),
    },
}

# Weight multipliers applied to a base profile (renormalised afterwards).
PROFILE_PILLAR_MULTIPLIER = {
    "semiconductor": {"durability": 1.4},   # cyclical: judge through the cycle
}

# Pillar roll-up for the headline subscores (informational; the score is the
# weight-renormalised sum of sub-scores).
PILLARS = ("strength", "durability", "discipline")

# ---------------------------------------------------------------------
# DATA CONFIDENCE (share of policy weight that was actually resolvable)
# Proposed cut-offs, not validated.
# ---------------------------------------------------------------------
CONFIDENCE_BANDS = [(0.90, "High"), (0.75, "Moderate"), (0.50, "Low"), (-np.inf, "Insufficient")]

# ---------------------------------------------------------------------
# DEPLOYMENT CAPS (multiplier ceilings consumed by Home.py). The most
# restrictive applicable cap wins. Proposed policy, not backtested.
# ---------------------------------------------------------------------
CAP_SCORE_FRAGILE = (35, 0.50)     # score < 35
CAP_SCORE_WEAK = (50, 0.75)        # 35 <= score < 50
CAP_CONFIDENCE = {"Low": 0.50, "Insufficient": 0.0}   # 0.0 = no new capital pending manual review


def score_metric(value, metric_name, spec=None):
    """
    Maps a raw metric value to a 0-100 score using QUALITY_THRESHOLDS.
    Returns np.nan if value is None/NaN (metric unavailable -- excluded
    from the blend and re-weighted, not silently treated as zero).
    """
    if value is None or (isinstance(value, float) and (np.isnan(value) or not np.isfinite(value))):
        return np.nan

    spec = spec or QUALITY_THRESHOLDS[metric_name]
    bands = spec["bands"]

    if spec["higher_is_better"]:
        for lower_bound, score in bands:
            if value >= lower_bound:
                return score
    else:
        for upper_bound, score in bands:
            if value <= upper_bound:
                return score

    return 0


def classify_quality(score):
    """Maps a blended 0-100 Quality Score to a status label."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "⚪ Insufficient Data"
    if score >= 80:
        return "🟢 Fortress Quality"
    elif score >= 65:
        return "✅ Strong Quality"
    elif score >= 50:
        return "🟡 Adequate Quality"
    elif score >= 35:
        return "🟠 Weak Quality"
    else:
        return "🔴 Fragile Quality"


def _norm_label(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def _first_present(df, candidates):
    """
    Returns the first row label from `candidates` present in df.index. Exact
    match first, then a case/space/punctuation-insensitive match, so label
    variants from Yahoo's Morningstar-based statements still resolve.
    """
    if df is None or df.empty:
        return None
    for label in candidates:
        if label in df.index:
            return label
    norm_map = {}
    for existing in df.index:
        norm_map.setdefault(_norm_label(existing), existing)
    for label in candidates:
        hit = norm_map.get(_norm_label(label))
        if hit is not None:
            return hit
    return None


_REVENUE_CANDIDATES = [
    "Total Revenue", "TotalRevenue", "Total Revenues", "Revenue", "Revenues",
    "Net Revenue", "Net Sales", "Total Net Sales", "Sales", "Operating Revenue",
    "Total Operating Revenue",
]
_REVENUE_EXCLUDE = (
    "cost", "expense", "growth", "pershare", "margin", "deferred", "unearned",
    "receivable", "interest", "gain", "loss", "tax", "percent", "other",
    "forecast", "estimate", "income",
)


def _find_revenue_row(df):
    """
    Best total-revenue row label or None: candidate match first, then any label
    reading as a TOTAL revenue/sales line (largest latest value). A lone
    component line ("Product Revenue") is deliberately rejected -- it would
    understate revenue and distort every margin built on it.
    """
    if df is None or df.empty:
        return None
    label = _first_present(df, _REVENUE_CANDIDATES)
    if label is not None and df.loc[label].dropna().shape[0] > 0:
        return label
    best, best_val = None, -np.inf
    for lbl in df.index:
        n = _norm_label(lbl)
        if ("revenue" in n or "sales" in n) and "total" in n and not any(x in n for x in _REVENUE_EXCLUDE):
            row = pd.to_numeric(df.loc[lbl], errors="coerce").dropna()
            if row.empty:
                continue
            val = float(row.sort_index().iloc[-1])
            if val > best_val:
                best, best_val = lbl, val
    return best


# yfinance has renamed statement accessors across versions; try each alias.
_STATEMENT_ALIASES = {
    "financials": ["financials", "income_stmt"],
    "balance_sheet": ["balance_sheet", "balancesheet"],
    "cashflow": ["cashflow", "cash_flow"],
}


def _safe_get_statement(stock, attr_name, errors):
    """
    Fetches one statement, trying aliases, and records the REAL exception.
    yfinance >= 1.x defaults to config.debug.hide_exceptions = True, which turns
    a Yahoo-side failure (429 / timeout / block) into a silently EMPTY frame --
    indistinguishable from "this ticker has no data". We switch the real
    exceptions back on for the call and restore the setting afterwards.
    """
    dbg, prev = None, None
    try:
        dbg = yf.config.debug
        prev = dbg.hide_exceptions
        dbg.hide_exceptions = False
    except Exception:
        dbg = None  # older yfinance without the config API

    try:
        for name in _STATEMENT_ALIASES.get(attr_name, [attr_name]):
            try:
                result = getattr(stock, name)
                result = result() if callable(result) else result
                if isinstance(result, pd.DataFrame) and not result.empty:
                    return result
            except AttributeError:
                continue
            except Exception as e:
                errors[attr_name] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        if dbg is not None:
            try:
                dbg.hide_exceptions = prev
            except Exception:
                pass
    return pd.DataFrame()


def _latest_value(df, row_label):
    """Returns the most recent (first) column's value for a row label, or NaN."""
    if df is None or df.empty or row_label is None or row_label not in df.index:
        return np.nan
    row = df.loc[row_label].dropna()
    return row.iloc[0] if not row.empty else np.nan


def _prior_year_value(df, row_label):
    """Returns the second-most-recent column's value for a row label (YoY comparison), or NaN."""
    if df is None or df.empty or row_label is None or row_label not in df.index:
        return np.nan
    row = df.loc[row_label].dropna()
    return row.iloc[1] if len(row) > 1 else np.nan


_SHARE_ROWS_INCOME = ["Diluted Average Shares", "DilutedAverageShares", "Basic Average Shares",
                      "BasicAverageShares", "Weighted Average Shares Diluted"]
_SHARE_ROWS_BALANCE = ["Ordinary Shares Number", "OrdinarySharesNumber", "Share Issued", "ShareIssued"]


def _dilution_from_row(df, candidates):
    """
    Annualised share-count change from the two most recent NON-NaN points of the
    first usable row in `candidates`. Yahoo often leaves the newest or oldest year blank,
    so gaps are skipped and a gap longer than one year is annualised, not read as one year.
    Returns (rate, shares_now, shares_prior) or None.
    """
    if df is None or df.empty:
        return None
    for label in candidates:
        row_label = _first_present(df, [label])
        if row_label is None:
            continue
        row = pd.to_numeric(df.loc[row_label], errors="coerce").dropna()
        row = row[row > 0]
        if len(row) < 2:
            continue
        try:
            row.index = pd.to_datetime(row.index)
            row = row.sort_index(ascending=False)
            years = (row.index[0] - row.index[1]).days / 365.25
        except Exception:
            years = 1.0  # unparseable column labels: assume yfinance's newest-first annual order
        now, prior = float(row.iloc[0]), float(row.iloc[1])
        ratio = now / prior
        rate = ratio - 1.0 if not (1.5 < years < 10) else ratio ** (1.0 / years) - 1.0
        return rate, now, prior
    return None


def _dilution_from_share_history(stock):
    """Fallback: yfinance share-count history, latest vs the point nearest one year earlier."""
    try:
        hist = stock.get_shares_full(start=(pd.Timestamp.today() - pd.Timedelta(days=800)).strftime("%Y-%m-%d"))
        if hist is None or len(hist) < 2:
            return None
        hist = pd.to_numeric(hist, errors="coerce").dropna()
        hist = hist[hist > 0]
        hist.index = pd.to_datetime(hist.index).tz_localize(None)
        hist = hist.sort_index()
        latest_date, now = hist.index[-1], float(hist.iloc[-1])
        target = latest_date - pd.Timedelta(days=365)
        older = hist[hist.index <= target + pd.Timedelta(days=45)]
        if older.empty:
            return None
        prior = float(older.iloc[-1])
        return now / prior - 1.0, now, prior
    except Exception:
        return None


def get_dilution(stock, income, balance):
    """Tries income-statement rows, then balance-sheet rows, then share history. -> (rate, now, prior, source)."""
    for df, labels, src in ((income, _SHARE_ROWS_INCOME, "income statement"),
                            (balance, _SHARE_ROWS_BALANCE, "balance sheet")):
        res = _dilution_from_row(df, labels)
        if res:
            return (*res, src)
    res = _dilution_from_share_history(stock)
    if res:
        return (*res, "share history")
    return np.nan, np.nan, np.nan, "unavailable"


# ---------------------------------------------------------------------
# MULTI-YEAR EXTRACTION (v2.0)
# ---------------------------------------------------------------------
def _yr_series(df, candidates):
    """Row as a float Series indexed by fiscal YEAR (int), newest first; empty if absent."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    label = _first_present(df, candidates)
    if label is None:
        return pd.Series(dtype=float)
    row = pd.to_numeric(df.loc[label], errors="coerce")
    try:
        row.index = pd.to_datetime(row.index).year
    except Exception:
        return pd.Series(dtype=float)
    row = row[~row.index.duplicated(keep="first")]
    return row.sort_index(ascending=False)


def _clean(series):
    return series.replace([np.inf, -np.inf], np.nan).dropna()


def _median(series):
    c = _clean(series)
    return float(c.median()) if len(c) >= 2 else np.nan


def _multi_year_dilution(df_list, candidates):
    """Annualised share change from the oldest to newest positive point (needs >=3 points spanning >=2y)."""
    for df in df_list:
        ser = _clean(_yr_series(df, candidates))
        ser = ser[ser > 0]
        if len(ser) >= 3:
            span = ser.index.max() - ser.index.min()
            if span >= 2:
                return float((ser.iloc[0] / ser.iloc[-1]) ** (1.0 / span) - 1.0), int(len(ser))
    return np.nan, 0


def _multi_year_metrics(income, balance, cashflow):
    """Per-year ROIC, margins, FCF, leverage, ROE and summary statistics. All values are floats or NaN."""
    rev_label = _find_revenue_row(income)
    rev = _yr_series(income, [rev_label]) if rev_label else pd.Series(dtype=float)
    gp = _yr_series(income, ["Gross Profit", "GrossProfit"])
    if gp.empty and not rev.empty:
        cogs = _yr_series(income, ["Cost Of Revenue", "CostOfRevenue"])
        gp = rev - cogs
    ebit = _yr_series(income, ["EBIT", "Operating Income", "OperatingIncome",
                               "Total Operating Profit/Loss", "Total Operating Profit Loss"])
    tax = _yr_series(income, ["Tax Provision", "TaxProvision"])
    pretax = _yr_series(income, ["Pretax Income", "PretaxIncome"])
    ni = _yr_series(income, ["Net Income Common Stockholders", "Net Income", "NetIncome"])
    debt = _yr_series(balance, ["Total Debt", "TotalDebt"])
    equity = _yr_series(balance, ["Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity"])
    cash = _yr_series(balance, ["Cash And Cash Equivalents", "CashAndCashEquivalents",
                                "Cash Cash Equivalents And Short Term Investments"])
    assets = _yr_series(balance, ["Total Assets", "TotalAssets"])
    ocf = _yr_series(cashflow, ["Operating Cash Flow", "OperatingCashFlow",
                                "Total Cash From Operating Activities"])
    capex = _yr_series(cashflow, ["Capital Expenditure", "CapitalExpenditure"])
    da = _yr_series(cashflow, ["Depreciation And Amortization", "DepreciationAndAmortization", "Depreciation"])

    rate = (tax / pretax).where(pretax != 0).clip(0.0, 0.40).fillna(0.21) if not tax.empty and not pretax.empty \
        else pd.Series(0.21, index=ebit.index)
    nopat = ebit * (1 - rate.reindex(ebit.index).fillna(0.21))
    ic = (debt.reindex(equity.index.union(debt.index)).fillna(0) + equity.reindex(equity.index.union(debt.index)).fillna(0)
          - cash.reindex(equity.index.union(debt.index)).fillna(0))
    ic = ic[(debt.reindex(ic.index).notna()) | (equity.reindex(ic.index).notna())]
    roic = (nopat / ic.where(ic > 0)) if not nopat.empty and not ic.empty else pd.Series(dtype=float)
    gm = (gp / rev.where(rev != 0)) if not gp.empty and not rev.empty else pd.Series(dtype=float)
    fcf = (ocf - capex.abs()) if not ocf.empty and not capex.empty else pd.Series(dtype=float)
    fcf_m = fcf / rev.where(rev != 0) if not fcf.empty and not rev.empty else pd.Series(dtype=float)
    ocf_m = ocf / rev.where(rev != 0) if not ocf.empty and not rev.empty else pd.Series(dtype=float)
    ebitda = (ebit + da.reindex(ebit.index)).where(da.reindex(ebit.index).notna(), ebit) if not ebit.empty \
        else pd.Series(dtype=float)
    nd = (debt - cash) if not debt.empty and not cash.empty else pd.Series(dtype=float)
    lev = (nd / ebitda.where(ebitda > 0)) if not nd.empty and not ebitda.empty else pd.Series(dtype=float)
    roe = (ni / equity.where(equity > 0)) if not ni.empty and not equity.empty else pd.Series(dtype=float)
    roa = (ni / assets.where(assets > 0)) if not ni.empty and not assets.empty else pd.Series(dtype=float)
    eq_ratio = (equity / assets.where(assets > 0)) if not equity.empty and not assets.empty else pd.Series(dtype=float)

    def latest(series):
        c = _clean(series)
        return float(c.iloc[0]) if len(c) else np.nan

    fcf_clean = _clean(fcf)
    lev_clean = _clean(lev)
    gm_clean = _clean(gm)
    out = {
        "roic_median": _median(roic),
        "fcf_margin_median": _median(fcf_m),
        "fcf_positive_share": float((fcf_clean > 0).mean()) if len(fcf_clean) >= 3 else np.nan,
        "gross_margin_median": _median(gm),
        "gross_margin_stdev": float(gm_clean.std(ddof=0)) if len(gm_clean) >= 3 else np.nan,
        "leverage_trend": float(lev_clean.iloc[0] - lev_clean.iloc[-1]) if len(lev_clean) >= 3 else np.nan,
        "roe": latest(roe), "roe_median": _median(roe), "roa": latest(roa), "equity_ratio": latest(eq_ratio),
        "ocf_margin": latest(ocf_m), "ocf_margin_median": _median(ocf_m),
        "years_used": int(max(len(_clean(roic)), len(_clean(fcf_m)), len(gm_clean), 0)),
        "_series": {name: {int(y): float(v) for y, v in _clean(ser).items()}
                    for name, ser in (("roic", roic), ("fcf_margin", fcf_m), ("gross_margin", gm),
                                      ("net_debt_to_ebitda", lev), ("roe", roe))},
    }
    return out


def resolve_profile(ticker, sector="", industry=""):
    """Business-model profile from a ticker override, else Yahoo sector/industry keywords."""
    t = (ticker or "").upper()
    if t in PROFILE_TICKER_OVERRIDES:
        return PROFILE_TICKER_OVERRIDES[t]
    text = f"{industry or ''} {sector or ''}".lower()
    for key, prof in PROFILE_KEYWORDS:
        if key in text:
            return prof
    return "standard"



class _QualityFetchError(Exception):
    """Carries a failed fetch out of the cached function so st.cache_data does NOT store it."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


@st.cache_data(ttl=86400)
def _cached_quality_data(ticker: str):
    # st.cache_data stores return values, never exceptions. Returning
    # (None, "error") used to cache a transient Yahoo failure for 24h. Raising
    # keeps failures out of the cache so the next call retries.
    metrics, err = _build_quality_data(ticker)
    if metrics is None:
        raise _QualityFetchError(err or "Unknown quality data failure.")
    return metrics, err


def get_quality_data(ticker: str):
    """Public API (unchanged): (metrics | None, error | None). Successes cached 24h, failures are not."""
    try:
        return _cached_quality_data(ticker)
    except _QualityFetchError as e:
        return None, e.message


# keep `get_quality_data.clear()` working for any caller that clears the cache
get_quality_data.clear = _cached_quality_data.clear


def _build_quality_data(ticker: str):
    """
    Fetches annual income statement, balance sheet, and cash flow data and
    derives the five raw quality metrics. Uses annual statements (not TTM)
    since ROIC/leverage are balance-sheet-anchored, point-in-time measures
    where TTM splicing (useful for revenue in the other engines) doesn't
    apply the same way.

    Returns (metrics: dict | None, error: str | None)
    metrics keys: roic, gross_margin, fcf_margin, net_debt_to_ebitda,
                  dilution_rate, plus raw components for transparency.
    """
    try:
        stock = yf.Ticker(ticker)

        fetch_errors = {}
        income = _safe_get_statement(stock, "financials", fetch_errors)
        balance = _safe_get_statement(stock, "balance_sheet", fetch_errors)
        cashflow = _safe_get_statement(stock, "cashflow", fetch_errors)

        if income.empty and balance.empty and cashflow.empty:
            return None, (
                "No annual financial statement data returned for this ticker. "
                "If fetch errors are listed this is Yahoo throttling/blocking this host "
                f"(not a data problem). Fetch errors: {fetch_errors or 'none raised'}."
            )

        # --- Revenue & margins ---
        revenue_row = _find_revenue_row(income)
        revenue = _latest_value(income, revenue_row)

        gross_profit_row = _first_present(income, ["Gross Profit", "GrossProfit"])
        gross_profit = _latest_value(income, gross_profit_row)
        if np.isnan(gross_profit) and revenue_row:
            cogs_row = _first_present(income, ["Cost Of Revenue", "CostOfRevenue"])
            cogs = _latest_value(income, cogs_row)
            gross_profit = revenue - cogs if not np.isnan(cogs) else np.nan

        gross_margin = gross_profit / revenue if revenue and not np.isnan(gross_profit) and revenue != 0 else np.nan

        # --- ROIC ---
        ebit_row = _first_present(income, ["EBIT", "Operating Income", "OperatingIncome",
                                           "Total Operating Profit/Loss", "Total Operating Profit Loss"])
        ebit = _latest_value(income, ebit_row)

        tax_row = _first_present(income, ["Tax Provision", "TaxProvision"])
        pretax_row = _first_present(income, ["Pretax Income", "PretaxIncome"])
        tax_provision = _latest_value(income, tax_row)
        pretax_income = _latest_value(income, pretax_row)

        if not np.isnan(tax_provision) and not np.isnan(pretax_income) and pretax_income != 0:
            effective_tax_rate = np.clip(tax_provision / pretax_income, 0.0, 0.40)
        else:
            effective_tax_rate = 0.21  # US statutory corporate rate fallback

        nopat = ebit * (1 - effective_tax_rate) if not np.isnan(ebit) else np.nan

        debt_row = _first_present(balance, ["Total Debt", "TotalDebt"])
        total_debt = _latest_value(balance, debt_row)
        if np.isnan(total_debt):
            ltd_row = _first_present(balance, ["Long Term Debt", "LongTermDebt"])
            std_row = _first_present(balance, ["Current Debt", "CurrentDebt", "Short Long Term Debt"])
            ltd = _latest_value(balance, ltd_row)
            std = _latest_value(balance, std_row)
            total_debt = np.nansum([ltd, std]) if not (np.isnan(ltd) and np.isnan(std)) else np.nan

        equity_row = _first_present(balance, ["Stockholders Equity", "Total Stockholder Equity",
                                               "Common Stock Equity"])
        total_equity = _latest_value(balance, equity_row)

        cash_row = _first_present(balance, ["Cash And Cash Equivalents", "CashAndCashEquivalents",
                                             "Cash Cash Equivalents And Short Term Investments"])
        cash = _latest_value(balance, cash_row)

        invested_capital = np.nansum([total_debt, total_equity]) - (cash if not np.isnan(cash) else 0) \
            if not (np.isnan(total_debt) and np.isnan(total_equity)) else np.nan

        roic = nopat / invested_capital if (
            not np.isnan(nopat) and not np.isnan(invested_capital) and invested_capital > 0
        ) else np.nan

        # --- FCF margin ---
        ocf_row = _first_present(cashflow, ["Operating Cash Flow", "OperatingCashFlow",
                                             "Total Cash From Operating Activities"])
        capex_row = _first_present(cashflow, ["Capital Expenditure", "CapitalExpenditure"])
        ocf = _latest_value(cashflow, ocf_row)
        capex = _latest_value(cashflow, capex_row)
        fcf = ocf - abs(capex) if not np.isnan(ocf) and not np.isnan(capex) else np.nan
        fcf_margin = fcf / revenue if not np.isnan(fcf) and revenue else np.nan

        # --- Net Debt / EBITDA ---
        da_row = _first_present(cashflow, ["Depreciation And Amortization", "DepreciationAndAmortization",
                                            "Depreciation"])
        d_and_a = _latest_value(cashflow, da_row)
        ebitda = ebit + d_and_a if not np.isnan(ebit) and not np.isnan(d_and_a) else ebit

        net_debt = total_debt - cash if not np.isnan(total_debt) and not np.isnan(cash) else np.nan
        net_debt_to_ebitda = (
            net_debt / ebitda if not np.isnan(net_debt) and not np.isnan(ebitda) and ebitda > 0 else np.nan
        )

        # --- Dilution ---
        dilution_rate, shares_now, shares_prior, dilution_source = get_dilution(stock, income, balance)
        # If every route failed, record which share-like rows Yahoo DID return so the cause is visible.
        share_rows_seen = ""
        if dilution_source == "unavailable":
            seen = [f"{name}: {lbl}" for name, df in (("income", income), ("balance", balance))
                    if df is not None and not df.empty
                    for lbl in df.index if "share" in str(lbl).lower()]
            share_rows_seen = "; ".join(seen) or "no share-count rows returned by Yahoo"

        multi = _multi_year_metrics(income, balance, cashflow)
        dil_multi, dil_points = _multi_year_dilution(
            (income, balance), _SHARE_ROWS_INCOME if not income.empty else _SHARE_ROWS_BALANCE)
        if np.isnan(dil_multi):
            dil_multi, dil_points = _multi_year_dilution((balance,), _SHARE_ROWS_BALANCE)
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        sector, industry = info.get("sector", "") or "", info.get("industry", "") or ""

        # EBITDA state: negative EBITDA is information, unavailable EBITDA is not.
        if np.isnan(ebitda):
            ebitda_state = "unavailable"
        elif ebitda > 0:
            ebitda_state = "positive"
        else:
            ebitda_state = "non_positive"

        metrics = {
            "roic": roic,
            "gross_margin": gross_margin,
            "fcf_margin": fcf_margin,
            "net_debt_to_ebitda": net_debt_to_ebitda,
            "dilution_rate": dilution_rate,
            "dilution_multi_year": dil_multi,
            **{k: v for k, v in multi.items() if not k.startswith("_")},
            "_series": multi["_series"], "_dilution_points": dil_points,
            "_ebitda_state": ebitda_state, "_sector": sector, "_industry": industry,
            # raw components, kept for the standalone page's transparency panel
            "_revenue": revenue, "_gross_profit": gross_profit, "_ebit": ebit,
            "_nopat": nopat, "_invested_capital": invested_capital, "_fcf": fcf,
            "_net_debt": net_debt, "_ebitda": ebitda,
            "_shares_now": shares_now, "_shares_prior": shares_prior, "_dilution_source": dilution_source, "_share_rows_seen": share_rows_seen,
            "_effective_tax_rate": effective_tax_rate,
        }

        if all(np.isnan(metrics[k]) for k in ("roic", "gross_margin", "fcf_margin", "net_debt_to_ebitda", "dilution_rate")):
            return None, (
                "All five quality metrics were unresolvable from available statement rows. "
                f"income labels={[str(x) for x in income.index[:12]]}, "
                f"balance labels={[str(x) for x in balance.index[:8]]}, "
                f"cashflow labels={[str(x) for x in cashflow.index[:8]]}. "
                f"Fetch errors: {fetch_errors or 'none'}."
            )

        return metrics, None

    except Exception as e:
        return None, f"Fatal quality data pipeline error: {e}"


def _profile_table(profile):
    """Sub-score table (name -> (raw key, threshold key, pillar, weight)) after profile adjustments."""
    table = dict(PROFILE_SUBSCORES.get(profile) or SUBSCORES)
    mult = PROFILE_PILLAR_MULTIPLIER.get(profile, {})
    return {k: (r, t, p, w * mult.get(p, 1.0)) for k, (r, t, p, w) in table.items()}


def _score_leverage(metrics, spec):
    """
    Leverage score distinguishing the three EBITDA situations.
      positive EBITDA        -> banded score of net debt / EBITDA
      non-positive EBITDA    -> net debt > 0: 0 (indebted and not earning it);
                                net cash/zero debt: 40 (not leveraged, but not earning either)
      unavailable            -> NaN (excluded and reflected in data confidence)
    The 40 for net-cash/non-positive-EBITDA is an arbitrary policy choice.
    """
    state = metrics.get("_ebitda_state")
    if state == "non_positive":
        nd = metrics.get("_net_debt")
        if nd is None or (isinstance(nd, float) and np.isnan(nd)):
            return np.nan
        return 0.0 if nd > 0 else 40.0
    if state == "unavailable":
        return np.nan
    return score_metric(metrics.get("net_debt_to_ebitda"), "net_debt_to_ebitda", spec)


def _confidence_label(weight):
    for floor, label in CONFIDENCE_BANDS:
        if weight >= floor:
            return label
    return "Insufficient"


def compute_deployment_cap(score, confidence_label):
    """Most restrictive of the score cap and the confidence cap. -> (cap | nan, [reasons])."""
    caps, reasons = [], []
    if score is not None and not (isinstance(score, float) and np.isnan(score)):
        if score < CAP_SCORE_FRAGILE[0]:
            caps.append(CAP_SCORE_FRAGILE[1]); reasons.append(f"Quality score {score:.0f} < {CAP_SCORE_FRAGILE[0]}")
        elif score < CAP_SCORE_WEAK[0]:
            caps.append(CAP_SCORE_WEAK[1]); reasons.append(f"Quality score {score:.0f} < {CAP_SCORE_WEAK[0]}")
    if confidence_label in CAP_CONFIDENCE:
        caps.append(CAP_CONFIDENCE[confidence_label])
        reasons.append(f"Data confidence {confidence_label}")
    return (min(caps) if caps else np.nan), reasons


def compute_quality_score(ticker: str, metrics: dict, profile: str = None):
    """
    v2.0 scoring. Returns a dict that keeps the v1 keys
    (quality_score, classification, component_scores, available_weight,
    sector_caveat) and adds strength_score, durability_score,
    discipline_score, data_confidence, confidence_label, deployment_cap,
    cap_reasons, profile, manual_review, years_used.

    The headline score is re-normalised over resolvable sub-scores, but
    `data_confidence` (= resolvable policy weight) is reported and, when
    low, caps deployment -- so thin evidence can no longer masquerade as
    a clean 100.
    """
    profile = profile or resolve_profile(ticker, metrics.get("_sector", ""), metrics.get("_industry", ""))
    table = _profile_table(profile)
    overrides = PROFILE_THRESHOLD_OVERRIDES.get(profile, {})

    component_scores = {}
    for name, (raw_key, thr_key, _pillar, _w) in table.items():
        spec = overrides.get(thr_key)
        if name == "net_debt_to_ebitda":
            component_scores[name] = _score_leverage(metrics, spec)
        else:
            raw = metrics.get(raw_key)
            if raw is None and raw_key == "dilution_multi_year":
                raw = metrics.get("dilution_rate")
            if raw_key == "dilution_multi_year" and (raw is None or (isinstance(raw, float) and np.isnan(raw))):
                raw = metrics.get("dilution_rate")  # fall back to the latest-pair rate
            component_scores[name] = score_metric(raw, thr_key, spec)

    # v1-compatible latest-year gross margin score (reported, not weighted)
    component_scores.setdefault("gross_margin", score_metric(metrics.get("gross_margin"), "gross_margin",
                                                             overrides.get("gross_margin")))

    avail = {k: v for k, v in component_scores.items() if k in table and not np.isnan(v)}
    total_policy = sum(w for (_r, _t, _p, w) in table.values())
    avail_weight = sum(table[k][3] for k in avail)
    confidence = avail_weight / total_policy if total_policy else 0.0
    conf_label = _confidence_label(confidence)

    def pillar_score(pillar):
        items = [(v, table[k][3]) for k, v in avail.items() if table[k][2] == pillar]
        w = sum(x[1] for x in items)
        return sum(v * wt for v, wt in items) / w if w else np.nan

    if avail:
        score = sum(v * table[k][3] for k, v in avail.items()) / avail_weight
    else:
        score = np.nan
    # Insufficient evidence is never labelled as a quality tier.
    classification = classify_quality(np.nan if conf_label == "Insufficient" else score)
    cap, reasons = compute_deployment_cap(score, conf_label)

    note = PROFILE_NOTES.get(profile)
    caveat = SECTOR_CAVEAT_TICKERS.get((ticker or "").upper()) or note
    manual = profile in PROFILE_MANUAL_REVIEW
    if manual:
        reasons.append(f"Manual review: {profile} profile needs data not available from Yahoo (no numeric cap applied)")

    return {
        "quality_score": score,
        "classification": classification,
        "component_scores": component_scores,
        "available_weight": confidence,   # v1 key: share of policy weight resolved (now profile-relative)
        "sector_caveat": caveat,
        "strength_score": pillar_score("strength"),
        "durability_score": pillar_score("durability"),
        "discipline_score": pillar_score("discipline"),
        "data_confidence": confidence,
        "confidence_label": conf_label,
        "deployment_cap": cap,
        "cap_reasons": reasons,
        "profile": profile,
        "manual_review": manual,
        "years_used": int(metrics.get("years_used", 0) or 0),
    }
