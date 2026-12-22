"""
Shared Yahoo data layer (one implementation instead of three).

  * label matching and the total-revenue row finder
  * statement fetching with alias handling and REAL exceptions surfaced
  * one yf.Ticker object per symbol, shared by every engine in a scan (so `.info` and statements are
    fetched from Yahoo once, not once per engine)
  * clear_all(): the single "clear every cache" entry point used by Home's button

Not an engine: engines import this, never each other.
"""
import re
import threading
import time

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

REVENUE_CANDIDATES = [
    "Total Revenue", "TotalRevenue", "Total Revenues", "Revenue", "Revenues",
    "Net Revenue", "Net Sales", "Total Net Sales", "Sales", "Net Sales Revenue",
    "Operating Revenue", "Total Operating Revenue",
]
REVENUE_EXCLUDE = (
    "cost", "expense", "growth", "pershare", "margin", "deferred", "unearned",
    "receivable", "interest", "gain", "loss", "tax", "percent", "other",
    "forecast", "estimate", "income",
)

# yfinance has renamed statement accessors across versions; try each alias.
STATEMENT_ALIASES = {
    "financials": ["financials", "income_stmt", "get_income_stmt"],
    "quarterly_financials": ["quarterly_financials", "quarterly_income_stmt"],
    "balance_sheet": ["balance_sheet", "balancesheet"],
    "quarterly_balance_sheet": ["quarterly_balance_sheet", "quarterly_balancesheet"],
    "cashflow": ["cashflow", "cash_flow"],
}


def norm_label(label) -> str:
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def first_present(df, candidates):
    """First candidate that exists in df.index: exact match, then case/space/punctuation-insensitive."""
    if df is None or df.empty:
        return None
    for label in candidates:
        if label in df.index:
            return label
    norm_map = {}
    for existing in df.index:
        norm_map.setdefault(norm_label(existing), existing)
    for label in candidates:
        hit = norm_map.get(norm_label(label))
        if hit is not None:
            return hit
    return None


def find_revenue_row(df):
    """
    Best TOTAL-revenue row label or None: candidate match first, then any label reading as a total
    revenue/sales line (largest latest value). A lone component line ("Product Revenue") is rejected --
    it would understate revenue and distort every ratio built on it.
    """
    if df is None or df.empty:
        return None
    label = first_present(df, REVENUE_CANDIDATES)
    if label is not None and df.loc[label].dropna().shape[0] > 0:
        return label
    best, best_val = None, -np.inf
    for lbl in df.index:
        n = norm_label(lbl)
        if ("revenue" in n or "sales" in n) and "total" in n and not any(x in n for x in REVENUE_EXCLUDE):
            row = pd.to_numeric(df.loc[lbl], errors="coerce").dropna()
            if row.empty:
                continue
            val = float(row.sort_index().iloc[-1])
            if val > best_val:
                best, best_val = lbl, val
    return best


def get_statement(stock, attr_name, errors=None):
    """
    One statement as a DataFrame (empty if unavailable), trying aliases. yfinance >= 1.x hides Yahoo-side
    failures (429 / timeout / block) as an EMPTY frame by default; we switch the real exceptions on for the
    call, restore the setting after, and record the cause in `errors[attr_name]` when a dict is given.
    """
    dbg, prev = None, None
    try:
        dbg = yf.config.debug
        prev = dbg.hide_exceptions
        dbg.hide_exceptions = False
    except Exception:
        dbg = None  # older yfinance without the config API
    try:
        for name in STATEMENT_ALIASES.get(attr_name, [attr_name]):
            try:
                attr = getattr(stock, name)
                result = attr() if callable(attr) else attr
                if isinstance(result, pd.DataFrame) and not result.empty:
                    return result
            except AttributeError:
                continue
            except Exception as e:
                if errors is not None:
                    errors[attr_name] = f"{type(e).__name__}: {str(e)[:160]}"
    finally:
        if dbg is not None:
            try:
                dbg.hide_exceptions = prev
            except Exception:
                pass
    return pd.DataFrame()


# --- one Ticker object per symbol -------------------------------------
_TICKERS = {}
_TICKERS_LOCK = threading.Lock()
TICKER_TTL_SECONDS = 1800


def get_ticker(symbol):
    """Shared yf.Ticker for this symbol (30 min TTL, thread-safe). Engines reuse its cached .info/statements."""
    key = str(symbol).upper().strip()
    now = time.time()
    with _TICKERS_LOCK:
        hit = _TICKERS.get(key)
        if hit is not None and now - hit[0] < TICKER_TTL_SECONDS:
            return hit[1]
        obj = yf.Ticker(key)
        _TICKERS[key] = (now, obj)
        return obj


def clear_all():
    """Clear EVERY cache the app uses: all st.cache_data entries (valuation, quality, macro, fundamentals,
    portfolio) and the shared Ticker objects. Home's own scan cache is cleared by Home."""
    with _TICKERS_LOCK:
        _TICKERS.clear()
    try:
        st.cache_data.clear()
    except Exception:
        pass
