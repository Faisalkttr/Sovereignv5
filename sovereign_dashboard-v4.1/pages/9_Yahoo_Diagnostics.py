"""
Yahoo / yfinance diagnostics.

Tells you WHY an engine says "No usable revenue data": is Yahoo not answering
this host (timeouts, 429s), is the library version different from last week,
or did statements load but with unrecognised row names?  Also shows which
engine file/version the running app has actually imported (Streamlit keeps
old modules in memory until the app is fully restarted).
"""

import platform
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="Yahoo Diagnostics", page_icon="🩺", layout="wide")
st.title("🩺 Yahoo / yfinance Diagnostics")

# ---------------------------------------------------------------- environment
st.subheader("1. Environment (what is actually running)")
rows = [("Python", platform.python_version()), ("yfinance", getattr(yf, "__version__", "?"))]
try:
    import curl_cffi
    rows.append(("curl_cffi", getattr(curl_cffi, "__version__", "?")))
except Exception:
    rows.append(("curl_cffi", "not installed"))

try:
    from engines import expectations_engine as ee
    rows.append(("expectations_engine file", getattr(ee, "__file__", "?")))
    rows.append(("  has tolerant revenue lookup (patched)", str(hasattr(ee, "find_revenue_row"))))
except Exception as e:
    rows.append(("expectations_engine", f"import failed: {e}"))
try:
    from engines import valuation_engine as ve
    rows.append(("valuation_engine MODEL_VERSION", getattr(ve, "MODEL_VERSION", "?")))
except Exception as e:
    rows.append(("valuation_engine", f"import failed: {e}"))

st.dataframe(pd.DataFrame(rows, columns=["Item", "Value"]), hide_index=True)
st.caption(
    "If 'has tolerant revenue lookup' is False, the app is still running the OLD engine: "
    "replace engines/expectations_engine.py and fully stop/restart the app (reboot on Streamlit Cloud)."
)

# ---------------------------------------------------------------- live probes
st.subheader("2. Live Yahoo probes")
ticker = st.text_input("Ticker", value="AAPL").strip().upper()

if st.button("Run probes", type="primary") and ticker:
    results = []

    def probe(label, fn):
        t0 = time.time()
        try:
            out = fn()
            note = out if isinstance(out, str) else "ok"
            status = "✅"
        except Exception as e:  # show the REAL exception, not an empty result
            status, note = "❌", f"{type(e).__name__}: {str(e)[:220]}"
        results.append((label, status, f"{time.time() - t0:.1f}s", note))

    # make yfinance raise instead of silently returning empty frames
    prev = None
    try:
        prev = yf.config.debug.hide_exceptions
        yf.config.debug.hide_exceptions = False
    except Exception:
        pass

    tk = yf.Ticker(ticker)

    def _hist():
        h = tk.history(period="1mo")
        if h is None or h.empty:
            raise ValueError("empty price history")
        return f"{len(h)} rows, last close {h['Close'].dropna().iloc[-1]:.2f}"

    def _stmt(attr):
        def run():
            df = getattr(tk, attr)
            if df is None or df.empty:
                raise ValueError("empty DataFrame")
            rev = [str(i) for i in df.index if "revenue" in str(i).lower() or "sales" in str(i).lower()]
            return f"{df.shape[0]} rows x {df.shape[1]} periods; revenue-like rows: {rev[:6] or 'NONE'}"
        return run

    def _info():
        i = tk.info
        if not i:
            raise ValueError("empty info dict")
        return f"{len(i)} keys; totalRevenue={i.get('totalRevenue')}; sharesOutstanding={i.get('sharesOutstanding')}"

    def _fast():
        fi = tk.fast_info
        return f"shares={fi.get('shares')}, market_cap={fi.get('market_cap')}"

    probe("price history (1mo)", _hist)
    probe("financials (annual)", _stmt("financials"))
    probe("quarterly_financials", _stmt("quarterly_financials"))
    probe("info (quoteSummary/v7)", _info)
    probe("fast_info", _fast)

    try:
        if prev is not None:
            yf.config.debug.hide_exceptions = prev
    except Exception:
        pass

    st.dataframe(pd.DataFrame(results, columns=["Probe", "Result", "Time", "Detail"]),
                 hide_index=True)

    failed = [r for r in results if r[1] == "❌"]
    if len(failed) == len(results):
        st.error("Everything failed: Yahoo is not answering this host (timeout / 429 / blocked IP). "
                 "This is not a code or data-label problem. Retry later, or run the app from a different network.")
    elif any("price history" in r[0] and r[1] == "✅" for r in results) and failed:
        st.warning("Prices work but fundamentals/info fail: Yahoo is throttling the fundamentals endpoints for this host. "
                   "The engines cannot compute P/S until those return data.")
    elif not failed:
        st.success("All probes passed. If an engine still errors, it is running stale code (see section 1).")
