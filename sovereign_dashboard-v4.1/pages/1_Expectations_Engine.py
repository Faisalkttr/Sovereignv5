"""
Streamlit entry point for the Sovereign Expectations Engine.

DEPLOYMENT NOTE:
On Streamlit Community Cloud, set this file (streamlit_app.py) as the
"Main file path" in the app settings. app1.py contains only the engine
class and has no Streamlit UI code of its own, which is why the
previously-deployed app rendered a blank page.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines.expectations_engine import SovereignExpectationsEngine
from engines import valuation_engine

st.set_page_config(
    page_title="Sovereign Expectations Engine",
    page_icon="📊",
    layout="wide",
)

# ----------------------------------------------------------------------
# Cached data pulls — avoids re-hitting yfinance on every widget interaction
# ----------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner=False)
def run_engine(ticker: str, horizon: int, terminal_ps: float):
    """
    Runs the v3.0 pipeline. Uses the Valuation Engine's dataset (historical share counts, FX, reporting
    lag) when it can supply revenue and market cap; otherwise the engine's own reconstruction, which
    applies today's share count to history and is flagged as lower confidence.
    """
    engine = SovereignExpectationsEngine(ticker)
    df_data = None
    try:
        vdf, verr, vfreq, _fx = valuation_engine.get_hardened_valuation_data(ticker, 5)
        if not verr and vdf is not None:
            df_data = SovereignExpectationsEngine.shared_frame(vdf, vfreq)
    except Exception:
        df_data = None
    if df_data is None:
        df_data = engine.hydrate_standalone_data()
    metrics = engine.execute(df_data, terminal_ps=terminal_ps or None, horizon_years=horizon)
    return metrics, df_data


# ----------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------

st.sidebar.title("📊 Sovereign Expectations Engine")
st.sidebar.caption("Implied market expectations & priced-for-perfection risk")

ticker_input = st.sidebar.text_input("Ticker", value="AAPL").strip().upper()
horizon = st.sidebar.slider("Growth horizon (years)", 3, 10, 5,
                            help="Required and expected growth are both compared as CAGRs over this horizon.")
terminal_input = st.sidebar.number_input(
    "Terminal P/S (0 = historical median)", min_value=0.0, value=0.0, step=0.5,
    help="The sales multiple you assume the stock settles at. Default is the ticker's own historical median, "
         "one visible reference -- not an objectively correct fair-value multiple. Core/tactical status is not used.")
run_clicked = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

with st.sidebar.expander("Status legend"):
    for label, description in SovereignExpectationsEngine.EXPECTATIONS_STATUS_LEGEND.items():
        st.markdown(f"**{label}**  \n{description}")

# ----------------------------------------------------------------------
# Main panel
# ----------------------------------------------------------------------

st.title("Sovereign Expectations Engine")

if not ticker_input:
    st.info("Enter a ticker in the sidebar and click **Run Analysis** to begin.")
    st.stop()

if not run_clicked and "last_result" not in st.session_state:
    st.info("Click **Run Analysis** in the sidebar to fetch data and compute metrics.")
    st.stop()

if run_clicked:
    try:
        with st.spinner(f"Fetching data and computing expectations for {ticker_input}..."):
            metrics, df_data = run_engine(ticker_input, horizon, terminal_input)
        st.session_state["last_result"] = (ticker_input, metrics, df_data)
    except ValueError as e:
        st.error(f"Could not complete analysis: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Unexpected error while analyzing {ticker_input}: {e}")
        with st.expander("Show technical details"):
            st.exception(e)
        st.stop()

if "last_result" not in st.session_state:
    st.stop()

shown_ticker, metrics, df_data = st.session_state["last_result"]

# ----------------------------------------------------------------------
# Headline status
# ----------------------------------------------------------------------

st.subheader(f"{shown_ticker} — {metrics['Expectations Classification']}")

score = metrics["Expectations Burden Score"]
score_col, conf_col = st.columns([2, 1])
with score_col:
    if score == score:
        st.progress(min(max(score / 100, 0.0), 1.0))
        st.caption(f"Expectations Burden Score: {score:.1f} / 100  (0 = low burden, 100 = extreme). "
                   "A low burden means the implied requirement looks less demanding under the model's "
                   "assumptions, not that this is a good investment.")
    else:
        st.error("Insufficient evidence to score the expectations burden (no neutral value is assumed).")
with conf_col:
    st.caption(
        f"Evidence confidence: **{metrics['Expectations Confidence']}**  \n"
        f"Forward estimate: **{metrics['Forward Confidence']}** | Market-cap source: **{metrics['Market Cap Source']}**  \n"
        f"Terminal-multiple history: {metrics['Valuation Anchor Observation Count']} observations, "
        f"{metrics['Revenue Data Cadence']} revenue cadence"
    )
for note in metrics["Confidence Notes"]:
    st.warning(note)
cap = metrics["Expectations Cap"]
if cap == cap:
    st.info(f"Deployment cap {cap:.2f}x: " + "; ".join(metrics["Expectations Cap Reasons"]) +
            " (tiers carried over from v2.1; uncalibrated for the v3 score distribution)")

st.divider()

# ----------------------------------------------------------------------
# Key metrics
# ----------------------------------------------------------------------


def fmt_pct(x):
    return f"{x:.1%}" if x == x and np.isfinite(x) else "N/A"


def fmt_num(x, prefix="", suffix=""):
    return f"{prefix}{x:,.2f}{suffix}" if x == x and np.isfinite(x) else "N/A"


def fmt_money(x):
    if x != x or not np.isfinite(x):
        return "N/A"
    for divisor, label in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(x) >= divisor:
            return f"${x / divisor:,.2f}{label}"
    return f"${x:,.0f}"


c1, c2, c3, c4 = st.columns(4)
c1.metric("Current P/S", fmt_num(metrics["Current P/S"]))
c2.metric("Terminal P/S", fmt_num(metrics["Target Multiple Value"]), help=metrics["Target Multiple Label"])
c3.metric(f"Required revenue CAGR ({metrics['Horizon Years']}y)", fmt_pct(metrics["Required Revenue CAGR"]))
c4.metric(f"Expected CAGR, base ({metrics['Horizon Years']}y)", fmt_pct(metrics["Expected CAGR Base"]),
          help="First-year growth from analyst estimate (or realised trend) fading linearly to the "
               f"long-run assumption of {metrics['Long-Run Growth Assumption']:.1%}.")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Current Market Cap", fmt_money(metrics["Current Market Cap"]))
c6.metric("Current Revenue (TTM)", fmt_money(metrics["Current Revenue TTM"]))
c7.metric("Execution gap (base, pp)", fmt_pct(metrics["Execution Gap Base"]))
status = metrics["Catch-Up Status"]
years = metrics["Constant-Market-Cap Revenue Catch-Up Horizon (Years)"]
c8.metric("Constant-market-cap catch-up", f"{years:.1f} yrs" if years == years else status,
          help="Scenario only (market cap, target multiple and growth held constant) -- not a forecast of when valuation normalises.")

st.subheader("Scenarios")
scen = pd.DataFrame({
    "Scenario": ["Conservative", "Base", "Optimistic"],
    "First-year growth": [metrics["First-Year Growth Conservative"], metrics["First-Year Growth Base"], metrics["First-Year Growth Optimistic"]],
    "Expected CAGR": [metrics["Expected CAGR Conservative"], metrics["Expected CAGR Base"], metrics["Expected CAGR Optimistic"]],
    "Execution gap": [metrics["Execution Gap Conservative"], metrics["Execution Gap Base"], metrics["Execution Gap Optimistic"]],
})
st.dataframe(scen.style.format({c: "{:.1%}" for c in scen.columns[1:]}, na_rep="n/a"), hide_index=True, use_container_width=True)
st.caption(
    f"Required CAGR at other terminal multiples -- P25: {fmt_pct(metrics['Required CAGR @ P25 Terminal'])}, "
    f"median: {fmt_pct(metrics['Required CAGR @ Median Terminal'])}, P75: {fmt_pct(metrics['Required CAGR @ P75 Terminal'])}. "
    f"Historical median YoY growth {fmt_pct(metrics['Historical Median YoY Growth'])}, "
    f"volatility {fmt_pct(metrics['Historical Growth Volatility'])} ({metrics['Historical Growth Observations']} obs).")

st.caption(f"Forward source: {metrics['Forward Source Pipeline']}")

st.divider()

# ----------------------------------------------------------------------
# P/S history chart
# ----------------------------------------------------------------------

st.subheader("Historical P/S Ratio")

ps_series = df_data["PS_Ratio"].replace([np.inf, -np.inf], np.nan).dropna()

if ps_series.empty:
    st.info("No valid historical P/S series is available to chart for this ticker.")
else:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ps_series.index, y=ps_series.values,
        mode="lines", name="P/S Ratio", line=dict(width=2),
    ))
    fig.add_hline(
        y=metrics["Historical Median P/S"], line_dash="dot",
        annotation_text="Median", annotation_position="top left",
    )
    fig.add_hline(
        y=metrics["Historical 75th Percentile P/S"], line_dash="dash",
        annotation_text="75th pct", annotation_position="top left",
    )
    fig.add_hline(
        y=metrics["Historical 90th Percentile P/S"], line_dash="dashdot",
        annotation_text="90th pct", annotation_position="top left",
    )
    fig.add_hline(
        y=metrics["Current P/S"], line_color="red",
        annotation_text="Current", annotation_position="bottom left",
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="P/S Ratio",
        xaxis_title=None,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ----------------------------------------------------------------------
# Raw metrics / data
# ----------------------------------------------------------------------

with st.expander("Raw metrics"):
    metrics_df = pd.DataFrame(
        [(k, v) for k, v in metrics.items()],
        columns=["Metric", "Value"],
    )
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

with st.expander("Underlying price / revenue data (tail)"):
    st.dataframe(df_data.tail(50), use_container_width=True)

st.caption(
    "Data sourced from Yahoo Finance via yfinance. Estimates and classifications "
    "are for informational purposes only and are not investment advice."
)
