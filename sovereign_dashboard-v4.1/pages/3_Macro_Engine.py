import streamlit as st
import pandas as pd
import requests
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(page_title="Sovereign Macro Engine", layout="wide", page_icon="🛡️")

# --------------------------------------------------
# THEME / CSS
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }

/* Streamlit default title/caption restyle */
h1 { font-weight: 800 !important; letter-spacing: -0.02em; }

.sme-section-label {
    font-size: 12px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
    color: #8892a6; margin: 28px 0 10px 0; display: flex; align-items: center; gap: 8px;
}
.sme-section-label::after {
    content: ""; flex: 1; height: 1px; background: #232838; margin-left: 8px;
}

.sme-asof {
    display:inline-block; font-size:12px; color:#8892a6; background:#12161f;
    border:1px solid #232838; border-radius:999px; padding:4px 12px; margin-bottom:6px;
}

.sme-card {
    background: #12161f; border: 1px solid #232838; border-left: 4px solid var(--accent, #7fa8c9);
    border-radius: 12px; padding: 16px 18px; height: 100%;
}
.sme-card .lbl {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8892a6;
}
.sme-card .val {
    font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 700; color: #eef1f7; margin: 6px 0 2px 0;
}
.sme-card .delta { font-size: 13px; font-weight: 600; color: var(--accent, #7fa8c9); }
.sme-card .note { font-size: 11px; color: #6b7385; margin-top: 4px; }

.sme-badge {
    background: var(--bg, #12161f); border: 1px solid var(--accent, #7fa8c9); border-radius: 12px;
    padding: 16px 18px; text-align: center; height: 100%;
}
.sme-badge .lbl {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #8892a6;
}
.sme-badge .val {
    font-size: 19px; font-weight: 800; color: var(--accent, #7fa8c9); margin-top: 8px;
}
.sme-badge .note { font-size: 11px; color: #6b7385; margin-top: 6px; }

.sme-hero {
    border-radius: 16px; padding: 24px 28px; margin: 4px 0 26px 0;
    background: var(--bg, #12161f); border: 1px solid var(--accent, #7fa8c9);
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px;
}
.sme-hero .tag {
    font-size: 12px; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: #8892a6;
}
.sme-hero .phase {
    font-size: 30px; font-weight: 800; color: var(--accent, #7fa8c9); margin-top: 4px;
}
.sme-hero .side { text-align: right; font-size: 13px; color: #8892a6; line-height: 1.7; }
.sme-hero .side b { color: #eef1f7; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Sovereign Macro Execution Engine")
st.caption("Execution > Prediction  |  Survival First")

# --------------------------------------------------
# API CONFIG
# --------------------------------------------------
try:
    api_key = st.secrets.get("FRED_API_KEY")
except Exception:
    # st.secrets raises StreamlitSecretNotFoundError (instead of returning
    # None) when no secrets.toml exists at all -- which is the normal case
    # for a fresh local checkout of this app.
    api_key = None
if not api_key:
    api_key = st.sidebar.text_input("Enter FRED API Key", type="password")

if not api_key:
    st.warning("Enter FRED API Key")
    st.stop()

start_date = "2015-01-01"
end_date = datetime.now().strftime("%Y-%m-%d")

# --------------------------------------------------
# SOVEREIGN 15-YEAR ENGINE — USER INPUTS
# --------------------------------------------------
# These CANNOT be derived from FRED data -- they describe YOUR actual
# portfolio, which this engine has no independent visibility into. Manual
# entry here is intentional, not a placeholder: any "current allocation"
# or "drawdown" number this engine shows is only ever as accurate as what
# you enter.
st.sidebar.markdown("---")
st.sidebar.subheader("🏛️ Sovereign Engine Inputs")
current_alloc_pct = st.sidebar.slider(
    "Your current deployed % (risk sleeve vs. total investable cash)",
    min_value=0, max_value=100, value=50, step=1,
    help="What fraction of your investable money is currently deployed into the risk sleeve "
         "(everything except your dry-powder cash), as best you can estimate today."
)
current_alloc = current_alloc_pct / 100

portfolio_value_input = st.sidebar.number_input(
    "Today's total portfolio value (optional, for drawdown tracking)",
    min_value=0.0, value=0.0, step=100.0,
    help="Leave at 0 to skip drawdown tracking. If entered, this gets appended to a local "
         "history log each time you open the app so drawdown-from-peak can be computed over time."
)

log_snapshot_clicked = st.sidebar.button("📝 Log today's snapshot to history")

# --------------------------------------------------
# POSITIONING OVERLAY — USER INPUTS (manual, optional, off by default)
# --------------------------------------------------
# WHY MANUAL: unlike everything above the SERIES MAP below, none of these
# three proxies (index concentration, breadth, a VIX-term ratio) have a
# free FRED series -- FRED does not publish equity breadth or a
# short/long VIX ratio. This is not a placeholder to "fill in later with
# real data" inside this file; it is fundamentally the same kind of input
# as current_alloc above -- something only YOU can supply, from wherever
# you track it (your broker, a market-breadth site, CBOE VIX9D/VIX).
#
# OFF BY DEFAULT, ON PURPOSE: unlike current_alloc (which the rest of the
# engine already depended on), this is a brand-new overlay being added on
# top of an otherwise-working governor. Defaulting it to enabled would mean
# governed_target silently changes the moment this code ships, driven by
# three numbers nobody has entered or reviewed for today. Leaving it off
# until you deliberately turn it on and enter today's estimates keeps that
# a conscious choice rather than a silent behavior change.
st.sidebar.markdown("---")
st.sidebar.subheader("👥 Positioning Overlay (optional, manual)")
positioning_enabled = st.sidebar.checkbox(
    "Enable positioning overlay",
    value=False,
    help="Off by default -- turning this on lets crowding/breadth/vol-complacency estimates "
         "you enter below add an additional haircut in the System Governor. These are your "
         "own estimates, not fetched data; treat the resulting score with the same "
         "skepticism as the other hand-tuned heuristics in this engine."
)

if positioning_enabled:
    concentration_pct = st.sidebar.slider(
        "Top-10 index weight concentration (%)", min_value=0, max_value=60, value=25, step=1,
        help="Roughly, what % of your reference index's weight sits in its top 10 names. "
             "Higher = more crowded into a narrow set of leaders."
    )
    breadth_pct = st.sidebar.slider(
        "Market breadth -- advancing vs. total (%)", min_value=0, max_value=100, value=50, step=1,
        help="Roughly, what % of stocks/assets in your reference universe are trending up "
             "alongside the index. Lower = narrower, more crowded leadership."
    )
    vol_ratio_input = st.sidebar.number_input(
        "Short-term / long-term vol ratio (e.g. VIX9D / VIX)", min_value=0.0, value=1.0, step=0.05,
        help="Below 1.0 = short-term vol priced below long-term vol -- a common complacency "
             "signal. Leave at 1.0 (neutral) if you don't track this."
    )
else:
    concentration_pct, breadth_pct, vol_ratio_input = 25, 50, 1.0  # neutral values, unused unless enabled

# --------------------------------------------------
# SERIES MAP
# --------------------------------------------------
# NOTE ON "DXY": DTWEXAFEGS is the Fed's free Nominal Advanced Foreign
# Economies Dollar Index -- a broad ~26-currency, trade-weighted basket,
# base year 2006=100. It is NOT the ICE US Dollar Index (DXY), which is a
# fixed 6-currency basket (EUR-dominated), base year 1973=100, and is
# proprietary/paid data. The two are highly correlated on % moves but their
# RAW LEVELS are not comparable -- do not read this index's level as if it
# were a DXY quote. We label it "USD Index (Fed Broad-AFE)" throughout and
# only ever use its % change (trend), never its level, in engine logic.
# --------------------------------------------------
# DATA + ENGINE (logic lives in engines/macro_engine.py)
# --------------------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engines import macro_engine

SERIES = macro_engine.SERIES
_raw, _fetch_warnings = macro_engine.load_fred_data(api_key, start_date, end_date)
for _w in _fetch_warnings:
    st.warning(_w)

_res = macro_engine.compute_macro(
    _raw["USD_BROAD"], _raw["10Y"], _raw["FED"], _raw["RRP"], _raw["TGA"], _raw["CREDIT_SPREAD"],
    current_alloc, positioning_enabled, concentration_pct, breadth_pct, vol_ratio_input,
)
for _w in _res["data_warnings"]:
    st.error(_w)
globals().update(_res["namespace"])   # the rendering code below reads these names unchanged

# Publish the reading so Home.py can still pick it up from the session; Home can also call
# macro_engine.get_macro_reading() directly.
st.session_state["macro_reading"] = _res["reading"]


# --- 10) STATE MEMORY / HISTORY LOG ---
# IMPORTANT HOSTING CAVEAT: this writes to a local CSV file. On many free
# hosting tiers (including Streamlit Community Cloud), the filesystem is
# EPHEMERAL and can be wiped on redeploys or app restarts -- this is NOT
# guaranteed 15-year persistent storage as-is. For genuine long-horizon
# tracking you'd want this pointed at a real durable store (a Google
# Sheet via gspread, Airtable, a hosted Postgres/SQLite file on a
# persistent volume, etc.). Shipping with local CSV here so the mechanism
# is complete and testable; swapping the storage backend is a follow-up,
# not a redesign, when you're ready for it.
import os
HISTORY_FILE = "sovereign_engine_history.csv"

def log_snapshot(as_of, score, phase, target, actual, portfolio_value=None):
    row = pd.DataFrame([{
        "date": as_of, "macro_score": score, "phase": phase,
        "target_alloc": target, "current_alloc": actual,
        "portfolio_value": portfolio_value if portfolio_value else None,
    }])
    write_header = not os.path.exists(HISTORY_FILE)
    row.to_csv(HISTORY_FILE, mode="a", header=write_header, index=False)

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            return pd.read_csv(HISTORY_FILE, parse_dates=["date"])
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

if log_snapshot_clicked:
    log_snapshot(as_of_date, macro_score, macro_phase_v2, governed_target, current_alloc,
                 portfolio_value_input if portfolio_value_input > 0 else None)
    st.sidebar.success("Snapshot logged.")

history_df = load_history()

# --- 11) DRAWDOWN PROTECTION (from your own logged portfolio values) ---
def drawdown_protection(value_series, threshold=0.20):
    vals = value_series.dropna()
    if vals.empty:
        return "NO DATA", 0.0
    peak = vals.cummax()
    dd = (vals - peak) / peak
    current_dd = dd.iloc[-1]
    status = "DRAWDOWN PROTECTION ACTIVE" if current_dd <= -threshold else "NORMAL"
    return status, current_dd

if not history_df.empty and "portfolio_value" in history_df.columns and history_df["portfolio_value"].notna().any():
    drawdown_status, current_drawdown = drawdown_protection(history_df["portfolio_value"])
else:
    drawdown_status, current_drawdown = "NO DATA", 0.0


def format_liquidity(x_millions):
    # BUG FIX: FRED liquidity series are denominated in $ millions already.
    # The old version compared that millions-scale number directly against
    # 1e9 / 1e12 thresholds meant for raw dollars, so it could never reach
    # the "B" or "T" branches and always printed misleadingly small "M"
    # values. Convert to raw dollars first, then bucket.
    x = x_millions * 1e6
    if abs(x) >= 1e12:
        return f"${x/1e12:.2f}T"
    elif abs(x) >= 1e9:
        return f"${x/1e9:.0f}B"
    return f"${x/1e6:.0f}M"

# --------------------------------------------------
# STYLE MAPS (map computed states -> color/icon, purely presentational)
# --------------------------------------------------
PHASE_STYLE = {
    "SYSTEM BREAK":              {"accent": "#ff4d4d", "bg": "rgba(255,77,77,0.08)",  "icon": "🚨"},
    "FRACTURE":                  {"accent": "#ff8c42", "bg": "rgba(255,140,66,0.08)", "icon": "⚠️"},
    "CREDIT STRESS":             {"accent": "#ffb84d", "bg": "rgba(255,184,77,0.08)", "icon": "⚠️"},
    "FRAGILE EXPANSION":         {"accent": "#e8d44d", "bg": "rgba(232,212,77,0.08)", "icon": "🌀"},
    "EXPANSION (credit lagging)":{"accent": "#8de07a", "bg": "rgba(141,224,122,0.08)","icon": "📈"},
    "LIQUIDITY EXPANSION":       {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.08)", "icon": "✅"},
    "NORMAL":                    {"accent": "#7fa8c9", "bg": "rgba(127,168,201,0.08)","icon": "➖"},
}
REGIME_STYLE = {
    "QT":           {"accent": "#ff8c42", "bg": "rgba(255,140,66,0.06)", "icon": "🔻"},
    "SOFT_PIVOT":   {"accent": "#8de07a", "bg": "rgba(141,224,122,0.06)","icon": "🌤️"},
    "HARD_PIVOT":   {"accent": "#ffb84d", "bg": "rgba(255,184,77,0.06)", "icon": "⚡"},
    "EARLY_PIVOT":  {"accent": "#4dd6c9", "bg": "rgba(77,214,201,0.06)", "icon": "🔔"},
    "TRANSITION":   {"accent": "#9aa5b1", "bg": "rgba(154,165,177,0.06)","icon": "↔️"},
}
CREDIT_STYLE = {
    "STRESS SPIKE": {"accent": "#ff4d4d", "bg": "rgba(255,77,77,0.06)", "icon": "🔴"},
    "WIDENING":     {"accent": "#ffb84d", "bg": "rgba(255,184,77,0.06)","icon": "🟠"},
    "STABLE":       {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.06)","icon": "🟢"},
}
DCA_STYLE = {
    "HIGH DCA":                          {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.06)"},
    "MEDIUM DCA":                        {"accent": "#ffb84d", "bg": "rgba(255,184,77,0.06)"},
    "LOW / PAUSE":                       {"accent": "#9aa5b1", "bg": "rgba(154,165,177,0.06)"},
    "LOW / PAUSE (insufficient history)":{"accent": "#6b7385", "bg": "rgba(107,115,133,0.06)"},
}
RISK_STYLE = {
    "RISK OFF": {"accent": "#ff4d4d", "bg": "rgba(255,77,77,0.08)"},
    "ACTIVE":   {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.08)"},
}

def get_style(mapping, key, default_accent="#7fa8c9", default_bg="rgba(127,168,201,0.06)"):
    return mapping.get(key, {"accent": default_accent, "bg": default_bg, "icon": ""})

def arrow_html(x, up_color="#4dd68c", down_color="#ff6b6b", flat_color="#9aa5b1"):
    if x > 0:
        return f'<span style="color:{up_color};">▲</span>'
    elif x < 0:
        return f'<span style="color:{down_color};">▼</span>'
    return f'<span style="color:{flat_color};">→</span>'

def metric_card(label, value, delta_pct, note="", icon=""):
    accent = "#4dd68c" if delta_pct > 0 else ("#ff6b6b" if delta_pct < 0 else "#9aa5b1")
    arrow = arrow_html(delta_pct)
    html = f"""
    <div class="sme-card" style="--accent:{accent};">
        <div class="lbl">{icon} {label}</div>
        <div class="val">{value}</div>
        <div class="delta">{delta_pct*100:+.2f}% {arrow}</div>
        {f'<div class="note">{note}</div>' if note else ''}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

def badge_card(label, value, style, note=""):
    html = f"""
    <div class="sme-badge" style="--accent:{style['accent']}; --bg:{style['bg']}; background:{style['bg']};">
        <div class="lbl">{label}</div>
        <div class="val">{style.get('icon','')} {value}</div>
        {f'<div class="note">{note}</div>' if note else ''}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------
if as_of_date is not None:
    st.markdown(f'<div class="sme-asof">📅 Data as of {as_of_date.strftime("%Y-%m-%d")} '
                f'(forward-filled to common calendar)</div>', unsafe_allow_html=True)

# --- HERO: the one thing you should see first ---
phase_style = get_style(PHASE_STYLE, system_phase)
st.markdown(f"""
<div class="sme-hero" style="--accent:{phase_style['accent']}; background:{phase_style['bg']};">
    <div>
        <div class="tag">Current System Phase</div>
        <div class="phase">{phase_style['icon']} {system_phase}</div>
    </div>
    <div class="side">
        Regime &nbsp;<b>{REGIME_STYLE.get(regime,{}).get('icon','')} {regime}</b><br/>
        DCA Mode &nbsp;<b>{dca_mode}</b><br/>
        Liquidity Momentum &nbsp;<b>{liq_momentum}</b>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="sme-section-label">📊 Macro Chokepoints</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Liquidity", format_liquidity(latest_liquidity), liq_trend, icon="💧")
with c2:
    metric_card("10Y Yield", f"{latest_yield:.2f}%", yield_trend, icon="📉")
with c3:
    metric_card("USD Index (Fed Broad-AFE)", f"{latest_usd_broad:.2f}", dxy_trend, icon="💵",
                note="Fed's Nominal Advanced Foreign Economies index — NOT the ICE DXY quote. Levels aren't comparable; trend direction is.")
with c4:
    metric_card("Credit Spread", f"{latest_credit:.2f}%", credit_trend_val, icon="🏦")

st.markdown('<div class="sme-section-label">🧭 System State</div>', unsafe_allow_html=True)

c5, c6, c7, c8 = st.columns(4)
with c5:
    badge_card("Regime", regime, get_style(REGIME_STYLE, regime))
with c6:
    badge_card("Credit Condition", credit_status, get_style(CREDIT_STYLE, credit_status))
with c7:
    badge_card("System Phase", system_phase, phase_style)
with c8:
    badge_card("Liquidity Momentum", liq_momentum,
                {"accent": "#4dd68c" if liq_acceleration > 0 else "#ff6b6b", "bg": "rgba(127,168,201,0.06)"},
                note=f"acceleration: {liq_acceleration*100:+.2f}%")

st.markdown('<div class="sme-section-label">⚙️ Execution</div>', unsafe_allow_html=True)

risk_status = "RISK OFF" if system_phase in STRESS_PHASES else "ACTIVE"

col1, col2 = st.columns(2)
with col1:
    badge_card("DCA Mode", dca_mode, get_style(DCA_STYLE, dca_mode))
with col2:
    badge_card("Risk Status", risk_status, get_style(RISK_STYLE, risk_status))

# --------------------------------------------------
# TRIGGER-SIGNAL OVERLAY (heuristic second lens)
# --------------------------------------------------
st.markdown('<div class="sme-section-label">🎯 Trigger Signals (heuristic overlay -- unvalidated, not backtested)</div>',
            unsafe_allow_html=True)
st.caption("These are hand-tuned heuristics layered on top of the validated System Phase logic above. "
           "They can disagree with System Phase by design (see Distribution Trap note) -- "
           "treat as additional context for your own judgment, not as proof.")

TRIGGER_STYLE_ON = {"accent": "#ff8c42", "bg": "rgba(255,140,66,0.08)", "icon": "🔥"}
TRIGGER_STYLE_OFF = {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.06)", "icon": "—"}

t1, t2, t3 = st.columns(3)
with t1:
    badge_card("Distribution Trap", "ACTIVE" if is_distribution_trap else "not triggered",
               TRIGGER_STYLE_ON if is_distribution_trap else TRIGGER_STYLE_OFF,
               note="dollar↑ + credit calm + liquidity↓")
with t2:
    badge_card("Forced Liquidation", "ACTIVE" if is_forced_liquidation else "not triggered",
               TRIGGER_STYLE_ON if is_forced_liquidation else TRIGGER_STYLE_OFF,
               note=f"credit widening > {FORCED_LIQUIDATION_CREDIT_THRESHOLD*100:.0f}% + liq accel↓")
with t3:
    badge_card("Front-Run Pivot", "ACTIVE" if is_pivot_signal else "not triggered",
               TRIGGER_STYLE_ON if is_pivot_signal else TRIGGER_STYLE_OFF,
               note="liq↑ + accelerating + yields not rising")

dist_score_color = (
    "#ff4d4d" if dist_grade == "CONFIRMED" else
    "#ff8c42" if dist_grade == "ELEVATED" else
    "#ffb84d" if dist_grade == "WATCH" else
    "#4dd68c"
)
badge_card(
    "Distribution Trap Score", f"{dist_score}/100 -- {dist_grade}",
    {"accent": dist_score_color, "bg": "rgba(127,168,201,0.06)"},
    note=("Graded view of the badge above, same three inputs (dollar / credit / liquidity) "
          "plus a liquidity-acceleration bonus. CONFIRMED (>=75) is only reachable when "
          "Distribution Trap above also reads ACTIVE -- this can go no higher than ELEVATED "
          "otherwise, by construction, so the two can't contradict each other.")
)

if positioning_enabled:
    pos_color = (
        "#ff4d4d" if positioning_grade == "CROWDED" else
        "#ff8c42" if positioning_grade == "ELEVATED" else
        "#ffb84d" if positioning_grade == "NEUTRAL" else
        "#4dd68c"
    )
    badge_card(
        "Positioning Overlay", f"{positioning_score}/100 -- {positioning_grade}",
        {"accent": pos_color, "bg": "rgba(127,168,201,0.06)"},
        note=("Built entirely from the manual sidebar estimates (concentration / breadth / "
              "vol ratio) -- not fetched data. Suppressed in the governor during Forced "
              "Liquidation (see code comment: crowding unwinding is usually the cause of "
              "that trigger, not a separate reason to compound it).")
    )
else:
    badge_card(
        "Positioning Overlay", "OFF",
        {"accent": "#6b7385", "bg": "rgba(107,115,133,0.06)"},
        note="Optional manual overlay -- enable in the sidebar and enter today's estimates to use it."
    )

st.markdown(f"""
<div class="sme-hero" style="--accent:#e8d44d; background:rgba(232,212,77,0.06);">
    <div>
        <div class="tag">Resolved Stance (priority: forced liquidation → distribution trap → pivot → system phase)</div>
        <div class="phase" style="font-size:24px;">{resolved_stance}</div>
        <div style="font-size:13px;color:#8892a6;margin-top:6px;max-width:600px;">{resolved_rationale}</div>
    </div>
    <div class="side">
        Driving trigger &nbsp;<b>{resolved_trigger}</b>
    </div>
</div>
""", unsafe_allow_html=True)

with st.expander("Playbook notes for current System Phase"):
    pb = execution_playbook(system_phase)
    st.markdown(f"**Stance:** {pb['stance']}")
    for n in pb["notes"]:
        st.markdown(f"- {n}")
    st.caption("Illustrative starting points, not validated recommendations. Adjust to your own risk tolerance.")

# --------------------------------------------------
# SOVEREIGN 15-YEAR ENGINE (dashboard section)
# --------------------------------------------------
st.markdown('<div class="sme-section-label">🏛️ Sovereign 15-Year Engine</div>', unsafe_allow_html=True)
st.caption("A policy framework built from the signals above, not a new data source and not an autonomous "
           "trading system. No trades are placed. Every threshold and weight here is an editable assumption "
           "you set in the code -- treat the output as a consistent readout of YOUR policy, not a discovered truth. "
           "Not financial advice.")

s1, s2, s3, s4 = st.columns(4)
score_color = "#4dd68c" if macro_score > 0 else ("#ff6b6b" if macro_score < 0 else "#9aa5b1")
with s1:
    badge_card("Macro Score", f"{macro_score:+.1f}", {"accent": score_color, "bg": "rgba(127,168,201,0.06)"},
               note="-100 (max contraction) to +100 (max expansion)")
with s2:
    badge_card("Macro Phase", macro_phase_v2, {"accent": score_color, "bg": "rgba(127,168,201,0.06)"})
with s3:
    conf_color = {"HIGH": "#4dd68c", "MEDIUM": "#ffb84d", "LOW": "#ff8c42"}.get(confidence, "#9aa5b1")
    badge_card("Confidence", confidence, {"accent": conf_color, "bg": "rgba(127,168,201,0.06)"},
               note="% of the 4 signals agreeing with the overall score direction")
with s4:
    ks_style = {"accent": "#ff4d4d", "bg": "rgba(255,77,77,0.08)"} if kill_switch_active else {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.06)"}
    badge_card("Liquidity Kill-Switch", "ACTIVE" if kill_switch_active else "not active", ks_style)

st.markdown('<div class="sme-section-label">⚖️ Allocation Policy Readout</div>', unsafe_allow_html=True)

a1, a2, a3, a4 = st.columns(4)
with a1:
    metric_card("Policy Target", f"{allocation_target*100:.0f}%", 0, icon="🎯",
               note="from ALLOCATION_POLICY table, before governor")
with a2:
    metric_card("Governed Target", f"{governed_target*100:.0f}%", 0, icon="🏛️", note=governor_note)
with a3:
    metric_card("Your Reported Current", f"{current_alloc*100:.0f}%", 0, icon="📍",
               note="from sidebar input")
with a4:
    disc_color = {"ALIGNED": "#4dd68c", "DRIFT": "#ffb84d", "VIOLATION": "#ff4d4d"}.get(discipline_status, "#9aa5b1")
    badge_card("Discipline Status", discipline_status, {"accent": disc_color, "bg": "rgba(127,168,201,0.06)"})

st.info(f"**Rebalance suggestion:** {rebalance_note}")

st.markdown('<div class="sme-section-label">🧭 Multi-Horizon Liquidity</div>', unsafe_allow_html=True)
h1, h2, h3 = st.columns(3)
for col, (label, key) in zip((h1, h2, h3), [("Short (~1mo)", "short"), ("Medium (~1qtr)", "medium"), ("Long (~1yr)", "long")]):
    with col:
        metric_card(label, f"{liq_multi[key]*100:+.2f}%", liq_multi[key], icon="💧")

st.markdown('<div class="sme-section-label">📢 Alerts</div>', unsafe_allow_html=True)
for a in alerts:
    st.markdown(f"- {a}")

st.markdown('<div class="sme-section-label">🧩 Tilted Portfolio Grid (from your uploaded allocation sheet)</div>', unsafe_allow_html=True)
st.caption(f"Base weights tilted +/-{MAX_TILT*100:.0f}% max toward AI/Semis, BTC, EM (high-beta) or "
           f"Gold, Cash (defensive) based on the current macro score. Renormalized to sum to 100%.")
grid_df = pd.DataFrame([
    {"Sleeve": k, "Base Weight": f"{BASE_GRID[k]*100:.1f}%", "Tilted Weight": f"{v*100:.1f}%"}
    for k, v in tilted_grid.items()
])
st.dataframe(grid_df, hide_index=True, use_container_width=True)

st.markdown('<div class="sme-section-label">📉 Drawdown Tracking (from your logged history)</div>', unsafe_allow_html=True)
if drawdown_status == "NO DATA":
    st.caption("No portfolio value history logged yet. Enter a value in the sidebar and click "
               "'Log today's snapshot' to start tracking drawdown from peak over time.")
else:
    dd_style = {"accent": "#ff4d4d", "bg": "rgba(255,77,77,0.08)"} if drawdown_status == "DRAWDOWN PROTECTION ACTIVE" else {"accent": "#4dd68c", "bg": "rgba(77,214,140,0.06)"}
    badge_card("Drawdown Status", f"{drawdown_status} ({current_drawdown*100:.1f}% from peak)", dd_style)

with st.expander("📜 Logged history (session memory -- see hosting caveat in code comments)"):
    if history_df.empty:
        st.caption("No snapshots logged yet.")
    else:
        st.dataframe(history_df, hide_index=True, use_container_width=True)
    st.caption("⚠️ This log writes to a local CSV file. On ephemeral hosting (e.g. Streamlit Community "
               "Cloud free tier), this can be wiped on redeploy/restart -- it is NOT guaranteed durable "
               "15-year storage as shipped. For genuine long-horizon persistence, point this at a real "
               "backing store (Google Sheet, Airtable, hosted database) as a follow-up.")
