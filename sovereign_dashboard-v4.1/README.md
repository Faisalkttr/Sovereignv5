# Sovereign Conviction Engine

A combined dashboard wiring your structural allocation grid to your four
analytical engines (Expectations, Valuation, Quality, plus the standalone
Macro overlay), with a Ticker Verifier to sanity-check any symbol first.

## Structure

```
Home.py                        # Combined Conviction dashboard (start here)
structural_grid.py              # Your sections/layers/tickers/target weights (from the uploaded grid image)
engines/
  expectations_engine.py        # SovereignExpectationsEngine (was app1.py) -- unchanged logic
  valuation_engine.py           # Valuation/scoring functions extracted from app3.py -- unchanged logic
  quality_engine.py             # NEW: ROIC / margins / leverage / dilution scoring
  portfolio_engine.py           # NEW: concentration limits + cross-ticker correlation clustering
pages/
  1_Expectations_Engine.py      # Standalone single-ticker Expectations page (was streamlit_app.py)
  2_Valuation_Engine.py         # Standalone Valuation & Discipline page (was app3.py), now imports engines/valuation_engine.py
  3_Macro_Engine.py             # Macro regime page (was execution_engine.py), unchanged -- needs a FRED API key
  4_Quality_Engine.py           # NEW: standalone single-ticker Quality page
  5_Ticker_Verifier.py          # NEW: checks whether a ticker resolves in yfinance + has enough data for each engine
  6_Portfolio_Engine.py         # NEW: concentration (structural grid) + correlation (chosen ticker set) dashboard
```

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests
```

Tests mock Yahoo, so they run offline.

## Running it

```bash
pip install -r requirements.txt
streamlit run Home.py
```

Streamlit will automatically pick up everything in `pages/` as extra
navigation entries in the sidebar, so all four views (combined + the 3
individual engines) are reachable from one running app.

## How the pieces connect

- **structural_grid.py** is pure data: it encodes your sections (INFRA,
  ENERGY & COMMODITY, AI/SEMIS, EM, Business & Futuristic Overlay, BTC,
  GOLD, CASH), each ticker's layer, and its target weight within the
  portfolio. `flatten_universe()` turns that into one row per ticker with
  an `effective_weight` (section target % x layer weight). The old
  "satellite" watchlist tier (Rail & Logistics, Water & Waste, Cyber
  Security, Networking, Energy/Materials/Industrials, Human Healthcare)
  has been fully merged into the core sections -- `SATELLITE` is now an
  empty dict, kept only so nothing breaks if something still iterates it.
- **Home.py** has two tabs:
  - **📋 Structural Grid Scan** -- pick a subset of sections/tickers from
    `structural_grid.py`, then for each one runs:
    1. `valuation_engine.get_hardened_valuation_data()` + `sovereign_allocation_engine()`
       -> a 0-1.5x deployment multiplier based on how rich/cheap the ticker
       is vs. its own P/S history.
    2. `expectations_engine.SovereignExpectationsEngine` -> an Expectations
       Burden Score (0-100) measuring how much forward growth is priced in.
    3. `quality_engine.get_quality_data()` + `compute_quality_score()` -> a
       Quality Score (0-100) from ROIC, gross margin, FCF margin, net
       debt/EBITDA, and share dilution -- is this a *good business*,
       independent of price or timing?
    4. Equal-weights all three into a **Conviction Score**, and computes
       **Suggested $ Deployment** = structural weight x portfolio value x
       valuation multiplier (capped further if Expectations burden is high
       OR Quality is low) x a manual macro overlay multiplier.
  - **🔍 Ad-Hoc Ticker Scan** -- run the exact same three engines and blend
    on ANY ticker(s), including ones not in `structural_grid.py` at all.
    No structural weight exists for these, so $ sizing is optional and
    uses a hypothetical weight % you enter yourself -- meant for vetting a
    new idea before deciding whether it belongs in the grid. Both tabs
    call the same `scan_ticker()` function so the scoring logic lives in
    one place, not duplicated per-tab.
- **Macro Engine (page 3)** is intentionally *not* re-implemented inside
  Home.py -- it's a portfolio-wide regime call (FRED liquidity/credit/
  dollar data), not a per-ticker one, and its ~1,400 lines of governor/
  kill-switch/positioning logic would be a second copy to maintain if
  duplicated. Run it separately, read its `governed_target` output, and
  enter that as the "Macro overlay multiplier" in Home.py's sidebar.

## Quality Engine (new)

`engines/quality_engine.py` scores five metrics against an explicit,
editable threshold table (`QUALITY_THRESHOLDS`) -- ROIC, gross margin, FCF
margin, net debt/EBITDA, and YoY share dilution -- then blends them
(re-normalized over whichever metrics were actually resolvable from the
ticker's statements) into a single Quality Score and classification.

It intentionally does **not** try to be sector-aware: royalty/streaming
names (FNV, WPM, TPL) get an explicit warning banner (`sector_caveat`)
rather than a silently misleading score, since a generic operating-company
ROIC/margin template doesn't map cleanly onto their business model. If you
add more royalty/financial/REIT-style names to the grid, add them to
`SECTOR_CAVEAT_TICKERS` too.

## Portfolio Engine (new)

Every other engine scores one ticker at a time. `engines/portfolio_engine.py`
+ `pages/6_Portfolio_Engine.py` look at the RESULT of your allocation
decisions as a whole:

- **Concentration** -- runs directly against `structural_grid.py`'s target
  weights (no scan or price data needed): flags any single position,
  layer, or section that breaches an editable limit, and checks your cash
  buffer. BTC/GOLD/CASH are excluded from position/layer breach checks
  (they're deliberate strategic sleeves, not accidentally oversized stock
  positions) but still count toward section totals and the cash-buffer check.
- **Correlation** -- for a chosen ticker set (defaults to your most recent
  Home.py Structural Grid Scan via `st.session_state`, or pick manually),
  fetches real price history in one batched `yf.download()` call, computes
  pairwise return correlation, and flags/clusters tickers that move
  together above a threshold -- catching cases where several "different"
  high-conviction picks are actually the same underlying bet.

## Ticker Verifier (new)

`pages/5_Ticker_Verifier.py` -- run any ticker (or a whole pasted list, or
the entire structural grid at once) through the same category of data
fetches the three scoring engines depend on, and see a pass/fail verdict
*before* trusting it. This is the tool that would have caught the
ADNOC Gas/ACWA Power duplicate, `ABB` resolving to the wrong company, and
`CEO`/`CHL` being dead NYSE tickers since 2021 -- all in one batch check,
instead of one back-and-forth per bad ticker.

Use the "Verify entire grid" tab any time you edit `structural_grid.py`.

## Known gaps / things to sanity-check before trusting the output

- **Ticker symbology has been verified against Yahoo Finance** for the
  non-US names (`8035.T` Tokyo Electron, `6920.T` Lasertec, `2222.SR`
  Aramco, `ADNOCGAS.AB` ADNOC Gas, `2082.SR` ACWA Power, `7010.SR` STC,
  `ABB.NS`/`POWERINDIA.NS`/etc. for India, `HIJP.L`/`ISDE.L`/`EIDO` for
  the ETF names, `0883.HK`/`0941.HK` for CNOOC/China Mobile -- both
  delisted from the NYSE in 2021 and now HKEX-only). Run the **Ticker
  Verifier** page (`pages/5_Ticker_Verifier.py`) → "Verify entire grid"
  any time you edit `structural_grid.py`, since new tickers you add
  yourself won't have been through this check.
- `CORE_ELIGIBLE_TICKERS` in `structural_grid.py` is a carried-over read
  of which tickers the *previous* version of the grid marked "can be used
  as core" -- the current grid image doesn't have an equivalent
  annotation column, so double-check this list still matches your intent
  (it drives which floor logic and caps apply in the Valuation Engine).
- Layer `effective_weight` is a **ceiling for the layer**, not an
  automatic even split across every ticker listed in it -- e.g. INFRA
  Layer 3 now has 7 tickers (VRT, BE, ANET, FTNT, CHKP, CRWD, ZS) sharing
  one 2.8% (=14%×20%) slice of the portfolio. The grid image listed
  `FTNT/CHKP` and `CRWD/ZS` as slash-separated either/or pairs; all four
  are included as separate rows here since a layer's weight is a shared
  ceiling rather than a per-ticker entitlement -- narrow each pair to one
  name yourself if that was the intent, or let the Conviction Score rank
  within the layer to decide.

## Changes in this revision

- **Per-ticker sizing fixed.** A layer's weight is a shared ceiling, but `Home.py` used to size every
  ticker in it at the full ceiling, so suggested dollars summed to ~6x the portfolio. `flatten_universe()`
  now also returns `target_weight`: the ceiling split across the layer (core 1.0, satellite / light-only
  0.5, or an explicit `ticker_weights` dict on a layer). Per-ticker weights sum to exactly 100%.
- Tickers in two layers (FANUY) are aggregated (`aggregate_by_ticker`) instead of the second one being dropped.
- Removed delisted `CEO`/`CHL` (their live lines `0883.HK`/`0941.HK` were already in the grid); fixed
  the `GRID` / `GRID.TO` satellite mismatch.
- Portfolio Engine position limits use `target_weight` and verify the grid sums to 100%.
- Home.py: failed Yahoo fetches are no longer cached for 30 minutes, CSV export, deployment totals,
  cache-clear button, and the Macro page's reading is picked up automatically in the same session.

## Quality Engine v2.0 (sovereignv5)
- Score now has Financial Strength (latest year), Financial Durability (multi-year medians, positive-FCF share, margin stability, leverage trend) and Shareholder Discipline (multi-year dilution). Data Confidence is reported separately.
- Negative EBITDA is scored differently from unavailable EBITDA. Business-model profiles exist for financial, REIT, utility, semiconductor and royalty names; the financial, REIT and royalty profiles are flagged for manual review.
- `deployment_cap` (score tiers and data confidence, most restrictive wins) is read by Home.py.
- Limits: Yahoo gives ~4 annual periods; every threshold, weight, confidence cut-off and cap is unbacktested policy.

## Valuation Engine v5.0 (sovereignv5)
- v4.2.1 data pipeline and `sovereign_allocation_engine` are kept as the reference. v5 adds `valuation_decision()`.
- Consensus classification: Deep Value / Pressure need >=2 agreeing indicators; opposing indicators give "Conflicting Signals" (half the Normal-range multiplier). Fewer than 30 observations, or too few independent reporting periods, give INSUFFICIENT_VALUATION_HISTORY, not a neutral z=0 / percentile 50.
- Fundamental cross-check (revenue trend, operating margin vs its median, FCF sign) is fetched only for Deep Value names; Deteriorating caps them at the Normal-range multiplier.
- Core eligibility gate in Home.py: a structural-core name keeps core floors only with Quality score >= 50 and High/Moderate quality confidence; otherwise valuation treats it as tactical.
- Macro: new default "Macro Engine only" runs valuation regime-neutral and uses governed_target / 0.80 as the one macro multiplier. The legacy double-tier mode is selectable.
- Limits: history is still rebuilt with a fixed 45-day lag (labelled "estimated"), not actual filing dates. All cut-offs are unbacktested policy.

### Valuation v5.0 decisions (applied)
- Policy constants live in `sovereign_policy.py` (versioned, grouped: statistical, data confidence, deployment caps, fundamental check, core eligibility, macro). Unbacktested; not optimised.
- `core_floor_eligible = structural_core AND quality_verified AND quality score >= 50`. Missing/insufficient Quality data gives `QUALITY_UNVERIFIED` (structural core is preserved, floors are withheld); a verified score below the gate gives `QUALITY_BELOW_GATE`.
- Macro multiplier (Macro-only mode) = `min(1.0, governed_target / 0.80)`, assuming governed_target is a portfolio deployment fraction. The manual slider is capped at 1.0x in that mode.
- Every valuation decision carries `history_integrity = ESTIMATED_45D_LAG` plus `history_meta` (dates, lag, share-count method, FX assumption, policy version).
- Dollar column renamed "Pre-Portfolio-Risk $ Recommendation"; Home shows a notice that Portfolio Engine limits are not applied.

## Expectations Engine v3.0 (sovereignv5)
- Fixed-horizon reverse-revenue model: required revenue = market cap / an explicit terminal P/S (default: the ticker's own historical median, one visible reference; override in the page). Required CAGR and expected CAGR are both measured over the same horizon (default 5y).
- Burden (0 low, 100 extreme) = 45% required vs expected growth + 30% required vs realised growth + 25% forecast uncertainty (conservative-case gap and growth volatility). The historical P/S percentile and the forward-P/S-vs-target term are gone; core/tactical status is not an input.
- Expected growth = analyst low/avg/high (or a realised-trend fallback with volatility bands) for year one, fading linearly to a long-run 3% by the horizon end. A missing forecast is missing evidence: with no evidence the burden is NaN ("Insufficient Evidence") and Home caps deployment at 0.50x instead of treating it as neutral.
- Home feeds the engine the Valuation Engine's dataset (historical share counts, FX, reporting lag) through `shared_frame()`. If that dataset has no revenue (EV-based sectors) the engine falls back to its own reconstruction, which applies today's share count to history; that path lowers confidence and is labelled.
- "Years to Normalise" is now the Constant-Market-Cap Revenue Catch-Up Horizon with statuses OK / ALREADY_NORMALISED / NO_POSITIVE_CATCHUP / UNAVAILABLE (no infinity).
- Caps: burden >= 55 -> 0.75x, >= 75 -> 0.50x carried over from v2.1 but NOT recalibrated for the new score; every v3 weight and threshold is unbacktested policy in `sovereign_policy.EXPECTATIONS`. v2.1 stays available as `execute_v21()` for comparison.

### Integration review (all three engines)
- One definition of structural core: `structural_grid.CORE_ELIGIBLE_TICKERS` (the Valuation Engine's old 4-name `DEFAULT_CORE` now follows it).
- The 0.5x macro floor for core names follows core-FLOOR eligibility, not the structural flag, so a QUALITY_UNVERIFIED core name loses it too.
- Final multiplier is capped at 1.5x (`sovereign_policy.DEPLOYMENT`), so legacy-mode macro (up to 2.0x) can no longer stack to 3x.

## Audit items 4, 5, 7, 8 (integration-fixes)
- **8 Macro Engine module:** `engines/macro_engine.py` holds the scoring, phase, policy and governor logic (moved verbatim from the page). `get_macro_reading()` fetches FRED (cached 24h, failures not cached) and returns phase, confidence, both targets, a three-state regime and notes. Home calls it directly when a FRED key is available (secrets or sidebar); the page only collects inputs and renders. `tests/macro_harness.py` + `tests/test_macro_engine.py` reproduce the page's original readings on synthetic data.
- **7 Data layer:** `yf_data.py` is the one revenue finder, one statement fetcher, and one shared `yf.Ticker` per symbol (30 min). "Clear cached scan data" now clears Home's cache, every engine's `st.cache_data` and the shared tickers.
- **5 Completeness:** every row shows "n of 3" engines. Conviction is the mean of engines that reported (no neutral-50 fill). A missing engine limits dollars through `DEPLOYMENT["missing_engine_caps"]` (valuation 0.0, expectations 0.50, quality 0.0).
- **4 Caps and holdings:** `Engine Target $` -> `Capped Target $` (10% single position, then 15% layer and 25% section pro-rata among scanned tickers) -> `Recommended Buy $` = capped target minus the holdings you paste in the sidebar. Correlation limits and the cash buffer are still not applied.


## v5.1 log-Z shadow mode (Valuation Engine)

A raw Z on a price multiple has a floor at -mean/std, so a heavily de-rated name (e.g. NVO, LULU) can be
mathematically unable to reach -2 sigma. v5.1 adds a log basis: `ln(ratio)` is taken first, then mean/std and
median/MAD. The percentile vote is identical under both.

- Policy default is `STATISTICAL["z_basis"] = "raw"` (no behaviour change; Home uses this default).
- The Valuation page has a "Z-score basis" selector, a side-by-side comparison table (active vs shadow basis,
  with the shadow signal and its pre-fundamentals multiplier) and applies the basis to the rolling and expanding charts.
- The thresholds are the same +/-2.0 on both bases. That is a benchmark under validation, NOT calibrated:
  a log Z of -2 is not economically a raw Z of -2. Test 1.5 / 1.75 / 2.0 / 2.25 for signal frequency across tickers
  before switching the policy, and bump `POLICY_VERSION` when you do.
- The percentile, distribution diagnostics and the v4.2.1 reference view are unchanged.
