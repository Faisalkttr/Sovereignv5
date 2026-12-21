import re
import time

import numpy as np
import pandas as pd
import yfinance as yf

# ----------------------------------------------------------------------
# Revenue-row resolution (tolerant of Yahoo/Morningstar label changes)
# ----------------------------------------------------------------------
# Yahoo is migrating its Financials tab to a Morningstar dataset whose line
# items are renamed/split (e.g. "Operating Income" -> "Total Operating
# Profit/Loss", revenue broken into components). An exact-match lookup on
# "Total Revenue" then finds nothing and every downstream engine reports
# "no usable revenue data" even though the statement itself loaded fine.
_REVENUE_CANDIDATES = [
    "Total Revenue", "Total Revenues", "Revenue", "Revenues", "Net Revenue",
    "Net Sales", "Total Net Sales", "Sales", "Net Sales Revenue",
    "Operating Revenue", "Total Operating Revenue",
]
_REVENUE_EXCLUDE = (
    "cost", "expense", "growth", "pershare", "margin", "deferred", "unearned",
    "receivable", "interest", "gain", "loss", "tax", "percent", "other",
    "forecast", "estimate", "income",
)


def _norm_label(label) -> str:
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def find_revenue_row(fin_df):
    """
    Returns the index label of the best total-revenue row in a yfinance
    statement DataFrame, or None. Order: exact (normalized) candidates first,
    then any label containing 'total' + 'revenue'/'sales' that isn't a cost/growth/
    per-share/etc. line, choosing the one with the largest latest value
    (components can't exceed the total).
    """
    if fin_df is None or fin_df.empty:
        return None

    norm_map = {_norm_label(lbl): lbl for lbl in fin_df.index}
    for cand in _REVENUE_CANDIDATES:
        lbl = norm_map.get(_norm_label(cand))
        if lbl is not None and fin_df.loc[lbl].dropna().shape[0] > 0:
            return lbl

    best, best_val = None, -np.inf
    for lbl in fin_df.index:
        n = _norm_label(lbl)
        # Only accept labels that read as a TOTAL. A lone component line
        # (e.g. "Product Revenue") would silently understate revenue and
        # produce a wrong P/S, which is worse than falling through to
        # info['totalRevenue'].
        if ("revenue" in n or "sales" in n) and "total" in n and not any(x in n for x in _REVENUE_EXCLUDE):
            row = pd.to_numeric(fin_df.loc[lbl], errors="coerce").dropna()
            if row.empty:
                continue
            val = float(row.sort_index().iloc[-1])
            if val > best_val:
                best, best_val = lbl, val
    return best


class SovereignExpectationsEngine:
    """
    Sovereign Expectations Engine v2.1 (hardened)

    A completely decoupled, standalone analytical entity that processes
    implied market expectations and priced-for-perfection risk profiles.
    Operates independently or alongside Macro and v1.2 Engine architectures.

    Changes from v2.0:
      - Fixed a tz_localize crash in the hard revenue fallback path.
      - Revenue-row lookup now checks quarterly AND annual statements
        instead of abandoning annual data whenever quarterly_financials
        is non-empty but lacks a recognizable revenue row.
      - Forward growth from analyst estimates is now clipped to the same
        [-50%, +150%] band as the historical fallback, so a bad/garbled
        analyst number can no longer blow out downstream math unchecked.
      - "+1y" row selection is stricter, avoiding accidental matches on
        "0y" (current year) or "-1y" (trailing) rows.
      - Recent-momentum calculation is now cadence-aware (quarterly vs.
        annual data get different, appropriately-sized windows) instead
        of blindly taking the last 4 observations regardless of cadence.
      - Revenue_TTM is forward-filled only; leading (pre-first-known-value)
        rows are dropped instead of back-filled, so P/S is never computed
        against a fabricated revenue figure.
      - Market cap is no longer flattened into a constant across 5 years
        of history when shares_outstanding is unavailable. Only the most
        recent day gets a market-cap value in that case, and the engine
        flags reduced confidence in the historical valuation anchors
        rather than silently distorting the P/S history.
      - Degenerate inputs (no revenue, no market cap, non-positive revenue)
        now raise clear, specific errors instead of crashing deep inside
        numpy/pandas or silently producing garbage.
    """

    EXPECTATIONS_STATUS_LEGEND = {
        "✅ Forward Expectations Manageable": "Forward growth appears sufficient relative to the valuation normalization burden.",
        "🟡 Execution-Dependent Premium": "The premium may be justified, but future returns depend on continued growth delivery.",
        "🟠 High Execution Burden": "The market appears to require substantial forward growth to justify current valuation.",
        "🔴 Priced-for-Perfection Risk": "Current valuation requires aggressive future growth assumptions and leaves limited room for disappointment."
    }

    GROWTH_CLIP_BOUNDS = (-0.50, 1.50)
    MIN_VALID_PS_OBSERVATIONS = 30  # below this, valuation anchors are flagged low-confidence

    def __init__(self, ticker: str, is_core: bool = False):
        if not ticker or not isinstance(ticker, str):
            raise ValueError("A non-empty string ticker is required.")
        self.ticker = ticker.upper().strip()
        self.is_core = is_core
        self.stock = yf.Ticker(self.ticker)

        # Output Metrics Container
        self.metrics = {}

    # ------------------------------------------------------------------
    # Parsing / extraction helpers
    # ------------------------------------------------------------------

    def _parse_estimate_number(self, value) -> float:
        """Converts raw or string analyst estimates (e.g., '12.5B') into pure floats."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return np.nan
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if isinstance(value, str):
            text = value.strip().replace(",", "").upper()
            if text in ("", "N/A", "NA", "NAN", "-"):
                return np.nan
            multiplier = 1.0
            if text.endswith("T"):
                multiplier = 1e12
                text = text[:-1]
            elif text.endswith("B"):
                multiplier = 1e9
                text = text[:-1]
            elif text.endswith("M"):
                multiplier = 1e6
                text = text[:-1]
            elif text.endswith("K"):
                multiplier = 1e3
                text = text[:-1]
            try:
                return float(text) * multiplier
            except Exception:
                return np.nan
        return np.nan

    _STATEMENT_ALIASES = {
        "financials": ["financials", "income_stmt", "get_income_stmt"],
        "quarterly_financials": ["quarterly_financials", "quarterly_income_stmt"],
    }

    def _safe_get_df(self, attr_name: str) -> pd.DataFrame:
        """
        Safely extracts DataFrames from volatile yfinance endpoints. Tries
        known aliases (yfinance has renamed these across versions) and
        remembers the last exception so callers can report WHY a frame is
        empty (rate-limit/network) instead of just "no data".

        yfinance >= 1.x defaults to config.debug.hide_exceptions = True: a
        failed statement fetch is only LOGGED and an empty DataFrame comes
        back, which is indistinguishable from "this ticker has no revenue".
        That is exactly how a Yahoo-side block looks like a data problem. We
        turn the real exception back on for the duration of this call (and
        restore it afterwards) so the true cause lands in self._fetch_errors.
        """
        if not hasattr(self, "_fetch_errors"):
            self._fetch_errors = {}

        dbg, prev = None, None
        try:
            dbg = yf.config.debug
            prev = dbg.hide_exceptions
            dbg.hide_exceptions = False
        except Exception:
            dbg = None  # older yfinance without config API

        try:
            for name in self._STATEMENT_ALIASES.get(attr_name, [attr_name]):
                try:
                    attr = getattr(self.stock, name)
                    result = attr() if callable(attr) else attr
                    if isinstance(result, pd.DataFrame) and not result.empty:
                        return result
                except AttributeError:
                    continue  # alias not present in this yfinance version
                except Exception as e:
                    self._fetch_errors[attr_name] = f"{type(e).__name__}: {str(e)[:160]}"
        finally:
            if dbg is not None:
                try:
                    dbg.hide_exceptions = prev
                except Exception:
                    pass
        return pd.DataFrame()

    def _get_info(self) -> dict:
        """
        Fetches `.info` once per engine instance, retrying transient network
        failures. Never raises: on failure returns {} and records the reason in
        self._fetch_errors["info"], so callers can fall back (fast_info,
        statement data) or report a clear cause instead of a raw curl
        traceback. A timeout here usually means Yahoo is throttling/blocking
        the host (very common on shared cloud IPs such as Streamlit Cloud).
        """
        if getattr(self, "_info_cache", None) is not None:
            return self._info_cache
        if not hasattr(self, "_fetch_errors"):
            self._fetch_errors = {}
        last = None
        for attempt in range(2):
            try:
                self._info_cache = self.stock.info or {}
                if self._info_cache:
                    return self._info_cache
                last = "empty info dict"
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(1.5 * (attempt + 1))
        self._fetch_errors["info"] = last
        self._info_cache = {}
        return self._info_cache

    def _get_history(self, period="5y") -> pd.DataFrame:
        """Price history with retries; raises ValueError with a clear cause instead of a raw traceback."""
        last = None
        for attempt in range(3):
            try:
                hist = self.stock.history(period=period)
                if hist is not None and not hist.empty:
                    return hist
                last = "empty price history"
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(1.5 * (attempt + 1))
        raise ValueError(
            f"{self.ticker}: Failed to download historical price data ({last}). "
            f"If this says timeout/connection, Yahoo is not answering from this host "
            f"(rate-limit or blocked cloud IP) -- retry later; it is not a data/parsing problem."
        )

    def _align_index_tz(self, series: pd.Series, reference_tz) -> pd.Series:
        """
        Aligns a series' DatetimeIndex to a reference timezone (or naive),
        regardless of whether the series' own index started tz-aware or not.
        This is the single choke point for all tz handling in the engine,
        so no downstream code needs to guess about tz-awareness.
        """
        idx = pd.to_datetime(series.index)
        if reference_tz is not None:
            if idx.tz is None:
                idx = idx.tz_localize(reference_tz)
            else:
                idx = idx.tz_convert(reference_tz)
        else:
            if idx.tz is not None:
                idx = idx.tz_localize(None)
        series = series.copy()
        series.index = idx
        return series

    def _select_forward_revenue_row(self, index_labels) -> str:
        """
        Picks the analyst-estimate row that represents the NEXT fiscal year
        of revenue, avoiding accidental matches on the current year ("0y")
        or trailing year ("-1y") rows that a loose substring match could
        otherwise pick up.
        """
        labels = [str(x) for x in index_labels]

        exact_tags = ["+1y", "next year", "nextyear"]
        for tag in exact_tags:
            matches = [lbl for lbl in labels if tag in lbl.lower()]
            if matches:
                return matches[0]

        # "1y" alone is riskier (could theoretically appear elsewhere), so
        # it's tried after the more explicit tags but before the loose pass.
        matches = [lbl for lbl in labels if lbl.lower().replace(" ", "") in ("1y", "+1y")]
        if matches:
            return matches[0]

        # Loose fallback: contains "y" but is NOT the current-year ("0y")
        # or trailing-year ("-1y") row.
        loose_matches = [
            lbl for lbl in labels
            if "y" in lbl.lower()
            and "0y" not in lbl.lower().replace(" ", "")
            and "-1y" not in lbl.lower().replace(" ", "")
        ]
        if loose_matches:
            return loose_matches[0]

        return None

    # ------------------------------------------------------------------
    # Data hydration
    # ------------------------------------------------------------------

    def hydrate_standalone_data(self) -> pd.DataFrame:
        """
        Fallback internal data engine. Reconstructs necessary v1.2 historical
        pipelines (Revenue_TTM, Market_Cap, PS_Ratio) if the engine is
        executed completely solo.

        df_data.attrs["revenue_cadence"] is set to one of:
          "quarterly"     - TTM built by rolling 4 quarters of reported revenue
          "annual"        - annual statement revenue used directly
          "single_point"  - only a single current revenue figure was available
        This cadence flag lets downstream momentum calculations use an
        appropriately sized window instead of assuming quarterly spacing.

        df_data.attrs["market_cap_confidence"] is set to "high" when
        sharesOutstanding was available to reconstruct full history, or
        "low" when only a single current-day market cap value exists.
        """
        hist = self._get_history("5y")

        financials = self._safe_get_df("financials")
        quarterly_fin = self._safe_get_df("quarterly_financials")

        quarterly_rev_row = find_revenue_row(quarterly_fin)
        annual_rev_row = find_revenue_row(financials)

        # NOTE: yfinance's free `quarterly_financials` endpoint typically only
        # exposes the trailing ~4-5 reported quarters, not the full 5y window
        # `hist` covers. A rolling 4-quarter sum over that short a series
        # collapses to just 1-2 valid TTM points, which silently starves the
        # P/S valuation-anchor history down to a few months even though price
        # history goes back 5 years. `financials` (annual statements) usually
        # covers ~4 fiscal years further back than that, so it's stitched in
        # for any period *before* the quarterly-derived series begins -- this
        # extends anchor coverage with zero overlap/double-counting risk,
        # since annual points past the quarterly cutoff are excluded.
        cadence = None
        quarterly_series = None
        annual_series = None

        if quarterly_rev_row is not None:
            quarterly_series = (
                pd.to_numeric(quarterly_fin.loc[quarterly_rev_row], errors="coerce")
                .dropna()
                .sort_index()
                .rolling(window=4)
                .sum()
                .dropna()
            )
            if quarterly_series.empty:
                quarterly_series = None

        if annual_rev_row is not None:
            annual_series = pd.to_numeric(financials.loc[annual_rev_row], errors="coerce").dropna().sort_index()
            if annual_series.empty:
                annual_series = None

        if quarterly_series is not None and annual_series is not None:
            cutoff = quarterly_series.index.min()
            annual_extension = annual_series[annual_series.index < cutoff]
            rev_series = pd.concat([annual_extension, quarterly_series]).sort_index()
            cadence = "quarterly"  # tail cadence still drives the momentum-window logic
        elif quarterly_series is not None:
            rev_series = quarterly_series
            cadence = "quarterly"
        elif annual_series is not None:
            rev_series = annual_series
            cadence = "annual"

        if cadence is None:
            # Total hard fallback if financial tables fail completely.
            info = self._get_info()
            fallback_value = info.get("totalRevenue")
            if fallback_value is None or fallback_value <= 0:
                errs = getattr(self, "_fetch_errors", {})
                if financials.empty and quarterly_fin.empty and not info:
                    cause = ("Yahoo returned NO statement data and an empty info dict "
                             "(rate-limit / network / blocked request, not a parsing problem). "
                             f"Fetch errors: {errs or 'none raised'}.")
                else:
                    cause = (
                        "Statements loaded but no revenue row was recognized. "
                        f"annual labels={[str(x) for x in financials.index[:12]]}, "
                        f"quarterly labels={[str(x) for x in quarterly_fin.index[:12]]}. "
                        f"Fetch errors: {errs or 'none'}."
                    )
                raise ValueError(
                    f"{self.ticker}: No usable revenue data from financials, "
                    f"quarterly_financials, or info['totalRevenue']. {cause}"
                )
            # Build with a tz-naive timestamp; _align_index_tz will reconcile
            # it against hist's own tz below, whatever that is.
            naive_ts = pd.Timestamp(hist.index.max()).tz_localize(None)
            rev_series = pd.Series([float(fallback_value)], index=[naive_ts])
            cadence = "single_point"

        rev_series = self._align_index_tz(rev_series, hist.index.tz)

        df_data = pd.DataFrame(index=hist.index)
        df_data["Close"] = hist["Close"]

        # yfinance frequently appends a trailing "phantom" row for the current
        # calendar day before that day's price actually posts (a date-rollover
        # artifact driven by the caller's local timezone vs. the exchange's own
        # session clock). That row has NaN OHLC. Left in place, it becomes the
        # df_data.iloc[-1] row that downstream code treats as "today", giving a
        # NaN Close -> NaN Market_Cap even though real data exists one row back.
        # Drop any row with no Close so the true last trading day is what
        # "current" actually refers to everywhere below.
        df_data = df_data.dropna(subset=["Close"])
        if df_data.empty:
            raise ValueError(
                f"{self.ticker}: No valid (non-NaN) closing prices found in history."
            )

        info = self._get_info()

        def _valid_num(x):
            return (
                x is not None
                and not (isinstance(x, float) and np.isnan(x))
                and x > 0
            )

        # Priority 1: sharesOutstanding from `info` (best case: lets us
        # reconstruct a full 5y Market_Cap history).
        shares_outstanding = info.get("sharesOutstanding")
        shares_outstanding_valid = _valid_num(shares_outstanding)

        # Priority 2: impliedSharesOutstanding - sometimes populated in
        # `info` even when sharesOutstanding is missing (common on ADRs
        # like AZN and many non-US primary listings like *.NS tickers,
        # where Yahoo's quoteSummary payload is less complete than for
        # US-primary-listed names).
        if not shares_outstanding_valid:
            implied_shares = info.get("impliedSharesOutstanding")
            if _valid_num(implied_shares):
                shares_outstanding = implied_shares
                shares_outstanding_valid = True

        # Priority 3: `fast_info` is a separate, lighter-weight Yahoo
        # endpoint from `.info` (different scrape path). It frequently
        # still has shares/market cap data even when `.info` comes back
        # sparse for ADRs and foreign-exchange tickers - Yahoo's `info`
        # (quoteSummary) breakage doesn't always take `fast_info` down
        # with it.
        fast_info = {}
        if not shares_outstanding_valid:
            try:
                fi = self.stock.fast_info
                # fast_info supports both dict-style and attribute-style
                # access depending on yfinance version; normalise to a dict.
                fast_info = dict(fi) if not isinstance(fi, dict) else fi
            except Exception:
                fast_info = {}

            fi_shares = fast_info.get("shares")
            if _valid_num(fi_shares):
                shares_outstanding = fi_shares
                shares_outstanding_valid = True

        if shares_outstanding_valid:
            df_data["Market_Cap"] = df_data["Close"] * shares_outstanding
            market_cap_confidence = "high"
        else:
            # Fall back to a single current-day market cap value instead
            # of a reconstructible history. Try info.marketCap, then
            # fast_info.market_cap, before giving up.
            market_cap_now = info.get("marketCap")
            if not _valid_num(market_cap_now):
                market_cap_now = fast_info.get("market_cap")

            market_cap_now_valid = _valid_num(market_cap_now)
            if not market_cap_now_valid:
                raise ValueError(
                    f"{self.ticker}: Unable to determine shares outstanding or "
                    f"market cap from info or fast_info; cannot compute P/S history. "
                    f"Yahoo appears to be withholding this data entirely for this "
                    f"ticker (common for ADRs / non-US primary listings)."
                )
            # Do NOT flatten the whole 5y history to today's market cap -
            # that fabricates a P/S history that never existed. Only the
            # most recent observation is trustworthy here.
            df_data["Market_Cap"] = np.nan
            df_data.loc[df_data.index[-1], "Market_Cap"] = float(market_cap_now)
            market_cap_confidence = "low"

        # Forward-fill revenue steps daily, but do NOT back-fill: rows
        # before the first known revenue print have no real TTM revenue
        # and should be dropped rather than fabricated.
        #
        # NOTE: rev_series is indexed on fiscal *period-end* dates (quarter/
        # year end), which very often fall on a weekend or market holiday
        # and therefore almost never appear verbatim in df_data's trading-
        # day index. A plain `.join(how="left")` only fills a value when the
        # two indexes share an EXACT timestamp -- if none of a ticker's
        # report dates happen to land on an actual trading day (luck of the
        # calendar; e.g. FDS's Aug 31 fiscal year end), every row silently
        # stays NaN, ffill() has nothing to propagate, and the subsequent
        # dropna() wipes the entire frame. `reindex(..., method="ffill")`
        # instead does an asof-style lookup: for each trading day it takes
        # the most recent known revenue print at or before that day,
        # regardless of whether the dates match exactly.
        rev_series = rev_series.sort_index()
        df_data["Revenue_TTM"] = rev_series.reindex(df_data.index, method="ffill")
        df_data = df_data.dropna(subset=["Revenue_TTM"])

        if df_data.empty:
            raise ValueError(
                f"{self.ticker}: No overlapping price/revenue history remained "
                f"after alignment; cannot compute P/S ratios."
            )

        df_data["PS_Ratio"] = df_data["Market_Cap"] / df_data["Revenue_TTM"]

        df_data.attrs["revenue_cadence"] = cadence
        df_data.attrs["market_cap_confidence"] = market_cap_confidence
        return df_data

    # ------------------------------------------------------------------
    # Forward revenue estimation
    # ------------------------------------------------------------------

    def fetch_analyst_revenue_estimate(self) -> dict:
        """Priority 1: Parses institutional analyst forward expectations."""
        candidate_names = ["get_revenue_estimate", "revenue_estimate"]
        for name in candidate_names:
            df = self._safe_get_df(name)
            if df.empty:
                continue

            df_clean = df.copy()
            df_clean.columns = [str(c).lower() for c in df_clean.columns]

            avg_col = next((c for c in df_clean.columns if "avg" in c or "average" in c), None)
            if not avg_col:
                continue

            selected_idx = self._select_forward_revenue_row(df_clean.index)
            if selected_idx is None:
                continue

            val = self._parse_estimate_number(df_clean.loc[selected_idx, avg_col])
            if not np.isnan(val) and val > 0:
                return {"forward_revenue": val, "source": f"Yahoo analyst estimate row: {selected_idx}"}

        return {"forward_revenue": np.nan, "source": "No automated analyst revenue estimate available"}

    def estimate_historical_revenue_growth(self, df_data: pd.DataFrame) -> dict:
        """Priority 2-4: Multi-tier fallback calculations from realized data trends."""
        revenue = df_data["Revenue_TTM"].replace([np.inf, -np.inf], np.nan).dropna()
        if revenue.empty:
            return {"growth_estimate": np.nan, "source": "No historical data footprint available"}

        revenue_unique = revenue[~revenue.index.duplicated(keep="last")]
        revenue_unique = revenue_unique[revenue_unique != revenue_unique.shift(1)].dropna()

        if len(revenue_unique) < 2:
            return {"growth_estimate": np.nan, "source": "Insufficient historical distinct observations"}

        cadence = df_data.attrs.get("revenue_cadence", "unknown")

        latest_date = revenue_unique.index.max()
        current_revenue = revenue_unique.iloc[-1]
        growth_inputs = []
        source_parts = []

        # 1Y TTM Growth
        one_yr = latest_date - pd.DateOffset(years=1)
        rev_1y = revenue_unique[revenue_unique.index <= one_yr]
        if not rev_1y.empty and rev_1y.iloc[-1] > 0:
            g_1y = (current_revenue / rev_1y.iloc[-1]) - 1
            growth_inputs.append((g_1y, 0.50))
            source_parts.append(f"1Y Trailing Realized: {g_1y:.1%}")

        # 2Y CAGR
        two_yr = latest_date - pd.DateOffset(years=2)
        rev_2y = revenue_unique[revenue_unique.index <= two_yr]
        if not rev_2y.empty and rev_2y.iloc[-1] > 0:
            g_2y = (current_revenue / rev_2y.iloc[-1]) ** 0.5 - 1
            growth_inputs.append((g_2y, 0.30))
            source_parts.append(f"2Y Realized CAGR: {g_2y:.1%}")

        # Recent Momentum - cadence-aware window.
        # Quarterly TTM data: last 4 steps approximate ~1 year of momentum.
        # Annual data: 4 steps would span ~4 years, which is not "recent"
        # momentum at all, so use a much shorter window (and only if
        # there's enough data to make it meaningful).
        if cadence == "quarterly":
            window = 4
        elif cadence == "annual":
            window = 2
        else:
            window = 4  # unknown cadence: keep prior default behavior

        if len(revenue_unique) >= window + 1 and window >= 2:
            g_mom = revenue_unique.pct_change().tail(window).median()
            if not np.isnan(g_mom):
                growth_inputs.append((g_mom, 0.20))
                source_parts.append(f"Recent Momentum ({cadence}, window={window}): {g_mom:.1%}")

        if not growth_inputs:
            return {"growth_estimate": np.nan, "source": "No historical pipeline inputs valid"}

        blended = sum(g * w for g, w in growth_inputs) / sum(w for _, w in growth_inputs)
        clipped = float(np.clip(blended, *self.GROWTH_CLIP_BOUNDS))
        return {"growth_estimate": clipped, "source": " | ".join(source_parts)}

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, df_data: pd.DataFrame = None) -> dict:
        """
        Runs the complete forward calculations.
        If df_data is passed, it extracts metrics contextually.
        If df_data is None, it triggers standalone data hydration.
        """
        if df_data is None:
            df_data = self.hydrate_standalone_data()

        if "Revenue_TTM" not in df_data.columns or "Market_Cap" not in df_data.columns:
            raise ValueError(
                f"{self.ticker}: df_data must contain 'Revenue_TTM' and 'Market_Cap' columns."
            )

        market_cap_confidence = df_data.attrs.get("market_cap_confidence", "unknown")

        ps_series = df_data["PS_Ratio"].replace([np.inf, -np.inf], np.nan).dropna() \
            if "PS_Ratio" in df_data.columns else \
            (df_data["Market_Cap"] / df_data["Revenue_TTM"]).replace([np.inf, -np.inf], np.nan).dropna()

        current_revenue = float(df_data["Revenue_TTM"].iloc[-1])
        current_market_cap = float(df_data["Market_Cap"].iloc[-1])

        if current_revenue <= 0:
            raise ValueError(
                f"{self.ticker}: Current TTM revenue is non-positive ({current_revenue}); "
                f"valuation-burden math is undefined for this ticker."
            )
        if current_market_cap <= 0 or np.isnan(current_market_cap):
            raise ValueError(
                f"{self.ticker}: Current market cap is missing or non-positive; "
                f"cannot compute current P/S."
            )

        current_ps = float(current_market_cap / current_revenue)

        # Baseline Multiple Extraction
        anchor_confidence = "high"
        if ps_series.empty:
            median_ps = np.nan
            p75_ps = np.nan
            p90_ps = np.nan
            current_percentile = np.nan
            anchor_confidence = "none"
        else:
            median_ps = float(ps_series.median())
            p75_ps = float(ps_series.quantile(0.75))
            p90_ps = float(ps_series.quantile(0.90))
            current_percentile = float((ps_series <= current_ps).mean() * 100)
            if len(ps_series) < self.MIN_VALID_PS_OBSERVATIONS or market_cap_confidence == "low":
                anchor_confidence = "low"

        # Target Assignment Anchor Logic
        target_ps = p75_ps if self.is_core else median_ps
        target_label = "75th Percentile Scarcity Anchor" if self.is_core else "Historical Median Tactical Anchor"

        # Automated Cascade Data Pulls
        analyst = self.fetch_analyst_revenue_estimate()
        if not np.isnan(analyst["forward_revenue"]):
            forward_revenue = analyst["forward_revenue"]
            # Clip analyst-derived growth to the same bounds as the
            # historical fallback so a garbled/outlier estimate can't
            # blow out downstream math unchecked.
            forward_growth = float(
                np.clip((forward_revenue / current_revenue) - 1, *self.GROWTH_CLIP_BOUNDS)
            )
            # Recompute forward_revenue from the clipped growth so the two
            # stay internally consistent even if clipping engaged.
            forward_revenue = current_revenue * (1 + forward_growth)
            forward_source = f"Analyst Pipeline -> {analyst['source']}"
            forward_confidence = "High / Analyst Estimate Available"
        else:
            hist_growth = self.estimate_historical_revenue_growth(df_data)
            forward_growth = hist_growth["growth_estimate"]
            if np.isnan(forward_growth):
                forward_growth = 0.0
                forward_source = "Neutralized Baseline Fallback (Zero Visibility)"
                forward_confidence = "Low / Forward Data Unavailable"
            else:
                forward_growth = float(forward_growth)
                forward_source = f"Historical Pipeline Fallback -> {hist_growth['source']}"
                forward_confidence = "Medium / Historical Trend Fallback"

            forward_revenue = current_revenue * (1 + forward_growth)

        # Mathematical Valuation Burden Extractions
        forward_ps = float(current_market_cap / forward_revenue) if forward_revenue > 0 else np.nan
        required_revenue = float(current_market_cap / target_ps) if target_ps and target_ps > 0 else np.nan
        required_growth = float((required_revenue / current_revenue) - 1) if not np.isnan(required_revenue) else np.nan
        growth_gap = float(required_growth - forward_growth) if not np.isnan(required_growth) else np.nan

        # Years to Normalize Calculations
        if np.isnan(required_revenue) or required_revenue <= 0:
            years_to_normalise = np.nan
        elif required_revenue <= current_revenue:
            years_to_normalise = 0.0
        elif forward_growth <= 0:
            years_to_normalise = np.inf
        else:
            try:
                years_to_normalise = float(np.log(required_revenue / current_revenue) / np.log(1 + forward_growth))
            except Exception:
                years_to_normalise = np.nan

        # Continuous Score Compilation Engine (0-100 max points allocation)
        score = 0.0
        if not np.isnan(current_percentile):
            score += min(max((current_percentile - 50) / 50, 0), 1) * 25
        if not np.isnan(required_growth):
            score += min(max(required_growth, 0) / 1.00, 1) * 25
        if not np.isnan(growth_gap):
            score += min(max(growth_gap, 0) / 0.50, 1) * 25
        if not np.isnan(forward_ps) and target_ps and target_ps > 0:
            score += min(max(((forward_ps / target_ps) - 1), 0) / 1.00, 1) * 25

        # Posture Status Formatting
        if score >= 75:
            status = "🔴 Priced-for-Perfection Risk"
        elif score >= 55:
            status = "🟠 High Execution Burden"
        elif score >= 35:
            status = "🟡 Execution-Dependent Premium"
        else:
            status = "✅ Forward Expectations Manageable"

        self.metrics = {
            "Current Revenue TTM": current_revenue,
            "Current Market Cap": current_market_cap,
            "Current P/S": current_ps,
            "Historical Median P/S": median_ps,
            "Historical 75th Percentile P/S": p75_ps,
            "Historical 90th Percentile P/S": p90_ps,
            "Forward Revenue Estimate": forward_revenue,
            "Forward Revenue Growth Estimate": forward_growth,
            "Forward P/S": forward_ps,
            "Required Revenue to Normalise Valuation": required_revenue,
            "Required Revenue Growth": required_growth,
            "Growth Gap": growth_gap,
            "Years to Normalise Multiple": years_to_normalise,
            "Expectations Burden Score": score,
            "Expectations Classification": status,
            "Forward Confidence": forward_confidence,
            "Forward Source Pipeline": forward_source,
            "Target Multiple Value": target_ps,
            "Target Multiple Label": target_label,
            "Valuation Anchor Confidence": anchor_confidence,
            "Valuation Anchor Observation Count": int(len(ps_series)),
            "Revenue Data Cadence": df_data.attrs.get("revenue_cadence", "unknown"),
        }
        return self.metrics
