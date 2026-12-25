# Formal Verification Findings (`market-frictions` v0.1.0 → v0.2.0)

This log records all 10 defects discovered against `market-frictions` `v0.1.0`
(commit `cfffbd9`) via bounded property-based testing (Pilot A: Hypothesis +
independent analytical oracles), TLA+ model checking & trace validation
(Pilot C: TLC), and adversarial Codex `gpt-6.3-astra` reviews.

**In `v0.2.0`, all 10 findings (`MF-FV-01` through `MF-FV-10`) are fixed** and
locked by permanent passing regression tests in `tests/test_formal_witnesses.py`
(standard minimal CI), `tests/test_formal_properties.py` (Hypothesis), and
`tests/test_tla_verification.py` (TLC). All 8 synthetic traces in
`tests/fixtures/construction_oracle.json` have been updated for `v0.2.0` and
now pass **every** normative TLA+ safety invariant (`SettledCashNonNegative`,
`DividendTagBoundedBySettledCash`, `NoStalePending`, `ZeroShortfall`).

> **Reproducibility note:** Synthetic oracle parity (`construction_oracle.json`)
> is distinct from historical CIFEr 2027 campaign reproducibility. Exact
> CIFEr 2027 bit-parity remains permanently preserved at tag `v0.1.0` in
> `market-frictions` and tag `cifer-2027-camera-ready` in
> `market-frictions-experiments`.

---

## All 10 Findings — Fixed in `v0.2.0`

| ID | Summary | Root Cause in `v0.1.0` | Fix in `v0.2.0` |
|---|---|---|---|
| **MF-FV-01** | `BoardLotRounding._round_one` non-idempotence & float boundaries | Float division + double flooring (`8→7→0` at `f=1.5`, `3→2→0` at `f=0.5`, `110@1.1→99`, real PSE BPI `2254→2244→2233`). | Exact integer-ratio arithmetic (`Decimal(str(f)).as_integer_ratio()`) on the floored panel-share lot lattice; immune to ambient `Decimal` precision; unconditional `after_cash_scaling` hook preserved. |
| **MF-FV-02** | `SettlementLag._mature` FIFO stall on >1-day compression | Stopped at first `settle_date > today`, trapping due cash under T+3 → T+1. | Matures every entry with `settle_date <= today`; verified by Hypothesis ledger and TLC. |
| **MF-FV-03** | Buy-side or negative-net-sell costs spent unsettled proceeds (`cash < in_transit_cash`) | `_scale_buys_to_cash` enforced `minimum_cash=0.0` on buys only, ignoring existing + newly queued unsettled proceeds and losing sells (present in `v0.1.0` `nyse__F3` steps 2 & 6). | `_scale_buys_to_cash(..., reserve_settlement=True)` reserves `existing_in_transit + new_net_sell` and scales down losing sells too; all 8 oracle traces (plus tick/CS spread traces) pass TLC + raw-float checks. |
| **MF-FV-04** | `SettlementLag._settle_date` holiday tail, continuation & absent-date early maturity | Tail fallback `today + BDay(cycle)` matured 1 session early across holidays; continuation kept provisional dates; absent/NaT dates & non-positive cycles unhandled. | Counts `cycle` sessions strictly after `today`, advances `extra` business days past `max(today, trading_dates[-1])`, re-resolves provisional tail dates on continuation, rejects `NaT` dates and `cycle_days < 1`. |
| **MF-FV-05** | `panel.insert_full_day_outage_rows` duplicated dividends & dropped consecutive cancellations | Copied prior dividend columns onto synthetic rows; added synthetic date to `existing` before concat; retained stale derived columns. | Resolves template rows from `observed_dates`, sorts chronologically, zeros dividend columns, clears stale derived columns (`daily_return`, `volatility`, `adv20`). |
| **MF-FV-06** | `NextDayExecution` + Corwin–Schultz intra-session lookahead | Unlagged Corwin–Schultz at row `t` used day-`t` intraday high/low unknown at day-`t` open. | Added `lag` to `corwin_schultz_spread` + provenance tag `_uses_same_day_hl` + `SpreadHaircut.from_corwin_schultz`; `build_pipeline_from_config` auto-applies `lag=1` for next-open; `FrictionPipeline` rejects unlagged or unclassified time-varying spreads under next-open. |
| **MF-FV-07** | Ordinary rebalances did not debit `_dividend_reinvestment_cash` | Spent dividend cash stayed tagged, letting later `reinvest_dividends=True` spend equity-sale or unsettled proceeds. | Post-execution and post-F0-credit `_dividend_reinvestment_cash` is capped by settled cash (`max(0.0, cash - in_transit_cash)`), satisfying H4 `DividendTagBoundedBySettledCash`. |
| **MF-FV-08** | Malformed `OutageFilter` inputs & post-`after_cash_scaling` hook bypasses | Negative `duration_minutes` gave `scale > 1.0`; `null`/bool durations and non-integer `session_minutes` accepted; hooks could short, overflow int64, or break holds/lots/cash. | Strict `OutageFilter` validation (incl. `np.bool_`); strict hook dtype/range/integrality validation + final no-shorting (`blocked_by_short_limit`), non-expansive intent, board-lot, and cash/settlement convergence before execution. |
| **MF-FV-09** | `corwin_schultz_spread(..., spread_floor=0)` int truncation & negative spreads | `np.full((T,N), 0)` created `int64`, truncating spreads to 0; negative spreads & `high < low` accepted. | Explicit `float64` initialization; strict validation of `high >= low > 0` and finite non-negative `spread_array`, `spread_floor`, `flat_spread`. |
| **MF-FV-10** | Direct zero/mutable prices & unvalidated env/ADV arrays | Direct zero prices clamped to `EPS_PRICE=1e-4`; input arrays aliased caller memory; negative ADV and unvalidated quotes/volume/volatility/capital accepted. | Owned copies (`copy=True`) for all env panel arrays and `AdvCap.adv20_array`; strict shape, finiteness, positivity (prices/quotes/share factors), and non-negativity (volume/volatility/dividends/ADV/capital) checks. |
