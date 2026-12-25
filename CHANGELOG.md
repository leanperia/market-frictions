# Changelog

## 0.2.0 (2026-12-26)

### Formal-verification accounting & execution fixes
- **Settlement cash reservation (`MF-FV-03`):** `_scale_buys_to_cash` now reserves
  both existing pending settlement proceeds and newly queued net sell proceeds
  (and scales down negative-net-proceeds sells when impact or per-share/minimum
  fees exceed gross notional), keeping `cash >= in_transit_cash`
  (`settled_cash >= 0`) across mixed, sell-only, and terminal steps.
- **Tagged dividend cash conservation (`MF-FV-07`):** Ordinary rebalances, holds,
  and F0 post-trade dividend credits now cap `_dividend_reinvestment_cash` by
  post-execution settled cash (`max(0.0, cash - in_transit_cash)`), preventing
  spent dividend income from being reused out of equity-sale or unsettled
  proceeds.
- **Board-lot exact idempotence (`MF-FV-01`):** `BoardLotRounding._round_one`
  now uses exact integer-ratio arithmetic (`Decimal(str(share_factor)).as_integer_ratio()`)
  on the floored legal-lot panel lattice, fixing non-idempotence under fractional
  stock-dividend `share_factor`s and binary floating-point boundary drops
  (e.g., `110 @ 1.1 -> 110`).
- **Multi-day settlement compression, holiday tails & continuation (`MF-FV-02`, `MF-FV-04`):**
  `SettlementLag._mature` now matures every due entry regardless of insertion
  order (supporting T+3 → T+1 compression), `_settle_date` handles absent trade
  dates and advances past calendar tails without maturing early across holidays,
  provisional tail dates re-resolve against the real exchange calendar on
  checkpoint continuation, and `cycle_days` / `trading_dates` reject invalid or
  `NaT` inputs.
- **Synthetic outage row insertion (`MF-FV-05`):**
  `panel.insert_full_day_outage_rows` now handles consecutive and unsorted
  full-day cancellations, zeros dividend columns on synthetic rows, and clears
  stale precomputed derived columns.
- **Causal next-open Corwin–Schultz spreads & spread validation (`MF-FV-06`, `MF-FV-09`):**
  `corwin_schultz_spread` now returns `float64` even for integer `spread_floor`,
  validates positive `high >= low`, supports `lag`, and tags unlagged arrays so
  combining unlagged or unclassified time-varying spreads with `NextDayExecution`
  is rejected (while `build_pipeline_from_config` applies `lag=1` automatically).
  `SpreadHaircut` and `flat_spread` reject negative/non-finite spreads.
- **Outage, hook, ADV & environment input validation (`MF-FV-08`, `MF-FV-10`):**
  `OutageFilter` rejects negative/non-finite/bool/`np.bool_`/null `duration_minutes`
  and invalid `session_minutes`; `AdvCap` owns a copy of `adv20_array` and
  rejects negative/non-finite ADV or `max_pov`; `PortfolioOptimizationImpactEnv`
  owns copies of all input panel arrays, validates positive finite prices and
  non-negative finite volumes/volatility/dividends/capital, rejects unsafe hook
  dtypes/overflows, and enforces non-expansive intent, board-lot legality,
  no-shorting, and cash/settlement/reinvestment floors before execution.

### Notes
- `v0.1.0` remains tagged (`v0.1.0`) for historical CIFEr 2027 bit-parity
  reproduction; `tests/fixtures/construction_oracle.json` is updated for `v0.2.0`
  semantics (`MF-FV-03` and `MF-FV-07` fixes).

## 0.1.0 (2026-12-13)

- Simulate daily target portfolios with a Gymnasium environment or compose
  individual friction layers in a Python pipeline.
- Choose from seven profiles covering same-close and next-open fills, U.S.
  and Philippine fees, spreads, participation limits, market impact, cash
  settlement and Philippine board lots.
- Estimate spreads from a constant, daily highs and lows, or Philippine tick
  sizes. Supply a calendar to model cancelled and shortened sessions.
- Load long-format CSV data with optional history, quoted prices, share
  adjustments and cash dividends.
- Inspect target and realized weights, charges, cash availability and
  blocked quantities. Explore capital and rebalance frequency using the
  synthetic examples.
