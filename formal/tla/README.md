# TLA+ Formal Specification & Python Trace Validation (Pilot C)

This directory contains a TLA+ state-machine specification of the core
`market-frictions` accounting/settlement protocol and a TLC-backed trace
validator for real Python `PortfolioOptimizationImpactEnv` trajectories.

## Requirements (dev-only, not added to `pyproject.toml`)
- Java 17+ (`java` on `PATH`)
- `tla2tools.jar` installed at `~/.local/share/tla2tools/tla2tools.jar` (or set
  `TLA2TOOLS_JAR=/path/to/tla2tools.jar`).

## Files & Scope
- `MarketFrictions.tla` — Bounded-price state machine covering cash/holdings
  conservation, F0 vs F1–F3 dividend chronology, settlement maturity across
  multi-day cycle compression, buy-side cost affordability against settled
  cash, and tagged dividend reinvestment (capped by settled cash).
- `MarketFrictionsIdeal.cfg` / `MarketFrictionsIdealF0.cfg` — Normative
  specifications exhaustively checked by TLC against 10 safety invariants,
  action-level transition obligations (`DividendChronologyObligation`,
  `SettlementTimingObligation`), and terminal queue-drainage liveness
  (`AllPendingEventuallyMatures`).
- `MarketFrictionsBugMF02.cfg`, `MarketFrictionsBugMF03.cfg`,
  `MarketFrictionsBugMF07.cfg` — True single-flag toggles paired against
  `MarketFrictionsIdeal.cfg`, reproducing `MF-FV-02`, `MF-FV-03`, and
  `MF-FV-07`.
- `TraceValidation.tla` + `validate_traces.py` — Checks an execution-trace
  abstraction of the accounting and settlement rules against real Python
  `env.step()` trajectories (with variable per-asset prices, independently
  derived dividend entitlements, notionals, NAV, sell-side costs, and
  settlement queues; safe dynamic 32-bit fixed-point scaling). Note that
  `TraceValidation.tla` checks this trace abstraction directly rather than
  instantiating `MarketFrictions.tla`.

## Quick Run
```bash
PYTHONPATH=src pytest -v tests/test_tla_verification.py
```
All TLC executions run inside isolated temporary directories (leaving no
`*_TTrace_*` artifacts in the repository). When Java, `tla2tools.jar`, or the
`formal/tla` directory is absent (e.g., installed-wheel CI), the pytest module
skips cleanly.
