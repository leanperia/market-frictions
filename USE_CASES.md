# What changes between a target portfolio and a filled portfolio?

An equal-weight strategy wants 20% in each of five stocks. You increase the
account size while keeping the signals and prices fixed. Can the strategy
still get close to those weights by the next rebalance?

`market-frictions` lets you examine that question with daily stock data.
It records the shares traded, charges, available cash and portfolio weights
at the close. You can inspect individual trades or compare entire runs.

## A low cost can hide a missed investment

After [installation](README.md#run-an-example), run this from the repository root.

```bash
python examples/equal_weight_capacity.py
```

The example uses invented prices and volumes for five stocks over 250 sessions.
It starts in cash and applies the same NYSE profile at two account sizes.
Compare the first two rows to isolate account size, then the last two to see
the same comparison with daily trading.

| Starting capital | Rebalance | Charges / starting capital | Cash / final equity | Final equity / starting capital |
| ---: | --- | ---: | ---: | ---: |
| USD 1 million | Every 21 sessions | 0.14% | 2.53% | 96.63% |
| USD 1 billion | Every 21 sessions | 0.01% | 93.47% | 100.40% |
| USD 1 million | Daily | 0.19% | 0.98% | 96.09% |
| USD 1 billion | Daily | 0.25% | 24.70% | 102.85% |

With 21 sessions between orders, the larger account spent a smaller fraction of its capital on
trading and ended with more than 93% of its equity in cash. The volume cap
limited how many shares it could buy. The strategy had much less exposure to
the synthetic price moves, so the higher final equity tells you little about
the quality of its stock selection.

Now compare the daily rebalance rows. At USD 1 billion the ending cash share
falls to 24.70%. More frequent orders give the portfolio more chances to
invest, and incur additional costs. These figures illustrate one synthetic
path. Estimating a capacity limit for your own strategy takes your own data
and account assumptions.

## For finance researchers

**Does a conclusion depend on how you model trading?** Start with a dated
sequence of target weights. Keep the universe, signals, dates and initial cash
fixed. Build a fresh environment for each run and send the same targets on
the same decision dates. Use `rebalance=False` between decisions.

1. Compare the [packaged profiles](README.md#choose-an-execution-profile) to
   measure sensitivity to different combinations of rules.
2. To study one mechanism, duplicate a profile and change a single setting.
   For example, lower the maximum participation rate from 10% to 5% and
   inspect how often it binds.
3. Record net returns, turnover, uninvested cash and the distance between
   target and realized weights. A smaller cost bill can come from trading
   less. Check whether that also changes the ranking of strategies.

A fixed allocation replay measures the consequences of a given set of
decisions. If your strategy responds to holdings or available cash, recompute
its decisions inside each simulation. Those runs answer a different question
because execution can change tomorrow's signal or order size.

## For trading practitioners

**Which constraint would force a change to my rebalance?** Compare account
sizes and trading frequencies using your own quote units and fee schedule.
Use the daily diagnostics to decide where to investigate.

| Question | What to inspect |
| --- | --- |
| Did my order trade? | Compare requested weights with `info["trades"]` and the execution price. |
| Did liquidity or lot size matter? | Look at `blocked_by_adv` and `blocked_by_lot` in the daily summary. |
| Could the account reuse sale proceeds? | Inspect `settled_cash`, `in_transit_cash` and `blocked_by_cash` with settlement enabled. |
| How much did trading cost? | Sum `fees_explicit`, `spread_cost` and `impact_cost` for direct modeled charges. |
| How far did the portfolio drift? | Compare `target_weights` and `realized_weights`. Closing weights also reflect price changes after the fill. |

Use `market_frictions.diagnostics.flatten_step_info(info)` for the daily
summary. Blocked quantities describe individual stages. An initial limit
based on daily volume can reduce an order before the ADV layer sees it.
A repeated attempt can count the same intended shares on several days.

With settlement enabled, `settled_cash` describes buying power before trades.
The settlement layer updates `in_transit_cash` after sales. Adding the two
can mix points in time. For costs, `info["cost"]` covers impact alone.
Use the three fields above to include fees and spread.

## Where the model fits

The current version suits long-only daily equity simulations. It accepts
cash-first target weights through `weights_to_logits`. It includes U.S. and
Philippine scenarios and supports custom layers. Data, signals and statistical
inference come from your research workflow.

- **Timing.** Next-open simulations can use the full session's volume. The
  optional high–low spread estimator also uses the current session's range.
  These inputs suit retrospective scenarios. For an estimate available at
  the open, you need inputs known by that time.
- **Calibration.** Compare fees and settlement with your account terms.
  Check modeled costs against actual orders, including unfilled quantities,
  before using the estimates for sizing. Daily bars cannot represent queue
  position, routing or intraday execution quality.
- **Other frameworks.** Qlib and FinRL currently require integration code.
  For an allocation-based strategy, the simplest handoff is a dated set of
  target weights before execution. Let one simulator own cash, fills and
  charges. A forecast score or a signed share order needs a separate sizing
  rule before it can serve as a target portfolio.

[Trace one order](WALKTHROUGH.md) · [Report your results](REPRODUCIBILITY.md)
