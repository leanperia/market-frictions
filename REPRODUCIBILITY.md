# How to report a portfolio simulation

A reader should be able to tell what the strategy wanted to own, what it
bought and which assumptions explain the difference. Use this short example
as a starting point for a methods section or an internal review.

## Example report

> We targeted equal weights in five synthetic stocks over 250 sessions,
> starting in cash and rebalancing every 21 sessions. We used the
> `F3_structural_nyse` profile with its default settings and seed 0 for both
> data generation and simulation. The only change between runs was starting
> capital. At USD 1 million, cash accounted for 2.53% of ending equity. At
> USD 1 billion, it accounted for 93.47%. The larger account repeatedly hit
> its volume limit. These results describe one simulated path. The model
> uses realized session volume, which was unknown at the opening trade.

[Reproduce all four scenarios](USE_CASES.md) with the
[example script](examples/equal_weight_capacity.py). For a published result,
also record the exact software revision and dependency versions.

## Save with each run

| Item | Details to record |
| --- | --- |
| Software | Package version, Git commit if using a checkout, Python version, dependency versions and random seeds |
| Inputs | Data version or checksum, dates, exchange calendar, ticker order, universe selection, missing sessions and history used to initialize ADV |
| Units | Currency, shares or lots, quoted and adjusted price conventions, splits and dividends |
| Decisions | When each signal became available, target weights including cash, rebalance schedule and whether decisions respond to earlier fills |
| Execution | Starting cash, fill time, full profile including overrides, fee schedule, settlement rules and the time each volume and spread input became available |
| Outputs | Dated targets, trades, holdings, cash, equity and daily cost and constraint diagnostics |

Save the actual configuration alongside the results. A profile name alone
cannot recover local overrides. When sharing a reproduction publicly, use
synthetic inputs and remove account identifiers, private paths and vendor data.

## Check the interpretation

1. **Hold decisions fixed for a sensitivity check.** Change one setting,
   such as the participation cap. Switching from the bare profile to a
   liquidity profile also changes fill timing and fees. For a strategy that
   adapts to prior fills, report a separate run with decisions recomputed.
2. **Pair costs with exposure.** In the example, charges are the sum of
   explicit fees, spread and impact divided by starting capital. Ending cash
   is total cash, including unsettled proceeds, divided by final equity.
   A portfolio that stays in cash can look inexpensive to trade.
3. **Check units and timing.** Final equity at 96.63% of starting capital
   means a return of −3.37% with no external cash flows. Closing weights
   include price moves since execution. To investigate a missed allocation,
   inspect the trades as well as the closing weights.
4. **Trace a binding constraint.** Pick a large deviation and reconstruct
   the order [one step at a time](WALKTHROUGH.md). Summed blocked shares
   can include repeated attempts to buy the same position. They cannot tell
   you how many distinct shares went unfilled.

For a paper, cite the [software](CITATION.cff) and describe the settings
that materially affected your conclusion. For a trading review, compare
simulated fills and costs with independent observations before relying on
them for sizing.
