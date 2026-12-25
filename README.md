# market-frictions

**How much of your target portfolio could you actually buy?** This Python
library simulates daily stock trades and shows how fees, liquidity limits,
market impact and settlement change your holdings and cash balance.

Use it to replay a rule such as equal weighting or to run a strategy in a
Gymnasium environment. It includes example profiles for U.S. equities (NYSE)
and the Philippine Stock Exchange (PSE).

[Trace one order](WALKTHROUGH.md) · [Compare portfolio sizes](USE_CASES.md) ·
[Report a simulation](REPRODUCIBILITY.md)

## Run an example

Use Python 3.10 or later in a fresh virtual environment.

```bash
git clone https://github.com/leanperia/market-frictions.git
cd market-frictions
python -m pip install .
python examples/equal_weight_capacity.py
```

The strategy targets equal weights in five synthetic stocks. When it rebalances
every 21 sessions, the USD 1 million account ends with **2.53% in cash**.
The USD 1 billion account ends with **93.47% in cash**. Both follow the same
signals. Compare `cash_left_pct` with `shares_blocked_by_volume_cap` to see
why the larger account struggles to invest.

For a step-by-step record of targets, fills, costs and settled cash, run
`python examples/synthetic_execution.py --market nyse` or switch to `--market pse`.
Both examples use invented data. The package depends on NumPy, pandas, PyYAML
and Gymnasium. You can run it without a training framework.

## Try one rebalance

This example runs from the repository root after installation. It uses the
same synthetic inputs as the capacity example.

```python
import numpy as np

from examples.equal_weight_capacity import synthetic_inputs
from market_frictions import load_profile, weights_to_logits
from market_frictions.diagnostics import flatten_step_info
from market_frictions.env import build_portfolio_env

inputs = synthetic_inputs()
settings = {
    "market": "nyse",
    "environment": {"initial_amount": 1_000_000.0},
    "friction": load_profile("F3_structural_nyse"),
}
env = build_portfolio_env(inputs, settings, seed=0)
try:
    # Cash first, then five stocks in inputs["tic_list"] order.
    target = np.array([0.0, 0.2, 0.2, 0.2, 0.2, 0.2])
    observation, reward, terminated, truncated, info = env.step(weights_to_logits(target))
    summary = flatten_step_info(info)
    print("Target weights", info["target_weights"])
    print("Closing weights", info["realized_weights"])
    print("Shares blocked by the volume cap", summary["blocked_by_adv"])
    print("Fees", summary["fees_explicit"], "Spread cost", summary["spread_cost"])
finally:
    env.close()
```

The builder returns a reset environment. Supply nonnegative weights that sum
to one. `weights_to_logits` converts them into the action scores the environment
expects. The F3 profile fills at the next open and values the portfolio at the
next close. Price moves between those times also affect closing weights.

For a longer run, repeat `step` until `terminated` or `truncated`. On days you
want to hold the portfolio, pass `rebalance=False` to `step`. The reward is a
scaled log return. Use `info["trades"]` for individual fills and
`flatten_step_info(info)` for daily totals. The `cost` field in `info` covers
the impact model only. Fees and spread charges are separate.

## Bring your own data

Use one CSV row per date and ticker. Supply the same set of tickers on each
date, positive prices and nonnegative volume in shares. For example, save
these rows as `prices.csv`:

```csv
date,tic,open,high,low,close,volume
2025-01-06,AAA,10,11,9,10,20000
2025-01-06,BBB,40,42,39,41,10000
2025-01-07,AAA,10,12,10,11,18000
2025-01-07,BBB,41,42,40,42,12000
```

Replace the `synthetic_inputs()` call with the following and use a three-element
target such as `np.array([0.0, 0.5, 0.5])` for cash, AAA and BBB.

```python
from market_frictions.panel import load_env_config

inputs = load_env_config("prices.csv", tech_features=())
```

- `tech_features=()` skips technical indicators. Pass a list of feature columns
  to include them in observations. Use `inputs["tic_list"]` to align weights.
- Average daily volume (ADV) uses up to 20 previous sessions. Pass an earlier
  CSV as `history_csv` to supply past observations. With no prior volume the
  loader uses one share, so a participation limit below 100% permits zero shares.
- For adjusted prices, include `quote_open`, `quote_high`, `quote_low` and
  `quote_close` in unadjusted exchange units for price bands. For split and
  dividend accounting, supply both `cum_share_factor` and
  `dividend_per_panel_share`. Avoid counting dividends twice in total-return prices.

## Choose an execution profile

Call `list_profiles()` from `market_frictions` to see the names. Each call to
`load_profile(name)` returns an independent dictionary you can edit before
building the environment.

| Profile | Execution assumptions |
| --- | --- |
| `F0_bare` | Same-close fill with a 0.10% proportional cost |
| `F1_basic_nyse`, `F1_basic_pse` | Next-open fill with market fees and a flat bid-ask spread |
| `F2_liquidity_nyse`, `F2_liquidity_pse` | F1 plus a 10% ADV cap and square-root impact with temporary and permanent components |
| `F3_structural_nyse`, `F3_structural_pse` | F2 plus cash settlement in both markets and board-lot rounding on the PSE |

These are **scenario assumptions**. The full spreads are 4 basis points for
NYSE and 12 for PSE. Each side pays half. The impact coefficient is `Y = 0.6`.
The NYSE settlement profile changes from two sessions to one on 2024-05-28.
The PSE profile uses two sessions throughout. Adjust the profiles for your
broker, market and period. To isolate one effect, change one parameter at a time.

**Timing limitation.** Even with lagged ADV, the environment uses the fill
session's full daily volume for a separate trade limit and as an input to
impact. That total becomes known after the open. Treat next-open results as
historical scenarios when assessing what could have been known at order time.

### U.S. equity assumptions

The examples use USD prices and whole shares. The NYSE profiles that model
market fees assume zero broker commission. To simulate a broker charging
one basis point per trade, set `commission_bps: 1.0` in the `fees` layer.
The F3 profile restricts purchases to settled cash. Run the same decisions
under F2 to see how access to sale proceeds affects the next purchase.

### PSE tick spreads

Replace the existing `spread` entry under `layers` with this configuration:

```yaml
- name: spread
  params:
    pse_tick_multiplier: 1.0
    price_basis: quote_open
    spread_floor: 0.0
```

The full relative spread is `pse_tick_multiplier * tick_size / quote_price`.
Use a positive finite multiplier and unadjusted PHP quotes. Next-open execution
requires `quote_open_array`. For same-close execution, `quote_close` selects
`quote_price_array`. The default `quote_open` basis can fall back to that array
for same-close fills if the opening key is absent.

The registry defaults to a floor of 5 basis points. Set it to zero for the
tick-implied spread. The standalone `market_frictions.pse_tick_spread` helper
takes a matrix of prices with shape `(time, asset)` and defaults to one tick,
a zero floor and `DEFAULT_PSE_TICK_TABLE`.

### PSE outages

The optional `outages` layer reads a YAML file from `params.calendar`. Supply
an `outages` list with `date`, `nature` and `duration_minutes` for each event.
Relative paths start at the working directory. Empty files and null or empty
lists represent zero events. To insert missing full-day cancellations, also
pass the file to the CSV loader as `outage_calendar`.

## Development and citation

Version 0.2.0 is in alpha. The API may change before 1.0. (Tag `v0.1.0` preserves the original CIFEr 2027 execution traces.)

```bash
python -m pip install -e ".[test]"
python -m pytest
```

Regression tests replay seven decisions on two synthetic stocks across eight
market and profile combinations. They check observations, trade timing, fills,
costs, holdings and cash against recorded results.

Please cite the software version you used. See [CITATION.cff](CITATION.cff).
The environment extends POE (Costa & Costa, 2023) from FinRL-Meta. See the
[MIT license](LICENSE) and [upstream and model attributions](NOTICE.md).
