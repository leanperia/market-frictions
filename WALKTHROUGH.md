# Why did a 997-share order fill only 250 shares?

A portfolio starts with USD 25,000 and targets one U.S. stock trading at
USD 25. How much can the strategy buy if it limits participation to 10% of
average daily volume (ADV)? What changes at 5%?

## Work out the order

The `F3_structural_nyse` profile sets aside 0.3% when sizing the order.
Divide USD 25,000 × 0.997 by USD 25 to get 997 shares. The buffer reduces
the order size without debiting cash.

The first session trades 2,500 shares. That single observation is all the
history available for estimating ADV. The next session trades 10,000 shares,
so the separate limit based on that session's volume does not bind.

| Step | 10% participation | 5% participation |
| --- | ---: | ---: |
| Whole shares requested after the buffer | 997 | 997 |
| Shares allowed by the ADV cap | 250 | 125 |
| Shares removed by the ADV cap | 747 | 872 |
| **Shares purchased** | **250** | **125** |
| Purchase value before charges | USD 6,250 | USD 3,125 |

Both orders target a fully invested portfolio. Even the more permissive
limit lets the account invest only a quarter of its starting cash.

## Run both cases

After [installation](README.md#run-an-example), copy this block into a Python
file and run it. It creates a temporary CSV and loads a fresh profile for each
case. Only the participation rate changes.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from market_frictions import load_profile, weights_to_logits
from market_frictions.diagnostics import flatten_step_info
from market_frictions.env import build_portfolio_env
from market_frictions.panel import load_env_config

prices = """date,tic,open,high,low,close,volume
2025-01-06,AAA,25,25,25,25,2500
2025-01-07,AAA,25,25,25,25,10000
"""

with TemporaryDirectory() as folder:
    path = Path(folder) / "prices.csv"
    path.write_text(prices, encoding="utf-8")
    inputs = load_env_config(path, tech_features=())

action = weights_to_logits(np.array([0.0, 1.0]))  # cash, AAA
for rate in (0.10, 0.05):
    profile = load_profile("F3_structural_nyse")
    cap = next(layer for layer in profile["layers"] if layer["name"] == "adv_cap")
    cap["params"]["max_pov"] = rate
    settings = {
        "market": "nyse",
        "environment": {"initial_amount": 25_000.0},
        "friction": profile,
    }
    env = build_portfolio_env(inputs, settings, seed=0)
    try:
        _, _, _, _, info = env.step(action)
        row = flatten_step_info(info)
        print(
            f"{rate:.0%} cap | bought {row['traded_shares']:.0f} | "
            f"blocked by ADV {row['blocked_by_adv']:.0f}"
        )
    finally:
        env.close()
```

Expected output

```text
10% cap | bought 250 | blocked by ADV 747
5% cap | bought 125 | blocked by ADV 872
```

## Try a different assumption

Change the first session's volume from 2,500 to 20,000. Both limits now
allow the entire 997-share order. The extra historical volume changes
the fill even though the execution day's price and volume stay the same.

This example holds prices fixed and starts in cash. The profile also uses
realized session volume for impact and a separate trade limit. Treat these
fills as retrospective scenarios. A real opening auction could have very
different liquidity.

[Compare account sizes](USE_CASES.md) · [Choose a profile](README.md#choose-an-execution-profile)
