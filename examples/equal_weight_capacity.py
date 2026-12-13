#!/usr/bin/env python3
"""How capital and rebalancing frequency change the cost of one simple strategy.

The strategy holds equal weights in five invented stocks and rebalances every
``k`` sessions. The script runs it under the packaged ``F3_structural_nyse``
profile at two capital levels and two rebalancing frequencies, and prints the
final equity, the modelled costs and the quantities that the frictions blocked.

Prices and volumes are random and invented. The profile's fees, spread and
impact settings are research assumptions, not broker calibration. The output
shows a modelling sensitivity; it is not evidence that a strategy is profitable.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from market_frictions import load_profile, weights_to_logits
from market_frictions.diagnostics import flatten_step_info
from market_frictions.env import build_portfolio_env

N_STOCKS = 5
N_DAYS = 250


def synthetic_inputs(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS).to_numpy(dtype="datetime64[ns]")
    start = np.array([8.0, 25.0, 60.0, 140.0, 900.0])
    returns = rng.normal(0.0003, 0.015, size=(N_DAYS, N_STOCKS))
    close = start * np.exp(np.cumsum(returns, axis=0))
    open_ = close * np.exp(rng.normal(0.0, 0.004, size=close.shape))
    # Daily traded value of roughly 2-20 million currency units per stock.
    traded_value = rng.lognormal(np.log([2e6, 5e6, 8e6, 12e6, 20e6]), 0.4, size=close.shape)
    volume = np.floor(traded_value / close)
    frame = pd.DataFrame(volume)
    adv20 = frame.rolling(20, min_periods=1).mean().shift().fillna(1.0).to_numpy()
    return {
        "date_list": dates,
        "tic_list": np.array([f"SYN-{i}" for i in range(N_STOCKS)]),
        "price_array": close,
        "open_array": open_,
        "high_array": np.maximum(close, open_) * 1.01,
        "low_array": np.minimum(close, open_) * 0.99,
        "quote_price_array": close,
        "quote_open_array": open_,
        "share_factor_array": np.ones_like(close),
        "dividend_array": np.zeros_like(close),
        "tech_array": np.zeros_like(close),
        "volatility_array": np.full_like(close, 0.015),
        "volume_array": volume,
        "adv20_array": adv20,
        "synthetic_halt_array": np.zeros_like(close, dtype=bool),
    }


def run(capital: float, every: int, market: str = "nyse") -> dict:
    settings = {
        "market": market,
        "environment": {"initial_amount": capital},
        "friction": load_profile(f"F3_structural_{market}"),
    }
    env = build_portfolio_env(synthetic_inputs(), settings, seed=0)
    action = weights_to_logits(np.r_[0.0, np.full(N_STOCKS, 1.0 / N_STOCKS)])
    totals = dict.fromkeys(
        ["fees_explicit", "spread_cost", "impact_cost",
         "blocked_by_adv", "blocked_by_lot", "blocked_by_cash"], 0.0
    )
    step, terminated = 0, False
    try:
        while not terminated:
            _, _, terminated, truncated, info = env.step(action, rebalance=step % every == 0)
            d = flatten_step_info(info)
            for key in totals:
                totals[key] += float(d.get(key) or 0.0)
            step += 1
            if truncated:
                break
        return {
            "capital": capital,
            "rebalance_every": every,
            "final_equity_pct": 100.0 * env.total_asset / capital,
            "costs_pct_of_capital": 100.0
            * (totals["fees_explicit"] + totals["spread_cost"] + totals["impact_cost"])
            / capital,
            "impact_pct_of_capital": 100.0 * totals["impact_cost"] / capital,
            "cash_left_pct": 100.0 * env.cash / env.total_asset,
            "shares_blocked_by_volume_cap": totals["blocked_by_adv"],
            "shares_blocked_by_lots": totals["blocked_by_lot"],
            "shares_blocked_by_cash": totals["blocked_by_cash"],
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("nyse", "pse"), default="nyse")
    args = parser.parse_args()
    rows = [run(capital, every, args.market) for capital in (1e6, 1e9) for every in (1, 21)]
    table = pd.DataFrame(rows)
    with pd.option_context("display.float_format", "{:,.2f}".format, "display.width", 140):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
