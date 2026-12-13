"""Deterministic buy-and-hold strategy for integration tests."""

from __future__ import annotations

import numpy as np

from market_frictions import weights_to_logits


class UniformBuyAndHold:
    """Hold a uniform initial allocation and compound cash dividends pro rata."""

    name = "ubah"

    def __init__(self) -> None:
        self._initial_allocation_submitted = False

    def target_weights(self, env) -> np.ndarray:
        n_stocks = env.stock_dim
        w = np.zeros(1 + n_stocks)
        w[1:] = 1.0 / n_stocks
        return w

    def act(self, env) -> np.ndarray:
        w = np.maximum(np.asarray(self.target_weights(env), dtype=np.float64), 0.0)
        return weights_to_logits(w / w.sum())

    def rebalance_requested(self, env) -> bool:
        if not self._initial_allocation_submitted:
            self._initial_allocation_submitted = True
            holdings = np.asarray(getattr(env, "holdings", []), dtype=np.float64)
            if not (holdings.size and np.abs(holdings).sum() > 0):
                return True
        return False

    def step(self, env):
        initial_allocation = self.rebalance_requested(env)
        return env.step(
            self.act(env),
            rebalance=initial_allocation,
            reinvest_dividends=not initial_allocation,
        )
