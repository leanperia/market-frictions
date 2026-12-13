"""Bid-ask spread haircut.

Estimator: Corwin & Schultz (2012) two-day high-low estimator.

    S_hat = 2 (e^α - 1) / (1 + e^α)

with

    α = (sqrt(2β) - sqrt(β)) / (3 - 2 sqrt(2)) - sqrt(γ / (3 - 2 sqrt(2)))
    β = sum over two days of (ln(H_d / L_d))^2
    γ = (ln(H_{t,t-1} / L_{t,t-1}))^2

Where ``H_{t,t-1}`` is the max(High_t, High_{t-1}) and ``L_{t,t-1}``
is the min(Low_t, Low_{t-1}). The published estimator can be negative
on noisy days; we clip at zero and apply a per-market floor for
realism.

The execution charge is half-spread × notional per trade, applied as a
cash deduction (mathematically equivalent to filling at the bid/ask
side of the mid). This layer expects a precomputed
``spread_array`` of shape ``(time, asset)`` (fraction-of-price units).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .pipeline import FrictionLayer, TradeContext

# Each tuple is (lower_price_inclusive, tick_size_php). The 15 price bands
# also define the boundaries in DEFAULT_PSE_LOT_TABLE.
DEFAULT_PSE_TICK_TABLE: tuple[tuple[float, float], ...] = (
    (0.0001, 0.0001),
    (0.01, 0.001),
    (0.05, 0.001),
    (0.25, 0.005),
    (0.50, 0.01),
    (5.0, 0.01),
    (10.0, 0.02),
    (20.0, 0.05),
    (50.0, 0.05),
    (100.0, 0.10),
    (200.0, 0.20),
    (500.0, 0.50),
    (1000.0, 1.0),
    (2000.0, 2.0),
    (5000.0, 5.0),
)


def pse_tick_spread(
    quote_prices: np.ndarray,
    tick_multiplier: float = 1.0,
    spread_floor: float = 0.0,
    schedule: Sequence[tuple[float, float]] = DEFAULT_PSE_TICK_TABLE,
) -> np.ndarray:
    """Return the full relative spread as ``tick_multiplier * tick / price``.

    Pass unadjusted exchange-quoted PHP prices with shape ``(time, asset)``.
    Non-positive or non-finite prices use the non-negative, finite
    ``spread_floor``. A custom schedule must contain at least one band,
    with finite, strictly increasing lower bounds and positive finite ticks.
    """
    prices = np.asarray(quote_prices, dtype=np.float64)
    if prices.ndim != 2:
        raise ValueError("quote_prices must have shape (time, asset)")
    multiplier = float(tick_multiplier)
    if multiplier <= 0.0 or not np.isfinite(multiplier):
        raise ValueError(f"tick_multiplier must be positive and finite; got {tick_multiplier!r}")
    floor = float(spread_floor)
    if floor < 0.0 or not np.isfinite(floor):
        raise ValueError(f"spread_floor must be non-negative and finite; got {spread_floor!r}")

    bands = np.asarray(schedule, dtype=np.float64)
    if bands.ndim != 2 or bands.shape[0] == 0 or bands.shape[1] != 2:
        raise ValueError("tick schedule must contain at least one (lower price, tick size) pair")
    lowers, ticks = bands.T
    if not np.isfinite(lowers).all() or not (lowers[1:] > lowers[:-1]).all():
        raise ValueError("tick schedule lower prices must be finite and strictly increasing")
    if not np.isfinite(ticks).all() or (ticks <= 0).any():
        raise ValueError("tick sizes must be positive and finite")

    valid = np.isfinite(prices) & (prices > 0.0)
    safe_prices = np.where(valid, prices, 1.0)
    indices = np.clip(np.searchsorted(lowers, safe_prices, side="right") - 1, 0, len(ticks) - 1)
    relative_spread = multiplier * ticks[indices] / safe_prices
    return np.maximum(np.where(valid, relative_spread, floor), floor)


def corwin_schultz_spread(
    high: np.ndarray,
    low: np.ndarray,
    spread_floor: float = 0.0,
) -> np.ndarray:
    """Per-day CS spread estimate. ``high``/``low`` shape: (time, asset).

    Returns an array of the same shape; the first row is filled with
    the spread_floor (no previous day to pair with).
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    if high.shape != low.shape:
        raise ValueError("high and low must share shape (time, asset)")
    T, N = high.shape
    out = np.full((T, N), spread_floor)

    if T < 2:
        return out

    h_t = high[1:]
    l_t = low[1:]
    h_prev = high[:-1]
    l_prev = low[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.log(h_t / l_t) ** 2 + np.log(h_prev / l_prev) ** 2
        h_pair = np.maximum(h_t, h_prev)
        l_pair = np.minimum(l_t, l_prev)
        gamma = np.log(h_pair / l_pair) ** 2

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(np.clip(gamma / denom, 0.0, None))
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    spread = np.where(np.isnan(spread), spread_floor, spread)
    spread = np.maximum(spread, spread_floor)
    out[1:] = spread
    return out


class SpreadHaircut(FrictionLayer):
    name = "spread"

    def __init__(
        self,
        spread_array: np.ndarray,
        spread_floor: float = 0.0,
        *,
        uses_closing_quotes: bool = False,
    ) -> None:
        self.spread_array = np.asarray(spread_array, dtype=np.float64)
        if self.spread_array.ndim != 2:
            raise ValueError("spread_array must be (time, asset)")
        self.spread_floor = float(spread_floor)
        self.uses_closing_quotes = uses_closing_quotes

    def _apply(self, ctx: TradeContext) -> TradeContext:
        if ctx.time >= self.spread_array.shape[0]:
            return ctx
        half_spread = np.maximum(self.spread_array[ctx.time], self.spread_floor) / 2.0
        prices = np.asarray(ctx.prices, dtype=np.float64)
        trades = ctx.trades.astype(np.float64)
        notional = np.abs(trades) * prices
        per_trade_cost = notional * half_spread
        cost = float(per_trade_cost.sum())
        sell_side = float(np.where(trades < 0, per_trade_cost, 0.0).sum())

        ctx.cash -= cost
        ctx.diagnostics.add_scalar("spread_cost", cost)
        ctx.diagnostics["half_spread_avg"] = float(half_spread.mean())
        ctx.diagnostics.add_scalar("sell_side_costs", sell_side)
        return ctx

    def after_trade(self, ctx: TradeContext) -> TradeContext:
        return self._apply(ctx)

    def estimate_after_trade(self, ctx: TradeContext) -> TradeContext:
        return self._apply(ctx)
