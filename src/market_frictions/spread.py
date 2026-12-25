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

import hashlib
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
    out = np.maximum(np.where(valid, relative_spread, floor), floor)
    return _SpreadEstimateArray(out, uses_same_day_hl=False)


def _spread_digest(arr: np.ndarray) -> bytes:
    """Shape-bound SHA-256 digest of a float64 spread array."""
    contig = np.ascontiguousarray(arr.view(np.ndarray), dtype=np.float64)
    return hashlib.sha256(f"{contig.shape!r}:".encode("ascii") + contig.tobytes()).digest()


class _SpreadEstimateArray(np.ndarray):
    """Immutable float64 ndarray carrying tamper-evident causal provenance.

    Both the backing buffer and view are marked read-only so in-place element
    writes, base writes, views, ``np.copyto``, and ufunc ``out=``/``at``
    operations fail immediately. A shape-bound SHA-256 content digest is
    verified before trusting causal provenance, so even disabling read-only via
    ``setflags``, mutating, reshaping, re-locking, or pickling fails closed.
    """

    _uses_same_day_hl: bool = False
    _provenance_known: bool = False
    _provenance_digest: bytes = b""

    def __new__(cls, input_array: np.ndarray, *, uses_same_day_hl: bool = False):
        arr = np.array(input_array, dtype=np.float64, copy=True)
        digest = _spread_digest(arr)
        arr.setflags(write=False)
        obj = arr.view(cls)
        obj._uses_same_day_hl = bool(uses_same_day_hl)
        obj._provenance_known = True
        obj._provenance_digest = digest
        return obj

    def __array_finalize__(self, obj) -> None:
        if obj is None:
            return
        self._uses_same_day_hl = bool(getattr(obj, "_uses_same_day_hl", False))
        self._provenance_known = bool(getattr(obj, "_provenance_known", False))
        self._provenance_digest = bytes(getattr(obj, "_provenance_digest", b""))

    def _has_verified_causal_provenance(self) -> bool:
        if not self._provenance_known or self._uses_same_day_hl:
            return False
        if self.flags.writeable:
            return False
        if self.base is not None and getattr(self.base, "flags", None) is not None and self.base.flags.writeable:
            return False
        if not self._provenance_digest:
            return False
        return _spread_digest(self) == self._provenance_digest

    def __reduce__(self):
        state = super().__reduce__()
        new_state = state[2] + (
            self._uses_same_day_hl,
            self._provenance_known,
            self._provenance_digest,
        )
        return (state[0], state[1], new_state)

    def __setstate__(self, state) -> None:
        self._uses_same_day_hl = bool(state[-3])
        self._provenance_known = bool(state[-2])
        self._provenance_digest = bytes(state[-1])
        super().__setstate__(state[:-3])
        self.setflags(write=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        orig_out = kwargs.get("out")
        if (method == "at" and inputs and isinstance(inputs[0], _SpreadEstimateArray)) or (
            orig_out is not None and any(isinstance(o, _SpreadEstimateArray) for o in orig_out)
        ):
            raise ValueError("output array is read-only")
        raw_inputs = [
            x.view(np.ndarray) if isinstance(x, _SpreadEstimateArray) else x
            for x in inputs
        ]
        result = super().__array_ufunc__(ufunc, method, *raw_inputs, **kwargs)
        any_same_day = any(
            isinstance(x, _SpreadEstimateArray) and getattr(x, "_uses_same_day_hl", False)
            for x in inputs
        )

        def _wrap(item):
            if not isinstance(item, np.ndarray) or item.dtype.kind != "f":
                return item
            if any_same_day:
                return _SpreadEstimateArray(item, uses_same_day_hl=True)
            # Fail closed on all derived ufunc outputs (reductions, masked writes,
            # mixed lists/arrays): return a plain ndarray without causal provenance
            # unless time-constant or explicitly certified via uses_same_day_hl=False.
            return np.asarray(item)

        if isinstance(result, tuple):
            return tuple(_wrap(r) for r in result)
        return _wrap(result)


def corwin_schultz_spread(
    high: np.ndarray,
    low: np.ndarray,
    spread_floor: float = 0.0,
    *,
    lag: int = 0,
) -> np.ndarray:
    """Per-day CS spread estimate. ``high``/``low`` shape: (time, asset).

    Requires finite, strictly positive ``high`` and ``low`` arrays with
    ``high >= low``. Returns a float64 array of the same shape; rows without
    enough prior observations are filled with ``spread_floor``. Pass ``lag=1``
    for next-open execution so row ``t`` only uses highs/lows completed
    through session ``t - 1``.
    """
    high = np.asarray(high, dtype=np.float64)
    low = np.asarray(low, dtype=np.float64)
    if high.shape != low.shape or high.ndim != 2:
        raise ValueError("high and low must share 2D shape (time, asset)")
    if not np.isfinite(high).all() or not np.isfinite(low).all():
        raise ValueError("high and low must contain only finite values")
    if (high <= 0.0).any() or (low <= 0.0).any():
        raise ValueError("high and low must be strictly positive")
    if (high < low).any():
        raise ValueError("high must be greater than or equal to low")
    floor = float(spread_floor)
    if floor < 0.0 or not np.isfinite(floor):
        raise ValueError(f"spread_floor must be non-negative and finite; got {spread_floor!r}")
    if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)) or int(lag) < 0:
        raise ValueError(f"lag must be a non-negative integer; got {lag!r}")
    lag = int(lag)
    T, N = high.shape
    out = np.full((T, N), floor, dtype=np.float64)

    if T < 2:
        return _SpreadEstimateArray(out, uses_same_day_hl=(lag == 0))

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
    spread = np.where(np.isnan(spread), floor, spread)
    spread = np.maximum(spread, floor)
    out[1:] = spread
    if lag > 0:
        shifted = np.full((T, N), floor, dtype=np.float64)
        if lag < T:
            shifted[lag:] = out[:-lag]
        return _SpreadEstimateArray(shifted, uses_same_day_hl=False)
    return _SpreadEstimateArray(out, uses_same_day_hl=True)


class SpreadHaircut(FrictionLayer):
    name = "spread"

    def __init__(
        self,
        spread_array: np.ndarray,
        spread_floor: float = 0.0,
        *,
        uses_closing_quotes: bool = False,
        uses_same_day_hl: bool | None = None,
    ) -> None:
        is_immutable_provenance = (
            isinstance(spread_array, _SpreadEstimateArray)
            and spread_array._has_verified_causal_provenance()
        )
        inferred_same_day_hl = bool(getattr(spread_array, "_uses_same_day_hl", False))
        explicit_flag = None if uses_same_day_hl is None else bool(uses_same_day_hl)
        if inferred_same_day_hl and explicit_flag is False:
            raise ValueError(
                "Cannot set uses_same_day_hl=False on an unlagged Corwin-Schultz spread array"
            )
        arr = np.array(spread_array, dtype=np.float64, copy=True)
        if arr.ndim != 2:
            raise ValueError("spread_array must be (time, asset)")
        if not np.isfinite(arr).all() or (arr < 0.0).any():
            raise ValueError("spread_array must contain finite non-negative spreads")
        floor = float(spread_floor)
        if not np.isfinite(floor) or floor < 0.0:
            raise ValueError(f"spread_floor must be non-negative and finite; got {spread_floor!r}")
        digest = _spread_digest(arr)
        arr.setflags(write=False)
        self._spread_array = arr
        self._spread_digest = digest
        self.spread_floor = floor
        self.uses_closing_quotes = bool(uses_closing_quotes)
        if explicit_flag is not None:
            self.uses_same_day_hl = explicit_flag
            self.causal_provenance_verified = not explicit_flag
        elif is_immutable_provenance:
            self.uses_same_day_hl = inferred_same_day_hl
            self.causal_provenance_verified = not inferred_same_day_hl
        else:
            self.uses_same_day_hl = inferred_same_day_hl
            is_time_constant = arr.shape[0] <= 1 or bool(np.all(arr == arr[:1]))
            self.causal_provenance_verified = (not inferred_same_day_hl) and is_time_constant

    @property
    def spread_array(self) -> np.ndarray:
        """Return an immutable defensive copy so external mutations cannot alter execution spreads."""
        out = self._spread_array.copy()
        out.setflags(write=False)
        return out

    def _verify_stored_spread(self) -> None:
        if self._spread_array.flags.writeable or _spread_digest(self._spread_array) != self._spread_digest:
            raise ValueError("SpreadHaircut stored spread_array was mutated after validation")

    def __getstate__(self):
        self._verify_stored_spread()
        return {
            "_spread_array": self._spread_array,
            "_spread_digest": self._spread_digest,
            "spread_floor": self.spread_floor,
            "uses_closing_quotes": self.uses_closing_quotes,
            "uses_same_day_hl": self.uses_same_day_hl,
            "causal_provenance_verified": self.causal_provenance_verified,
            "layer_id": getattr(self, "layer_id", None),
        }

    def __setstate__(self, state) -> None:
        arr = np.array(state["_spread_array"], dtype=np.float64, copy=True)
        arr.setflags(write=False)
        digest = bytes(state["_spread_digest"])
        if _spread_digest(arr) != digest:
            raise ValueError("SpreadHaircut stored spread_array failed integrity check on unpickle")
        self._spread_array = arr
        self._spread_digest = digest
        self.spread_floor = float(state["spread_floor"])
        self.uses_closing_quotes = bool(state["uses_closing_quotes"])
        self.uses_same_day_hl = bool(state["uses_same_day_hl"])
        self.causal_provenance_verified = bool(state["causal_provenance_verified"])
        self.layer_id = state.get("layer_id")

    def __deepcopy__(self, memo):
        self._verify_stored_spread()
        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        arr = self._spread_array.copy()
        arr.setflags(write=False)
        clone._spread_array = arr
        clone._spread_digest = self._spread_digest
        clone.spread_floor = self.spread_floor
        clone.uses_closing_quotes = self.uses_closing_quotes
        clone.uses_same_day_hl = self.uses_same_day_hl
        clone.causal_provenance_verified = self.causal_provenance_verified
        clone.layer_id = getattr(self, "layer_id", None)
        return clone

    @classmethod
    def from_corwin_schultz(
        cls,
        high: np.ndarray,
        low: np.ndarray,
        spread_floor: float = 0.0,
        *,
        lag: int = 0,
    ) -> "SpreadHaircut":
        """Build a provenance-tagged Corwin-Schultz spread layer."""
        arr = corwin_schultz_spread(high, low, spread_floor=spread_floor, lag=lag)
        return cls(arr, spread_floor=spread_floor, uses_same_day_hl=(lag == 0))

    def _apply(self, ctx: TradeContext) -> TradeContext:
        self._verify_stored_spread()
        if ctx.time >= self._spread_array.shape[0]:
            return ctx
        half_spread = np.maximum(self._spread_array[ctx.time], self.spread_floor) / 2.0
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
