"""Friction-pipeline scaffolding.

A ``FrictionPipeline`` is an ordered list of ``FrictionLayer`` instances
that transform a per-step ``TradeContext``. The env calls
``pipeline.before_trade(ctx)`` after computing target trades but before
executing them, and ``pipeline.after_trade(ctx)`` once trades have been
applied and impact has decayed. Each layer can mutate ``ctx.trades`` and
record numbers under ``ctx.diagnostics``.

An env constructed with ``FrictionPipeline()`` (empty layer list) must
produce the same trajectory as one constructed with ``friction_pipeline
= None``. Stateful layers should implement ``reset()`` so training and
backtest episodes do not leak state across resets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Optional

import numpy as np

from .diagnostics import FrictionStepDiagnostics


def validate_trade_vector(trades: Any, expected_dim: int, hook_name: str) -> np.ndarray:
    """Validate trade vector shape, dtype kind, int64 range, and integrality."""
    arr = np.asarray(trades)
    if arr.shape != (expected_dim,):
        raise ValueError(
            f"Friction hook {hook_name!r} returned trades with shape {arr.shape}, "
            f"expected ({expected_dim},)"
        )
    int64_min = np.iinfo(np.int64).min
    int64_max = np.iinfo(np.int64).max
    kind = arr.dtype.kind
    if kind == "b":
        raise ValueError(f"Friction hook {hook_name!r} returned boolean trades")
    if kind == "i":
        return arr.astype(np.int64, copy=True)
    if kind == "u":
        if np.any(arr > np.uint64(int64_max)):
            raise ValueError(
                f"Friction hook {hook_name!r} returned out-of-range unsigned trades: {arr}"
            )
        return arr.astype(np.int64, copy=True)
    if kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(f"Friction hook {hook_name!r} returned non-finite trades")
        if arr.dtype.itemsize > 8:
            native = arr.astype(np.longdouble, copy=False)
            lo_ld = np.longdouble(int64_min)
            hi_ld = np.longdouble(int64_max)
            out = np.empty(expected_dim, dtype=np.int64)
            for idx, val in enumerate(native):
                rounded_ld = np.rint(val)
                if abs(val - rounded_ld) > np.longdouble(1e-9):
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned non-integral trade quantities: {arr}"
                    )
                if rounded_ld < lo_ld or rounded_ld > hi_ld:
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned out-of-range float trades: {arr}"
                    )
                val_i = int(Decimal(np.format_float_positional(rounded_ld, trim="-")))
                if val_i < int64_min or val_i > int64_max:
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned out-of-range float trades: {arr}"
                    )
                out[idx] = val_i
            return out
        arr_f = np.asarray(arr, dtype=np.float64)
        if np.any((arr_f < -9223372036854775808.0) | (arr_f >= 9223372036854775808.0)):
            raise ValueError(
                f"Friction hook {hook_name!r} returned out-of-range float trades: {arr_f}"
            )
        rounded = np.rint(arr_f)
        if not np.all(np.abs(arr_f - rounded) <= 1e-9):
            raise ValueError(
                f"Friction hook {hook_name!r} returned non-integral trade quantities: {arr_f}"
            )
        return rounded.astype(np.int64)
    if kind == "O":
        out = np.empty(expected_dim, dtype=np.int64)
        for idx, item in enumerate(arr.tolist()):
            if isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
                raise ValueError(
                    f"Friction hook {hook_name!r} returned unsupported trade value at index {idx}: {item!r}"
                )
            if isinstance(item, (int, np.integer)):
                val_i = int(item)
                if val_i < int64_min or val_i > int64_max:
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned out-of-range integer trade: {item!r}"
                    )
                out[idx] = val_i
            elif isinstance(item, (float, np.floating)):
                if isinstance(item, np.longdouble) and np.finfo(np.longdouble).bits > 64:
                    if not np.isfinite(item):
                        raise ValueError(
                            f"Friction hook {hook_name!r} returned invalid float trade: {item!r}"
                        )
                    rounded_ld = np.rint(item)
                    if abs(item - rounded_ld) > np.longdouble(1e-9):
                        raise ValueError(
                            f"Friction hook {hook_name!r} returned non-integral trade: {item!r}"
                        )
                    if rounded_ld < np.longdouble(int64_min) or rounded_ld > np.longdouble(int64_max):
                        raise ValueError(
                            f"Friction hook {hook_name!r} returned out-of-range float trade: {item!r}"
                        )
                    val_i = int(Decimal(np.format_float_positional(rounded_ld, trim="-")))
                    if val_i < int64_min or val_i > int64_max:
                        raise ValueError(
                            f"Friction hook {hook_name!r} returned out-of-range float trade: {item!r}"
                        )
                    out[idx] = val_i
                    continue
                val_f = float(item)
                if (
                    not np.isfinite(val_f)
                    or val_f < -9223372036854775808.0
                    or val_f >= 9223372036854775808.0
                ):
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned invalid float trade: {item!r}"
                    )
                rounded_i = int(round(val_f))
                if abs(val_f - rounded_i) > 1e-9:
                    raise ValueError(
                        f"Friction hook {hook_name!r} returned non-integral trade: {item!r}"
                    )
                out[idx] = rounded_i
            else:
                raise ValueError(
                    f"Friction hook {hook_name!r} returned unsupported trade value {item!r}"
                )
        return out
    raise ValueError(
        f"Friction hook {hook_name!r} returned unsupported trade dtype {arr.dtype}"
    )


def enforce_non_expansive_trades(
    trades: np.ndarray, ceiling_trades: np.ndarray
) -> np.ndarray:
    """Clamp hook outputs so friction layers can only reduce/quantize intended trades."""
    out = np.zeros_like(trades, dtype=np.int64)
    pos = ceiling_trades > 0
    neg = ceiling_trades < 0
    out[pos] = np.clip(trades[pos], 0, ceiling_trades[pos])
    out[neg] = np.clip(trades[neg], ceiling_trades[neg], 0)
    return out


@dataclass
class TradeContext:
    """Mutable per-step state passed through the pipeline.

    Layers are free to overwrite ``trades`` (integer share deltas, sign
    = side) and ``cash``, and to write into ``diagnostics``. Anything
    else should be treated as read-only — the env owns those fields.
    """

    time: int
    date: Any
    prices: np.ndarray
    volume: np.ndarray
    volatility: np.ndarray
    holdings: np.ndarray
    cash: float
    target_weights: np.ndarray
    trades: np.ndarray
    quoted_prices: Optional[np.ndarray] = None
    close_prices: Optional[np.ndarray] = None
    open_prices: Optional[np.ndarray] = None
    # Current shares per share held on this bar (CRSP CFACSHR analogue). Board
    # lots are defined in the shares that legally existed on the trade date, so
    # a layer enforcing them must convert into that space and back. A missing
    # share factor means panel units are already legal shares.
    share_factors: Optional[np.ndarray] = None
    diagnostics: FrictionStepDiagnostics = field(default_factory=FrictionStepDiagnostics)

    def __post_init__(self) -> None:
        self.diagnostics = FrictionStepDiagnostics.coerce(self.diagnostics)


class FrictionLayer:
    """Base class for a single friction layer.

    Subclasses override either ``before_trade`` or ``after_trade`` (or
    both). The default implementations are pass-through so subclasses
    only implement the side they care about.
    """

    name: str = "friction_layer"
    layer_id: Optional[str] = None
    execution_price_source: str = "close"

    def reset(self) -> None:
        """Reset any episode-local state held by the layer."""
        return None

    def before_trade(self, ctx: TradeContext) -> TradeContext:
        return ctx

    def after_trade(self, ctx: TradeContext) -> TradeContext:
        return ctx

    def estimate_after_trade(self, ctx: TradeContext) -> TradeContext:
        return ctx

    def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
        return ctx

    @property
    def uses_open_prices(self) -> bool:
        return self.execution_price_source == "open"


class FrictionPipeline:
    """Ordered composition of friction layers.

    An empty pipeline leaves trades and cash unchanged.
    """

    def __init__(self, layers: Optional[List[FrictionLayer]] = None) -> None:
        self.layers: List[FrictionLayer] = list(layers) if layers else []
        self._validate_layer_ordering()
        if self.uses_open_prices and any(
            getattr(layer, "uses_closing_quotes", False) for layer in self.layers
        ):
            raise ValueError(
                "Next-open execution requires opening quotes for the PSE tick spread. "
                "Use price_basis='quote_open' and supply quote_open_array."
            )
        if self.uses_open_prices and any(
            getattr(layer, "uses_same_day_hl", False) for layer in self.layers
        ):
            raise ValueError(
                "Next-open execution cannot use an unlagged Corwin-Schultz spread "
                "(same-day high/low is unavailable at the open). Pass lag>=1."
            )
        if self.uses_open_prices and any(
            not getattr(layer, "causal_provenance_verified", True) for layer in self.layers
        ):
            raise ValueError(
                "Next-open execution requires causal spread provenance for time-varying "
                "spreads: pass a lagged spread via corwin_schultz_spread(..., lag>=1) "
                "or SpreadHaircut.from_corwin_schultz(..., lag>=1), a constant flat "
                "spread, or explicitly certify uses_same_day_hl=False."
            )

    def _validate_layer_ordering(self) -> None:
        """Check that settlement appears after all sell-side cost layers.

        Settlement reads ``sell_side_costs`` from diagnostics, which is
        written by ``fees*`` and ``spread`` layers.  If settlement comes
        before any configured cost producer, it silently omits those costs
        and computes incorrect net proceeds.
        """
        names = [getattr(layer, "name", type(layer).__name__) for layer in self.layers]
        settlement_positions = [i for i, n in enumerate(names) if n == "settlement"]
        if len(settlement_positions) > 1:
            raise ValueError(
                f"FrictionPipeline supports at most one 'settlement' layer; "
                f"found {len(settlement_positions)} at positions {settlement_positions}. "
                f"Layer order: {names}"
            )
        if settlement_positions:
            settlement_idx = settlement_positions[0]
            preceding = names[:settlement_idx]
            following = names[settlement_idx + 1:]

            def is_sell_side_cost_producer(name: str) -> bool:
                return name.startswith("fees") or name.startswith("spread")

            preceding_cost_producers = [n for n in preceding if is_sell_side_cost_producer(n)]
            following_cost_producers = [n for n in following if is_sell_side_cost_producer(n)]
            if not preceding_cost_producers or following_cost_producers:
                raise ValueError(
                    f"FrictionPipeline: 'settlement' at position {settlement_idx} "
                    f"requires all fees/spread layers before it (they write "
                    f"'sell_side_costs' to diagnostics). Layers after settlement: "
                    f"{following_cost_producers}. "
                    f"Layer order: {names}"
                )

    def __len__(self) -> int:
        return len(self.layers)

    def __repr__(self) -> str:
        names = [getattr(layer, "name", type(layer).__name__) for layer in self.layers]
        return f"FrictionPipeline(layers={names})"

    def before_trade(self, ctx: TradeContext) -> TradeContext:
        n_assets = len(ctx.holdings)
        prev_trades = validate_trade_vector(ctx.trades, n_assets, "before_trade")
        ctx.trades = prev_trades.copy()
        max_sell = -np.asarray(ctx.holdings, dtype=np.int64)
        for layer in self.layers:
            ctx = layer.before_trade(ctx)
            cand = validate_trade_vector(ctx.trades, n_assets, "before_trade")
            effective_min = np.minimum(prev_trades, max_sell)
            clipped_short = np.maximum(cand, effective_min)
            short_blocked = clipped_short - cand
            if np.any(short_blocked > 0):
                ctx.diagnostics.add_array(
                    "blocked_by_short_limit", short_blocked.astype(np.int64)
                )
            prev_trades = enforce_non_expansive_trades(clipped_short, prev_trades)
            ctx.trades = prev_trades.copy()
        return ctx

    def after_trade(self, ctx: TradeContext) -> TradeContext:
        executed_trades = np.array(ctx.trades, copy=True)
        executed_prices = np.array(ctx.prices, copy=True)
        has_sell_key = "sell_side_costs" in ctx.diagnostics
        auth_sell_costs = max(0.0, float(ctx.diagnostics.get("sell_side_costs", 0.0)))
        for layer in self.layers:
            ctx.trades = executed_trades.copy()
            ctx.prices = executed_prices.copy()
            layer_name = getattr(layer, "name", type(layer).__name__)
            if has_sell_key or auth_sell_costs > 0.0:
                ctx.diagnostics["sell_side_costs"] = auth_sell_costs
            elif "sell_side_costs" in ctx.diagnostics:
                del ctx.diagnostics["sell_side_costs"]
            ctx = layer.after_trade(ctx)
            if layer_name.startswith("fees") or layer_name.startswith("spread"):
                if "sell_side_costs" in ctx.diagnostics:
                    has_sell_key = True
                    updated = float(ctx.diagnostics["sell_side_costs"])
                    if updated > auth_sell_costs:
                        auth_sell_costs = updated
            if has_sell_key or auth_sell_costs > 0.0:
                ctx.diagnostics["sell_side_costs"] = auth_sell_costs
            elif "sell_side_costs" in ctx.diagnostics:
                del ctx.diagnostics["sell_side_costs"]
        ctx.trades = executed_trades
        ctx.prices = executed_prices
        return ctx

    def estimate_after_trade(self, ctx: TradeContext) -> TradeContext:
        executed_trades = np.array(ctx.trades, copy=True)
        executed_prices = np.array(ctx.prices, copy=True)
        has_sell_key = "sell_side_costs" in ctx.diagnostics
        auth_sell_costs = max(0.0, float(ctx.diagnostics.get("sell_side_costs", 0.0)))
        for layer in self.layers:
            ctx.trades = executed_trades.copy()
            ctx.prices = executed_prices.copy()
            layer_name = getattr(layer, "name", type(layer).__name__)
            if has_sell_key or auth_sell_costs > 0.0:
                ctx.diagnostics["sell_side_costs"] = auth_sell_costs
            elif "sell_side_costs" in ctx.diagnostics:
                del ctx.diagnostics["sell_side_costs"]
            ctx = layer.estimate_after_trade(ctx)
            if layer_name.startswith("fees") or layer_name.startswith("spread"):
                if "sell_side_costs" in ctx.diagnostics:
                    has_sell_key = True
                    updated = float(ctx.diagnostics["sell_side_costs"])
                    if updated > auth_sell_costs:
                        auth_sell_costs = updated
            if has_sell_key or auth_sell_costs > 0.0:
                ctx.diagnostics["sell_side_costs"] = auth_sell_costs
            elif "sell_side_costs" in ctx.diagnostics:
                del ctx.diagnostics["sell_side_costs"]
        ctx.trades = executed_trades
        ctx.prices = executed_prices
        return ctx

    def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
        n_assets = len(ctx.holdings)
        prev_trades = validate_trade_vector(ctx.trades, n_assets, "after_cash_scaling")
        ctx.trades = prev_trades.copy()
        max_sell = -np.asarray(ctx.holdings, dtype=np.int64)
        for layer in self.layers:
            ctx = layer.after_cash_scaling(ctx)
            cand = validate_trade_vector(ctx.trades, n_assets, "after_cash_scaling")
            effective_min = np.minimum(prev_trades, max_sell)
            clipped_short = np.maximum(cand, effective_min)
            short_blocked = clipped_short - cand
            if np.any(short_blocked > 0):
                ctx.diagnostics.add_array(
                    "blocked_by_short_limit", short_blocked.astype(np.int64)
                )
            prev_trades = enforce_non_expansive_trades(clipped_short, prev_trades)
            ctx.trades = prev_trades.copy()
        return ctx

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

    def get_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {}
        for key, layer in self._stateful_layers():
            get_state = getattr(layer, "get_state", None)
            if callable(get_state):
                state[key] = get_state()
        return state

    def set_state(self, state: Dict[str, Any]) -> None:
        for key, layer in self._stateful_layers():
            if key in state:
                set_state = getattr(layer, "set_state", None)
                if callable(set_state):
                    set_state(state[key])

    def _stateful_layers(self):
        seen: Dict[str, int] = {}
        for layer in self.layers:
            base_key = getattr(layer, "layer_id", None) or getattr(layer, "name", type(layer).__name__)
            seen[base_key] = seen.get(base_key, 0) + 1
            key = base_key if seen[base_key] == 1 else f"{base_key}#{seen[base_key]}"
            yield key, layer

    @property
    def execution_price_source(self) -> str:
        sources = {
            getattr(layer, "execution_price_source", "close")
            for layer in self.layers
            if getattr(layer, "execution_price_source", "close") != "close"
        }
        if len(sources) > 1:
            raise ValueError(f"Conflicting execution price sources in pipeline: {sorted(sources)}")
        return next(iter(sources), "close")

    @property
    def uses_open_prices(self) -> bool:
        return self.execution_price_source == "open"
