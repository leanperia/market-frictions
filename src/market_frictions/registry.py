"""Layer registry and pipeline construction for the friction stack."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Sequence

from .markets import get_market_layer_builders
from .pipeline import FrictionLayer, FrictionPipeline

LayerFactory = Callable[[Dict[str, Any], Mapping[str, Any]], FrictionLayer]


@dataclass(frozen=True)
class LayerBuilder:
    factory: LayerFactory
    required_env_keys: tuple[str, ...] = ()

    def build(self, name: str, params: Dict[str, Any], env_config: Mapping[str, Any]) -> FrictionLayer:
        missing = [key for key in self.required_env_keys if key not in env_config]
        if missing:
            raise ValueError(f"Layer {name!r} requires env inputs: {missing}")
        return self.factory(dict(params or {}), env_config)


def _build_execution_timing(params: Dict[str, Any], _env_config: Mapping[str, Any]) -> FrictionLayer:
    from .execution_timing import NextDayExecution

    return NextDayExecution(**params)


def _build_adv_cap(params: Dict[str, Any], env_config: Mapping[str, Any]) -> FrictionLayer:
    from .adv_cap import AdvCap

    return AdvCap(adv20_array=env_config["adv20_array"], **params)


def _build_spread(params: Dict[str, Any], env_config: Mapping[str, Any]) -> FrictionLayer:
    import numpy as np

    from .spread import SpreadHaircut, corwin_schultz_spread, pse_tick_spread

    floor = params.pop("spread_floor", 0.0005)
    flat_spread = params.pop("flat_spread", None)
    tick_multiplier = params.pop("pse_tick_multiplier", None)
    price_basis = (
        params.pop("price_basis", "quote_open") if tick_multiplier is not None else None
    )
    cs_lag = (
        params.pop("lag", 0)
        if flat_spread is None and tick_multiplier is None
        else None
    )
    if params:
        unknown = ", ".join(sorted(map(repr, params)))
        raise ValueError(f"Unsupported spread parameters: {unknown}")

    if tick_multiplier is not None:
        if flat_spread is not None:
            raise ValueError("spread layer cannot set both flat_spread and pse_tick_multiplier")
        if price_basis == "quote_open":
            quote_key = (
                "quote_open_array" if "quote_open_array" in env_config else "quote_price_array"
            )
        elif price_basis == "quote_close":
            quote_key = "quote_price_array"
        else:
            raise ValueError(f"unsupported spread price_basis: {price_basis!r}")
        prices = env_config.get(quote_key)
        if prices is None:
            raise ValueError(
                "pse_tick_multiplier requires quote price arrays in env_config "
                f"(price_basis={price_basis!r}, missing {quote_key})"
            )
        spread = pse_tick_spread(prices, tick_multiplier=tick_multiplier, spread_floor=floor)
        return SpreadHaircut(
            spread,
            spread_floor=floor,
            uses_closing_quotes=quote_key == "quote_price_array",
            uses_same_day_hl=False,
        )

    missing = [key for key in ("high_array", "low_array") if key not in env_config]
    if missing:
        raise ValueError(f"Layer 'spread' requires env inputs: {missing}")
    high = np.asarray(env_config["high_array"], dtype=np.float64)
    if flat_spread is not None:
        # A profile can assume a constant effective spread when the daily
        # high–low estimate is too noisy. Use that value as the floor too.
        flat_val = float(flat_spread)
        if not np.isfinite(flat_val) or flat_val < 0.0:
            raise ValueError(f"flat_spread must be non-negative and finite; got {flat_spread!r}")
        spread = np.full(high.shape, flat_val, dtype=np.float64)
        return SpreadHaircut(spread, spread_floor=flat_val, uses_same_day_hl=False)
    return SpreadHaircut.from_corwin_schultz(
        high, env_config["low_array"], spread_floor=floor, lag=cs_lag
    )


def _build_settlement(params: Dict[str, Any], env_config: Mapping[str, Any]) -> FrictionLayer:
    from .settlement import SettlementLag

    return SettlementLag(trading_dates=env_config.get("date_list"), **params)


CORE_LAYER_BUILDERS = {
    "execution_timing": LayerBuilder(factory=_build_execution_timing),
    "adv_cap": LayerBuilder(factory=_build_adv_cap, required_env_keys=("adv20_array",)),
    "spread": LayerBuilder(factory=_build_spread),
    "settlement": LayerBuilder(factory=_build_settlement),
}


def _market_builder(name: str, market: str) -> LayerBuilder | None:
    market_builders = get_market_layer_builders(market)
    spec = market_builders.get(name)
    if spec is None:
        return None
    return LayerBuilder(
        factory=spec["factory"],
        required_env_keys=tuple(spec.get("required_env_keys", ())),
    )


def build_layer(
    name: str,
    params: Dict[str, Any],
    env_config: Mapping[str, Any],
    *,
    market: str,
) -> FrictionLayer:
    builder = CORE_LAYER_BUILDERS.get(name) or _market_builder(name, market)
    if builder is None:
        raise ValueError(f"Unknown or unsupported friction layer {name!r} for market {market!r}")
    return builder.build(name, params, env_config)


def build_pipeline_from_config(
    friction_config: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    env_config: Mapping[str, Any],
    *,
    market: str,
) -> FrictionPipeline:
    layer_specs = (
        list(friction_config)
        if isinstance(friction_config, Sequence) and not isinstance(friction_config, Mapping)
        else list((friction_config or {}).get("layers", []))
    )
    uses_next_open = any(spec.get("name") == "execution_timing" for spec in layer_specs)
    seen_ids: Dict[str, int] = {}
    layers = []
    for spec in layer_specs:
        name = spec["name"]
        params = dict(spec.get("params") or {})
        if (
            uses_next_open
            and name == "spread"
            and params.get("flat_spread") is None
            and params.get("pse_tick_multiplier") is None
            and params.get("lag") is None
        ):
            # Next-open execution cannot observe the execution session's high/low;
            # lag Corwin-Schultz by 1 session so spreads stay strictly causal.
            params["lag"] = 1
        layer = build_layer(name, params, env_config, market=market)
        base_id = spec.get("id") or name
        seen_ids[base_id] = seen_ids.get(base_id, 0) + 1
        layer.layer_id = base_id if seen_ids[base_id] == 1 else f"{base_id}#{seen_ids[base_id]}"
        layers.append(layer)
    return FrictionPipeline(layers)
