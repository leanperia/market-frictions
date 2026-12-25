"""Composable market-friction models for portfolio backtests and RL environments.

The core objects are friction layers (fees, spread, volume cap, market impact,
settlement, board lots, execution timing, outages) that a ``FrictionPipeline``
applies to the trades of each step. ``market_frictions.env`` provides a
Gymnasium portfolio environment that executes target weights through a
pipeline and reports typed diagnostics for every step.
"""

from .actions import weights_to_logits
from .diagnostics import FrictionStepDiagnostics
from .impact import IMPACT_MODEL_FAMILIES, build_impact_model, estimate_impact_cost
from .pipeline import FrictionLayer, FrictionPipeline, TradeContext
from .profiles import list_profiles, load_profile
from .registry import build_layer, build_pipeline_from_config
from .spread import DEFAULT_PSE_TICK_TABLE, pse_tick_spread

__version__ = "0.2.0"

__all__ = [
    "FrictionLayer",
    "FrictionPipeline",
    "FrictionStepDiagnostics",
    "TradeContext",
    "DEFAULT_PSE_TICK_TABLE",
    "IMPACT_MODEL_FAMILIES",
    "build_impact_model",
    "build_layer",
    "build_pipeline_from_config",
    "estimate_impact_cost",
    "list_profiles",
    "load_profile",
    "pse_tick_spread",
    "weights_to_logits",
    "__version__",
]
