"""Packaged friction profiles.

Each profile is a YAML file with one top-level ``friction`` mapping, in the
format accepted by :func:`market_frictions.build_pipeline_from_config` and by
:func:`market_frictions.env.build_portfolio_env`.

F0 through F3 model different execution assumptions. Load a fresh copy with
``load_profile`` and adjust it to your market, account and data.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROFILE_DIR = Path(str(resources.files(__name__)))


def list_profiles() -> List[str]:
    """Return the names of the packaged profiles, for example ``F3_structural_pse``."""
    return sorted(path.stem for path in PROFILE_DIR.glob("*.yaml"))


def load_profile(name: str) -> Dict[str, Any]:
    """Return the ``friction`` mapping of a packaged profile."""
    path = PROFILE_DIR / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(f"unknown profile {name!r}; available: {list_profiles()}")
    return yaml.safe_load(path.read_text())["friction"]
