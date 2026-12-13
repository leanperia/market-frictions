"""Observable contracts for shared friction-aware environment construction.

The reset/step traces record expected behavior for synthetic market inputs and bind
observations, chronology, fills, costs and diagnostics at every step exactly.
Rewards permit two float64 ULPs for NumPy's CPU-specific logarithm implementation.
"""

import copy
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from market_frictions.panel import load_env_config
from market_frictions.env import (
    build_portfolio_env,
)
from market_frictions.profiles import PROFILE_DIR

FIXTURES = Path(__file__).parent / "fixtures"
PANEL = FIXTURES / "construction_panel.csv"
ORACLE = json.loads((FIXTURES / "construction_oracle.json").read_text())
TESTS_DIR = Path(__file__).resolve().parent


def _settings(market, level):
    # Read each packaged profile directly to check environment construction.
    path = next(
        path
        for path in sorted(PROFILE_DIR.glob(f"{level}_*.yaml"))
        if level == "F0" or path.stem.endswith("_" + market)
    )
    friction = yaml.safe_load(path.read_text())["friction"]
    return {
        "market": market,
        "environment": {
            "initial_amount": ORACLE["initial_amount"],
            "reward_scaling": ORACLE["reward_scaling"],
        },
        "friction": friction,
    }


def _normal(value):
    if isinstance(value, (np.datetime64, date, datetime)):
        return str(value)
    if isinstance(value, np.ndarray):
        return [_normal(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _normal(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normal(item) for item in value]
    return value


def _step_record(env, action):
    observation, reward, terminated, truncated, info = env.step(np.array(action))
    return {
        "observation": observation,
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
        "holdings": env.holdings.copy(),
        "wealth": env.total_asset,
        "info": info,
    }


def _trace(env):
    observation, info = env.reset(seed=ORACLE["seed"])
    trace = [{"observation": observation, "info": info}]
    for action in ORACLE["actions"]:
        trace.append(_step_record(env, action))
    return _normal(trace)


def assert_frozen_trace(trace, expected):
    """Keep original hashes, bounding only independently recorded rewards."""
    np.testing.assert_array_max_ulp(
        np.array([row["reward"] for row in trace[1:]], dtype=np.float64),
        np.array(expected["rewards"], dtype=np.float64),
        maxulp=2,
    )
    canonical = copy.deepcopy(trace)
    for row, reward in zip(canonical[1:], expected["rewards"]):
        row["reward"] = reward
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    assert hashlib.sha256(encoded).hexdigest() == expected["trace_sha256"]


@pytest.mark.parametrize("market", ["nyse", "pse"])
@pytest.mark.parametrize("level", ["F0", "F1", "F2", "F3"])
def test_constructed_environment_preserves_the_frozen_synthetic_trace(market, level):
    assert hashlib.sha256(PANEL.read_bytes()).hexdigest() == ORACLE["panel_sha256"]
    settings = _settings(market, level)
    env = build_portfolio_env(
        load_env_config(PANEL, require_option1_accounting=True),
        settings,
        seed=ORACLE["seed"],
    )
    trace = _trace(env)
    expected = ORACLE["cases"][f"{market}__{level}"]
    assert_frozen_trace(trace, expected)
    assert trace[-1]["terminated"] and not trace[-1]["truncated"]
    assert env.total_asset == expected["final_equity"]
    assert sum(len(row["info"]["trades"]) for row in trace[1:]) == expected["trades"]
    assert (
        sum(row["info"]["dividend_income"] for row in trace[1:])
        == expected["dividend_income"]
    )
    env.close()


def test_construction_and_reset_keep_impact_and_settlement_state_independent():
    settings = _settings("pse", "F3")
    inputs = load_env_config(PANEL, require_option1_accounting=True)
    reference = build_portfolio_env(inputs, settings, seed=7)
    expected = _trace(reference)
    reference.close()
    first = build_portfolio_env(inputs, settings, seed=7)
    second = build_portfolio_env(inputs, settings, seed=7)

    # Two environments trade concurrently. Reset only first while second has
    # live impact/settlement state; second must follow its uninterrupted path.
    for index, action in enumerate(ORACLE["actions"]):
        if index == 3:
            first.reset(seed=7)
        _step_record(first, action)
        assert _normal(_step_record(second, action)) == expected[index + 1]
    assert _trace(first) == expected
    first.close()
    second.close()


def test_constructed_environment_applies_the_nonzero_f0_cost():
    inputs = {
        "date_list": np.array(["2024-05-23", "2024-05-24"], dtype="datetime64[ns]"),
        "tic_list": np.array(["SYNTHETIC"]),
        "price_array": np.full((2, 1), 100.0),
        "tech_array": np.zeros((2, 1)),
        "volume_array": np.full((2, 1), 1_000_000.0),
    }
    settings = {
        "market": "nyse",
        "environment": {"initial_amount": 1000.0},
        "friction": {
            "level": "F0",
            "max_trade_volume_pct": 1.0,
            "impact_model": {"name": "baseline", "basis_points": 10},
            "layers": [],
        },
    }
    env = build_portfolio_env(inputs, settings, seed=7)

    _, _, terminated, truncated, info = env.step(np.array([-20.0, 20.0]))

    # A 1,000 cash account cannot afford ten 100 shares plus the 10 bps
    # charge: nine shares cost 900 + 0.90 and leave 99.10 cash.
    np.testing.assert_array_equal(env.holdings, [9.0])
    assert env.cash == 99.1
    assert env.total_asset == 999.1
    assert info["cost"] == pytest.approx(0.9, abs=1e-12)
    assert terminated and not truncated


def test_frozen_construction_contract_without_avx512():
    """Exercise the hosted-runner CPU dispatch through real public environments."""
    process_env = os.environ.copy()
    if pythonpath := process_env.get("PYTHONPATH"):
        process_env["PYTHONPATH"] = os.pathsep.join(
            str(Path.cwd() / entry) for entry in pythonpath.split(os.pathsep)
        )
    process_env["NPY_DISABLE_CPU_FEATURES"] = (
        "AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_environment_construction import "
            "test_constructed_environment_preserves_the_frozen_synthetic_trace as check; "
            "[check(market, level) "
            "for market in ('nyse', 'pse') for level in ('F0', 'F1', 'F2', 'F3')]",
        ],
        cwd=TESTS_DIR,
        env=process_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "changed", ["reward", "wealth", "holdings", "cost", "observation"]
)
def test_trace_contract_rejects_changes_outside_reward_roundoff(changed):
    env = build_portfolio_env(
        load_env_config(PANEL, require_option1_accounting=True),
        _settings("pse", "F0"),
        seed=ORACLE["seed"],
    )
    trace = _trace(env)
    env.close()
    expected = ORACLE["cases"]["pse__F0"]
    assert_frozen_trace(trace, expected)

    if changed == "reward":
        # Three ULPs must fail: only the measured one/two-ULP dispatch delta
        # is admissible. No broad decimal rounding or relative tolerance.
        for _ in range(3):
            trace[1]["reward"] = float(np.nextafter(trace[1]["reward"], np.inf))
    elif changed == "wealth":
        trace[1]["wealth"] = float(np.nextafter(trace[1]["wealth"], np.inf))
    elif changed == "holdings":
        trace[1]["holdings"][0] += 1
    elif changed == "cost":
        trace[1]["info"]["cost"] = float(np.nextafter(trace[1]["info"]["cost"], np.inf))
    else:
        trace[1]["observation"][0] = float(
            np.nextafter(trace[1]["observation"][0], np.inf)
        )
    with pytest.raises(AssertionError):
        assert_frozen_trace(trace, expected)
