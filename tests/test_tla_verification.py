"""Pilot C: TLA+ model checking and Python-to-TLC trace validation.

Skips cleanly when Java, ``tla2tools.jar``, or ``formal/tla`` is unavailable
so minimal installed-wheel CI remains dependency-free.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
TLA_DIR = REPO_ROOT / "formal" / "tla"
if not TLA_DIR.is_dir():
    pytest.skip(
        "formal/tla directory not present outside repository checkout",
        allow_module_level=True,
    )
if str(TLA_DIR) not in sys.path:
    sys.path.insert(0, str(TLA_DIR))

from validate_traces import (  # noqa: E402
    record_env_trace,
    run_tlc,
    tla_runtime_available,
    validate_trace_with_tlc,
)

from test_environment_construction import assert_frozen_trace, _trace as _oracle_raw_trace  # noqa: E402

from market_frictions.env import PortfolioOptimizationImpactEnv, build_portfolio_env  # noqa: E402
from market_frictions.fees import NyseFeeSchedule  # noqa: E402
from market_frictions.impact_models import BaselineImpactModel  # noqa: E402
from market_frictions.panel import load_env_config  # noqa: E402
from market_frictions.pipeline import FrictionPipeline  # noqa: E402
from market_frictions.profiles import PROFILE_DIR, load_profile  # noqa: E402
from market_frictions.settlement import SettlementLag  # noqa: E402

pytestmark = pytest.mark.skipif(
    not tla_runtime_available(),
    reason="Java or tla2tools.jar not available (set TLA2TOOLS_JAR to run TLA+ checks)",
)

FIXTURES = Path(__file__).parent / "fixtures"
PANEL = FIXTURES / "construction_panel.csv"
ORACLE = json.loads((FIXTURES / "construction_oracle.json").read_text())


def _oracle_env_and_inputs(market: str, level: str):
    path = next(
        p
        for p in sorted(PROFILE_DIR.glob(f"{level}_*.yaml"))
        if level == "F0" or p.stem.endswith("_" + market)
    )
    friction = yaml.safe_load(path.read_text())["friction"]
    panel_cfg = load_env_config(PANEL, require_option1_accounting=True)
    settings = {
        "market": market,
        "environment": {
            "initial_amount": ORACLE["initial_amount"],
            "reward_scaling": ORACLE["reward_scaling"],
        },
        "friction": friction,
    }
    env = build_portfolio_env(panel_cfg, settings, seed=ORACLE["seed"])
    return env, panel_cfg, friction


# ── 1. Exhaustive TLC model checking (safety + action obligations + liveness)


@pytest.mark.parametrize(
    "cfg_name",
    ["MarketFrictionsIdeal.cfg", "MarketFrictionsIdealF0.cfg"],
)
def test_tla_ideal_spec_passes_exhaustive_safety_obligations_and_liveness(cfg_name: str) -> None:
    res = run_tlc(TLA_DIR / "MarketFrictions.tla", TLA_DIR / cfg_name)
    assert res.passed, res.stdout
    assert res.distinct_states > 100


@pytest.mark.parametrize(
    "cfg_name,expected_invariant",
    [
        ("MarketFrictionsBugMF02.cfg", "NoStalePending"),
        ("MarketFrictionsBugMF03.cfg", "SettledCashNonNegative"),
        ("MarketFrictionsBugMF07.cfg", "DividendTagBoundedByCash"),
    ],
)
def test_tla_single_flag_v010_bug_models_synthesize_expected_counterexamples(
    cfg_name: str, expected_invariant: str
) -> None:
    """Each bug config differs from MarketFrictionsIdeal.cfg by ONLY its single
    v0.1.0 flag and reproduces the exact named invariant violation."""
    res = run_tlc(TLA_DIR / "MarketFrictions.tla", TLA_DIR / cfg_name)
    assert not res.passed
    assert res.violated_invariant == expected_invariant, res.stdout


# ── 2. Real Python -> TLC trace validation on all 8 hash-verified oracle traces


@pytest.mark.parametrize("market", ["nyse", "pse"])
@pytest.mark.parametrize("level", ["F0", "F1", "F2", "F3"])
def test_tlc_validates_all_eight_hash_bound_v020_oracle_traces_normatively(
    market: str, level: str
) -> None:
    """In v0.2.0 (MF-FV-03 & MF-FV-07 fixed), ALL 8 hash-bound oracle traces
    pass EVERY normative TLA+ safety invariant and transition check."""
    check_env, _, _ = _oracle_env_and_inputs(market, level)
    assert_frozen_trace(_oracle_raw_trace(check_env), ORACLE["cases"][f"{market}__{level}"])

    env, panel_cfg, friction = _oracle_env_and_inputs(market, level)
    steps = [{"action": act} for act in ORACLE["actions"]]
    trace = record_env_trace(
        env,
        steps,
        panel_config=panel_cfg,
        market=market,
        friction_profile=friction,
    )

    norm = validate_trace_with_tlc(trace, normative=True)
    assert norm.passed, norm.stdout
    assert norm.distinct_states == len(trace["records"])


# ── 3. Large-capital scaling (H6) & non-integral holdings rejection (H2) ─


@pytest.mark.parametrize("initial_amount", [528_933.0, 1_000_000.0])
def test_tlc_trace_validator_handles_large_portfolio_capital_without_overflow(
    initial_amount: float,
) -> None:
    dates = pd.date_range("2024-05-20", periods=6, freq="B")
    close = np.full((6, 2), 100.0, dtype=np.float64)
    cfg = {
        "date_list": np.array(dates),
        "price_array": close,
        "open_array": close.copy(),
        "high_array": close.copy(),
        "low_array": close.copy(),
        "quote_price_array": close.copy(),
        "quote_open_array": close.copy(),
        "tech_array": np.zeros((6, 2), dtype=np.float64),
        "volatility_array": np.full((6, 2), 0.02, dtype=np.float64),
        "volume_array": np.full((6, 2), 1_000_000.0, dtype=np.float64),
        "adv20_array": np.full((6, 2), 1_000_000.0, dtype=np.float64),
        "tic_list": np.array(["S0", "S1"]),
    }
    friction = load_profile("F3_structural_pse")
    env = build_portfolio_env(
        cfg,
        {"market": "pse", "environment": {"initial_amount": initial_amount}, "friction": friction},
        seed=0,
    )
    steps = [
        {"action": np.array([-2.0, 0.0, 0.0]), "rebalance": True},
        {"action": np.zeros(3), "rebalance": False},
        {"action": np.array([1.0, -1.0, 0.0]), "rebalance": True},
    ]
    trace = record_env_trace(
        env, steps, panel_config=cfg, market="pse", friction_profile=friction
    )
    res = validate_trace_with_tlc(trace, normative=True)
    assert res.passed, res.stdout


def test_trace_exporter_rejects_non_integral_holdings() -> None:
    dates = pd.date_range("2024-05-20", periods=4, freq="B")
    close = np.full((4, 1), 100.0, dtype=np.float64)
    cfg = {
        "date_list": np.array(dates),
        "price_array": close,
        "open_array": close.copy(),
        "tech_array": np.zeros((4, 1), dtype=np.float64),
        "tic_list": np.array(["S0"]),
    }
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=1_000.0,
        initial_portfolio_state={"cash": 1_000.0, "holdings": np.array([-0.4])},
    )
    env.reset()
    with pytest.raises(ValueError, match="Non-integral initial holdings"):
        record_env_trace(env, [], panel_config=cfg)


# ── 4. Real Python MF-FV-02 (FIFO stall) & MF-FV-07 (actual spending) ───


def test_tlc_trace_validator_passes_real_python_t3_to_t1_compression_after_mf_fv_02_fix() -> None:
    """After fixing MF-FV-02 in v0.1.1, a real Python T+3 -> T+1 trajectory
    passes TLC's independent AllDueMature normative trace validator."""
    dates = pd.date_range("2024-05-20", periods=10, freq="B")
    close = np.full((10, 1), 100.0, dtype=np.float64)
    cfg = {
        "date_list": np.array(dates),
        "price_array": close,
        "open_array": close.copy(),
        "high_array": close.copy(),
        "low_array": close.copy(),
        "quote_price_array": close.copy(),
        "quote_open_array": close.copy(),
        "tech_array": np.zeros((10, 1), dtype=np.float64),
        "volatility_array": np.full((10, 1), 0.02, dtype=np.float64),
        "volume_array": np.full((10, 1), 1_000_000.0, dtype=np.float64),
        "adv20_array": np.full((10, 1), 1_000_000.0, dtype=np.float64),
        "tic_list": np.array(["S0"]),
    }
    t1_date = str(dates[2].date())
    friction = {
        "layers": [
            {"name": "fees", "params": {}},
            {"name": "settlement", "params": {"cycle_days": 3, "t1_effective_date": t1_date}},
        ]
    }
    pipe = FrictionPipeline(
        [
            NyseFeeSchedule(),
            SettlementLag(cycle_days=3, t1_effective_date=t1_date, trading_dates=dates),
        ]
    )
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=100_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        initial_portfolio_state={"cash": 50_000.0, "holdings": np.array([500.0])},
        friction_pipeline=pipe,
        cost_buffer_pct=0.0,
    )
    env.reset()
    steps = [
        {"action": np.zeros(2), "rebalance": False},
        {"action": np.array([0.8, 0.0]), "rebalance": True},
        {"action": np.array([20.0, -20.0]), "rebalance": True},
        {"action": np.zeros(2), "rebalance": False},
    ]
    trace = record_env_trace(
        env,
        steps,
        panel_config=cfg,
        market="nyse",
        friction_profile=friction,
        uses_next_open=False,
        has_settlement=True,
        init_cycle=3,
        t1_effective_date=t1_date,
    )
    res = validate_trace_with_tlc(trace, normative=True)
    assert res.passed, res.stdout
    assert res.distinct_states == len(trace["records"])


def test_tlc_trace_validator_passes_real_python_rebalance_then_reinvest_after_mf_fv_07_fix() -> None:
    """After fixing MF-FV-07 in v0.2.0, ordinary rebalances debit tagged dividend
    cash down to settled cash, so the full trajectory passes normative TLC."""
    close = np.full((6, 1), 100.0, dtype=np.float64)
    div = np.zeros((6, 1), dtype=np.float64)
    div[1, 0] = 10.0
    cfg = {
        "date_list": np.array(
            ["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23", "2024-05-24", "2024-05-27"],
            dtype="datetime64[ns]",
        ),
        "price_array": close,
        "open_array": close.copy(),
        "high_array": close.copy(),
        "low_array": close.copy(),
        "quote_price_array": close.copy(),
        "quote_open_array": close.copy(),
        "tech_array": np.zeros((6, 1), dtype=np.float64),
        "volatility_array": np.full((6, 1), 0.02, dtype=np.float64),
        "volume_array": np.full((6, 1), 1_000_000.0, dtype=np.float64),
        "adv20_array": np.full((6, 1), 1_000_000.0, dtype=np.float64),
        "dividend_array": div,
        "tic_list": np.array(["S0"]),
    }
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=10),
        friction_pipeline=None,
        cost_buffer_pct=0.0,
    )
    env.reset()
    steps = [
        {"action": np.array([-20.0, 20.0]), "rebalance": True},
        {"action": np.array([-20.0, 20.0]), "rebalance": True},
        {"action": np.array([0.0, 0.0]), "rebalance": True},
        {"action": np.array([0.0, 0.0]), "rebalance": False, "reinvest_dividends": True},
    ]
    trace = record_env_trace(
        env, steps, panel_config=cfg, uses_next_open=False, has_settlement=False
    )
    # Budget/spend bounded by remaining ~79.10 (NOT 900.90 from equity sale)
    assert trace["records"][-1]["reinvest_budget"] < 100.0
    assert trace["records"][-1]["reinvest_spent"] < 100.0

    norm = validate_trace_with_tlc(trace, normative=True)
    assert norm.passed, norm.stdout
    assert norm.distinct_states == len(trace["records"])


# ── 5. Adversarial mutation tests on TraceValidation.tla (all rejected) ──


@pytest.mark.parametrize(
    "mutation",
    [
        "corrupt_cash",
        "corrupt_holdings",
        "unpaid_shares",
        "drop_pending",
        "corrupt_settle_day",
        "invalid_holiday_settle_date",
        "corrupt_chronology",
        "corrupt_nav",
        "corrupt_init_nav",
        "corrupt_hold_trade",
        "fabricate_div_income",
        "erase_div_tag",
        "negative_div_tag",
        "inflate_sell_side_costs",
        "negative_shortfall",
        "truncated_trace",
    ],
)
def test_tlc_trace_validator_rejects_adversarial_trace_mutations(mutation: str) -> None:
    """Every economic, dividend, settlement, chronology, shortfall, or completeness
    corruption in a valid normative PSE F3 trace must be rejected by TLC."""
    dates = pd.date_range("2024-05-20", periods=7, freq="B")
    close = np.full((7, 2), 100.0, dtype=np.float64)
    div = np.zeros((7, 2), dtype=np.float64)
    div[2, 0] = 0.5  # modest dividend that stays well within settled cash
    panel_cfg = {
        "date_list": np.array(dates),
        "price_array": close,
        "open_array": close.copy(),
        "high_array": close.copy(),
        "low_array": close.copy(),
        "quote_price_array": close.copy(),
        "quote_open_array": close.copy(),
        "tech_array": np.zeros((7, 2), dtype=np.float64),
        "volatility_array": np.full((7, 2), 0.02, dtype=np.float64),
        "volume_array": np.full((7, 2), 1_000_000.0, dtype=np.float64),
        "adv20_array": np.full((7, 2), 1_000_000.0, dtype=np.float64),
        "dividend_array": div,
        "tic_list": np.array(["S0", "S1"]),
    }
    friction = load_profile("F3_structural_pse")
    env = build_portfolio_env(
        panel_cfg,
        {"market": "pse", "environment": {"initial_amount": 100_000.0}, "friction": friction},
        seed=0,
    )
    steps = [
        {"action": np.array([1.0, 0.0, 0.0]), "rebalance": True},  # buy modest amount, keep plenty settled cash
        {"action": np.zeros(3), "rebalance": False},               # hold across dividend day 2
        {"action": np.array([2.0, -2.0, 0.0]), "rebalance": True}, # sell S0 -> creates pending settlement entry
        {"action": np.zeros(3), "rebalance": False},               # hold while pending
        {"action": np.zeros(3), "rebalance": False},               # pending matures
    ]
    trace = record_env_trace(
        env,
        steps,
        panel_config=panel_cfg,
        market="pse",
        friction_profile=friction,
    )
    assert validate_trace_with_tlc(trace, normative=True).passed

    bad = copy.deepcopy(trace)
    if mutation == "corrupt_cash":
        bad["records"][2]["cash"] += 10.0
    elif mutation == "corrupt_holdings":
        bad["records"][2]["holdings"][0] += 1
    elif mutation == "unpaid_shares":
        bad["records"][1]["signed_delta"][0] += 100
        for r in bad["records"][1:]:
            r["holdings"][0] += 100
            r["nav"] += 100.0 * r["base_close_prices"][0]
    elif mutation == "drop_pending":
        idx = next(i for i, r in enumerate(bad["records"]) if r["pending_post"])
        bad["records"][idx]["pending_post"] = []
        bad["records"][idx]["in_transit_post"] = 0.0
    elif mutation == "corrupt_settle_day":
        idx = next(i for i, r in enumerate(bad["records"]) if r["pending_post"])
        bad["records"][idx]["pending_post"][0]["settle_day"] -= 1
    elif mutation == "invalid_holiday_settle_date":
        idx = next(i for i, r in enumerate(bad["records"]) if r["pending_post"])
        bad["records"][idx]["pending_post"][0]["settle_day"] = -999
    elif mutation == "corrupt_chronology":
        bad["records"][1]["exec_day"] -= 1
    elif mutation == "corrupt_nav":
        bad["records"][2]["nav"] += 10.0
    elif mutation == "corrupt_init_nav":
        bad["records"][0]["nav"] += 10.0
    elif mutation == "corrupt_hold_trade":
        idx = next(i for i, r in enumerate(bad["records"]) if any(d != 0 for d in r["signed_delta"]))
        bad["records"][idx]["rebalance"] = False
        bad["records"][idx]["reinvest_dividends"] = False
    elif mutation == "fabricate_div_income":
        bad["records"][1]["div_income"] += 500.0
        bad["records"][1]["cash"] += 500.0
        bad["records"][1]["nav"] += 500.0
        bad["records"][1]["settled_cash_pre"] += 500.0
        bad["records"][1]["div_cash"] += 500.0
    elif mutation == "erase_div_tag":
        for r in bad["records"]:
            r["div_cash"] = 0.0
    elif mutation == "negative_div_tag":
        bad["records"][1]["div_cash"] = -10.0
    elif mutation == "inflate_sell_side_costs":
        idx = next(i for i, r in enumerate(bad["records"]) if r["pending_post"])
        bad["records"][idx]["sell_side_costs"] += 1_000.0
    elif mutation == "negative_shortfall":
        bad["records"][1]["shortfall"] = -5.0
        bad["records"][1]["cash"] -= 5.0
        bad["records"][1]["nav"] -= 5.0
    elif mutation == "truncated_trace":
        bad["records"] = bad["records"][:1]

    res = validate_trace_with_tlc(bad, normative=False)
    assert not res.passed, f"Mutation {mutation} unexpectedly passed TLC!"
    if mutation in ("corrupt_init_nav", "truncated_trace"):
        # Init predicate rejects corrupted reset state / incomplete trace with 0 states
        assert res.distinct_states == 0 and res.returncode == 0, res.stdout
    else:
        # Transition predicate rejects step corruption with TLC deadlock (rc=11)
        assert res.deadlock and res.returncode == 11, res.stdout


@pytest.mark.parametrize(
    "spread_params",
    [
        {"pse_tick_multiplier": 1.0, "price_basis": "quote_open", "spread_floor": 0.0005},
        {"spread_floor": 0.001, "lag": 1},
    ],
    ids=["pse_tick_spread", "lagged_corwin_schultz"],
)
def test_tlc_validates_non_flat_spread_profiles(spread_params) -> None:
    """Astra v0.2.0 M7: TLC independently derives sell-side costs for tick and CS spreads."""
    _, panel_cfg, base_friction = _oracle_env_and_inputs("pse", "F3")
    friction = copy.deepcopy(base_friction)
    for layer in friction["layers"]:
        if layer["name"] == "spread":
            layer["params"] = dict(spread_params)

    env = build_portfolio_env(
        panel_cfg,
        {
            "market": "pse",
            "environment": {
                "initial_amount": ORACLE["initial_amount"],
                "reward_scaling": ORACLE["reward_scaling"],
            },
            "friction": friction,
        },
        seed=ORACLE["seed"],
    )
    steps = [{"action": a} for a in ORACLE["actions"]]
    trace = record_env_trace(
        env,
        steps,
        panel_config=panel_cfg,
        friction_profile=friction,
        market="pse",
    )
    res = validate_trace_with_tlc(trace, normative=True)
    assert res.passed, f"Non-flat spread profile {spread_params} failed TLC:\n{res.stdout}"


def test_tlc_raw_float_check_catches_sub_rounding_shortfall() -> None:
    """Astra v0.2.0 Low: sub-rounding float shortfall (0.0004) fails even when integer rounding is 0."""
    env, panel_cfg, friction = _oracle_env_and_inputs("pse", "F3")
    steps = [{"action": a} for a in ORACLE["actions"]]
    trace = record_env_trace(
        env,
        steps,
        panel_config=panel_cfg,
        friction_profile=friction,
        market="pse",
    )
    bad = copy.deepcopy(trace)
    bad["records"][1]["shortfall"] = 0.0004
    res = validate_trace_with_tlc(bad, normative=True, tol=0)
    assert not res.passed
    assert res.violated_invariant == "ZeroShortfall"
