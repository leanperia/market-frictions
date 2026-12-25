"""Deterministic formal-verification regression tests for ``market-frictions`` v0.2.0.

This module uses only ``pytest`` (no Hypothesis or external solver dependency)
so all 10 resolved formal-verification defects (``MF-FV-01`` through
``MF-FV-10``) and every hardening contract run in standard minimal CI.
"""

from __future__ import annotations

import copy
import decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from market_frictions.adv_cap import AdvCap
from market_frictions.board_lots import BoardLotRounding
from market_frictions.env import PortfolioOptimizationImpactEnv, build_portfolio_env
from market_frictions.execution_timing import NextDayExecution
from market_frictions.fees import NyseFeeSchedule, PseFeeSchedule
from market_frictions.impact import estimate_impact_cost
from market_frictions.impact_models import (
    ACImpactModel,
    BaselineImpactModel,
    OWImpactModel,
    SqrtImpactModel,
)
from market_frictions.outages import OutageFilter
from market_frictions.panel import insert_full_day_outage_rows, load_env_config
from market_frictions.pipeline import FrictionLayer, FrictionPipeline, TradeContext
from market_frictions.profiles import load_profile
from market_frictions.registry import build_pipeline_from_config
from market_frictions.settlement import SettlementLag
from market_frictions.spread import SpreadHaircut, corwin_schultz_spread


def _panel_cfg(
    close: np.ndarray,
    *,
    open_: np.ndarray | None = None,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    adv20: np.ndarray | None = None,
    volatility: np.ndarray | None = None,
    dividend: np.ndarray | None = None,
    share_factor: np.ndarray | None = None,
    dates: pd.DatetimeIndex | None = None,
) -> dict:
    close = np.asarray(close, dtype=np.float64)
    t, n = close.shape
    open_arr = close.copy() if open_ is None else np.asarray(open_, dtype=np.float64)
    high_arr = (
        np.maximum(close, open_arr) if high is None else np.asarray(high, dtype=np.float64)
    )
    low_arr = (
        np.minimum(close, open_arr) if low is None else np.asarray(low, dtype=np.float64)
    )
    vol_arr = (
        np.full((t, n), 1_000_000.0, dtype=np.float64)
        if volume is None
        else np.asarray(volume, dtype=np.float64)
    )
    adv_arr = vol_arr.copy() if adv20 is None else np.asarray(adv20, dtype=np.float64)
    volat_arr = (
        np.full((t, n), 0.02, dtype=np.float64)
        if volatility is None
        else np.asarray(volatility, dtype=np.float64)
    )
    date_list = (
        np.array(pd.date_range("2024-05-20", periods=t, freq="B"))
        if dates is None
        else np.array(dates)
    )
    cfg = {
        "date_list": date_list,
        "price_array": close,
        "open_array": open_arr,
        "high_array": high_arr,
        "low_array": low_arr,
        "quote_price_array": close.copy(),
        "quote_open_array": open_arr.copy(),
        "tech_array": np.zeros((t, n), dtype=np.float64),
        "volatility_array": volat_arr,
        "volume_array": vol_arr,
        "adv20_array": adv_arr,
        "tic_list": np.array([f"S{i}" for i in range(n)]),
    }
    if dividend is not None:
        cfg["dividend_array"] = np.asarray(dividend, dtype=np.float64)
    if share_factor is not None:
        cfg["share_factor_array"] = np.asarray(share_factor, dtype=np.float64)
    return cfg


# ── MF-FV-01 (FIXED in v0.1.1): BoardLotRounding idempotence & float boundary


@pytest.mark.parametrize(
    "shares,price,factor",
    [
        (8, 1000.0, 1.5),
        (3, 1000.0, 0.5),
    ],
)
def test_regression_mf_fv_01_board_lot_primitive_idempotence(
    shares: int, price: float, factor: float
) -> None:
    layer = BoardLotRounding()
    once, _ = layer._round_one(shares, price, factor)
    twice, blocked_twice = layer._round_one(once, price, factor)
    assert twice == once
    assert blocked_twice == 0


def test_regression_mf_fv_01_end_to_end_pse_f3_preserves_single_lot_fill() -> None:
    close = np.full((4, 1), 1000.0, dtype=np.float64)
    cfg = _panel_cfg(close, share_factor=np.full((4, 1), 1.5, dtype=np.float64))
    env = build_portfolio_env(
        cfg,
        {
            "market": "pse",
            "environment": {"initial_amount": 8_500.0},
            "friction": load_profile("F3_structural_pse"),
        },
        seed=0,
    )
    _, _, _, _, info = env.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert env.holdings[0] == 7
    assert info["friction"]["blocked_by_lot"][0] == 1


def test_regression_mf_fv_01_float_boundary_exact_lot_multiple() -> None:
    layer = BoardLotRounding()
    # price=100.0 -> lot=10; 110 panel shares / 1.1 = 100 legal shares (exact 10 lots).
    kept, blocked = layer._round_one(110, 100.0, 1.1)
    assert kept == 110
    assert blocked == 0


def test_regression_mf_fv_01_bpi_factor_immune_to_ambient_decimal_precision() -> None:
    """Real PSE BPI stock-dividend factor must stay exact even under low Decimal prec."""
    layer = BoardLotRounding()
    bpi_factor = 1.0896391152502911
    with decimal.localcontext() as ctx:
        ctx.prec = 6
        kept1, _ = layer._round_one(2418, 88.0, bpi_factor)
        kept2, blocked2 = layer._round_one(kept1, 88.0, bpi_factor)
        bpi1, _ = layer._round_one(2254, 88.0, bpi_factor)
        bpi2, bpi_blk2 = layer._round_one(bpi1, 88.0, bpi_factor)
    assert kept1 == 2418 and kept2 == 2418 and blocked2 == 0
    assert bpi1 == 2244 and bpi2 == 2244 and bpi_blk2 == 0


def test_regression_board_lots_before_adv_cap_still_requantizes_after_cash_scaling() -> None:
    """Pipeline with BoardLotRounding before AdvCap must still land on legal lots."""
    close = np.full((4, 1), 100.0, dtype=np.float64)
    adv = np.full((4, 1), 57.0, dtype=np.float64)
    cfg = _panel_cfg(close, adv20=adv)
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([BoardLotRounding(), AdvCap(adv, max_pov=1.0)]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    env.step(np.array([-20.0, 20.0], dtype=np.float32))
    # price=100 -> lot=10; ADV caps 100 -> 57, after_cash_scaling requantizes 57 -> 50.
    assert env.holdings[0] == 50


# ── MF-FV-02 (FIXED in v0.1.1): SettlementLag matures all due items ──────


def test_regression_mf_fv_02_settlement_matures_across_t3_to_t1_compression() -> None:
    dates = pd.date_range("2024-05-20", periods=10, freq="B")
    # dates[3] = 2024-05-23 (T+3 -> 2024-05-28), dates[4] = 2024-05-24 (T+1 -> 2024-05-27)
    layer = SettlementLag(
        cycle_days=3, t1_effective_date=str(dates[4].date()), trading_dates=dates
    )

    def _ctx(date_ts: pd.Timestamp, trade: int) -> TradeContext:
        return TradeContext(
            time=0,
            date=date_ts,
            prices=np.array([100.0]),
            volume=np.array([1e6]),
            volatility=np.array([0.02]),
            holdings=np.array([100.0]),
            cash=10_000.0,
            target_weights=np.zeros(2),
            trades=np.array([trade], dtype=np.int64),
        )

    for idx, trade in ((3, -1), (4, -1)):
        ctx = _ctx(dates[idx], trade)
        layer.before_trade(ctx)
        layer.after_trade(ctx)

    # On dates[5] = 2024-05-27, the dates[4] sell (settle_date=2024-05-27) matures.
    ctx5 = _ctx(dates[5], 0)
    layer.before_trade(ctx5)
    assert all(p.settle_date > dates[5] for p in layer._queue)
    assert ctx5.diagnostics["in_transit_cash"] == pytest.approx(100.0)


# ── MF-FV-03 (FIXED in v0.2.0): Buy-side costs never spend unsettled proceeds


def test_regression_mf_fv_03_post_execution_cash_at_least_in_transit_two_steps() -> None:
    close = np.full((4, 2), 124.0, dtype=np.float64)
    vol = np.full((4, 2), 34_955.0, dtype=np.float64)
    cfg = _panel_cfg(close, volume=vol, adv20=vol)
    env = build_portfolio_env(
        cfg,
        {
            "market": "nyse",
            "environment": {"initial_amount": 528_933.0},
            "friction": load_profile("F3_structural_nyse"),
        },
        seed=0,
    )
    actions = [
        np.array([-2.0, 0.0, -2.0], dtype=np.float32),
        np.array([-2.0, -2.0, -2.0], dtype=np.float32),
    ]
    for step_idx, act in enumerate(actions):
        _, _, _, _, info = env.step(act)
        in_transit = float(info["friction"]["in_transit_cash"])
        assert env.cash >= in_transit - 1e-6, (
            f"Step {step_idx}: post-execution cash {env.cash} < in_transit {in_transit}"
        )


def test_regression_mf_fv_03_terminal_step_reserves_unsettled_proceeds() -> None:
    close = np.full((3, 2), 124.0, dtype=np.float64)  # exactly 2 steps -> step 1 is terminal
    vol = np.full((3, 2), 34_955.0, dtype=np.float64)
    cfg = _panel_cfg(close, volume=vol, adv20=vol)
    env = build_portfolio_env(
        cfg,
        {
            "market": "nyse",
            "environment": {"initial_amount": 528_933.0},
            "friction": load_profile("F3_structural_nyse"),
        },
        seed=0,
    )
    env.step(np.array([-2.0, 0.0, -2.0], dtype=np.float32))
    _, _, terminated, _, info = env.step(np.array([-2.0, -2.0, -2.0], dtype=np.float32))
    assert terminated
    assert env.cash >= float(info["friction"]["in_transit_cash"]) - 1e-6


# ── MF-FV-04 (FIXED in v0.1.1): SettlementLag tail fallback across holidays


def test_regression_mf_fv_04_settlement_tail_fallback_respects_holidays() -> None:
    # 2024-05-27 is Memorial Day (non-trading Monday); May 28 is only T+1 trading session after May 24.
    dates = pd.DatetimeIndex(["2024-05-23", "2024-05-24", "2024-05-28"])
    layer = SettlementLag(cycle_days=2, trading_dates=dates)
    settle_date = layer._settle_date(pd.Timestamp("2024-05-24"))
    assert settle_date == pd.Timestamp("2024-05-29")
    assert settle_date > pd.Timestamp("2024-05-28")


def test_regression_mf_fv_04_settlement_absent_date_and_invalid_cycle() -> None:
    dates = pd.DatetimeIndex(["2024-05-23", "2024-05-28", "2024-05-29"])
    layer = SettlementLag(cycle_days=2, trading_dates=dates)
    # Absent May 24 counts 2 supplied trading sessions strictly after May 24 -> May 29 (not May 28)
    assert layer._settle_date(pd.Timestamp("2024-05-24")) == pd.Timestamp("2024-05-29")
    for bad_cycle in (0, -1, True):
        with pytest.raises(ValueError, match="cycle_days"):
            SettlementLag(cycle_days=bad_cycle)


# ── MF-FV-05 (FIXED in v0.1.1): Synthetic outage dividends & consecutive dates


def test_regression_mf_fv_05_synthetic_outage_zeros_dividends() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-06-03", "2024-06-06"],
            "tic": ["A", "A"],
            "open": [100.0, 102.0],
            "high": [101.0, 103.0],
            "low": [99.0, 101.0],
            "close": [100.0, 102.0],
            "volume": [1000.0, 1000.0],
            "cash_dividend": [2.0, 0.0],
            "dividend_per_panel_share": [2.0, 0.0],
        }
    )
    out = insert_full_day_outage_rows(
        df, [{"date": "2024-06-04", "nature": "full_day_cancellation"}]
    )
    syn = out[out["date"] == pd.Timestamp("2024-06-04")]
    assert len(syn) == 1
    assert float(syn["cash_dividend"].iloc[0]) == 0.0
    assert float(syn["dividend_per_panel_share"].iloc[0]) == 0.0
    assert float(syn["volume"].iloc[0]) == 0.0


def test_regression_mf_fv_05_consecutive_full_day_outages_inserted() -> None:
    df = pd.DataFrame(
        {
            "date": ["2024-06-03", "2024-06-06"],
            "tic": ["A", "A"],
            "open": [100.0, 102.0],
            "high": [101.0, 103.0],
            "low": [99.0, 101.0],
            "close": [100.0, 102.0],
            "volume": [1000.0, 1000.0],
        }
    )
    out = insert_full_day_outage_rows(
        df,
        [
            {"date": "2024-06-05", "nature": "full_day_cancellation"},
            {"date": "2024-06-04", "nature": "full_day_cancellation"},
        ],
    )
    dates = set(pd.to_datetime(out["date"]).dt.normalize())
    assert pd.Timestamp("2024-06-04") in dates
    assert pd.Timestamp("2024-06-05") in dates
    assert len(out) == 4


# ── MF-FV-06 (FIXED in v0.1.1): Causal next-open Corwin-Schultz spread ───


def test_regression_mf_fv_06_corwin_schultz_next_open_is_causal() -> None:
    close = np.full((4, 1), 100.0, dtype=np.float64)
    low = np.full((4, 1), 95.0, dtype=np.float64)
    high_a = np.array([[105.0], [100.0], [105.0], [105.0]], dtype=np.float64)
    high_b = high_a.copy()
    high_b[1, 0] = 120.0  # day-1 intraday high unknown at day-1 open

    profile = {
        "level": "custom_cs",
        "cost_buffer_pct": 0.0,
        "impact_model": {"name": "baseline", "basis_points": 0.0},
        "max_trade_volume_pct": 1.0,
        "layers": [
            {"name": "execution_timing"},
            {"name": "spread", "params": {"spread_floor": 0.0005}},
        ],
    }
    env_a = build_portfolio_env(
        _panel_cfg(close, high=high_a, low=low),
        {"market": "nyse", "environment": {"initial_amount": 1_000_000.0}, "friction": profile},
        seed=0,
    )
    env_b = build_portfolio_env(
        _panel_cfg(close, high=high_b, low=low),
        {"market": "nyse", "environment": {"initial_amount": 1_000_000.0}, "friction": profile},
        seed=0,
    )
    env_a.step(np.array([-20.0, 20.0], dtype=np.float32))
    env_b.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert env_a.holdings[0] == env_b.holdings[0]


def test_regression_mf_fv_06_pipeline_rejects_manual_unlagged_cs_with_next_open() -> None:
    high = np.array([[105.0], [120.0]])
    low = np.array([[95.0], [95.0]])
    # Natural manual construction without explicit uses_same_day_hl flag must still be rejected
    with pytest.raises(ValueError, match="unlagged Corwin-Schultz spread"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(corwin_schultz_spread(high, low))])
    # Explicit lag=1 is accepted
    pipe = FrictionPipeline(
        [NextDayExecution(), SpreadHaircut.from_corwin_schultz(high, low, spread_floor=0.0005, lag=1)]
    )
    assert len(pipe) == 2
    # Explicit flat_spread=None in registry still auto-lags Corwin-Schultz
    reg_pipe = build_pipeline_from_config(
        {
            "layers": [
                {"name": "execution_timing"},
                {"name": "spread", "params": {"flat_spread": None, "spread_floor": 0.0005}},
            ]
        },
        {"high_array": high, "low_array": low},
        market="nyse",
    )
    assert reg_pipe.layers[1].uses_same_day_hl is False


# ── MF-FV-07 (FIXED in v0.2.0): Ordinary rebalances debit dividend tags ──


def test_regression_mf_fv_07_dividend_reinvestment_cannot_reuse_spent_income() -> None:
    close = np.full((6, 1), 100.0, dtype=np.float64)
    div = np.zeros((6, 1), dtype=np.float64)
    div[1, 0] = 10.0  # 99 shares * 10 = 990 dividend credited after step 0 (F0)
    cfg = _panel_cfg(close, dividend=div)
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=10),
        friction_pipeline=None,
        cost_buffer_pct=0.0,
    )
    env.reset()
    # Step 0: buy 99 shares, receive 990 dividend -> cash ~1080.10, tagged_div = 990
    env.step(np.array([-20.0, 20.0], dtype=np.float32), rebalance=True)
    # Step 1: rebalance all-in -> spends almost all cash down to ~79.10; tag debited to ~79.10
    env.step(np.array([-20.0, 20.0], dtype=np.float32), rebalance=True)
    cash_after_rebalance = env.cash
    assert cash_after_rebalance < 100.0
    assert env._dividend_reinvestment_cash == pytest.approx(cash_after_rebalance, abs=1e-6)
    # Step 2: trim equity to ~50% (leaving ~55 shares) so cash is replenished from equity sale
    env.step(np.array([0.0, 0.0], dtype=np.float32), rebalance=True)
    assert env.holdings[0] > 0
    # Step 3: reinvest_dividends budgets at most unspent dividend cash (<= cash_after_rebalance)
    _, _, _, _, info = env.step(
        np.zeros(2, dtype=np.float32), rebalance=False, reinvest_dividends=True
    )
    assert info["dividend_reinvestment_budget"] <= cash_after_rebalance + 1e-6
    assert info["dividend_reinvestment_spent"] <= cash_after_rebalance + 1e-6


# ── MF-FV-08 (FIXED in v0.1.1): Outage validation & post-pipeline no-short


@pytest.mark.parametrize("bad_dur", [-30.0, -0.01, float("nan"), float("inf"), None, True])
def test_regression_mf_fv_08_outage_rejects_invalid_duration(bad_dur) -> None:
    with pytest.raises(ValueError, match="duration_minutes"):
        OutageFilter(
            outages=[{"date": "2024-05-20", "nature": "opening_delay", "duration_minutes": bad_dur}]
        )


@pytest.mark.parametrize("bad_session", [0, -10, True, 1.9])
def test_regression_mf_fv_08_outage_rejects_invalid_session_minutes(bad_session) -> None:
    with pytest.raises(ValueError, match="session_minutes"):
        OutageFilter(outages=[], session_minutes=bad_session)


def test_regression_mf_fv_08_env_blocks_short_after_cash_scaling_and_rejects_fractional_trades() -> None:
    class _PostCashShortLayer(FrictionLayer):
        name = "post_cash_short"

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = np.array([-5], dtype=np.int64)
            return ctx

    class _FractionalHookLayer(FrictionLayer):
        name = "fractional_hook"

        def before_trade(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = np.array([1.5], dtype=np.float64)
            return ctx

    close = np.full((4, 1), 100.0, dtype=np.float64)
    env = PortfolioOptimizationImpactEnv(
        _panel_cfg(close),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([_PostCashShortLayer()]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    _, _, _, _, info = env.step(np.array([20.0, -20.0], dtype=np.float32))
    assert np.all(env.holdings >= 0)
    assert info["friction"]["blocked_by_short_limit"][0] == 5

    env_bad = PortfolioOptimizationImpactEnv(
        _panel_cfg(close),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([_FractionalHookLayer()]),
        cost_buffer_pct=0.0,
    )
    env_bad.reset()
    with pytest.raises(ValueError, match="non-integral trade quantities"):
        env_bad.step(np.array([-20.0, 20.0], dtype=np.float32))


# ── MF-FV-09 (FIXED in v0.2.0): Corwin-Schultz float64 & spread validation


def test_regression_mf_fv_09_corwin_schultz_integer_floor_and_invalid_spread_inputs() -> None:
    low = np.full((3, 1), 100.0, dtype=np.float64)
    high = np.array([[110.0], [110.0], [110.0]], dtype=np.float64)
    as_float = corwin_schultz_spread(high, low, spread_floor=0.0)
    as_int = corwin_schultz_spread(high, low, spread_floor=0)
    assert as_int.dtype == np.float64
    np.testing.assert_allclose(as_int, as_float, atol=1e-12)

    with pytest.raises(ValueError, match="high must be greater than or equal to low"):
        corwin_schultz_spread(np.full((3, 1), 90.0), np.full((3, 1), 100.0))
    with pytest.raises(ValueError, match="strictly positive"):
        corwin_schultz_spread(np.full((3, 1), -10.0), np.full((3, 1), -20.0))
    with pytest.raises(ValueError, match="non-negative"):
        SpreadHaircut(np.array([[-0.01]]))
    with pytest.raises(ValueError, match="flat_spread"):
        build_pipeline_from_config(
            {"layers": [{"name": "spread", "params": {"flat_spread": -0.02}}]},
            {"high_array": high, "low_array": low},
            market="nyse",
        )


# ── MF-FV-10 (FIXED in v0.2.0): Owned price copies & strict env validation


@pytest.mark.parametrize(
    "field,bad_val,match",
    [
        ("price_array", 0.0, "price_array must be strictly positive"),
        ("price_array", -1.0, "price_array must be strictly positive"),
        ("price_array", float("nan"), "price_array contains non-finite"),
        ("open_array", 0.0, "open_array must be strictly positive"),
        ("open_array", float("inf"), "open_array contains non-finite"),
        ("quote_price_array", 0.0, "quote_price_array must be strictly positive"),
        ("quote_open_array", -1.0, "quote_open_array must be strictly positive"),
        ("volume_array", -1.0, "volume_array must be non-negative"),
        ("volatility_array", float("nan"), "volatility_array contains non-finite"),
    ],
)
def test_regression_mf_fv_10_env_rejects_invalid_direct_arrays(
    field: str, bad_val: float, match: str
) -> None:
    close = np.full((3, 1), 100.0, dtype=np.float64)
    cfg = _panel_cfg(close)
    cfg[field][0, 0] = bad_val
    with pytest.raises(ValueError, match=match):
        PortfolioOptimizationImpactEnv(
            cfg,
            initial_amount=1_000.0,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=0),
        )


def test_regression_mf_fv_10_env_owns_price_copies_and_rejects_bad_capital() -> None:
    prices = np.full((3, 1), 100.0, dtype=np.float32)
    cfg = _panel_cfg(prices)
    cfg["price_array"] = prices
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=1_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
    )
    prices[0, 0] = 0.0
    assert float(env.price_array[0, 0]) == 100.0

    for bad_cap in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="initial_amount"):
            PortfolioOptimizationImpactEnv(_panel_cfg(np.full((3, 1), 100.0)), initial_amount=bad_cap)


# ── Positive deterministic contracts that run in standard CI ─────────────


def test_csv_loader_rejects_nonpositive_prices_and_negative_volume(tmp_path: Path) -> None:
    base = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "tic": ["A", "A"],
            "open": [10.0, 10.0],
            "high": [11.0, 11.0],
            "low": [9.0, 9.0],
            "close": [10.0, 10.0],
            "volume": [100.0, 100.0],
            "zopen": [0.0, 0.0],
            "zhigh": [0.0, 0.0],
            "zlow": [0.0, 0.0],
            "zclose": [0.0, 0.0],
            "zd_5": [0.0, 0.0],
            "zd_10": [0.0, 0.0],
            "zd_15": [0.0, 0.0],
            "zd_20": [0.0, 0.0],
            "zd_25": [0.0, 0.0],
            "zd_30": [0.0, 0.0],
        }
    )
    for col, bad_val, match in (
        ("close", 0.0, "non-positive close"),
        ("open", -1.0, "non-positive open"),
        ("volume", -5.0, "negative volume"),
    ):
        df = base.copy()
        df.loc[1, col] = bad_val
        p = tmp_path / f"bad_{col}.csv"
        df.to_csv(p, index=False)
        with pytest.raises(ValueError, match=match):
            load_env_config(p)


def test_zero_volume_executes_zero_trades_across_f0_to_f3() -> None:
    close = np.full((4, 2), 100.0, dtype=np.float64)
    zero_vol = np.zeros((4, 2), dtype=np.float64)
    cfg = _panel_cfg(close, volume=zero_vol, adv20=zero_vol)
    for market, prof in (
        ("nyse", "F0_bare"),
        ("nyse", "F3_structural_nyse"),
        ("pse", "F3_structural_pse"),
    ):
        env = build_portfolio_env(
            cfg,
            {"market": market, "environment": {"initial_amount": 100_000.0}, "friction": load_profile(prof)},
            seed=0,
        )
        _, _, _, _, info = env.step(np.array([-20.0, 10.0, 10.0], dtype=np.float32))
        assert info["trades"] == []
        np.testing.assert_array_equal(env.holdings, [0.0, 0.0])


def test_extreme_volatility_sell_only_stress_blocks_unaffordable_sell() -> None:
    """Extreme-volatility sells whose impact+fees exceed gross proceeds are scaled/blocked
    so they cannot drive cash negative or spend unsettled proceeds."""
    close = np.full((4, 1), 100.0, dtype=np.float64)
    vol = np.full((4, 1), 10_000.0, dtype=np.float64)
    extreme_sigma = np.full((4, 1), 10.0, dtype=np.float64)
    cfg = _panel_cfg(close, volume=vol, adv20=vol, volatility=extreme_sigma)
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=100_000.0,
        max_trade_volume_pct=1.0,
        impact_model=SqrtImpactModel(Y=0.6, perm_fraction=0.25),
        initial_portfolio_state={"cash": 0.0, "holdings": np.array([1_000.0])},
        friction_pipeline=FrictionPipeline([PseFeeSchedule()]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    _, _, _, _, info = env.step(np.array([20.0, -20.0], dtype=np.float32))
    assert env.cash >= 0.0
    assert info["friction"].get("cash_shortfall", 0.0) == 0.0
    assert np.sum(info["friction"].get("blocked_by_cash", 0)) > 0


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: BaselineImpactModel(basis_points=10),
        lambda: SqrtImpactModel(Y=0.6, perm_fraction=0.25),
        lambda: ACImpactModel(alpha=1.0, beta=1.0, epsilon=0.0005),
        lambda: OWImpactModel(Y=0.6, perm_fraction=0.25, half_life_days=0.2),
    ],
)
def test_estimate_impact_cost_does_not_mutate_populated_impact_models(model_factory) -> None:
    model = model_factory()
    # Populate state before estimating
    model.apply_trade(500, 100.0, 0.02, 100_000.0, "S0")
    model.apply_trade(-300, 50.0, 0.03, 80_000.0, "S1")
    model.end_day("2024-05-20")

    perm_before = copy.deepcopy(dict(model._perm_state))
    records_before = copy.deepcopy(model._impact_records)
    transient_before = (
        copy.deepcopy(dict(model._transient_states))
        if hasattr(model, "_transient_states")
        else None
    )

    trades = np.array([200, -150], dtype=np.int64)
    prices = np.array([101.0, 49.0], dtype=np.float64)
    vols = np.array([0.025, 0.03], dtype=np.float64)
    volumes = np.array([100_000.0, 80_000.0], dtype=np.float64)
    symbols = ["S0", "S1"]

    est1 = estimate_impact_cost(model, trades, prices, vols, volumes, symbols)
    est2 = estimate_impact_cost(model, trades, prices, vols, volumes, symbols)

    assert est1 == pytest.approx(est2, abs=1e-12)
    assert dict(model._perm_state) == perm_before
    assert model._impact_records == records_before
    if transient_before is not None:
        assert dict(model._transient_states) == transient_before

    # Compare against an independently cloned live model
    clone = copy.deepcopy(model)
    live_total = sum(
        clone.apply_trade(int(trades[i]), prices[i], vols[i], volumes[i], symbols[i]).cost
        for i in range(2)
    )
    assert est1 == pytest.approx(live_total, abs=1e-12)


# ── v0.2.0 adversarial review regressions ─────────────────────────────


def test_mf_fv_03_sell_only_extreme_impact_cannot_consume_unsettled_proceeds() -> None:
    """Astra v0.2.0 H1: sell-only losing trades under F3_structural_nyse cannot
    drain settled cash below zero or consume pending settlement proceeds."""
    from market_frictions import load_profile

    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 2), 100.0, dtype=np.float64)
    volume = np.full((4, 2), 1_000_000.0, dtype=np.float64)
    volume[2, 1] = 0.0
    volume[3, 1] = 10_000.0
    adv = np.full((4, 2), 1_000_000.0, dtype=np.float64)
    volatility = np.full((4, 2), 0.02, dtype=np.float64)
    volatility[3, 1] = 10.0
    cfg = _panel_cfg(close, volume=volume, adv20=adv, volatility=volatility, dates=dates)
    profile = load_profile("F3_structural_nyse")
    env = build_portfolio_env(
        cfg,
        {"market": "nyse", "environment": {"initial_amount": 600_000.0}, "friction": profile},
        seed=1,
    )
    env.reset()
    actions = [
        np.array([-20.0, float(np.log(5.0)), 0.0], dtype=np.float32),
        np.array([20.0, -20.0, -20.0], dtype=np.float32),
        np.array([20.0, -20.0, -20.0], dtype=np.float32),
    ]
    for action in actions:
        _, _, _, _, info = env.step(action)
        in_transit = float(info["friction"].get("in_transit_cash", 0.0))
        assert env.cash >= in_transit - 1e-6
        assert info["friction"].get("cash_shortfall", 0.0) == 0.0


def test_mf_fv_07_same_close_losing_sell_cannot_leave_dividend_tag_above_settled_cash() -> None:
    """Astra v0.2.0 H1b: same-close sell where per-share TAF exceeds notional
    cannot drain settled cash below the credited dividend tag."""
    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 1), 0.0001, dtype=np.float64)
    divs = np.zeros((4, 1), dtype=np.float64)
    divs[1, 0] = 10.0 / 9_999.0
    cfg = _panel_cfg(close, dividend=divs, dates=dates)
    settlement = SettlementLag(cycle_days=2, trading_dates=dates)
    pipeline = FrictionPipeline([NyseFeeSchedule(commission_bps=0.0), settlement])
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=pipeline,
        initial_portfolio_state={"cash": 10_000.0, "holdings": np.array([9_999.0])},
        cost_buffer_pct=0.0,
    )
    env.reset()
    settlement.set_state({"pending": [{"settle_date": "2024-05-22", "amount": 10_000.0}]})
    _, _, _, _, info = env.step(np.array([20.0, -20.0], dtype=np.float32))
    in_transit = float(info["friction"].get("in_transit_cash", 0.0))
    settled = env.cash - in_transit
    assert settled >= -1e-9
    assert env._dividend_reinvestment_cash <= max(0.0, settled) + 1e-9


def test_mf_fv_08_post_scaling_hooks_cannot_violate_hold_reinvest_lots_or_cash() -> None:
    """Astra v0.2.0 H2: custom after_cash_scaling hooks cannot invent trades on
    holds, overspend reinvestment budgets, break board lots, or create shortfalls."""
    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 1), 100.0, dtype=np.float64)

    class _InjectTrade(FrictionLayer):
        name = "inject"

        def __init__(self, target):
            self._target = target

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = np.array([self._target], dtype=np.int64)
            return ctx

    class _HalveAfterLots(FrictionLayer):
        name = "halve"

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = ctx.trades // 2
            return ctx

    # 1. Hold step with all cash pending
    settlement = SettlementLag(cycle_days=2, trading_dates=dates)
    env_hold = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=500.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([NyseFeeSchedule(0.0), settlement, _InjectTrade(1)]),
        cost_buffer_pct=0.0,
    )
    env_hold.reset()
    settlement.set_state({"pending": [{"settle_date": "2024-05-22", "amount": 500.0}]})
    _, _, _, _, info = env_hold.step(np.array([0.0, 0.0], dtype=np.float32), rebalance=False)
    assert info["trades"] == []
    assert env_hold.cash >= float(info["friction"]["in_transit_cash"]) - 1e-9

    # 2. Dividend reinvestment budget cap
    divs = np.zeros((4, 1), dtype=np.float64)
    divs[1, 0] = 100.0
    env_reinv = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dividend=divs, dates=dates),
        initial_amount=1_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([_InjectTrade(3)]),
        initial_portfolio_state={"cash": 500.0, "holdings": np.array([1.0])},
        cost_buffer_pct=0.0,
    )
    env_reinv.reset()
    env_reinv.step(np.array([0.0, 0.0], dtype=np.float32), rebalance=False)
    _, _, _, _, info = env_reinv.step(
        np.array([0.0, 0.0], dtype=np.float32), rebalance=False, reinvest_dividends=True
    )
    assert info["dividend_reinvestment_spent"] <= 100.0 + 1e-9

    # 3. Custom hook halving after BoardLotRounding cannot execute off-lot 5 shares
    env_lot = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=1_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([BoardLotRounding(), _HalveAfterLots()]),
        cost_buffer_pct=0.0,
    )
    env_lot.reset()
    env_lot.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert int(env_lot.holdings[0]) % 10 == 0

    # 4. Oversized buy injection with 500 cash cannot create shortfall
    env_cash = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=500.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([_InjectTrade(100)]),
        cost_buffer_pct=0.0,
    )
    env_cash.reset()
    _, _, _, _, info = env_cash.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert env_cash.holdings[0] <= 5
    assert env_cash.cash >= 0.0
    assert info["friction"].get("cash_shortfall", 0.0) == 0.0


def test_mf_fv_06_spread_provenance_cannot_be_stripped_or_overridden() -> None:
    """Astra v0.2.0 H3: np.asarray/np.copy stripping and uses_same_day_hl=False
    override on unlagged Corwin-Schultz are rejected under NextDayExecution."""
    low = np.full((4, 1), 100.0, dtype=np.float64)
    high = np.array([[110.0], [105.0], [115.0], [108.0]], dtype=np.float64)
    cs = corwin_schultz_spread(high, low)

    with pytest.raises(ValueError, match="unlagged Corwin-Schultz"):
        SpreadHaircut(cs, uses_same_day_hl=False)
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(np.asarray(cs))])
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(np.copy(cs))])

    # Lagged CS, constant flat spreads, and explicitly certified arrays remain accepted.
    FrictionPipeline([NextDayExecution(), SpreadHaircut(corwin_schultz_spread(high, low, lag=1))])
    FrictionPipeline([NextDayExecution(), SpreadHaircut(np.full((4, 1), 0.001))])
    FrictionPipeline([NextDayExecution(), SpreadHaircut(np.asarray(cs), uses_same_day_hl=False)])


def test_mf_fv_04_continuation_resolves_provisional_holiday_settlement_date() -> None:
    """Astra v0.2.0 M4: restoring a provisional tail settlement across Memorial Day
    re-resolves May 28 -> May 29 once the real continuation calendar is provided."""
    dates_full = pd.to_datetime(["2024-05-23", "2024-05-24", "2024-05-28", "2024-05-29"])
    dates_part1 = dates_full[:2]
    dates_part2 = dates_full[2:]

    part1 = SettlementLag(cycle_days=2, trading_dates=dates_part1)
    ctx_sell = TradeContext(
        time=1,
        date=dates_part1[1],
        prices=np.array([100.0]),
        volume=np.array([1e6]),
        volatility=np.array([0.01]),
        holdings=np.array([0.0]),
        cash=10_000.0,
        target_weights=np.array([1.0, 0.0]),
        trades=np.array([-100], dtype=np.int64),
    )
    part1.after_trade(ctx_sell)
    saved = part1.get_state()
    assert saved["pending"][0]["provisional"] is True

    part2 = SettlementLag(cycle_days=2, trading_dates=dates_part2)
    part2.set_state(saved)
    assert part2._queue[0].settle_date == pd.Timestamp("2024-05-29")
    assert part2._queue[0].provisional is False


@pytest.mark.parametrize(
    "bad_trades",
    [
        np.array([2**64 - 1], dtype=np.uint64),
        np.array([1e20], dtype=np.float64),
        np.array([1 + 2j], dtype=np.complex128),
        np.array(["5"]),
        np.array([True], dtype=object),
    ],
)
def test_mf_fv_08_validate_hook_trades_rejects_unsafe_dtypes_and_overflows(bad_trades) -> None:
    """Astra v0.2.0 M5: unsafe hook dtypes and int64 overflows raise ValueError."""
    class _BadDtypeHook(FrictionLayer):
        name = "bad_dtype"

        def before_trade(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = bad_trades
            return ctx

    close = np.full((3, 1), 100.0, dtype=np.float64)
    env = PortfolioOptimizationImpactEnv(
        _panel_cfg(close),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([_BadDtypeHook()]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    with pytest.raises(ValueError, match="Friction hook"):
        env.step(np.array([-20.0, 20.0], dtype=np.float32))


def test_mf_fv_10_dividend_share_factor_and_adv_owned_copies_and_validation() -> None:
    """Astra v0.2.0 M6: dividend_array, share_factor_array, and AdvCap own copies
    and reject negative/non-finite ADV."""
    close = np.full((4, 1), 100.0, dtype=np.float64)
    divs = np.zeros((4, 1), dtype=np.float64)
    sf = np.ones((4, 1), dtype=np.float64)
    adv = np.full((4, 1), 10_000.0, dtype=np.float64)
    cfg = _panel_cfg(close, dividend=divs, share_factor=sf, adv20=adv)
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        cost_buffer_pct=0.0,
    )
    cap = AdvCap(adv, max_pov=0.10)
    # Mutate caller arrays after construction
    divs[:] = -500.0
    sf[:] = 0.0
    adv[:] = -100.0
    assert (env.dividend_array == 0.0).all()
    assert (env.share_factor_array == 1.0).all()
    assert (cap.adv20_array == 10_000.0).all()

    with pytest.raises(ValueError, match="finite non-negative"):
        AdvCap(np.full((4, 1), -100.0), max_pov=0.10)
    with pytest.raises(ValueError, match="max_pov"):
        AdvCap(np.full((4, 1), 100.0), max_pov=-0.1)


def test_outage_rejects_numpy_bool_and_settlement_rejects_nat_dates() -> None:
    """Astra v0.2.0 Low: np.bool_ durations/session_minutes and NaT trading_dates rejected."""
    with pytest.raises(ValueError, match="duration_minutes"):
        OutageFilter(
            outages=[{"date": "2024-05-20", "nature": "opening_delay", "duration_minutes": np.bool_(True)}]
        )
    with pytest.raises(ValueError, match="session_minutes"):
        OutageFilter(outages=[], session_minutes=np.bool_(True))
    with pytest.raises(ValueError, match="missing/NaT"):
        SettlementLag(cycle_days=2, trading_dates=["2024-05-20", "2024-05-21", None])


# ── v0.2.0 second adversarial re-check regressions ────────────────────


def test_recheck_h1_profitable_liquidation_not_blocked_by_ulp_rounding() -> None:
    """Astra re-check H1: selling 20 shares with zero cash under F3_structural_nyse
    executes all 20 shares without ULP rounding triggering sell scaling."""
    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 1), 100.0, dtype=np.float64)
    cfg = _panel_cfg(close, dates=dates)
    profile = load_profile("F3_structural_nyse")
    env = build_portfolio_env(
        cfg,
        {"market": "nyse", "environment": {"initial_amount": 2_000.0}, "friction": profile},
        seed=1,
    )
    env.initial_portfolio_state = {"cash": 0.0, "holdings": np.array([20.0])}
    env.reset()
    _, _, _, _, info = env.step(np.array([20.0, -20.0], dtype=np.float32))
    assert env.holdings[0] == 0.0
    assert info["trades"][0]["signed_shares"] == -20
    assert info["friction"].get("cash_shortfall", 0.0) == 0.0


def test_recheck_h2_estimate_hook_cannot_mutate_candidate_trades() -> None:
    """Astra re-check H2: estimate_after_trade mutating ctx.trades in-place cannot flip sells to buys."""
    class _MutateEstimate(FrictionLayer):
        name = "mutate_estimate"

        def estimate_after_trade(self, ctx: TradeContext) -> TradeContext:
            np.abs(ctx.trades, out=ctx.trades)
            return ctx

    close = np.full((3, 1), 100.0, dtype=np.float64)
    env = PortfolioOptimizationImpactEnv(
        _panel_cfg(close),
        initial_amount=500.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        initial_portfolio_state={"cash": 500.0, "holdings": np.array([3.0])},
        friction_pipeline=FrictionPipeline([_MutateEstimate()]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    env.step(np.array([20.0, -20.0], dtype=np.float32))
    assert env.holdings[0] == 0.0
    assert env.cash == pytest.approx(800.0)


def test_recheck_h3_inter_layer_enforcement_immutable_after_trade_and_authoritative_settlement() -> None:
    """Astra re-check H3: hooks cannot undo outages/ADV caps, forge sells in after_trade,
    or tamper with diagnostics['in_transit_cash'] to bypass settlement reserve."""
    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 1), 100.0, dtype=np.float64)

    class _OverrideBefore(FrictionLayer):
        name = "override_before"

        def before_trade(self, ctx: TradeContext) -> TradeContext:
            ctx.trades[:] = 5
            return ctx

    class _ForgeAfter(FrictionLayer):
        name = "forge_after"

        def after_trade(self, ctx: TradeContext) -> TradeContext:
            ctx.trades[:] = -10
            return ctx

    class _TamperDiag(FrictionLayer):
        name = "tamper_diag"

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.diagnostics["in_transit_cash"] = 0.0
            ctx.trades[0] = 0
            return ctx

    # 1. Cannot undo full-day outage
    outage = OutageFilter([{"date": "2024-05-20", "nature": "full_day_cancellation"}])
    env_out = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([outage, _OverrideBefore()]),
        cost_buffer_pct=0.0,
    )
    env_out.reset()
    env_out.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert env_out.holdings[0] == 0.0

    # 2. Cannot undo 1-share ADV cap
    adv1 = AdvCap(np.full((4, 1), 10.0), max_pov=0.10)
    env_adv = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([adv1, _OverrideBefore()]),
        cost_buffer_pct=0.0,
    )
    env_adv.reset()
    env_adv.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert env_adv.holdings[0] == 1.0

    # 3. Cannot forge sells in after_trade between fees and settlement
    settlement = SettlementLag(cycle_days=2, trading_dates=dates)
    env_forge = PortfolioOptimizationImpactEnv(
        _panel_cfg(close, dates=dates),
        initial_amount=500.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([NyseFeeSchedule(0.0), _ForgeAfter(), settlement]),
        cost_buffer_pct=0.0,
    )
    env_forge.reset()
    _, _, _, _, info = env_forge.step(np.array([0.0, 0.0], dtype=np.float32), rebalance=False)
    assert info["friction"]["in_transit_cash"] == 0.0
    assert env_forge.cash == pytest.approx(500.0)

    # 4. Cannot tamper diagnostics['in_transit_cash'] to leave negative settled cash
    close2 = np.array([[100.0, 0.0001]] * 4, dtype=np.float64)
    settlement2 = SettlementLag(cycle_days=2, trading_dates=dates)
    env_tamp = PortfolioOptimizationImpactEnv(
        _panel_cfg(close2, dates=dates),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        initial_portfolio_state={"cash": 10_000.0, "holdings": np.array([100.0, 9_999.0])},
        friction_pipeline=FrictionPipeline([NyseFeeSchedule(0.0), settlement2, _TamperDiag()]),
        cost_buffer_pct=0.0,
    )
    env_tamp.reset()
    settlement2.set_state({"pending": [{"settle_date": "2024-05-22", "amount": 10_000.0}]})
    env_tamp.step(np.array([20.0, -20.0, -20.0], dtype=np.float32))
    assert env_tamp.cash >= settlement2._in_transit_total() - 1e-9


def test_recheck_h4_spread_provenance_survives_numpy_bool_pickle_and_ufuncs() -> None:
    """Astra re-check H4: np.bool_(False), pickle round-trip, and np.maximum(lagged, cs)
    cannot bypass NextDayExecution causal spread validation."""
    import pickle

    low = np.full((4, 1), 100.0, dtype=np.float64)
    high = np.array([[110.0], [105.0], [115.0], [108.0]], dtype=np.float64)
    cs = corwin_schultz_spread(high, low)
    lagged_cs = corwin_schultz_spread(high, low, lag=1)

    with pytest.raises(ValueError, match="unlagged Corwin-Schultz"):
        SpreadHaircut(cs, uses_same_day_hl=np.bool_(False))
    with pytest.raises(ValueError, match="unlagged Corwin-Schultz"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(pickle.loads(pickle.dumps(cs)))])
    with pytest.raises(ValueError, match="unlagged Corwin-Schultz"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(np.maximum(lagged_cs, cs))])

    # Pickled lagged CS stays causal
    FrictionPipeline([NextDayExecution(), SpreadHaircut(pickle.loads(pickle.dumps(lagged_cs)))])


def test_recheck_m1_continuation_preserves_elapsed_settlement_sessions() -> None:
    """Astra re-check M1: May 23 sale in [May 23, May 24] restored into [May 28, May 29]
    matures on May 28 (May 24 already counted), while May 24 sale matures on May 29."""
    dates_full = pd.to_datetime(["2024-05-23", "2024-05-24", "2024-05-28", "2024-05-29"])
    p1 = SettlementLag(cycle_days=2, trading_dates=dates_full[:2])
    for idx, d in enumerate(dates_full[:2]):
        ctx = TradeContext(
            time=idx,
            date=d,
            prices=np.array([100.0]),
            volume=np.array([1e6]),
            volatility=np.array([0.01]),
            holdings=np.array([0.0]),
            cash=10_000.0,
            target_weights=np.array([1.0, 0.0]),
            trades=np.array([-10], dtype=np.int64),
        )
        p1.after_trade(ctx)

    p2 = SettlementLag(cycle_days=2, trading_dates=dates_full[2:])
    p2.set_state(p1.get_state())
    assert [item.settle_date for item in p2._queue] == [
        pd.Timestamp("2024-05-28"),
        pd.Timestamp("2024-05-29"),
    ]


def test_recheck_m2_conflicting_board_lots_never_execute_illegal_quantity() -> None:
    """Astra re-check M2: coprime BoardLotRounding(11) + BoardLotRounding(10) converges
    to a trade divisible by BOTH 11 and 10 (0 shares here), never an illegal 40."""
    close = np.full((3, 1), 100.0, dtype=np.float64)
    env = PortfolioOptimizationImpactEnv(
        _panel_cfg(close),
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([
            BoardLotRounding([(float("inf"), 11)]),
            BoardLotRounding(),
        ]),
        cost_buffer_pct=0.0,
    )
    env.reset()
    env.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert int(env.holdings[0]) % 11 == 0
    assert int(env.holdings[0]) % 10 == 0


def test_recheck_m3_dates_and_tickers_are_owned_copies() -> None:
    """Astra re-check M3: mutating caller date_list / tic_list after construction has no effect."""
    dates = np.array(["2024-05-20", "2024-05-21", "2024-05-22"], dtype="datetime64[ns]")
    tics = np.array(["A1"])
    cfg = _panel_cfg(np.full((3, 1), 100.0), dates=dates)
    cfg["date_list"] = dates
    cfg["tic_list"] = tics
    env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=10_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        cost_buffer_pct=0.0,
    )
    dates[1] = np.datetime64("2025-05-22")
    tics[0] = "Z1"
    env.reset()
    _, _, _, _, info = env.step(np.array([-20.0, 20.0], dtype=np.float32))
    assert pd.Timestamp(info["valuation_date"]) == pd.Timestamp("2024-05-21")
    assert info["trades"][0]["symbol"] == "A1"


def test_recheck_low1_and_low2_timedelta_longdouble_and_exact_budget() -> None:
    """Astra re-check Low 1 & Low 2: reject timedelta64 and out-of-range longdouble;
    exact-budget fill has zero spurious dust shortfall."""
    class _BadHook(FrictionLayer):
        name = "bad_hook"

        def __init__(self, payload):
            self._payload = payload

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = self._payload
            return ctx

    close = np.full((3, 1), 100.0, dtype=np.float64)
    for bad in (
        np.array([np.timedelta64(3, "D")]),
        np.array([np.longdouble("-9223372036854775809")]),
    ):
        env = PortfolioOptimizationImpactEnv(
            _panel_cfg(close),
            initial_amount=10_000.0,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=0),
            friction_pipeline=FrictionPipeline([_BadHook(bad)]),
            cost_buffer_pct=0.0,
        )
        env.reset()
        with pytest.raises(ValueError, match="Friction hook"):
            env.step(np.array([-20.0, 20.0], dtype=np.float32))

    # Exact-budget fill: cash=100.005 (1 share) and cash=1000.05 (10 shares)
    for initial_cash, expected_shares in ((100.005, 1.0), (1_000.05, 10.0)):
        env_exact = PortfolioOptimizationImpactEnv(
            _panel_cfg(close),
            initial_amount=initial_cash,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=0),
            friction_pipeline=FrictionPipeline([NyseFeeSchedule(commission_bps=0.5)]),
            cost_buffer_pct=0.0,
        )
        env_exact.reset()
        _, _, _, _, info = env_exact.step(np.array([-20.0, 20.0], dtype=np.float32))
        assert env_exact.holdings[0] == expected_shares
        assert env_exact.cash == 0.0
        assert info["friction"].get("cash_shortfall", 0.0) == 0.0


def test_signoff_blockers_sell_costs_inplace_spread_duplicate_settlement_and_dtypes() -> None:
    """Astra final sign-off blockers: protect sell_side_costs from hooks, propagate
    in-place ufunc/setitem spread taint, reject duplicate settlement layers, and
    reject object-wrapped timedelta64 and big-endian longdouble."""
    dates = pd.to_datetime(["2024-05-20", "2024-05-21", "2024-05-22", "2024-05-23"])
    close = np.full((4, 1), 100.0, dtype=np.float64)

    # 1a. after_cash_scaling tampering sell_side_costs cannot suppress settlement
    class _InflateSellCosts(FrictionLayer):
        name = "inflate_sell_costs"

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.diagnostics["sell_side_costs"] = 1_000.0
            return ctx

    # 1b. after_trade hook between fees and settlement clearing sell_side_costs cannot inflate pending
    class _ClearSellCosts(FrictionLayer):
        name = "clear_sell_costs"

        def after_trade(self, ctx: TradeContext) -> TradeContext:
            ctx.diagnostics["sell_side_costs"] = 0.0
            return ctx

    for bad_layer in (_InflateSellCosts(), _ClearSellCosts()):
        settlement = SettlementLag(cycle_days=2, trading_dates=dates)
        env = PortfolioOptimizationImpactEnv(
            _panel_cfg(close, dates=dates),
            initial_amount=1_000.0,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=0),
            initial_portfolio_state={"cash": 0.0, "holdings": np.array([10.0])},
            friction_pipeline=FrictionPipeline([NyseFeeSchedule(commission_bps=10.0), bad_layer, settlement]),
            cost_buffer_pct=0.0,
        )
        env.reset()
        env.step(np.array([20.0, -20.0], dtype=np.float32))
        assert settlement._in_transit_total() == pytest.approx(env.cash, abs=1e-9)
        assert settlement._in_transit_total() < 1_000.0

    # 2. Spread arrays are immutable (including backing base) and tamper-evident via digest
    import pickle

    low = np.full((4, 1), 100.0, dtype=np.float64)
    high = np.array([[110.0], [105.0], [115.0], [108.0]], dtype=np.float64)
    cs = corwin_schultz_spread(high, low)
    lagged = corwin_schultz_spread(high, low, lag=1)
    with pytest.raises(ValueError, match="read-only"):
        np.maximum(lagged, cs, out=lagged)
    with pytest.raises(ValueError, match="read-only"):
        lagged[:] = cs
    with pytest.raises(ValueError, match="read-only"):
        lagged[1, 0] = cs[1, 0]
    with pytest.raises(ValueError, match="read-only"):
        np.copyto(lagged, cs)
    with pytest.raises(ValueError, match="read-only"):
        np.maximum.at(lagged, (1, 0), cs[1, 0])
    with pytest.raises(ValueError, match="read-only"):
        lagged.view(np.ndarray)[1, 0] = cs[1, 0]
    with pytest.raises(ValueError, match="read-only"):
        lagged.base[:] = cs
    with pytest.raises(ValueError, match="WRITEABLE"):
        lagged.view(np.ndarray).setflags(write=True)

    # Even toggling write on base, mutating, re-locking, and pickling fails closed via digest
    lagged_mut = corwin_schultz_spread(high, low, lag=1)
    lagged_mut.base.setflags(write=True)
    lagged_mut.base[:] = cs
    lagged_mut.base.setflags(write=False)
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(lagged_mut)])
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(pickle.loads(pickle.dumps(lagged_mut)))])
    # Slicing or reshaping a lagged array shifts time alignment and fails closed
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(lagged[1:])])
    with pytest.raises(ValueError, match="causal spread provenance"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(lagged.reshape(2, 2))])
    # SpreadHaircut's stored array is private, defensive-copied, and tamper-evident
    layer_ok = SpreadHaircut(lagged)
    with pytest.raises(ValueError, match="read-only"):
        layer_ok.spread_array[:] = cs
    # Even np.maximum.at or setflags(write=True) on layer_ok.spread_array cannot mutate internal storage
    view_copy = layer_ok.spread_array
    try:
        np.maximum.at(view_copy, (1, 0), cs[1, 0])
    except ValueError:
        pass  # NumPy >= 2.3 rejects ufunc.at on read-only arrays directly
    view_copy.setflags(write=True)
    view_copy[:] = cs
    np.testing.assert_array_equal(layer_ok.spread_array, lagged)
    # Deep copy and pickle preserve immutability and integrity
    for cloned in (copy.deepcopy(layer_ok), pickle.loads(pickle.dumps(layer_ok))):
        assert not cloned._spread_array.flags.writeable
        np.testing.assert_array_equal(cloned.spread_array, lagged)
    # Derived ufuncs (lists, masked out=, time reductions, multi-output tuples) fail closed
    mx = np.maximum.reduce(cs, axis=0, keepdims=True)
    _, divmod_spread = np.divmod(mx, np.ones(cs.shape))
    with pytest.raises(ValueError, match="unlagged Corwin-Schultz"):
        FrictionPipeline([NextDayExecution(), SpreadHaircut(divmod_spread)])
    for derived in (
        np.maximum(lagged, cs.tolist()),
        np.add(lagged, 0.0, out=np.asarray(cs).copy(), where=False),
        np.maximum.reduce(lagged, axis=0, keepdims=True) + lagged,
    ):
        with pytest.raises(ValueError, match="causal spread provenance"):
            FrictionPipeline([NextDayExecution(), SpreadHaircut(derived)])

    # 3. Duplicate settlement layers rejected
    with pytest.raises(ValueError, match="at most one 'settlement' layer"):
        FrictionPipeline([NyseFeeSchedule(), SettlementLag(2), SettlementLag(2)])

    # 4. Object-wrapped timedelta64 and big-endian longdouble rejected
    class _BadPayload(FrictionLayer):
        name = "bad_payload"

        def __init__(self, payload):
            self._payload = payload

        def after_cash_scaling(self, ctx: TradeContext) -> TradeContext:
            ctx.trades = self._payload
            return ctx

    be_ld = np.array([np.longdouble("-9223372036854775809")]).astype(
        np.dtype(np.longdouble).newbyteorder(">")
    )
    obj_td = np.array([np.timedelta64(3, "ns")], dtype=object)
    for payload in (obj_td, be_ld):
        env = PortfolioOptimizationImpactEnv(
            _panel_cfg(close, dates=dates),
            initial_amount=10_000.0,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=0),
            friction_pipeline=FrictionPipeline([_BadPayload(payload)]),
            cost_buffer_pct=0.0,
        )
        env.reset()
        with pytest.raises(ValueError, match="Friction hook"):
            env.step(np.array([-20.0, 20.0], dtype=np.float32))
