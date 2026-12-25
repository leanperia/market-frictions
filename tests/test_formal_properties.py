"""Pilot A: Bounded property-based and stateful checks for ``market-frictions``.

This module uses Hypothesis with **independent analytical oracles** (never
relying on the implementation's own helpers or internal queues as ground truth)
to test accounting conservation, fee/spread/impact formulas, ADV/outage/lot
constraints, settlement ledgers, causal non-interference, continuation parity,
and pipeline/diagnostic contracts.

It skips cleanly when ``hypothesis`` is not installed so the library's
minimal ``[test]`` extra stays dependency-free. Deterministic witnesses for
all confirmed ``v0.1.0`` defects live in ``tests/test_formal_witnesses.py`` so
they execute in standard CI without Hypothesis.
"""

from __future__ import annotations

from decimal import Decimal
import copy
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import example, given, settings, strategies as st  # noqa: E402
from hypothesis.extra import numpy as hnp  # noqa: E402
from hypothesis.stateful import (  # noqa: E402
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

from market_frictions.actions import EPS as ACTION_EPS, weights_to_logits  # noqa: E402
from market_frictions.adv_cap import AdvCap  # noqa: E402
from market_frictions.board_lots import (  # noqa: E402
    DEFAULT_PSE_LOT_TABLE,
    BoardLotRounding,
    _lot_for_price,
)
from market_frictions.diagnostics import (  # noqa: E402
    FrictionStepDiagnostics,
    expand_asset_step_info,
    flatten_step_info,
)
from market_frictions.env import (  # noqa: E402
    PortfolioOptimizationImpactEnv,
    build_portfolio_env,
)
from market_frictions.fees import NyseFeeSchedule, PseFeeSchedule  # noqa: E402
from market_frictions.impact import estimate_impact_cost  # noqa: E402
from market_frictions.impact_models import (  # noqa: E402
    ACImpactModel,
    BaselineImpactModel,
    OWImpactModel,
    SqrtImpactModel,
)
from market_frictions.outages import DEFAULT_SESSION_MINUTES, OutageFilter  # noqa: E402
from market_frictions.pipeline import FrictionPipeline, TradeContext  # noqa: E402
from market_frictions.profiles import load_profile  # noqa: E402
from market_frictions.settlement import SettlementLag  # noqa: E402
from market_frictions.spread import SpreadHaircut, corwin_schultz_spread  # noqa: E402


# ── Helpers & independent reference oracles ──────────────────────────────


def _make_panel_config(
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
    start_date: str = "2024-05-20",
) -> Dict[str, Any]:
    close = np.array(close, dtype=np.float64, copy=True)
    t, n = close.shape
    open_arr = close.copy() if open_ is None else np.array(open_, dtype=np.float64, copy=True)
    high_arr = (
        np.maximum(close, open_arr) * 1.02
        if high is None
        else np.array(high, dtype=np.float64, copy=True)
    )
    low_arr = (
        np.minimum(close, open_arr) * 0.98
        if low is None
        else np.array(low, dtype=np.float64, copy=True)
    )
    vol_arr = (
        np.full((t, n), 1_000_000.0, dtype=np.float64)
        if volume is None
        else np.array(volume, dtype=np.float64, copy=True)
    )
    adv_arr = vol_arr.copy() if adv20 is None else np.array(adv20, dtype=np.float64, copy=True)
    sigma_arr = (
        np.full((t, n), 0.02, dtype=np.float64)
        if volatility is None
        else np.array(volatility, dtype=np.float64, copy=True)
    )
    cfg: Dict[str, Any] = {
        "date_list": np.array(pd.date_range(start_date, periods=t, freq="B")),
        "price_array": close,
        "open_array": open_arr,
        "high_array": high_arr,
        "low_array": low_arr,
        "quote_price_array": close.copy(),
        "quote_open_array": open_arr.copy(),
        "tech_array": np.zeros((t, n), dtype=np.float64),
        "volatility_array": sigma_arr,
        "volume_array": vol_arr,
        "adv20_array": adv_arr,
        "tic_list": np.array([f"S{i}" for i in range(n)]),
    }
    if dividend is not None:
        cfg["dividend_array"] = np.asarray(dividend, dtype=np.float64)
    if share_factor is not None:
        cfg["share_factor_array"] = np.asarray(share_factor, dtype=np.float64)
    return cfg


def _trade_ctx(
    *,
    trades: np.ndarray,
    prices: np.ndarray,
    cash: float = 1_000_000.0,
    date: str = "2024-06-03",
    share_factors: np.ndarray | None = None,
) -> TradeContext:
    n = len(trades)
    return TradeContext(
        time=0,
        date=pd.Timestamp(date),
        prices=np.asarray(prices, dtype=np.float64),
        volume=np.full(n, 1_000_000.0, dtype=np.float64),
        volatility=np.full(n, 0.02, dtype=np.float64),
        holdings=np.full(n, 100_000.0, dtype=np.float64),
        cash=float(cash),
        target_weights=np.zeros(n + 1, dtype=np.float64),
        trades=np.asarray(trades, dtype=np.int64),
        quoted_prices=np.asarray(prices, dtype=np.float64),
        share_factors=(
            None if share_factors is None else np.asarray(share_factors, dtype=np.float64)
        ),
    )


def _slice_panel_config(cfg: Dict[str, Any], start: int) -> Dict[str, Any]:
    sliced: Dict[str, Any] = {}
    for key, value in cfg.items():
        if key == "tic_list":
            sliced[key] = value.copy()
        elif isinstance(value, np.ndarray) and value.ndim >= 1:
            sliced[key] = value[start:].copy()
        else:
            sliced[key] = copy.deepcopy(value)
    return sliced


def _step_lookup(schedule: Tuple[Tuple[str, float], ...], date: pd.Timestamp) -> float:
    value = schedule[0][1]
    for eff_str, eff_val in schedule:
        if date >= pd.Timestamp(eff_str):
            value = eff_val
        else:
            break
    return value


def _independent_nyse_fees(
    layer: NyseFeeSchedule, trades: np.ndarray, prices: np.ndarray, date: pd.Timestamp
) -> Tuple[float, float, Dict[str, float]]:
    sec_rate = _step_lookup(layer.sec_fee_schedule, date)
    taf_rate = _step_lookup(layer.finra_taf_schedule, date)
    taf_cap = _step_lookup(layer.finra_taf_cap_schedule, date)
    comm_total = sec_total = taf_total = sell_total = 0.0
    for q, p in zip(trades, prices):
        qf, pf = float(q), float(p)
        notional = abs(qf) * pf
        comm = notional * (layer.commission_bps / 10_000.0)
        sec = notional * sec_rate if qf < 0 else 0.0
        taf = min(abs(qf) * taf_rate, taf_cap) if qf < 0 else 0.0
        comm_total += comm
        sec_total += sec
        taf_total += taf
        if qf < 0:
            sell_total += comm + sec + taf
    total = comm_total + sec_total + taf_total
    return total, sell_total, {"commission": comm_total, "sec": sec_total, "finra_taf": taf_total}


def _independent_pse_fees(
    layer: PseFeeSchedule, trades: np.ndarray, prices: np.ndarray, date: pd.Timestamp
) -> Tuple[float, float, Dict[str, float]]:
    stt_rate = (
        layer.stt_post_cmepa
        if date >= pd.Timestamp(layer.cmepa_effective_date)
        else layer.stt_pre_cmepa
    )
    comm_t = vat_t = sccp_t = pse_t = stt_t = sell_t = 0.0
    for q, p in zip(trades, prices):
        qf, pf = float(q), float(p)
        notional = abs(qf) * pf
        comm = notional * (layer.commission_bps / 10_000.0)
        vat = comm * layer.vat_on_commission
        sccp = notional * layer.sccp_fee_rate
        pse_tx = notional * layer.pse_transaction_fee_rate
        stt = notional * stt_rate if qf < 0 else 0.0
        comm_t += comm
        vat_t += vat
        sccp_t += sccp
        pse_t += pse_tx
        stt_t += stt
        if qf < 0:
            sell_t += comm + vat + sccp + pse_tx + stt
    total = comm_t + vat_t + sccp_t + pse_t + stt_t
    return total, sell_t, {
        "commission": comm_t,
        "vat_on_commission": vat_t,
        "sccp": sccp_t,
        "pse_transaction_fee": pse_t,
        "stock_transaction_tax": stt_t,
    }


def _independent_lot_for_price(price: float) -> int:
    for upper, lot in DEFAULT_PSE_LOT_TABLE:
        if price <= upper:
            return lot
    return DEFAULT_PSE_LOT_TABLE[-1][1]


# ── 1. BoardLotRounding algebraic properties ──────────────────────────────


@settings(max_examples=250, deadline=None)
@given(
    shares=st.integers(min_value=-1_000_000, max_value=1_000_000),
    price=st.floats(min_value=0.001, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    share_factor=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_board_lot_shrinkage_sign_and_conservation(
    shares: int, price: float, share_factor: float
) -> None:
    layer = BoardLotRounding()
    kept, blocked = layer._round_one(shares, price, share_factor)

    assert blocked >= 0
    assert abs(kept) + blocked == abs(shares)
    assert abs(kept) <= abs(shares)
    if shares > 0:
        assert kept >= 0
    elif shares < 0:
        assert kept <= 0
    else:
        assert kept == 0 and blocked == 0


@settings(max_examples=250, deadline=None)
@given(
    shares=st.integers(min_value=-100_000, max_value=100_000),
    price=st.floats(min_value=0.01, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    share_factor=st.integers(min_value=1, max_value=20),
)
def test_board_lot_exact_integer_factor_formula_and_idempotence(
    shares: int, price: float, share_factor: int
) -> None:
    """For integer share_factor >= 1, verify exact lot multiple and idempotence."""
    layer = BoardLotRounding()
    lot = _independent_lot_for_price(price)
    expected_mag = (abs(shares) // (lot * share_factor)) * (lot * share_factor)
    expected_kept = expected_mag if shares >= 0 else -expected_mag
    kept, blocked = layer._round_one(shares, price, float(share_factor))

    assert kept == expected_kept
    assert blocked == abs(shares) - expected_mag
    twice, blocked_twice = layer._round_one(kept, price, float(share_factor))
    assert twice == kept
    assert blocked_twice == 0


@example(shares=8, price=1000.0, share_factor=1.5)
@example(shares=3, price=1000.0, share_factor=0.5)
@example(shares=110, price=100.0, share_factor=1.1)
@settings(max_examples=250, deadline=None)
@given(
    shares=st.integers(min_value=-100_000, max_value=100_000),
    price=st.floats(min_value=0.01, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    share_factor=st.floats(min_value=0.25, max_value=15.0, allow_nan=False, allow_infinity=False),
)
def test_board_lot_rounding_is_idempotent_for_fractional_share_factors(
    shares: int, price: float, share_factor: float
) -> None:
    layer = BoardLotRounding()
    once, _ = layer._round_one(shares, price, share_factor)
    twice, blocked_twice = layer._round_one(once, price, share_factor)
    assert twice == once
    assert blocked_twice == 0


# ── 2. SettlementLag independent-ledger maturity & serialization ──────────


def _run_independent_settlement_ledger(
    *,
    dates: pd.DatetimeIndex,
    cycle_days: int,
    t1_date: str | None,
    sell_amounts: List[int],
    sell_costs: List[float],
) -> None:
    """Compare SettlementLag against an independent calendar-position ledger."""
    layer = SettlementLag(
        cycle_days=cycle_days,
        t1_effective_date=t1_date,
        trading_dates=dates,
    )
    t1_ts = pd.Timestamp(t1_date).normalize() if t1_date is not None else None
    # Independent ledger of (expected_settle_date, net_amount)
    expected_pending: List[Tuple[pd.Timestamp, float]] = []

    for day_idx, date in enumerate(dates):
        today = pd.Timestamp(date).normalize()
        # Independent maturity: retain strictly future obligations
        expected_pending = [(sd, amt) for sd, amt in expected_pending if sd > today]
        expected_in_transit = sum(amt for _, amt in expected_pending)

        cash = 1_000_000.0
        ctx = _trade_ctx(
            trades=np.array([0], dtype=np.int64),
            prices=np.array([100.0]),
            cash=cash,
            date=str(today.date()),
        )
        layer.before_trade(ctx)

        assert ctx.diagnostics["in_transit_cash"] == pytest.approx(expected_in_transit, abs=1e-6)
        assert ctx.diagnostics["settled_cash"] == pytest.approx(
            cash - expected_in_transit, abs=1e-6
        )
        assert len(layer._queue) == len(expected_pending)
        assert all(p.settle_date > today for p in layer._queue)

        if day_idx < len(sell_amounts) and sell_amounts[day_idx] > 0:
            sell_qty = -sell_amounts[day_idx]
            gross = float(sell_amounts[day_idx] * 100.0)
            cost = float(sell_costs[day_idx])
            after_ctx = _trade_ctx(
                trades=np.array([sell_qty], dtype=np.int64),
                prices=np.array([100.0]),
                cash=cash,
                date=str(today.date()),
            )
            after_ctx.diagnostics.add_scalar("sell_side_costs", cost)
            layer.after_trade(after_ctx)

            net = max(0.0, gross - cost)
            if net > 0.0:
                eff_cycle = 1 if (t1_ts is not None and today >= t1_ts) else cycle_days
                target_pos = day_idx + eff_cycle
                assert target_pos < len(dates), "Test calendar must cover full settlement horizon"
                expected_pending.append((pd.Timestamp(dates[target_pos]).normalize(), net))

            expected_after = sum(amt for _, amt in expected_pending)
            assert after_ctx.diagnostics["in_transit_cash"] == pytest.approx(
                expected_after, abs=1e-6
            )
            actual_pairs = sorted((p.settle_date, p.amount) for p in layer._queue)
            expected_pairs = sorted(expected_pending)
            assert len(actual_pairs) == len(expected_pairs)
            for (ad, aa), (ed, ea) in zip(actual_pairs, expected_pairs):
                assert ad == ed
                assert aa == pytest.approx(ea, abs=1e-6)

    # All obligations must have matured by calendar end
    assert expected_pending == []
    assert list(layer._queue) == []


@settings(max_examples=120, deadline=None)
@given(
    cycle_days=st.integers(min_value=1, max_value=2),
    t1_offset=st.one_of(st.none(), st.integers(min_value=1, max_value=5)),
    gaps=st.lists(st.integers(min_value=1, max_value=4), min_size=10, max_size=14),
    sell_amounts=st.lists(st.integers(min_value=0, max_value=500), min_size=5, max_size=7),
    sell_costs=st.lists(
        st.floats(min_value=0.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        min_size=7,
        max_size=7,
    ),
)
def test_settlement_matches_independent_ledger_on_irregular_calendars_t1_t2(
    cycle_days: int,
    t1_offset: int | None,
    gaps: List[int],
    sell_amounts: List[int],
    sell_costs: List[float],
) -> None:
    """Against an independent calendar-position ledger on irregular calendars
    (with multi-day holidays), T+1/T+2 and T+2->T+1 match every pending date
    and net amount exactly."""
    day_offsets = np.cumsum([0] + gaps)
    dates = pd.DatetimeIndex([pd.Timestamp("2024-05-20") + pd.Timedelta(days=int(d)) for d in day_offsets])
    t1_date = str(dates[t1_offset].date()) if t1_offset is not None else None
    _run_independent_settlement_ledger(
        dates=dates,
        cycle_days=cycle_days,
        t1_date=t1_date,
        sell_amounts=sell_amounts,
        sell_costs=sell_costs,
    )


@example(cycle_days=3, t1_offset=4, sell_amounts=[0, 0, 0, 1, 1])
@settings(max_examples=120, deadline=None)
@given(
    cycle_days=st.integers(min_value=3, max_value=5),
    t1_offset=st.integers(min_value=1, max_value=5),
    sell_amounts=st.lists(st.integers(min_value=0, max_value=500), min_size=5, max_size=8),
)
def test_settlement_independent_ledger_under_multi_day_compression(
    cycle_days: int, t1_offset: int, sell_amounts: List[int]
) -> None:
    dates = pd.date_range("2024-05-20", periods=len(sell_amounts) + cycle_days + 2, freq="B")
    _run_independent_settlement_ledger(
        dates=dates,
        cycle_days=cycle_days,
        t1_date=str(dates[t1_offset].date()),
        sell_amounts=sell_amounts,
        sell_costs=[0.0] * len(sell_amounts),
    )


@settings(max_examples=80, deadline=None)
@given(
    cycle_days=st.integers(min_value=1, max_value=2),
    sell_amounts=st.lists(st.integers(min_value=0, max_value=200), min_size=4, max_size=8),
)
def test_settlement_get_set_state_roundtrip_is_exact(
    cycle_days: int, sell_amounts: List[int]
) -> None:
    dates = pd.date_range("2024-05-20", periods=len(sell_amounts) + 4, freq="B")
    split = len(sell_amounts) // 2

    ref = SettlementLag(cycle_days=cycle_days, t1_effective_date="2024-05-28", trading_dates=dates)
    cloned = SettlementLag(cycle_days=cycle_days, t1_effective_date="2024-05-28", trading_dates=dates)

    for idx, qty in enumerate(sell_amounts):
        date_str = str(dates[idx].date())
        trades = np.array([-qty], dtype=np.int64)

        ref_ctx = _trade_ctx(trades=trades, prices=np.array([50.0]), date=date_str)
        ref.before_trade(ref_ctx)
        ref.after_trade(ref_ctx)

        c_ctx = _trade_ctx(trades=trades, prices=np.array([50.0]), date=date_str)
        cloned.before_trade(c_ctx)
        cloned.after_trade(c_ctx)

        if idx == split - 1:
            state = copy.deepcopy(cloned.get_state())
            cloned = SettlementLag(
                cycle_days=cycle_days, t1_effective_date="2024-05-28", trading_dates=dates
            )
            cloned.set_state(state)
            assert cloned.get_state() == ref.get_state()
        elif idx >= split:
            assert cloned.get_state() == ref.get_state()
            assert c_ctx.diagnostics["in_transit_cash"] == pytest.approx(
                ref_ctx.diagnostics["in_transit_cash"], abs=1e-9
            )
            assert c_ctx.diagnostics["settled_cash"] == pytest.approx(
                ref_ctx.diagnostics["settled_cash"], abs=1e-9
            )


# ── 3. Independent fee, spread, ADV, and outage analytical oracles ────────


@settings(max_examples=200, deadline=None)
@given(
    trades=hnp.arrays(np.int64, shape=(3,), elements=st.integers(min_value=-100_000, max_value=100_000)),
    prices=hnp.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(min_value=0.1, max_value=5_000.0, allow_nan=False, allow_infinity=False),
    ),
    date_offset=st.integers(min_value=0, max_value=2400),
    market=st.sampled_from(["nyse", "pse"]),
    commission_bps=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_fee_schedules_match_independent_component_oracle(
    trades: np.ndarray, prices: np.ndarray, date_offset: int, market: str, commission_bps: float
) -> None:
    date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=date_offset)
    if market == "nyse":
        layer = NyseFeeSchedule(commission_bps=commission_bps)
        exp_total, exp_sell, exp_parts = _independent_nyse_fees(layer, trades, prices, date)
    else:
        layer = PseFeeSchedule(commission_bps=commission_bps)
        exp_total, exp_sell, exp_parts = _independent_pse_fees(layer, trades, prices, date)

    ctx_actual = _trade_ctx(trades=trades, prices=prices, cash=10_000_000.0, date=str(date.date()))
    ctx_est = _trade_ctx(trades=trades, prices=prices, cash=10_000_000.0, date=str(date.date()))
    layer.after_trade(ctx_actual)
    layer.estimate_after_trade(ctx_est)

    assert ctx_actual.diagnostics["fees_explicit"] == pytest.approx(exp_total, rel=1e-12, abs=1e-9)
    assert ctx_actual.diagnostics["sell_side_costs"] == pytest.approx(exp_sell, rel=1e-12, abs=1e-9)
    assert ctx_actual.cash == pytest.approx(10_000_000.0 - exp_total, rel=1e-12, abs=1e-7)
    assert ctx_est.cash == pytest.approx(ctx_actual.cash, abs=1e-12)
    for part_name, expected_val in exp_parts.items():
        assert ctx_actual.diagnostics["fees_by_type"][part_name] == pytest.approx(
            expected_val, rel=1e-12, abs=1e-9
        )


@settings(max_examples=150, deadline=None)
@given(
    trades=hnp.arrays(np.int64, shape=(3,), elements=st.integers(min_value=-50_000, max_value=50_000)),
    prices=hnp.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(min_value=1.0, max_value=2_000.0, allow_nan=False, allow_infinity=False),
    ),
    spreads=hnp.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
    ),
    floor=st.floats(min_value=0.0, max_value=0.02, allow_nan=False, allow_infinity=False),
)
def test_spread_haircut_matches_independent_half_spread_oracle(
    trades: np.ndarray, prices: np.ndarray, spreads: np.ndarray, floor: float
) -> None:
    # Snapshot mutable inputs before passing into production layer (M5)
    spreads_orig = spreads.copy()
    prices_orig = prices.copy()
    layer = SpreadHaircut(spread_array=spreads.reshape(1, -1), spread_floor=floor)
    ctx_act = _trade_ctx(trades=trades, prices=prices_orig, cash=10_000_000.0)
    ctx_est = _trade_ctx(trades=trades, prices=prices_orig, cash=10_000_000.0)
    layer.after_trade(ctx_act)
    layer.estimate_after_trade(ctx_est)

    # Assert input array immutability and compute oracle from independent snapshot
    np.testing.assert_array_equal(spreads, spreads_orig)
    half = np.maximum(spreads_orig, floor) / 2.0
    per_trade = np.abs(trades.astype(np.float64)) * prices_orig * half
    exp_cost = float(per_trade.sum())
    exp_sell = float(per_trade[trades < 0].sum())

    assert ctx_act.diagnostics["spread_cost"] == pytest.approx(exp_cost, rel=1e-12, abs=1e-9)
    assert ctx_act.diagnostics["sell_side_costs"] == pytest.approx(exp_sell, rel=1e-12, abs=1e-9)
    assert ctx_act.cash == pytest.approx(10_000_000.0 - exp_cost, rel=1e-12, abs=1e-7)
    assert ctx_est.cash == pytest.approx(ctx_act.cash, abs=1e-12)


@settings(max_examples=120, deadline=None)
@given(
    low=hnp.arrays(
        np.float64,
        shape=(5, 2),
        elements=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    ),
    ratio=hnp.arrays(
        np.float64,
        shape=(5, 2),
        elements=st.floats(min_value=1.0, max_value=1.25, allow_nan=False, allow_infinity=False),
    ),
    floor=st.floats(min_value=0.0, max_value=0.05, allow_nan=False, allow_infinity=False),
)
def test_corwin_schultz_spread_matches_independent_formula_and_floor(
    low: np.ndarray, ratio: np.ndarray, floor: float
) -> None:
    high = low * ratio
    out = corwin_schultz_spread(high, low, spread_floor=floor)
    assert out.shape == low.shape
    assert np.issubdtype(out.dtype, np.floating)
    assert np.all(np.isfinite(out))
    assert np.all(out >= floor - 1e-12)
    np.testing.assert_allclose(out[0], floor, atol=1e-12)

    denom = 3.0 - 2.0 * math.sqrt(2.0)
    for t in range(1, low.shape[0]):
        for j in range(low.shape[1]):
            beta = math.log(high[t, j] / low[t, j]) ** 2 + math.log(high[t - 1, j] / low[t - 1, j]) ** 2
            gamma = math.log(max(high[t, j], high[t - 1, j]) / min(low[t, j], low[t - 1, j])) ** 2
            alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / denom - math.sqrt(max(0.0, gamma / denom))
            raw = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
            expected = max(raw, floor)
            assert out[t, j] == pytest.approx(expected, rel=1e-12, abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(
    trades=hnp.arrays(np.int64, shape=(3,), elements=st.integers(min_value=-100_000, max_value=100_000)),
    adv=hnp.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(min_value=0.0, max_value=500_000.0, allow_nan=False, allow_infinity=False),
    ),
    max_pov=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_adv_cap_matches_exact_signed_clipping_and_participation_oracle(
    trades: np.ndarray, adv: np.ndarray, max_pov: float
) -> None:
    # Snapshot mutable input array before constructing layer (M5)
    adv_orig = adv.copy()
    layer = AdvCap(adv20_array=adv.reshape(1, -1), max_pov=max_pov)
    ctx = _trade_ctx(trades=trades, prices=np.full(3, 50.0))
    out = layer.before_trade(ctx)

    np.testing.assert_array_equal(adv, adv_orig)
    caps = np.array([int(a * max_pov) for a in adv_orig], dtype=np.int64)
    expected_trades = np.array(
        [(1 if q > 0 else (-1 if q < 0 else 0)) * min(abs(int(q)), int(c)) for q, c in zip(trades, caps)],
        dtype=np.int64,
    )
    expected_blocked = np.abs(trades) - np.abs(expected_trades)
    expected_pov = np.array(
        [abs(int(q)) / a if a > 0 else 0.0 for q, a in zip(expected_trades, adv_orig)], dtype=np.float64
    )

    np.testing.assert_array_equal(out.trades, expected_trades)
    np.testing.assert_array_equal(out.diagnostics["blocked_by_adv"], expected_blocked)
    np.testing.assert_allclose(out.diagnostics["participation_pct"], expected_pov, rtol=1e-12, atol=1e-12)

    # Idempotence
    out2 = layer.before_trade(_trade_ctx(trades=out.trades.copy(), prices=np.full(3, 50.0)))
    np.testing.assert_array_equal(out2.trades, out.trades)
    np.testing.assert_array_equal(out2.diagnostics["blocked_by_adv"], np.zeros(3, dtype=np.int64))


@settings(max_examples=150, deadline=None)
@given(
    trades=hnp.arrays(np.int64, shape=(3,), elements=st.integers(min_value=-50_000, max_value=50_000)),
    nature=st.sampled_from(["full_day_cancellation", "mid_session_halt", "opening_delay", "pre_open_delay"]),
    duration=st.floats(min_value=0.0, max_value=600.0, allow_nan=False, allow_infinity=False),
)
def test_outage_filter_matches_exact_surviving_fraction_oracle(
    trades: np.ndarray, nature: str, duration: float
) -> None:
    layer = OutageFilter(
        outages=[{"date": "2024-06-03", "nature": nature, "duration_minutes": duration}]
    )
    ctx = _trade_ctx(trades=trades, prices=np.full(3, 50.0), date="2024-06-03")
    out = layer.before_trade(ctx)

    expected_scale = (
        0.0
        if nature == "full_day_cancellation"
        else max(0.0, DEFAULT_SESSION_MINUTES - duration) / DEFAULT_SESSION_MINUTES
    )
    expected_trades = np.array([int(float(q) * expected_scale) for q in trades], dtype=np.int64)
    expected_blocked = np.abs(trades - expected_trades)

    assert out.diagnostics["outage_scale"] == pytest.approx(expected_scale, abs=1e-12)
    np.testing.assert_array_equal(out.trades, expected_trades)
    np.testing.assert_array_equal(out.diagnostics["blocked_by_outage"], expected_blocked)


# ── 4. Impact models (all four families) analytical & isolation checks ───


@settings(max_examples=120, deadline=None)
@given(
    q1=st.integers(min_value=-20_000, max_value=20_000),
    q2=st.integers(min_value=-20_000, max_value=20_000),
    price=st.floats(min_value=1.0, max_value=1_000.0, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.005, max_value=0.10, allow_nan=False, allow_infinity=False),
    volume=st.floats(min_value=10_000.0, max_value=5_000_000.0, allow_nan=False, allow_infinity=False),
    family=st.sampled_from(["baseline", "sqrt", "ac", "ow"]),
)
def test_all_four_impact_models_match_analytical_formulas_decay_and_isolation(
    q1: int, q2: int, price: float, sigma: float, volume: float, family: str
) -> None:
    if family == "baseline":
        model = BaselineImpactModel(basis_points=10, perm_half_life_days=5.0)
    elif family == "sqrt":
        model = SqrtImpactModel(Y=0.6, perm_fraction=0.25, perm_half_life_days=5.0)
    elif family == "ac":
        model = ACImpactModel(alpha=1.0, beta=1.0, epsilon=0.0005, perm_half_life_days=5.0)
    else:
        model = OWImpactModel(Y=0.6, perm_fraction=0.25, half_life_days=0.2, perm_half_life_days=5.0)

    imp1 = model.apply_trade(q1, price, sigma, volume, "SYM_A")
    assert imp1.cost >= 0.0 and np.isfinite(imp1.cost)
    if q1 == 0:
        assert imp1.cost == 0.0 and imp1.price_shift == 0.0
    else:
        p1 = abs(q1) / volume
        sgn = 1.0 if q1 > 0 else -1.0
        if family == "baseline":
            exp_cost, exp_shift = 0.001 * abs(q1) * price, 0.0
        elif family == "sqrt":
            peak = 0.6 * sigma * math.sqrt(p1)
            exp_shift = sgn * 0.25 * peak * price
            exp_cost = (2.0 / 3.0) * peak * abs(q1) * price
        elif family == "ac":
            exp_shift = (1.0 * sigma) * (q1 / volume) * price
            exp_cost = (0.5 * abs(exp_shift) + 0.0005 * price + sigma * p1 * price) * abs(q1)
        else:
            inst = 0.6 * sigma * math.sqrt(p1)
            exp_shift = sgn * 0.25 * inst * price
            exp_cost = (0.5 * abs(exp_shift) + 0.75 * inst * price) * abs(q1)
        assert imp1.cost == pytest.approx(exp_cost, rel=1e-12, abs=1e-9)
        assert imp1.price_shift == pytest.approx(exp_shift, rel=1e-12, abs=1e-9)

    # Symbol isolation: trading SYM_A must not mutate SYM_B
    assert model.get_perm_state("SYM_B") == 0.0
    model.apply_trade(q2, price, sigma, volume, "SYM_B")
    assert model.get_perm_state("SYM_A") == pytest.approx(imp1.price_shift, rel=1e-12, abs=1e-12)

    # Decay + estimate_impact_cost non-mutation on populated state
    model.end_day("2024-05-20")
    decay = 0.5 ** (1.0 / 5.0)
    assert model.get_perm_state("SYM_A") == pytest.approx(imp1.price_shift * decay, rel=1e-12, abs=1e-12)

    perm_snap = copy.deepcopy(dict(model._perm_state))
    est = estimate_impact_cost(
        model,
        np.array([q1, q2], dtype=np.int64),
        np.array([price, price]),
        np.array([sigma, sigma]),
        np.array([volume, volume]),
        ["SYM_A", "SYM_B"],
    )
    assert dict(model._perm_state) == perm_snap
    assert np.isfinite(est) and est >= 0.0

    model.reset()
    assert model.get_perm_state("SYM_A") == 0.0
    assert model.get_perm_state("SYM_B") == 0.0


# ── 5. Pipeline ordering & diagnostics contracts ──────────────────────────


@settings(max_examples=80, deadline=None)
@given(
    perm=st.permutations(["fees", "spread", "settlement", "board_lots"]),
)
def test_pipeline_settlement_ordering_contract_across_permutations(perm: List[str]) -> None:
    """Settlement must appear strictly after all fees/spread cost producers."""
    factories = {
        "fees": lambda: PseFeeSchedule(),
        "spread": lambda: SpreadHaircut(np.full((2, 1), 0.001)),
        "settlement": lambda: SettlementLag(cycle_days=2),
        "board_lots": lambda: BoardLotRounding(),
    }
    layers = [factories[name]() for name in perm]
    s_idx = perm.index("settlement")
    valid = perm.index("fees") < s_idx and perm.index("spread") < s_idx

    if valid:
        pipe = FrictionPipeline(layers)
        assert len(pipe) == 4
    else:
        with pytest.raises(ValueError, match="requires all fees/spread layers before it"):
            FrictionPipeline(layers)


@settings(max_examples=80, deadline=None)
@given(
    s1=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    s2=st.floats(min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    a1=hnp.arrays(np.int64, shape=(2,), elements=st.integers(min_value=0, max_value=1000)),
    a2=hnp.arrays(np.int64, shape=(2,), elements=st.integers(min_value=0, max_value=1000)),
)
def test_diagnostics_clone_isolation_accumulation_and_flattening(
    s1: float, s2: float, a1: np.ndarray, a2: np.ndarray
) -> None:
    d = FrictionStepDiagnostics()
    d.add_scalar("fees_explicit", s1)
    d.add_scalar("fees_explicit", s2)
    d.add_array("blocked_by_lot", a1)
    d.add_array("blocked_by_lot", a2)

    cloned = d.clone()
    cloned.add_scalar("fees_explicit", 999.0)
    cloned["blocked_by_lot"][0] = -1

    assert d["fees_explicit"] == pytest.approx(s1 + s2, abs=1e-9)
    np.testing.assert_array_equal(d["blocked_by_lot"], a1 + a2)

    info = {
        "reallocation_requested": True,
        "target_weights": np.array([0.2, 0.5, 0.3]),
        "realized_weights": np.array([0.25, 0.45, 0.3]),
        "trades": [
            {"stock_idx": 0, "side": "buy", "signed_shares": 10, "shares": 10, "notional": 1000.0, "pov": 0.01, "impact_cost": 1.0}
        ],
        "friction": d.to_dict(),
    }
    flat = flatten_step_info(info)
    assert flat["fees_explicit"] == pytest.approx(s1 + s2, abs=1e-9)
    assert flat["blocked_by_lot"] == pytest.approx(float((a1 + a2).sum()), abs=1e-9)
    assert flat["realized_target_l1"] == pytest.approx(0.1, abs=1e-12)

    rows = expand_asset_step_info("2024-05-20", ["S0", "S1"], info)
    assert len(rows) == 2
    assert sum(r["blocked_by_lot"] for r in rows) == pytest.approx(flat["blocked_by_lot"], abs=1e-9)


# ── 6. Weights-to-logits direct simplex round-trip ────────────────────────


@st.composite
def _simplex_vectors(draw, dim: int = 4) -> np.ndarray:
    kind = draw(st.sampled_from(["vertex", "sparse", "dense"]))
    if kind == "vertex":
        idx = draw(st.integers(min_value=0, max_value=dim - 1))
        w = np.zeros(dim, dtype=np.float64)
        w[idx] = 1.0
        return w
    if kind == "sparse":
        mask = draw(st.lists(st.booleans(), min_size=dim, max_size=dim).filter(any))
        vals = np.array(
            [
                draw(st.floats(min_value=1e-3, max_value=10.0, allow_nan=False, allow_infinity=False))
                if m
                else 0.0
                for m in mask
            ],
            dtype=np.float64,
        )
        return vals / vals.sum()
    cuts = sorted(
        draw(
            st.lists(
                st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
                min_size=dim - 1,
                max_size=dim - 1,
            )
        )
    )
    pts = [0.0, *cuts, 1.0]
    return np.array([pts[i + 1] - pts[i] for i in range(dim)], dtype=np.float64)


@settings(max_examples=150, deadline=None)
@given(weights=_simplex_vectors(dim=4))
def test_weights_to_logits_roundtrips_direct_simplex_including_vertices(
    weights: np.ndarray,
) -> None:
    cfg = _make_panel_config(np.full((3, 3), 100.0))
    env = PortfolioOptimizationImpactEnv(cfg, initial_amount=100_000.0)
    recovered = env._softmax_normalization(weights_to_logits(weights))
    # Analytical softmax(log(w + eps)) = (w + eps) / (1 + dim * eps), plus float32 rounding
    expected = (weights + ACTION_EPS) / (1.0 + len(weights) * ACTION_EPS)
    assert np.all(np.isfinite(recovered))
    assert recovered.sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(recovered, expected, atol=1e-6)


# ── 7. Causal non-interference (suffix + intra-session open isolation) ───


@pytest.mark.parametrize(
    "market,profile_name",
    [
        ("nyse", "F0_bare"),
        ("nyse", "F1_basic_nyse"),
        ("nyse", "F2_liquidity_nyse"),
        ("nyse", "F3_structural_nyse"),
        ("pse", "F1_basic_pse"),
        ("pse", "F2_liquidity_pse"),
        ("pse", "F3_structural_pse"),
    ],
)
@settings(max_examples=12, deadline=None)
@given(
    base_prices=hnp.arrays(
        np.float64,
        shape=(8, 2),
        elements=st.floats(min_value=10.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    ),
    future_mult=st.floats(min_value=0.3, max_value=3.0, allow_nan=False, allow_infinity=False),
    actions=hnp.arrays(
        np.float32,
        shape=(4, 3),
        elements=st.floats(min_value=-6.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_causal_non_interference_future_data_cannot_affect_past_steps(
    market: str,
    profile_name: str,
    base_prices: np.ndarray,
    future_mult: float,
    actions: np.ndarray,
) -> None:
    """Mutating market arrays strictly after bar K must produce bit-identical
    observations, rewards, holdings, cash, and fills for steps up to bar K."""
    cutoff = 4
    dividends = np.zeros_like(base_prices)
    dividends[2, 0] = 1.5
    dividends[5, 1] = 2.0

    cfg_a = _make_panel_config(base_prices, dividend=dividends)
    cfg_b = copy.deepcopy(cfg_a)
    for key in (
        "price_array",
        "open_array",
        "high_array",
        "low_array",
        "quote_price_array",
        "quote_open_array",
        "volume_array",
        "adv20_array",
        "volatility_array",
    ):
        cfg_b[key][cutoff + 1 :] = cfg_b[key][cutoff + 1 :] * future_mult
    cfg_b["dividend_array"][cutoff + 1 :] = cfg_b["dividend_array"][cutoff + 1 :] + 5.0
    cfg_b["tech_array"][cutoff + 1 :] = 42.0

    settings_dict = {
        "market": market,
        "environment": {"initial_amount": 1_000_000.0},
        "friction": load_profile(profile_name),
    }
    env_a = build_portfolio_env(cfg_a, settings_dict, seed=0)
    env_b = build_portfolio_env(cfg_b, settings_dict, seed=0)

    for action in actions:
        obs_a, rew_a, term_a, trunc_a, info_a = env_a.step(action)
        obs_b, rew_b, term_b, trunc_b, info_b = env_b.step(action)
        np.testing.assert_array_equal(obs_a, obs_b)
        assert rew_a == rew_b
        assert term_a == term_b and trunc_a == trunc_b
        assert env_a.cash == env_b.cash
        np.testing.assert_array_equal(env_a.holdings, env_b.holdings)
        assert info_a["trades"] == info_b["trades"]


@pytest.mark.parametrize(
    "market,profile_name",
    [
        ("nyse", "F1_basic_nyse"),
        ("nyse", "F3_structural_nyse"),
        ("pse", "F1_basic_pse"),
        ("pse", "F3_structural_pse"),
    ],
)
@settings(max_examples=12, deadline=None)
@given(
    open_prices=hnp.arrays(
        np.float64,
        shape=(5, 2),
        elements=st.floats(min_value=20.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    ),
    close_mult=st.floats(min_value=0.7, max_value=1.4, allow_nan=False, allow_infinity=False),
    action=hnp.arrays(
        np.float32,
        shape=(3,),
        elements=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    ),
)
def test_packaged_next_open_fills_do_not_leak_same_day_close_high_low(
    market: str, profile_name: str, open_prices: np.ndarray, close_mult: float, action: np.ndarray
) -> None:
    """Under packaged flat-spread F1-F3 (next-open execution), changing day-1
    close/high/low (unknown at day-1 open) must leave day-1 fills and cash
    post-execution bit-identical (only end-of-day mark-to-market changes)."""
    cfg_a = _make_panel_config(open_prices, open_=open_prices)
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["price_array"][1] = cfg_b["price_array"][1] * close_mult
    cfg_b["quote_price_array"][1] = cfg_b["quote_price_array"][1] * close_mult
    cfg_b["high_array"][1] = np.maximum(cfg_b["open_array"][1], cfg_b["price_array"][1]) * 1.15
    cfg_b["low_array"][1] = np.minimum(cfg_b["open_array"][1], cfg_b["price_array"][1]) * 0.85

    settings_dict = {
        "market": market,
        "environment": {"initial_amount": 500_000.0},
        "friction": load_profile(profile_name),
    }
    env_a = build_portfolio_env(cfg_a, settings_dict, seed=0)
    env_b = build_portfolio_env(cfg_b, settings_dict, seed=0)

    _, _, _, _, info_a = env_a.step(action)
    _, _, _, _, info_b = env_b.step(action)
    assert info_a["trades"] == info_b["trades"]
    np.testing.assert_array_equal(env_a.holdings, env_b.holdings)
    assert env_a.cash == env_b.cash


# ── 8. Exact metamorphic spread comparison & continuation parity ─────────


@settings(max_examples=80, deadline=None)
@given(
    price=st.floats(min_value=10.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    extra_spread=st.floats(min_value=0.001, max_value=0.02, allow_nan=False, allow_infinity=False),
)
def test_metamorphic_spread_nav_delta_equals_exact_half_spread_cost(
    price: float, extra_spread: float
) -> None:
    """With identical nonzero fills at flat open=close prices, adding a flat
    spread reduces NAV by the exact half-spread notional cost."""
    flat_prices = np.full((3, 2), price, dtype=np.float64)
    cfg = _make_panel_config(flat_prices)
    action = np.array([-20.0, 2.0, 2.0], dtype=np.float32)

    low_env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=500_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline([SpreadHaircut(np.zeros_like(flat_prices), spread_floor=0.0)]),
        cost_buffer_pct=0.05,
    )
    high_env = PortfolioOptimizationImpactEnv(
        cfg,
        initial_amount=500_000.0,
        max_trade_volume_pct=1.0,
        impact_model=BaselineImpactModel(basis_points=0),
        friction_pipeline=FrictionPipeline(
            [SpreadHaircut(np.full_like(flat_prices, extra_spread), spread_floor=extra_spread)]
        ),
        cost_buffer_pct=0.05,
    )
    low_env.reset()
    high_env.reset()
    _, _, _, _, info_lo = low_env.step(action)
    _, _, _, _, info_hi = high_env.step(action)

    # Identical nonzero fills under 5% cost buffer (max half-spread is 1%)
    np.testing.assert_array_equal(low_env.holdings, high_env.holdings)
    traded_notional = float(info_hi["total_buy_value"] + info_hi["total_sell_value"])
    assert traded_notional > 0.0
    expected_delta = traded_notional * (extra_spread / 2.0)
    assert info_hi["friction"]["spread_cost"] == pytest.approx(expected_delta, rel=1e-12, abs=1e-9)
    assert low_env.total_asset - high_env.total_asset == pytest.approx(
        expected_delta, rel=1e-9, abs=1e-6
    )


@settings(max_examples=35, deadline=None)
@given(
    close=hnp.arrays(
        np.float64,
        shape=(8, 2),
        elements=st.floats(min_value=10.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    ),
    dividends=hnp.arrays(
        np.float64,
        shape=(8, 2),
        elements=st.one_of(
            st.just(0.0),
            st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        ),
    ),
    actions=hnp.arrays(
        np.float32,
        shape=(7, 3),
        elements=st.floats(min_value=-6.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    ),
    split=st.integers(min_value=1, max_value=5),
)
def test_checkpoint_and_resume_matches_unbroken_episode_stateless_impact(
    close: np.ndarray, dividends: np.ndarray, actions: np.ndarray, split: int
) -> None:
    """Splitting an episode at an arbitrary bar via get_portfolio_state() +
    get_friction_state() (with nonzero initial holdings, dividends, and
    in-transit settlement cash) must match an unbroken episode on cash,
    holdings, serialized queue, tagged dividend cash, rewards, and fills.

    Scope: stateless impact model (BaselineImpactModel); permanent-impact
    transfer is not part of get_portfolio_state()/get_friction_state().
    """
    cfg = _make_panel_config(close, dividend=dividends, start_date="2024-05-23")
    profile = {
        "level": "F3_baseline_impact",
        "cost_buffer_pct": 0.02,
        "impact_model": {"name": "baseline", "basis_points": 5.0},
        "max_trade_volume_pct": 1.0,
        "layers": [
            {"name": "execution_timing"},
            {"name": "fees", "params": {"commission_bps": 25.0}},
            {"name": "spread", "params": {"spread_floor": 0.001, "flat_spread": 0.0012}},
            {"name": "settlement", "params": {"cycle_days": 2}},
            {"name": "board_lots"},
        ],
    }
    env_settings = {
        "market": "pse",
        "environment": {"initial_amount": 500_000.0},
        "friction": profile,
    }
    init_state = {
        "cash": 300_000.0,
        "holdings": np.array([100.0, 200.0]),
        "dividend_reinvestment_cash": 1_500.0,
    }

    def _build(panel_cfg: dict, portfolio_state: dict) -> PortfolioOptimizationImpactEnv:
        pipe = build_portfolio_env(panel_cfg, env_settings, seed=0).friction_pipeline
        env = PortfolioOptimizationImpactEnv(
            config=panel_cfg,
            initial_amount=500_000.0,
            max_trade_volume_pct=1.0,
            impact_model=BaselineImpactModel(basis_points=5.0),
            initial_portfolio_state=portfolio_state,
            friction_pipeline=pipe,
            cost_buffer_pct=0.02,
        )
        env.reset(seed=0)
        return env

    full_env = _build(cfg, copy.deepcopy(init_state))
    part_env = _build(cfg, copy.deepcopy(init_state))

    for idx, action in enumerate(actions):
        obs_full, rew_full, term_full, _, info_full = full_env.step(action)
        if idx < split:
            part_env.step(action)
            if idx == split - 1:
                p_state = part_env.get_portfolio_state()
                f_state = part_env.get_friction_state()
                sub_cfg = _slice_panel_config(cfg, split)
                resumed = _build(sub_cfg, p_state)
                resumed.set_friction_state(f_state)
                assert resumed.get_friction_state() == full_env.get_friction_state()
                assert resumed._dividend_reinvestment_cash == pytest.approx(
                    full_env._dividend_reinvestment_cash, abs=1e-9
                )
                part_env = resumed
        else:
            obs_part, rew_part, term_part, _, info_part = part_env.step(action)
            assert part_env.cash == pytest.approx(full_env.cash, abs=1e-7)
            np.testing.assert_array_equal(part_env.holdings, full_env.holdings)
            assert part_env.get_friction_state() == full_env.get_friction_state()
            assert part_env._dividend_reinvestment_cash == pytest.approx(
                full_env._dividend_reinvestment_cash, abs=1e-7
            )
            assert rew_part == pytest.approx(rew_full, rel=1e-9, abs=1e-9)
            assert term_part == term_full
            assert info_part["trades"] == info_full["trades"]
            # Check price_variation and current_weights slices of observation match
            n = full_env.stock_dim
            np.testing.assert_allclose(obs_part[:n], obs_full[:n], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(
                obs_part[n : n + 1 + n], obs_full[n : n + 1 + n], rtol=1e-6, atol=1e-6
            )


# ── 9. Full-stack stateful machine with independent oracles ──────────────


class FrictionEnvStateMachine(RuleBasedStateMachine):
    """Stateful bounded property-based fuzzing of PortfolioOptimizationImpactEnv
    across packaged F0-F3 profiles with independent cash/holdings/NAV/reward/
    chronology/settlement ledgers.
    """

    def __init__(self) -> None:
        super().__init__()
        self.env: PortfolioOptimizationImpactEnv | None = None
        self.cfg: Dict[str, Any] = {}
        self.profile_name: str = ""
        self.market: str = ""
        self.terminated: bool = False
        self.uses_next_open: bool = False
        self.has_settlement: bool = False
        self.has_board_lots: bool = False
        self.has_adv_cap: bool = False
        self.adv_max_pov: float = 1.0
        self.unit_share_factors: bool = True
        self.outage_dates: set[pd.Timestamp] = set()
        # Independent shadow settlement ledger: list of (settle_date, net_amount)
        self.expected_pending: List[Tuple[pd.Timestamp, float]] = []
        self.settlement_cycle: int = 2
        self.settlement_t1: pd.Timestamp | None = None

    @initialize(
        market_profile=st.sampled_from(
            [
                ("nyse", "F0_bare"),
                ("nyse", "F1_basic_nyse"),
                ("nyse", "F2_liquidity_nyse"),
                ("nyse", "F3_structural_nyse"),
                ("pse", "F1_basic_pse"),
                ("pse", "F2_liquidity_pse"),
                ("pse", "F3_structural_pse"),
            ]
        ),
        initial_amount=st.floats(min_value=50_000.0, max_value=5_000_000.0),
        close=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.floats(
                min_value=5.0, max_value=500.0, allow_nan=False, allow_infinity=False
            ),
        ),
        open_mult=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.floats(
                min_value=0.92, max_value=1.08, allow_nan=False, allow_infinity=False
            ),
        ),
        volume=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.floats(
                min_value=1_000.0, max_value=500_000.0, allow_nan=False, allow_infinity=False
            ),
        ),
        adv20=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.floats(
                min_value=1_000.0, max_value=500_000.0, allow_nan=False, allow_infinity=False
            ),
        ),
        volatility=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.floats(
                min_value=0.005, max_value=0.05, allow_nan=False, allow_infinity=False
            ),
        ),
        dividends=hnp.arrays(
            np.float64,
            shape=(10, 2),
            elements=st.one_of(
                st.just(0.0),
                st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            ),
        ),
        use_fractional_factors=st.booleans(),
        include_outage=st.booleans(),
    )
    def init_env(
        self,
        market_profile: tuple[str, str],
        initial_amount: float,
        close: np.ndarray,
        open_mult: np.ndarray,
        volume: np.ndarray,
        adv20: np.ndarray,
        volatility: np.ndarray,
        dividends: np.ndarray,
        use_fractional_factors: bool,
        include_outage: bool,
    ) -> None:
        self.market, self.profile_name = market_profile
        open_ = close * open_mult
        if use_fractional_factors:
            share_factors = np.full_like(close, 1.05)
            self.unit_share_factors = False
        else:
            share_factors = np.ones_like(close)
            self.unit_share_factors = True

        self.cfg = _make_panel_config(
            close,
            open_=open_,
            volume=volume,
            adv20=adv20,
            volatility=volatility,
            dividend=dividends,
            share_factor=share_factors,
            start_date="2024-05-23",  # crosses NYSE T+2 -> T+1 on 2024-05-28
        )
        profile = copy.deepcopy(load_profile(self.profile_name))
        self.outage_dates = set()
        if include_outage and self.market == "pse" and profile.get("layers"):
            outage_date = pd.Timestamp(self.cfg["date_list"][3]).normalize()
            self.outage_dates.add(outage_date)
            profile["layers"] = [
                {
                    "name": "outages",
                    "params": {
                        "outages": [
                            {
                                "date": str(outage_date.date()),
                                "nature": "full_day_cancellation",
                            }
                        ]
                    },
                }
            ] + list(profile["layers"])

        self.env = build_portfolio_env(
            self.cfg,
            {
                "market": self.market,
                "environment": {"initial_amount": initial_amount},
                "friction": profile,
            },
            seed=0,
        )
        self.terminated = False

        # Derive expected behavior from declared profile, not from env helpers
        declared_layers = {spec["name"]: spec.get("params", {}) for spec in profile.get("layers", [])}
        self.uses_next_open = "execution_timing" in declared_layers
        self.has_settlement = "settlement" in declared_layers
        self.has_board_lots = "board_lots" in declared_layers
        self.has_adv_cap = "adv_cap" in declared_layers
        self.adv_max_pov = float(declared_layers.get("adv_cap", {}).get("max_pov", 1.0))

        self.expected_pending = []
        s_params = declared_layers.get("settlement", {})
        self.settlement_cycle = int(s_params.get("cycle_days", 2))
        t1_str = s_params.get("t1_effective_date")
        self.settlement_t1 = pd.Timestamp(t1_str).normalize() if t1_str else None

    def _expected_settle_date(self, exec_idx: int) -> pd.Timestamp:
        # Extend calendar explicitly beyond the episode so every settlement date
        # is resolved from calendar positions rather than repeating BDay fallback.
        base_dates = pd.DatetimeIndex(self.cfg["date_list"]).normalize()
        ext_dates = pd.date_range(base_dates[0], periods=len(base_dates) + 5, freq="B")
        today = base_dates[exec_idx]
        cycle = 1 if (self.settlement_t1 is not None and today >= self.settlement_t1) else self.settlement_cycle
        return ext_dates[exec_idx + cycle]

    def _execute_and_check(
        self,
        action: np.ndarray,
        *,
        rebalance: bool,
        reinvest_dividends: bool,
    ) -> None:
        assert self.env is not None
        prev_cash = float(self.env._cash_balance)
        prev_nav = float(self.env.total_asset)
        prev_holdings = self.env.holdings.copy()
        prev_time = self.env.time

        obs, reward, terminated, truncated, info = self.env.step(
            action,
            rebalance=rebalance,
            reinvest_dividends=reinvest_dividends,
        )
        self.terminated = terminated
        assert terminated == (prev_time + 1 >= self.cfg["price_array"].shape[0] - 1)
        assert not truncated
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)

        friction = info["friction"]
        trades = info["trades"]

        # 1. Independent chronology from declared profile
        val_idx = prev_time + 1
        exec_idx = prev_time + 1 if self.uses_next_open else prev_time
        assert info["decision_date"] == self.cfg["date_list"][prev_time]
        assert info["execution_date"] == self.cfg["date_list"][exec_idx]
        assert info["valuation_date"] == self.cfg["date_list"][val_idx]

        # 2. Independent holdings & fill-notional reconciliation
        signed_delta = np.zeros(self.env.stock_dim, dtype=np.int64)
        recomputed_buy = 0.0
        recomputed_sell = 0.0
        recomputed_impact = 0.0
        for tr in trades:
            i = int(tr["stock_idx"])
            q = int(tr["signed_shares"])
            p = float(tr["price"])
            signed_delta[i] += q
            assert tr["shares"] == abs(q)
            assert tr["notional"] == pytest.approx(abs(q) * p, rel=1e-12, abs=1e-9)
            if q > 0:
                recomputed_buy += q * p
            else:
                recomputed_sell += (-q) * p
            recomputed_impact += float(tr["impact_cost"])

        np.testing.assert_array_equal(self.env.holdings, prev_holdings + signed_delta)
        assert np.all(self.env.holdings >= 0)
        assert float(info["total_buy_value"]) == pytest.approx(recomputed_buy, rel=1e-12, abs=1e-7)
        assert float(info["total_sell_value"]) == pytest.approx(recomputed_sell, rel=1e-12, abs=1e-7)
        assert float(info["cost"]) == pytest.approx(recomputed_impact, rel=1e-12, abs=1e-7)

        # 3. Independent dividend chronology check
        div_rates = self.cfg["dividend_array"][val_idx]
        expected_div = float(
            np.dot(prev_holdings if exec_idx == val_idx else self.env.holdings, div_rates)
        )
        assert float(info["dividend_income"]) == pytest.approx(expected_div, rel=1e-12, abs=1e-9)

        # 4. Tight step-level cash conservation (no shortfall under bounded volatility [0.5%, 5%])
        fees = float(friction.get("fees_explicit", 0.0))
        spread_cost = float(friction.get("spread_cost", 0.0))
        shortfall = float(friction.get("cash_shortfall", 0.0))
        assert shortfall == 0.0, (
            f"Unexpected cash shortfall={shortfall} under bounded volatility on {self.profile_name}"
        )
        expected_cash = (
            prev_cash
            + expected_div
            + recomputed_sell
            - recomputed_buy
            - recomputed_impact
            - fees
            - spread_cost
        )
        assert self.env.cash == pytest.approx(expected_cash, rel=1e-11, abs=1e-6)

        # 5. Independent implementation-shortfall NAV, individual weights, and log reward
        # Note: PortfolioOptimizationImpactEnv stores price_array as float32 (env.py:93).
        base_close = self.cfg["price_array"][val_idx].astype(np.float32)
        expected_nav = float(self.env.cash + np.dot(self.env.holdings, base_close))
        assert self.env.total_asset == pytest.approx(expected_nav, rel=1e-11, abs=1e-6)

        w = np.asarray(info["realized_weights"], dtype=np.float64)
        expected_w = np.empty(1 + self.env.stock_dim, dtype=np.float64)
        expected_w[0] = self.env.cash / expected_nav
        expected_w[1:] = (self.env.holdings * base_close) / expected_nav
        np.testing.assert_allclose(w, expected_w, rtol=1e-5, atol=1e-6)
        assert w.sum() == pytest.approx(1.0, abs=1e-5)

        expected_reward = math.log(max(expected_nav / prev_nav, 1e-8)) * self.env._reward_scaling
        assert reward == pytest.approx(expected_reward, rel=1e-7, abs=1e-7)

        # 6. Independent volume, ADV cap, outage, and board-lot constraints
        exec_date = pd.Timestamp(self.cfg["date_list"][exec_idx]).normalize()
        vol_bar = self.cfg["volume_array"][exec_idx]
        adv_bar = self.cfg["adv20_array"][exec_idx]
        quoted_bar = (
            self.cfg["quote_open_array"][exec_idx]
            if self.uses_next_open
            else self.cfg["quote_price_array"][exec_idx]
        )

        if exec_date in self.outage_dates:
            assert trades == []

        for tr in trades:
            i = int(tr["stock_idx"])
            qty = abs(int(tr["signed_shares"]))
            assert qty <= int(vol_bar[i] * self.env._max_trade_volume_pct)
            if self.has_adv_cap:
                assert qty <= int(adv_bar[i] * self.adv_max_pov)
            if self.has_board_lots:
                lot = _independent_lot_for_price(float(quoted_bar[i]))
                if self.unit_share_factors:
                    assert qty % lot == 0
                else:
                    # Verify exact membership in the floored fractional-lot panel lattice
                    sf = float(self.cfg["share_factor_array"][exec_idx, i])
                    num, den = Decimal(str(sf)).as_integer_ratio()
                    lot_num = lot * num
                    if lot_num > den:
                        k = (qty * den) // lot_num
                        assert ((k * lot_num) // den == qty) or (((k + 1) * lot_num) // den == qty)

        # 7. Independent shadow settlement ledger & v0.2.0 settled-cash invariants
        if self.has_settlement:
            self.expected_pending = [(sd, amt) for sd, amt in self.expected_pending if sd > exec_date]
            expected_in_transit_pre = sum(amt for _, amt in self.expected_pending)
            pre_trade_cash = prev_cash + (expected_div if exec_idx == val_idx else 0.0)
            expected_settled = pre_trade_cash - expected_in_transit_pre

            assert float(friction["settled_cash"]) == pytest.approx(
                expected_settled, rel=1e-9, abs=1e-5
            )
            assert recomputed_buy <= max(0.0, expected_settled) + 1e-3

            sell_side_costs = float(friction.get("sell_side_costs", 0.0))
            net_sell = max(0.0, recomputed_sell - sell_side_costs)
            if net_sell > 0.0:
                self.expected_pending.append((self._expected_settle_date(exec_idx), net_sell))
            expected_in_transit_post = sum(amt for _, amt in self.expected_pending)
            assert float(friction["in_transit_cash"]) == pytest.approx(
                expected_in_transit_post, rel=1e-9, abs=1e-5
            )
            # MF-FV-03 fixed in v0.2.0: post-execution cash always covers in-transit proceeds
            assert self.env.cash >= expected_in_transit_post - 1e-5
            # Compare actual serialized pending queue entries against independent ledger
            actual_entries = sorted(
                (pd.Timestamp(p["settle_date"]).normalize(), float(p["amount"]))
                for p in self.env.get_friction_state().get("settlement", {}).get("pending", [])
            )
            expected_entries = sorted(self.expected_pending)
            assert len(actual_entries) == len(expected_entries)
            for (ad, aa), (ed, ea) in zip(actual_entries, expected_entries):
                assert ad == ed
                assert aa == pytest.approx(ea, rel=1e-9, abs=1e-5)

        # 8. MF-FV-07 + H4 fixed in v0.2.0: dividend tag never exceeds settled cash
        in_transit_now = float(friction.get("in_transit_cash", 0.0)) if self.has_settlement else 0.0
        assert self.env._dividend_reinvestment_cash <= max(0.0, self.env.cash - in_transit_now) + 1e-5

        # 8. Mode-specific invariants
        if not rebalance and not reinvest_dividends:
            assert trades == []
        if reinvest_dividends:
            assert all(int(tr["signed_shares"]) > 0 for tr in trades)
            assert info["dividend_reinvestment_spent"] <= info["dividend_reinvestment_budget"] + 1e-6

    @precondition(lambda self: self.env is not None and not self.terminated)
    @rule(
        logits=hnp.arrays(
            np.float32,
            shape=(3,),
            elements=st.floats(min_value=-8.0, max_value=8.0, allow_nan=False, allow_infinity=False),
        )
    )
    def step_rebalance(self, logits: np.ndarray) -> None:
        self._execute_and_check(logits, rebalance=True, reinvest_dividends=False)

    @precondition(lambda self: self.env is not None and not self.terminated)
    @rule()
    def step_hold(self) -> None:
        self._execute_and_check(
            np.zeros(3, dtype=np.float32), rebalance=False, reinvest_dividends=False
        )

    @precondition(lambda self: self.env is not None and not self.terminated)
    @rule()
    def step_reinvest_dividends(self) -> None:
        self._execute_and_check(
            np.zeros(3, dtype=np.float32), rebalance=False, reinvest_dividends=True
        )

    @precondition(lambda self: self.env is not None and self.terminated)
    @rule()
    def reset_after_termination(self) -> None:
        """Exercise episode termination and verify reset() cleanly clears all state."""
        assert self.env is not None
        obs, _ = self.env.reset(seed=0)
        assert np.all(np.isfinite(obs))
        assert self.env.time == 0
        assert self.env.cash == pytest.approx(self.env._initial_amount, abs=1e-9)
        np.testing.assert_array_equal(self.env.holdings, np.zeros(self.env.stock_dim))
        assert self.env.get_friction_state() == (
            {"settlement": {"pending": []}} if self.has_settlement else {}
        )
        self.expected_pending = []
        self.terminated = False

    @invariant()
    def always_valid_portfolio(self) -> None:
        if self.env is None:
            return
        assert self.env.cash >= 0.0
        assert np.all(self.env.holdings >= 0)
        assert np.isfinite(self.env.total_asset) and self.env.total_asset >= 0.0


TestFrictionEnvStateMachine = FrictionEnvStateMachine.TestCase
TestFrictionEnvStateMachine.settings = settings(
    max_examples=35, stateful_step_count=15, deadline=None
)
