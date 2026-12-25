"""Cash settlement lag (NYSE T+2 → T+1 since 2024; PSE T+2 → T+2).

We don't change how the env tracks cash (single ``_cash_balance``).
Instead the layer maintains a side-account of in-transit sell proceeds
and only lets *buys* draw on ``settled_cash = cash − in_transit_total``.
Buys that would exceed settled cash are scaled down proportionally;
the deficit is reported as ``blocked_by_cash``.

NYSE's settlement cycle compressed from T+2 to T+1 on 2024-05-28; that
boundary is a constructor argument (``t1_effective_date``) so the
NYSE config can flip behaviour mid-sample without code changes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence

import numpy as np
import pandas as pd

from .pipeline import FrictionLayer, TradeContext


@dataclass
class _Pending:
    settle_date: pd.Timestamp
    amount: float
    trade_date: Optional[pd.Timestamp] = None
    provisional: bool = False
    remaining_sessions: Optional[int] = None
    provisional_after: Optional[pd.Timestamp] = None


class SettlementLag(FrictionLayer):
    name = "settlement"

    def __init__(
        self,
        cycle_days: int = 2,
        t1_effective_date: Optional[str] = None,
        trading_dates: Optional[Sequence] = None,
    ) -> None:
        if (
            isinstance(cycle_days, (bool, np.bool_))
            or not isinstance(cycle_days, (int, np.integer))
            or int(cycle_days) < 1
        ):
            raise ValueError(f"cycle_days must be an integer >= 1; got {cycle_days!r}")
        self.default_cycle = int(cycle_days)
        if t1_effective_date:
            t1_ts = pd.Timestamp(t1_effective_date)
            if pd.isna(t1_ts):
                raise ValueError(f"t1_effective_date is invalid: {t1_effective_date!r}")
            self._t1_effective = t1_ts.normalize()
        else:
            self._t1_effective = None
        self._queue: Deque[_Pending] = deque()
        self._trading_dates = None
        if trading_dates is not None:
            dates = pd.to_datetime(list(trading_dates)).normalize()
            if pd.isna(dates).any():
                raise ValueError("trading_dates must not contain missing/NaT dates")
            self._trading_dates = pd.DatetimeIndex(sorted(pd.unique(dates)))

    def reset(self) -> None:
        self._queue.clear()

    def get_state(self) -> dict:
        return {
            "pending": [
                {
                    "settle_date": p.settle_date.isoformat(),
                    "amount": p.amount,
                    **(
                        {"trade_date": p.trade_date.isoformat()}
                        if p.trade_date is not None
                        else {}
                    ),
                    **({"provisional": True} if p.provisional else {}),
                    **(
                        {"remaining_sessions": int(p.remaining_sessions)}
                        if p.provisional and p.remaining_sessions is not None
                        else {}
                    ),
                    **(
                        {"provisional_after": p.provisional_after.isoformat()}
                        if p.provisional and p.provisional_after is not None
                        else {}
                    ),
                }
                for p in self._queue
            ]
        }

    def set_state(self, state: dict) -> None:
        self._queue.clear()
        for item in state.get("pending", []):
            settle_date = pd.Timestamp(item["settle_date"]).normalize()
            trade_date = (
                pd.Timestamp(item["trade_date"]).normalize()
                if item.get("trade_date") is not None
                else None
            )
            provisional = bool(item.get("provisional", False))
            remaining_sessions = (
                int(item["remaining_sessions"])
                if item.get("remaining_sessions") is not None
                else None
            )
            provisional_after = (
                pd.Timestamp(item["provisional_after"]).normalize()
                if item.get("provisional_after") is not None
                else trade_date
            )
            if (
                provisional
                and provisional_after is not None
                and self._trading_dates is not None
                and len(self._trading_dates) > 0
                and self._trading_dates[-1] > provisional_after
            ):
                sessions_needed = (
                    remaining_sessions
                    if remaining_sessions is not None
                    else self._cycle_for(trade_date or provisional_after)
                )
                (
                    settle_date,
                    provisional,
                    remaining_sessions,
                    provisional_after,
                ) = self._advance_sessions(provisional_after, sessions_needed)
            self._queue.append(
                _Pending(
                    settle_date=settle_date,
                    amount=float(item["amount"]),
                    trade_date=trade_date,
                    provisional=provisional,
                    remaining_sessions=remaining_sessions if provisional else None,
                    provisional_after=provisional_after if provisional else None,
                )
            )

    def _cycle_for(self, date: pd.Timestamp) -> int:
        if self._t1_effective is not None and date >= self._t1_effective:
            return 1
        return self.default_cycle

    def _mature(self, today: pd.Timestamp) -> float:
        matured = 0.0
        remaining: Deque[_Pending] = deque()
        for item in self._queue:
            if item.settle_date <= today:
                matured += item.amount
            else:
                remaining.append(item)
        self._queue = remaining
        return matured

    def _in_transit_total(self) -> float:
        return float(sum(p.amount for p in self._queue))

    def _advance_sessions(
        self, after_date: pd.Timestamp, sessions_needed: int
    ) -> tuple[pd.Timestamp, bool, Optional[int], Optional[pd.Timestamp]]:
        """Advance ``sessions_needed`` trading sessions strictly after ``after_date``.

        Returns ``(settle_date, provisional, remaining_sessions, provisional_after)``.
        When the calendar runs out before all sessions elapse, records the exact
        number of remaining sessions and anchor date so continuation panels with
        exchange holidays resolve identically to uninterrupted runs.
        """
        if self._trading_dates is not None and len(self._trading_dates) > 0:
            next_pos = int(self._trading_dates.searchsorted(after_date, side="right"))
            target = next_pos + sessions_needed - 1
            if target < len(self._trading_dates):
                return self._trading_dates[target], False, None, None
            elapsed = len(self._trading_dates) - next_pos
            remaining = sessions_needed - elapsed
            anchor = max(after_date, self._trading_dates[-1])
            return anchor + pd.offsets.BDay(remaining), True, remaining, anchor
        return after_date + pd.offsets.BDay(sessions_needed), True, sessions_needed, after_date

    def _resolve_settle_date(
        self, today: pd.Timestamp
    ) -> tuple[pd.Timestamp, bool, Optional[int], Optional[pd.Timestamp]]:
        return self._advance_sessions(today, self._cycle_for(today))

    def _settle_date(self, today: pd.Timestamp) -> pd.Timestamp:
        settle_date, _, _, _ = self._resolve_settle_date(today)
        return settle_date

    def before_trade(self, ctx: TradeContext) -> TradeContext:
        today = pd.Timestamp(ctx.date).normalize()
        self._mature(today)
        settled = ctx.cash - self._in_transit_total()

        # Compute notional value of *buys only*. If they exceed settled cash, scale down.
        prices = np.asarray(ctx.prices, dtype=np.float64)
        trades = np.asarray(ctx.trades, dtype=np.int64)
        buy_mask = trades > 0
        buy_notional = float((trades[buy_mask] * prices[buy_mask]).sum())

        scale = 1.0
        blocked = np.zeros_like(trades)
        if buy_notional > settled and buy_notional > 0:
            scale = max(0.0, settled / buy_notional)
            scaled_buys = (trades[buy_mask].astype(np.float64) * scale).astype(np.int64)
            blocked[buy_mask] = trades[buy_mask] - scaled_buys
            new_trades = trades.copy()
            new_trades[buy_mask] = scaled_buys
            ctx.trades = new_trades.astype(ctx.trades.dtype, copy=False)

        ctx.diagnostics["settled_cash"] = settled
        ctx.diagnostics["in_transit_cash"] = self._in_transit_total()
        ctx.diagnostics.add_array("blocked_by_cash", blocked)
        ctx.diagnostics["settlement_scale"] = scale
        return ctx

    def after_trade(self, ctx: TradeContext) -> TradeContext:
        # Queue NET sell proceeds for delayed settlement.
        #
        # The amount that will actually mature into spendable cash is
        # gross sell proceeds minus the fees and spread costs the
        # broker/clearer takes out of those sells.  The fee/spread
        # layers (which must run earlier in the pipeline order) accumulate
        # their sell-side share into ctx.diagnostics["sell_side_costs"].
        # We subtract that here so subsequent steps see an in-transit
        # balance the agent can actually count on.
        today = pd.Timestamp(ctx.date).normalize()
        prices = np.asarray(ctx.prices, dtype=np.float64)
        trades = np.asarray(ctx.trades, dtype=np.int64)
        gross = float(np.where(trades < 0, -trades * prices, 0.0).sum())
        sell_side_costs = float(ctx.diagnostics.get("sell_side_costs", 0.0))
        net = max(0.0, gross - sell_side_costs)
        if net > 0:
            settle_date, provisional, remaining, prov_after = self._resolve_settle_date(today)
            self._queue.append(
                _Pending(
                    settle_date=settle_date,
                    amount=net,
                    trade_date=today,
                    provisional=provisional,
                    remaining_sessions=remaining,
                    provisional_after=prov_after,
                )
            )
        # Update the in_transit_cash diagnostic to reflect the new queue
        ctx.diagnostics["in_transit_cash"] = self._in_transit_total()
        return ctx
