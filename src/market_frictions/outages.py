"""Reduce executable trade sizes on dates in a user-supplied calendar.

The layer interprets the event type to determine how much trading survives:

* ``full_day_cancellation`` — *all* trades blocked.
* ``mid_session_halt`` / ``opening_delay`` / ``pre_open_delay`` —
  trades scaled by the fraction of the session that survived
  (``(session_minutes - duration) / session_minutes``).

The registry provides this layer for PSE configurations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np
import pandas as pd
import yaml

from .pipeline import FrictionLayer, TradeContext

DEFAULT_SESSION_MINUTES = 330


def _read_outage_calendar(path: Union[str, Path]) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data is None:
        return []
    if not isinstance(data, dict):
        raise ValueError(f"Outage calendar {path} must contain a mapping")

    outages = data.get("outages")
    if outages is None:
        return []
    if not isinstance(outages, list):
        raise ValueError(f"Outage calendar {path} must contain a list under 'outages'")

    for index, entry in enumerate(outages, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Outage calendar {path} entry {index} must contain a mapping")
        try:
            date = pd.Timestamp(entry.get("date"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Outage calendar {path} entry {index} has an invalid date") from exc
        if pd.isna(date):
            raise ValueError(f"Outage calendar {path} entry {index} has an invalid date")
    return outages


class OutageFilter(FrictionLayer):
    name = "outages"

    def __init__(
        self,
        outages: Iterable[Dict],
        session_minutes: int = DEFAULT_SESSION_MINUTES,
        block_full_day_only: bool = False,
    ) -> None:
        if (
            isinstance(session_minutes, (bool, np.bool_))
            or not isinstance(session_minutes, (int, np.integer))
            or int(session_minutes) <= 0
        ):
            raise ValueError(
                f"session_minutes must be a strictly positive integer; got {session_minutes!r}"
            )
        self.session_minutes = int(session_minutes)
        self.block_full_day_only = bool(block_full_day_only)
        self._by_date: Dict[pd.Timestamp, Dict] = {}
        for entry in outages:
            ts = pd.Timestamp(entry["date"])
            if pd.isna(ts):
                raise ValueError(f"Outage entry has an invalid date: {entry.get('date')!r}")
            normalized_entry = dict(entry)
            if "duration_minutes" in normalized_entry:
                raw_dur = normalized_entry["duration_minutes"]
                if raw_dur is None:
                    if normalized_entry.get("nature") != "full_day_cancellation":
                        raise ValueError(
                            "Outage duration_minutes cannot be null for partial halts/delays"
                        )
                elif isinstance(raw_dur, (bool, np.bool_)):
                    raise ValueError(
                        f"Outage duration_minutes must be numeric, not bool; got {raw_dur!r}"
                    )
                else:
                    try:
                        dur = float(raw_dur)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Outage duration_minutes must be numeric; got {raw_dur!r}"
                        ) from exc
                    if not np.isfinite(dur) or dur < 0.0:
                        raise ValueError(
                            f"Outage duration_minutes must be finite and non-negative; got {raw_dur!r}"
                        )
                    normalized_entry["duration_minutes"] = dur
            self._by_date[ts.normalize()] = normalized_entry

    @classmethod
    def from_yaml(cls, path: Union[str, Path], **kwargs) -> "OutageFilter":
        """Load a calendar file, interpreting relative paths from the working directory."""
        return cls(outages=_read_outage_calendar(path), **kwargs)

    def _scale_for(self, entry: Dict) -> float:
        nature = entry.get("nature", "")
        if nature == "full_day_cancellation":
            return 0.0
        if self.block_full_day_only:
            return 1.0
        raw_dur = entry.get("duration_minutes", 0.0)
        if raw_dur is None or isinstance(raw_dur, (bool, np.bool_)):
            raise ValueError(
                f"Outage duration_minutes must be finite and non-negative; got {raw_dur!r}"
            )
        dur = float(raw_dur)
        if not np.isfinite(dur) or dur < 0.0:
            raise ValueError(
                f"Outage duration_minutes must be finite and non-negative; got {raw_dur!r}"
            )
        surviving = min(float(self.session_minutes), max(0.0, self.session_minutes - dur))
        return surviving / self.session_minutes

    def before_trade(self, ctx: TradeContext) -> TradeContext:
        date = pd.Timestamp(ctx.date).normalize()
        entry = self._by_date.get(date)
        if entry is None:
            return ctx
        scale = self._scale_for(entry)
        # The env has already selected the execution price for this date
        # (next open when the execution-timing layer is active). Outages are
        # therefore modeled as a share-quantity constraint: full-day synthetic
        # rows carry forward prices and scale to zero; partial halts keep the
        # real daily prices but reduce executable size.
        original = ctx.trades.copy()
        scaled = (ctx.trades.astype(np.float64) * scale).astype(ctx.trades.dtype)
        blocked = original - scaled
        ctx.trades = scaled
        ctx.diagnostics.add_array("blocked_by_outage", np.abs(blocked))
        ctx.diagnostics["outage_scale"] = scale
        ctx.diagnostics["outage_nature"] = entry.get("nature")
        return ctx
