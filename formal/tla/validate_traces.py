"""Python-to-TLA+ trace validator for ``market-frictions``.

Runs real ``PortfolioOptimizationImpactEnv`` trajectories alongside declared
panel arrays and friction profiles, exports each step using safe 32-bit
fixed-point scaling (with preflight overflow checks), and invokes TLC
(``tlc2.TLC``) inside an isolated temporary directory.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from market_frictions.env import PortfolioOptimizationImpactEnv
from market_frictions.fees import NyseFeeSchedule, PseFeeSchedule
from market_frictions.settlement import SettlementLag

TLC_SAFE_INT_LIMIT = 1_000_000_000  # < 2^30 (headroom below signed 32-bit max 2^31-1)
DEFAULT_TOL_UNITS = 5
DEFAULT_TLC_TIMEOUT_SEC = 60

TLA_DIR = Path(__file__).resolve().parent
DEFAULT_TLA2TOOLS_CANDIDATES = (
    Path.home() / ".local" / "share" / "tla2tools" / "tla2tools.jar",
    Path("/usr/local/share/tla2tools/tla2tools.jar"),
    Path("/opt/tla2tools/tla2tools.jar"),
)


@dataclass(frozen=True)
class TlcResult:
    passed: bool
    returncode: int
    violated_invariant: Optional[str]
    deadlock: bool
    distinct_states: int
    stdout: str


def find_tla2tools_jar() -> Optional[Path]:
    env_path = os.environ.get("TLA2TOOLS_JAR")
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None
    for candidate in DEFAULT_TLA2TOOLS_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def tla_runtime_available() -> bool:
    return shutil.which("java") is not None and find_tla2tools_jar() is not None


def _tla_bool(v: bool) -> str:
    return "TRUE" if v else "FALSE"


def _tla_seq(items: Sequence[str]) -> str:
    return "<<" + ", ".join(items) + ">>"


def _tla_pending(entries: Sequence[Dict[str, int]]) -> str:
    return _tla_seq(
        [f"[settle_day |-> {e['settle_day']}, amount |-> {e['amount']}]" for e in entries]
    )


def _require_integral(values: Sequence[float], label: str) -> List[int]:
    out: List[int] = []
    for v in values:
        fv = float(v)
        iv = int(round(fv))
        if not np.isfinite(fv) or abs(fv - iv) > 1e-9:
            raise ValueError(f"Non-integral {label} value {v!r} cannot be exported to integer TLA+ spec")
        out.append(iv)
    return out


def _build_strict_calendar_mapper(date_list: Sequence[Any], tail_bdays: int = 10):
    """Build strict calendar lookup for observed dates and threshold lookup for T1.

    Observed execution, valuation, and settlement dates MUST match an explicit
    member of ``date_list`` or its trailing business-day extension; non-trading
    gap dates (such as holidays) map to ``-999`` so TLC rejects them instead of
    aliasing them onto the next session.
    """
    normalized = [pd.Timestamp(d).normalize() for d in date_list]
    date_to_idx: Dict[pd.Timestamp, int] = {d: i for i, d in enumerate(normalized)}
    last_date = normalized[-1]
    base_tail = len(normalized)
    for k in range(1, tail_bdays + 1):
        date_to_idx[last_date + pd.offsets.BDay(k)] = base_tail + k - 1

    def strict_ord(d: Any) -> int:
        ts = pd.Timestamp(d).normalize()
        if ts in date_to_idx:
            return date_to_idx[ts]
        return -999

    def threshold_ord(d: Any) -> int:
        ts = pd.Timestamp(d).normalize()
        if ts in date_to_idx:
            return date_to_idx[ts]
        return int(sum(1 for x in normalized if x < ts))

    return strict_ord, threshold_ord


def _find_settlement_layer(env: PortfolioOptimizationImpactEnv) -> Optional[SettlementLag]:
    if env.friction_pipeline is None:
        return None
    for layer in env.friction_pipeline.layers:
        if isinstance(layer, SettlementLag):
            return layer
    return None


def _step_lookup(schedule: Sequence[Tuple[str, float]], date: pd.Timestamp) -> float:
    val = schedule[0][1]
    for eff_str, eff_val in schedule:
        if date >= pd.Timestamp(eff_str):
            val = eff_val
        else:
            break
    return val


def _independent_sell_side_costs(
    *,
    market: str,
    friction_profile: Mapping[str, Any],
    signed_delta: Sequence[int],
    exec_prices: Sequence[float],
    exec_date: pd.Timestamp,
    sell_impact_cost: float,
    exec_day: int = 0,
    panel_config: Optional[Mapping[str, Any]] = None,
    uses_next_open: bool = False,
) -> float:
    """Independently derive sell-side costs from declared profile + fills."""
    from market_frictions.spread import corwin_schultz_spread, pse_tick_spread

    layers = friction_profile.get("layers", [])
    total = float(sell_impact_cost)
    for spec in layers:
        name = spec.get("name")
        params = dict(spec.get("params") or {})
        if name == "fees":
            if market == "nyse":
                sched = NyseFeeSchedule(**params)
                sec_r = _step_lookup(sched.sec_fee_schedule, exec_date)
                taf_r = _step_lookup(sched.finra_taf_schedule, exec_date)
                taf_c = _step_lookup(sched.finra_taf_cap_schedule, exec_date)
                for q, p in zip(signed_delta, exec_prices):
                    if q < 0:
                        notional = (-q) * float(p)
                        total += notional * (sched.commission_bps / 10_000.0)
                        total += notional * sec_r
                        total += min((-q) * taf_r, taf_c)
            elif market == "pse":
                sched = PseFeeSchedule(**params)
                stt_r = (
                    sched.stt_post_cmepa
                    if exec_date >= pd.Timestamp(sched.cmepa_effective_date)
                    else sched.stt_pre_cmepa
                )
                for q, p in zip(signed_delta, exec_prices):
                    if q < 0:
                        notional = (-q) * float(p)
                        comm = notional * (sched.commission_bps / 10_000.0)
                        total += (
                            comm
                            + comm * sched.vat_on_commission
                            + notional * sched.sccp_fee_rate
                            + notional * sched.pse_transaction_fee_rate
                            + notional * stt_r
                        )
        elif name == "spread":
            floor = float(params.get("spread_floor", 0.0005))
            flat = params.get("flat_spread")
            tick_mult = params.get("pse_tick_multiplier")
            if flat is not None:
                # registry.py sets spread_floor = flat_spread when flat_spread is supplied
                half_row = np.full(len(signed_delta), float(flat) / 2.0, dtype=np.float64)
            elif tick_mult is not None and panel_config is not None:
                price_basis = params.get("price_basis", "quote_open")
                if price_basis == "quote_open":
                    quote_key = (
                        "quote_open_array"
                        if "quote_open_array" in panel_config
                        else "quote_price_array"
                    )
                else:
                    quote_key = "quote_price_array"
                sp_arr = pse_tick_spread(
                    panel_config[quote_key],
                    tick_multiplier=float(tick_mult),
                    spread_floor=floor,
                )
                half_row = np.maximum(sp_arr[exec_day], floor) / 2.0
            elif panel_config is not None and "high_array" in panel_config and "low_array" in panel_config:
                lag = params.get("lag")
                if lag is None:
                    lag = 1 if uses_next_open else 0
                sp_arr = corwin_schultz_spread(
                    panel_config["high_array"],
                    panel_config["low_array"],
                    spread_floor=floor,
                    lag=int(lag),
                )
                half_row = np.maximum(sp_arr[exec_day], floor) / 2.0
            else:
                half_row = np.zeros(len(signed_delta), dtype=np.float64)
            for idx, (q, p) in enumerate(zip(signed_delta, exec_prices)):
                if q < 0:
                    total += (-q) * float(p) * float(half_row[idx])
    return total


def _select_safe_scaling(raw_records: Sequence[Dict[str, Any]], tol: int) -> Tuple[int, int]:
    """Choose ``(scale, price_mult)`` so every TLC integer and intermediate
    expression stays strictly inside ``[-TLC_SAFE_INT_LIMIT, TLC_SAFE_INT_LIMIT]``.
    """
    candidates = (
        (10_000, 1),
        (1_000, 10),
        (1_000, 1),
        (100, 100),
        (100, 10),
        (100, 1),
        (10, 100),
        (10, 10),
        (10, 1),
        (1, 100),
        (1, 10),
        (1, 1),
    )
    scalar_keys = (
        "cash",
        "buy_notional",
        "sell_notional",
        "impact_cost",
        "fees",
        "spread_cost",
        "sell_side_costs",
        "expected_sell_side_costs",
        "div_income",
        "shortfall",
        "settled_cash_pre",
        "in_transit_post",
        "div_cash",
        "reinvest_spent",
        "reinvest_budget",
        "nav",
    )

    for scale, price_mult in candidates:
        peak = 0
        cum_queued = 0
        for r in raw_records:
            for k in scalar_keys:
                peak = max(peak, abs(int(round(float(r[k]) * scale))))
            for p in r["pending_post"]:
                peak = max(peak, abs(int(round(float(p["amount"]) * scale))))
            # Intermediate cash/conservation sum bound
            step_sum = (
                abs(int(round(float(r["cash"]) * scale)))
                + abs(int(round(float(r["sell_notional"]) * scale)))
                + abs(int(round(float(r["buy_notional"]) * scale)))
                + abs(int(round(float(r["div_income"]) * scale)))
                + tol
            )
            peak = max(peak, step_sum)
            cum_queued += max(0, int(round(float(r["sell_notional"]) * scale)))
            peak = max(peak, cum_queued)

            # Check every DotSub product q * (p * scale * price_mult)
            for q_list, p_list in (
                (r["holdings"], r["base_close_prices"]),
                (r["signed_delta"], r["exec_prices"]),
                (r["holdings"], r["div_rates"]),
            ):
                dot_sum = 0
                for q, p in zip(q_list, p_list):
                    p_sub = int(round(float(p) * scale * price_mult))
                    prod = abs(int(q)) * abs(p_sub)
                    peak = max(peak, abs(p_sub), prod)
                    dot_sum += prod // price_mult
                peak = max(peak, dot_sum)

        if peak < TLC_SAFE_INT_LIMIT:
            return scale, price_mult

    raise ValueError(
        "Trajectory values exceed TLC 32-bit signed integer range even at scale=1, price_mult=1"
    )


def record_env_trace(
    env: PortfolioOptimizationImpactEnv,
    steps: Iterable[Dict[str, Any]],
    *,
    panel_config: Optional[Mapping[str, Any]] = None,
    market: str = "nyse",
    friction_profile: Optional[Mapping[str, Any]] = None,
    uses_next_open: Optional[bool] = None,
    has_settlement: Optional[bool] = None,
    init_cycle: Optional[int] = None,
    t1_effective_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Run ``steps`` on an already-reset ``env`` and return a raw float trace.

    Supplying ``panel_config`` and ``friction_profile`` keeps price, dividend,
    settlement presence, and sell-side cost checks independent of ``env``
    internals.
    """
    steps_list = list(steps)
    date_source = (
        panel_config["date_list"]
        if panel_config is not None and "date_list" in panel_config
        else env.date_list
    )
    strict_ord, threshold_ord = _build_strict_calendar_mapper(date_source)
    settlement_layer = _find_settlement_layer(env)

    # Derive declared profile parameters when provided
    declared_layers = (
        {spec["name"]: dict(spec.get("params") or {}) for spec in friction_profile.get("layers", [])}
        if friction_profile is not None
        else None
    )
    if uses_next_open is None:
        uses_next_open = (
            ("execution_timing" in declared_layers)
            if declared_layers is not None
            else bool(
                env.friction_pipeline is not None
                and env.friction_pipeline.execution_price_source == "open"
            )
        )
    if has_settlement is None:
        has_settlement = (
            ("settlement" in declared_layers)
            if declared_layers is not None
            else (settlement_layer is not None)
        )
    # Fail immediately if declared profile expects settlement but runtime env omitted it
    if has_settlement != (settlement_layer is not None):
        raise AssertionError(
            f"Declared has_settlement={has_settlement} disagrees with runtime pipeline "
            f"(settlement_layer present={settlement_layer is not None})"
        )

    if init_cycle is None:
        if declared_layers is not None and "settlement" in declared_layers:
            init_cycle = int(declared_layers["settlement"].get("cycle_days", 2))
        elif settlement_layer is not None:
            init_cycle = int(settlement_layer.default_cycle)
        else:
            init_cycle = 2

    if t1_effective_date is None:
        if declared_layers is not None and "settlement" in declared_layers:
            t1_effective_date = declared_layers["settlement"].get("t1_effective_date")
        elif settlement_layer is not None and settlement_layer._t1_effective is not None:
            t1_effective_date = str(settlement_layer._t1_effective.date())
    t1_ord = (
        threshold_ord(t1_effective_date)
        if t1_effective_date is not None
        else len(date_source) + 1000
    )

    price_source = (
        np.asarray(panel_config["price_array"], dtype=np.float32)
        if panel_config is not None and "price_array" in panel_config
        else env.price_array
    )
    div_source = (
        np.asarray(panel_config["dividend_array"], dtype=np.float64)
        if panel_config is not None and "dividend_array" in panel_config
        else env.dividend_array
    )

    def snapshot_pending() -> List[Dict[str, Any]]:
        if settlement_layer is None:
            return []
        return [
            {
                "settle_day": strict_ord(p.settle_date),
                "amount": float(p.amount),
            }
            for p in settlement_layer._queue
        ]

    init_holdings = _require_integral(env.holdings, "initial holdings")
    init_pending = snapshot_pending()
    raw_records: List[Dict[str, Any]] = [
        {
            "day": int(env.time),
            "exec_day": -1,
            "val_day": int(env.time),
            "cash": float(env.cash),
            "holdings": init_holdings,
            "signed_delta": [0] * env.stock_dim,
            "exec_prices": [float(p) for p in price_source[env.time]],
            "base_close_prices": [float(p) for p in price_source[env.time]],
            "div_rates": [0.0] * env.stock_dim,
            "buy_notional": 0.0,
            "sell_notional": 0.0,
            "impact_cost": 0.0,
            "fees": 0.0,
            "spread_cost": 0.0,
            "sell_side_costs": 0.0,
            "expected_sell_side_costs": 0.0,
            "div_income": 0.0,
            "shortfall": 0.0,
            "settled_cash_pre": float(env.cash),
            "in_transit_post": sum(p["amount"] for p in init_pending),
            "pending_post": init_pending,
            "div_cash": float(env._dividend_reinvestment_cash),
            "rebalance": False,
            "reinvest_dividends": False,
            "reinvest_spent": 0.0,
            "reinvest_budget": 0.0,
            "nav": float(env.total_asset),
        }
    ]

    for spec in steps_list:
        action = np.asarray(spec["action"], dtype=np.float32)
        rebalance = bool(spec.get("rebalance", True))
        reinvest_dividends = bool(spec.get("reinvest_dividends", False))

        _, _, _, _, info = env.step(
            action,
            rebalance=rebalance,
            reinvest_dividends=reinvest_dividends,
        )
        friction = info["friction"]
        trades = info["trades"]
        signed_delta = [0] * env.stock_dim
        sell_impact = 0.0
        for tr in trades:
            q = _require_integral([tr["signed_shares"]], "trade signed_shares")[0]
            signed_delta[int(tr["stock_idx"])] += q
            if q < 0:
                sell_impact += float(tr["impact_cost"])

        post_holdings = _require_integral(env.holdings, "post-step holdings")
        exec_day = strict_ord(info["execution_date"])
        val_day = strict_ord(info["valuation_date"])
        exec_prices = [float(p) for p in info["execution_prices"]]
        base_close_prices = (
            [float(p) for p in price_source[val_day]]
            if 0 <= val_day < len(price_source)
            else [float(p) for p in info["base_close_prices"]]
        )
        div_rates = (
            [float(d) for d in div_source[val_day]]
            if 0 <= val_day < len(div_source)
            else [0.0] * env.stock_dim
        )

        reported_sell_costs = float(friction.get("sell_side_costs", 0.0))
        if friction_profile is not None:
            expected_sell_costs = _independent_sell_side_costs(
                market=market,
                friction_profile=friction_profile,
                signed_delta=signed_delta,
                exec_prices=exec_prices,
                exec_date=pd.Timestamp(info["execution_date"]).normalize(),
                sell_impact_cost=sell_impact,
                exec_day=exec_day,
                panel_config=panel_config,
                uses_next_open=uses_next_open,
            )
        else:
            expected_sell_costs = reported_sell_costs

        raw_records.append(
            {
                "day": int(env.time),
                "exec_day": int(exec_day),
                "val_day": int(val_day),
                "cash": float(env.cash),
                "holdings": post_holdings,
                "signed_delta": signed_delta,
                "exec_prices": exec_prices,
                "base_close_prices": base_close_prices,
                "div_rates": div_rates,
                "buy_notional": float(info["total_buy_value"]),
                "sell_notional": float(info["total_sell_value"]),
                "impact_cost": float(info["cost"]),
                "fees": float(friction.get("fees_explicit", 0.0)),
                "spread_cost": float(friction.get("spread_cost", 0.0)),
                "sell_side_costs": reported_sell_costs,
                "expected_sell_side_costs": expected_sell_costs,
                "div_income": float(info["dividend_income"]),
                "shortfall": float(friction.get("cash_shortfall", 0.0)),
                "settled_cash_pre": float(friction.get("settled_cash", env.cash)),
                "in_transit_post": float(friction.get("in_transit_cash", 0.0)),
                "pending_post": snapshot_pending(),
                "div_cash": float(env._dividend_reinvestment_cash),
                "rebalance": rebalance,
                "reinvest_dividends": reinvest_dividends,
                "reinvest_spent": float(info["dividend_reinvestment_spent"]),
                "reinvest_budget": float(info["dividend_reinvestment_budget"]),
                "nav": float(env.total_asset),
            }
        )

    return {
        "uses_next_open": bool(uses_next_open),
        "has_settlement": bool(has_settlement),
        "init_cycle": int(init_cycle),
        "t1_ord": int(t1_ord),
        "num_assets": int(env.stock_dim),
        "expected_steps": len(steps_list),
        "records": raw_records,
    }


def _render_trace_data_tla(trace: Dict[str, Any], tol: int = DEFAULT_TOL_UNITS) -> str:
    scale, price_mult = _select_safe_scaling(trace["records"], tol)

    def sc(x: float) -> int:
        return int(round(float(x) * scale))

    def sc_price(x: float) -> int:
        return int(round(float(x) * scale * price_mult))

    rec_strs = []
    for r in trace["records"]:
        pending_scaled = [
            {"settle_day": int(p["settle_day"]), "amount": sc(p["amount"])}
            for p in r["pending_post"]
        ]
        fields = [
            f"day |-> {int(r['day'])}",
            f"exec_day |-> {int(r['exec_day'])}",
            f"val_day |-> {int(r['val_day'])}",
            f"cash |-> {sc(r['cash'])}",
            f"holdings |-> {_tla_seq([str(int(h)) for h in r['holdings']])}",
            f"signed_delta |-> {_tla_seq([str(int(d)) for d in r['signed_delta']])}",
            f"exec_prices |-> {_tla_seq([str(sc_price(p)) for p in r['exec_prices']])}",
            f"base_close_prices |-> {_tla_seq([str(sc_price(p)) for p in r['base_close_prices']])}",
            f"div_rates |-> {_tla_seq([str(sc_price(d)) for d in r['div_rates']])}",
            f"buy_notional |-> {sc(r['buy_notional'])}",
            f"sell_notional |-> {sc(r['sell_notional'])}",
            f"impact_cost |-> {sc(r['impact_cost'])}",
            f"fees |-> {sc(r['fees'])}",
            f"spread_cost |-> {sc(r['spread_cost'])}",
            f"sell_side_costs |-> {sc(r['sell_side_costs'])}",
            f"expected_sell_side_costs |-> {sc(r['expected_sell_side_costs'])}",
            f"div_income |-> {sc(r['div_income'])}",
            f"shortfall |-> {sc(r['shortfall'])}",
            f"settled_cash_pre |-> {sc(r['settled_cash_pre'])}",
            f"in_transit_post |-> {sc(r['in_transit_post'])}",
            f"pending_post |-> {_tla_pending(pending_scaled)}",
            f"div_cash |-> {sc(r['div_cash'])}",
            f"rebalance |-> {_tla_bool(r['rebalance'])}",
            f"reinvest_dividends |-> {_tla_bool(r['reinvest_dividends'])}",
            f"reinvest_spent |-> {sc(r['reinvest_spent'])}",
            f"reinvest_budget |-> {sc(r['reinvest_budget'])}",
            f"nav |-> {sc(r['nav'])}",
        ]
        rec_strs.append("[" + ", ".join(fields) + "]")

    body = ",\n    ".join(rec_strs)
    return (
        "--------------------------- MODULE TraceData ---------------------------\n"
        "EXTENDS Integers, Sequences\n\n"
        f"UsesNextOpen == {_tla_bool(trace['uses_next_open'])}\n"
        f"HasSettlement == {_tla_bool(trace['has_settlement'])}\n"
        f"InitCycle == {trace['init_cycle']}\n"
        f"T1Ord == {trace['t1_ord']}\n"
        f"NumAssets == {trace['num_assets']}\n"
        f"ExpectedSteps == {trace['expected_steps']}\n"
        f"PriceMult == {price_mult}\n"
        f"Tol == {tol}\n\n"
        f"Trace == <<\n    {body}\n>>\n\n"
        "========================================================================\n"
    )


def run_tlc(
    spec_path: Path,
    cfg_path: Path,
    *,
    extra_files: Sequence[Path] = (),
    timeout: int = DEFAULT_TLC_TIMEOUT_SEC,
) -> TlcResult:
    """Run TLC inside an isolated temporary directory (zero repo artifacts)."""
    jar = find_tla2tools_jar()
    if jar is None:
        raise RuntimeError(
            "tla2tools.jar not found; set TLA2TOOLS_JAR or install to ~/.local/share/tla2tools/tla2tools.jar"
        )

    with tempfile.TemporaryDirectory(prefix="mf_tlc_") as tmpdir:
        tmp = Path(tmpdir)
        tmp_spec = tmp / spec_path.name
        tmp_cfg = tmp / cfg_path.name
        shutil.copy2(spec_path, tmp_spec)
        shutil.copy2(cfg_path, tmp_cfg)
        for extra in extra_files:
            shutil.copy2(extra, tmp / extra.name)

        cmd = [
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-workers",
            "1",
            "-cleanup",
            "-config",
            str(tmp_cfg),
            str(tmp_spec),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(tmp),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        out = proc.stdout + "\n" + proc.stderr
        inv_match = re.search(r"Error:\s+Invariant\s+(\w+)\s+is violated", out)
        deadlock = "Error: Deadlock reached" in out
        states_match = re.findall(r"(\d+)\s+distinct states found", out)
        distinct = int(states_match[-1]) if states_match else 0
        passed = (
            proc.returncode == 0
            and "Model checking completed. No error has been found." in out
            and distinct > 0
        )
        return TlcResult(
            passed=passed,
            returncode=proc.returncode,
            violated_invariant=inv_match.group(1) if inv_match else None,
            deadlock=deadlock,
            distinct_states=distinct,
            stdout=out,
        )


def check_raw_float_invariants(
    trace: Mapping[str, Any],
    *,
    normative: bool = True,
    eps: float = 1e-9,
) -> Optional[str]:
    """Check unrounded float safety invariants so fixed-point rounding cannot mask sub-unit breaches."""
    for idx, r in enumerate(trace.get("records", [])):
        cash = float(r["cash"])
        in_transit = float(r["in_transit_post"])
        div_cash = float(r["div_cash"])
        shortfall = float(r["shortfall"])
        if any(h < 0 for h in r["holdings"]):
            return f"RawFloatNoShorting@step{idx}"
        if cash < -eps:
            return f"RawFloatCashNonNegative@step{idx}"
        if normative:
            if shortfall != 0.0:
                return "ZeroShortfall"
            if cash < in_transit - eps:
                return "SettledCashNonNegative"
            if div_cash < -eps or div_cash > max(0.0, cash - in_transit) + eps:
                return "DividendTagBoundedBySettledCash"
    return None


def validate_trace_with_tlc(
    trace: Dict[str, Any],
    *,
    normative: bool = True,
    tol: int = DEFAULT_TOL_UNITS,
    timeout: int = DEFAULT_TLC_TIMEOUT_SEC,
) -> TlcResult:
    """Validate a recorded Python trace against ``TraceValidation.tla`` via TLC."""
    invariants = [
        "NoShorting",
        "CashNonNegative",
        "NoStalePending",
        "PendingConservation",
    ]
    if normative:
        invariants.extend(
            [
                "SettledCashNonNegative",
                "DividendTagBoundedBySettledCash",
                "DividendTagBoundedByCash",
                "ZeroShortfall",
            ]
        )

    cfg_text = (
        "SPECIFICATION Spec\n\n"
        "INVARIANTS\n"
        + "".join(f"    {inv}\n" for inv in invariants)
        + "\nPROPERTIES\n"
        "    TraceCompleted\n"
    )

    with tempfile.TemporaryDirectory(prefix="mf_tla_trace_") as tmpdir:
        tmp = Path(tmpdir)
        trace_data_path = tmp / "TraceData.tla"
        trace_data_path.write_text(_render_trace_data_tla(trace, tol=tol), encoding="utf-8")
        cfg_path = tmp / "TraceValidation.cfg"
        cfg_path.write_text(cfg_text, encoding="utf-8")
        res = run_tlc(
            TLA_DIR / "TraceValidation.tla",
            cfg_path,
            extra_files=(trace_data_path,),
            timeout=timeout,
        )
    if res.passed:
        raw_violation = check_raw_float_invariants(trace, normative=normative)
        if raw_violation is not None:
            return TlcResult(
                passed=False,
                returncode=res.returncode,
                violated_invariant=raw_violation,
                deadlock=False,
                distinct_states=res.distinct_states,
                stdout=res.stdout + f"\nRaw float invariant violated: {raw_violation}\n",
            )
    return res
