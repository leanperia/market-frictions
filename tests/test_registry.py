"""Registry checks for market-specific friction adapters."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from market_frictions import build_layer, build_pipeline_from_config


def _env_config():
    return {
        "date_list": np.array(["2024-01-02", "2024-01-03"], dtype=object),
        "high_array": np.array([[101.0], [102.0]], dtype=np.float64),
        "low_array": np.array([[99.0], [100.0]], dtype=np.float64),
        "adv20_array": np.array([[1_000_000.0], [1_000_000.0]], dtype=np.float64),
    }


def test_market_profile_resolves_generic_fees_layer():
    nyse = build_pipeline_from_config({"layers": [{"name": "fees"}]}, _env_config(), market="nyse")
    pse = build_pipeline_from_config({"layers": [{"name": "fees"}]}, _env_config(), market="pse")

    assert nyse.layers[0].name == "fees_nyse"
    assert pse.layers[0].name == "fees_pse"


def test_market_profile_rejects_unsupported_layer():
    with pytest.raises(ValueError, match="unsupported friction layer"):
        build_pipeline_from_config({"layers": [{"name": "board_lots"}]}, _env_config(), market="nyse")


@pytest.mark.parametrize(
    ("basis_params", "quote_arrays", "expected"),
    [
        ({}, {"quote_open_array": [[199.9]], "quote_price_array": [[200.0]]}, 0.10 / 199.9),
        ({"price_basis": "quote_open"}, {"quote_open_array": [[199.9]]}, 0.10 / 199.9),
        (
            {"price_basis": "quote_close"},
            {"quote_open_array": [[199.9]], "quote_price_array": [[200.0]]},
            0.001,
        ),
        ({}, {"quote_price_array": [[200.0]]}, 0.001),
    ],
)
def test_pse_tick_spread_layer_selects_quoted_prices(basis_params, quote_arrays, expected):
    params = {"pse_tick_multiplier": 1.0, "spread_floor": 0.0, **basis_params}
    layer = build_layer("spread", params, quote_arrays, market="pse")

    np.testing.assert_allclose(layer.spread_array, [[expected]])
    assert layer.spread_floor == 0.0


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"flat_spread": 0.0012}, "cannot set both flat_spread and pse_tick_multiplier"),
        ({"price_basis": "adjusted_close"}, "unsupported spread price_basis"),
        ({"price_basis": "quote_close"}, "requires quote price arrays"),
        ({}, "requires quote price arrays"),
    ],
)
def test_pse_tick_spread_layer_rejects_invalid_configuration(params, error):
    with pytest.raises(ValueError, match=error):
        build_layer(
            "spread", {"pse_tick_multiplier": 1.0, **params}, _env_config(), market="pse"
        )


@pytest.mark.parametrize(
    ("params", "unknown"),
    [
        ({"tick_multiplier": 1.0}, "tick_multiplier"),
        ({"flat_spread": 0.0012, "price_basis": "quote_open"}, "price_basis"),
        ({"price_basis": "quote_close"}, "price_basis"),
        ({"pse_tick_multiplier": 1.0, "spread_flooor": 0.0}, "spread_flooor"),
    ],
)
def test_spread_layer_rejects_unused_parameters(params, unknown):
    env_config = {**_env_config(), "quote_open_array": [[10.0], [20.0]]}
    with pytest.raises(ValueError, match=f"Unsupported spread parameters.*{unknown}"):
        build_layer("spread", params, env_config, market="pse")


@pytest.mark.parametrize(
    ("basis_params", "quote_arrays"),
    [
        ({}, {"quote_price_array": [[200.0]]}),
        (
            {"price_basis": "quote_close"},
            {"quote_open_array": [[199.9]], "quote_price_array": [[200.0]]},
        ),
    ],
)
def test_pse_tick_pipeline_rejects_closing_quotes_for_next_open(basis_params, quote_arrays):
    spread = {"name": "spread", "params": {"pse_tick_multiplier": 1.0, **basis_params}}
    layers = [spread, {"name": "execution_timing"}]
    with pytest.raises(ValueError, match="Next-open execution requires opening quotes"):
        build_pipeline_from_config({"layers": layers}, quote_arrays, market="pse")


def test_pse_tick_pipeline_uses_opening_quote_for_next_open():
    layers = [
        {"name": "execution_timing"},
        {"name": "spread", "params": {"pse_tick_multiplier": 1.0}},
    ]
    quotes = {"quote_open_array": [[10.0]], "quote_price_array": [[20.0]]}
    pipeline = build_pipeline_from_config({"layers": layers}, quotes, market="pse")

    np.testing.assert_allclose(pipeline.layers[1].spread_array, [[0.002]])


def test_pse_tick_spread_reports_null_opening_quote():
    quotes = {"quote_open_array": None, "quote_price_array": [[20.0]]}
    with pytest.raises(ValueError, match="missing quote_open_array"):
        build_layer("spread", {"pse_tick_multiplier": 1.0}, quotes, market="pse")


@pytest.mark.parametrize("absolute", [False, True])
def test_pse_outage_calendar_loads_from_requested_path(tmp_path, monkeypatch, absolute):
    monkeypatch.chdir(tmp_path)
    calendar = tmp_path / "calendars" / "outages.yaml"
    calendar.parent.mkdir()
    calendar.write_text(
        "outages:\n"
        "  - date: 2024-01-03\n"
        "    nature: full_day_cancellation\n"
    )
    path = calendar if absolute else calendar.relative_to(tmp_path)
    pipeline = build_pipeline_from_config(
        {"layers": [{"name": "outages", "params": {"calendar": str(path)}}]}, {}, market="pse"
    )

    entry = pipeline.layers[0]._by_date[pd.Timestamp("2024-01-03")]
    assert entry == {"date": date(2024, 1, 3), "nature": "full_day_cancellation"}


@pytest.mark.parametrize("absolute", [False, True])
def test_missing_pse_outage_calendar_reports_requested_path(tmp_path, monkeypatch, absolute):
    monkeypatch.chdir(tmp_path)
    path = str(tmp_path / "missing.yaml") if absolute else "missing.yaml"

    with pytest.raises(FileNotFoundError) as exc:
        build_layer("outages", {"calendar": path}, {}, market="pse")

    assert exc.value.filename == path
