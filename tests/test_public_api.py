"""Contracts of the public API that the README documents."""

import numpy as np
import pytest

import market_frictions as mf
from market_frictions import spread


def test_version_and_exports():
    assert mf.__version__ == "0.2.0"
    for name in mf.__all__:
        assert hasattr(mf, name), name


def test_pse_tick_spread_and_schedule_are_public_exports():
    assert {"DEFAULT_PSE_TICK_TABLE", "pse_tick_spread"}.issubset(mf.__all__)
    assert mf.DEFAULT_PSE_TICK_TABLE is spread.DEFAULT_PSE_TICK_TABLE
    assert mf.pse_tick_spread is spread.pse_tick_spread


def test_packaged_profiles_load_and_build_pipelines():
    names = mf.list_profiles()
    assert names == [
        "F0_bare",
        "F1_basic_nyse",
        "F1_basic_pse",
        "F2_liquidity_nyse",
        "F2_liquidity_pse",
        "F3_structural_nyse",
        "F3_structural_pse",
    ]
    for name in names:
        profile = mf.load_profile(name)
        assert isinstance(profile, dict) and "layers" in profile


def test_unknown_profile_names_the_available_profiles():
    with pytest.raises(KeyError, match="F3_structural_pse"):
        mf.load_profile("F9_unknown")


def test_load_profile_returns_an_independent_copy():
    first = mf.load_profile("F3_structural_pse")
    first["layers"].clear()
    assert mf.load_profile("F3_structural_pse")["layers"]


@pytest.mark.parametrize(
    "weights",
    [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4], [0.0, 0.2, 0.2, 0.2, 0.2, 0.2]],
)
def test_weights_to_logits_round_trips_through_softmax(weights):
    logits = mf.weights_to_logits(np.array(weights))
    assert logits.dtype == np.float32
    exp = np.exp(logits.astype(np.float64) - logits.max())
    np.testing.assert_allclose(exp / exp.sum(), weights, atol=1e-6)
