from __future__ import annotations

import math

import pytest

from utils.solubility_ranking import (
    NORMALIZATION_METHOD,
    SolubilityNormalizationConfig,
    normalize_solubility,
    solubility_effective_weights,
)


@pytest.mark.parametrize(
    ("candidate_log_s", "delta_log_s", "field", "expected_q", "expected_final"),
    [
        (-4.0, 0.0, "absolute", 1.0 / 11.0, 0.1),
        (-3.0, 0.0, "absolute", 0.5, 0.5),
        (-2.0, 0.0, "absolute", 10.0 / 11.0, 10.0 / 11.0),
        (-3.0, -1.0, "delta", 1.0 / 11.0, 0.1),
        (-3.0, 0.0, "delta", 0.5, 0.5),
        (-3.0, 1.0, "delta", 10.0 / 11.0, 10.0 / 11.0),
    ],
)
def test_frozen_decimal_logistic_anchors(
    candidate_log_s: float,
    delta_log_s: float,
    field: str,
    expected_q: float,
    expected_final: float,
):
    result = normalize_solubility(candidate_log_s, delta_log_s)

    assert result[f"q_{field}"] == pytest.approx(expected_q)
    assert result[f"{field}_logS_desirability"] == pytest.approx(expected_final)
    assert result["normalization_method"] == NORMALIZATION_METHOD
    assert result["parameters"] == {
        "c_abs": -3.0,
        "s_abs": 1.0,
        "s_delta": 1.0,
        "d_floor": 0.1,
        "hard_min_logS": None,
    }


def test_floor_is_explicit_policy_not_epsilon():
    result = normalize_solubility(-1000.0, -1000.0)

    assert result["q_absolute"] == 0.0
    assert result["q_delta"] == 0.0
    assert result["absolute_logS_desirability"] == 0.1
    assert result["delta_logS_desirability"] == 0.1
    assert result["floor_interpretation"] == "utility impact floor, not numerical epsilon"


def test_frozen_effective_weights_are_exact():
    assert solubility_effective_weights(0.05, absolute_fraction=0.8) == {
        "solubility::absolute_logS": pytest.approx(0.04),
        "solubility::delta_logS": pytest.approx(0.01),
    }


@pytest.mark.parametrize(
    "config",
    [
        SolubilityNormalizationConfig(s_abs=0),
        SolubilityNormalizationConfig(s_delta=-1),
        SolubilityNormalizationConfig(d_floor=0),
        SolubilityNormalizationConfig(d_floor=1.1),
        SolubilityNormalizationConfig(hard_min_logS=-4.0),
    ],
)
def test_invalid_or_unapproved_policy_parameters_fail_closed(config):
    with pytest.raises(ValueError):
        normalize_solubility(-3.0, 0.0, config=config)


def test_worst_case_multiplicative_effect_matches_frozen_weight():
    multiplier = math.pow(0.1, 0.04) * math.pow(0.1, 0.01)
    assert multiplier == pytest.approx(math.pow(0.1, 0.05))
    assert multiplier == pytest.approx(0.8912509381)
