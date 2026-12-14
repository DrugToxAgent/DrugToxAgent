"""Frozen normalization policy for the aqueous-solubility ranking objective."""

from __future__ import annotations

from dataclasses import asdict, dataclass


NORMALIZATION_METHOD = "decimal_logistic_v1"


@dataclass(frozen=True)
class SolubilityNormalizationConfig:
    c_abs: float = -3.0
    s_abs: float = 1.0
    s_delta: float = 1.0
    d_floor: float = 0.10
    hard_min_logS: float | None = None


def _validate(config: SolubilityNormalizationConfig) -> None:
    if config.s_abs <= 0 or config.s_delta <= 0:
        raise ValueError("solubility normalization scales must be positive")
    if not 0 < config.d_floor <= 1:
        raise ValueError("solubility desirability floor must be in (0, 1]")
    if config.hard_min_logS is not None:
        raise ValueError("hard_min_logS is not approved for the baseline policy")


def _decimal_logistic(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + 10.0 ** (-value))
    power = 10.0**value
    return power / (1.0 + power)


def normalize_solubility(
    candidate_log_s: float,
    delta_log_s: float,
    *,
    config: SolubilityNormalizationConfig | None = None,
) -> dict[str, object]:
    """Apply the frozen cross-run mapping without candidate-set fitting."""
    active = config or SolubilityNormalizationConfig()
    _validate(active)
    q_absolute = _decimal_logistic((float(candidate_log_s) - active.c_abs) / active.s_abs)
    q_delta = _decimal_logistic(float(delta_log_s) / active.s_delta)
    return {
        "normalization_method": NORMALIZATION_METHOD,
        "parameters": asdict(active),
        "q_absolute": q_absolute,
        "q_delta": q_delta,
        "absolute_logS_desirability": max(active.d_floor, q_absolute),
        "delta_logS_desirability": max(active.d_floor, q_delta),
        "floor_interpretation": "utility impact floor, not numerical epsilon",
        "score_interpretation": "ranking desirability, not probability or calibrated confidence",
    }


def solubility_effective_weights(
    group_weight: float,
    *,
    absolute_fraction: float = 0.80,
) -> dict[str, float]:
    if not 0 <= group_weight <= 1:
        raise ValueError("solubility group weight must be in [0, 1]")
    if not 0 <= absolute_fraction <= 1:
        raise ValueError("absolute solubility fraction must be in [0, 1]")
    return {
        "solubility::absolute_logS": group_weight * absolute_fraction,
        "solubility::delta_logS": group_weight * (1.0 - absolute_fraction),
    }
