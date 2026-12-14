"""Calibration metrics shared by evaluation scripts and tests."""

from __future__ import annotations

from collections.abc import Sequence


def _validate_inputs(predicted_probs: Sequence[float], true_labels: Sequence[int]) -> None:
    if len(predicted_probs) != len(true_labels):
        raise ValueError("predicted_probs and true_labels must have the same length")
    if not predicted_probs:
        raise ValueError("at least one prediction is required")
    for probability in predicted_probs:
        if probability < 0.0 or probability > 1.0:
            raise ValueError("predicted probabilities must be in [0, 1]")
    for label in true_labels:
        if label not in (0, 1):
            raise ValueError("true labels must be binary integers: 0 or 1")


def expected_calibration_error(
    predicted_probs: Sequence[float],
    true_labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute ECE via equal-width probability bins."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    _validate_inputs(predicted_probs, true_labels)

    total = len(predicted_probs)
    ece = 0.0
    for bin_idx in range(n_bins):
        lower = bin_idx / n_bins
        upper = (bin_idx + 1) / n_bins
        in_bin = [
            idx
            for idx, probability in enumerate(predicted_probs)
            if lower <= probability < upper
            or (bin_idx == n_bins - 1 and probability == 1.0)
        ]
        if not in_bin:
            continue
        accuracy = sum(true_labels[idx] for idx in in_bin) / len(in_bin)
        confidence = sum(predicted_probs[idx] for idx in in_bin) / len(in_bin)
        ece += len(in_bin) / total * abs(accuracy - confidence)
    return ece


def brier_score(predicted_probs: Sequence[float], true_labels: Sequence[int]) -> float:
    """Compute mean squared probability error against binary labels."""
    _validate_inputs(predicted_probs, true_labels)
    return sum((probability - label) ** 2 for probability, label in zip(predicted_probs, true_labels)) / len(predicted_probs)
