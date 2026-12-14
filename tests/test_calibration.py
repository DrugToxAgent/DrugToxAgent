from pathlib import Path
import subprocess
import sys

import pytest

from utils.calibration import brier_score, expected_calibration_error


def test_brier_score_matches_binary_mean_squared_error():
    assert brier_score([0.0, 1.0, 0.25, 0.75], [0, 1, 1, 0]) == pytest.approx(0.28125)


def test_expected_calibration_error_uses_equal_width_bins():
    assert expected_calibration_error([0.1, 0.9], [0, 1], n_bins=2) == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("predicted", "labels", "message"),
    [
        ([0.1], [], "same length"),
        ([], [], "at least one"),
        ([-0.1], [0], r"in \[0, 1\]"),
        ([1.1], [1], r"in \[0, 1\]"),
        ([0.1], [2], "binary"),
    ],
)
def test_calibration_metrics_reject_invalid_inputs(predicted, labels, message):
    with pytest.raises(ValueError, match=message):
        brier_score(predicted, labels)


def test_expected_calibration_error_rejects_non_positive_bin_count():
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.5], [1], n_bins=0)


def test_calibration_cli_runs_directly_from_the_repository_root():
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "calibration_eval.py"),
            "--benchmark",
            "pharmabench",
            "--endpoints",
            "DILI",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "STATUS: SCAFFOLD ONLY" in result.stdout
