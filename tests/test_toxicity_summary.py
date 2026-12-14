from __future__ import annotations

import pytest

from tools.toxicity_tools import format_prediction_results, normalize_toxcsm_response
from utils.toxicity_summary import build_toxicity_summary, normalize_toxicity_risk
from web.backend.routes.report import _build_conclusion
from agents.consensus_agent import _compute_overall_risk_index


@pytest.mark.parametrize(
    ("raw_label", "raw_score", "semantics", "expected_risk", "expected_rule"),
    [
        (None, 0.73, "toxic_probability", 0.73, "direct_toxic_probability"),
        ("Toxic", 0.82, "class_confidence", 0.82, "toxic_or_active_confidence"),
        ("Active", 0.64, "class_confidence", 0.64, "toxic_or_active_confidence"),
        ("Safe", 0.82, "class_confidence", 0.18, "safe_or_inactive_one_minus_confidence"),
        ("Inactive", 0.64, "class_confidence", 0.36, "safe_or_inactive_one_minus_confidence"),
        ("Not Calculated", 0.91, "class_confidence", None, "not_calculated_to_na"),
        ("Toxic", 0.91, "ambiguous_score", None, "ambiguous_semantics_to_na"),
        (None, None, "toxic_probability", None, "missing_score_to_na"),
    ],
)
def test_normalize_toxicity_risk_uses_declared_score_semantics(
    raw_label,
    raw_score,
    semantics,
    expected_risk,
    expected_rule,
):
    result = normalize_toxicity_risk(
        raw_label=raw_label,
        raw_score=raw_score,
        raw_score_semantics=semantics,
    )

    assert result["normalized_risk"] == pytest.approx(expected_risk) if expected_risk is not None else result["normalized_risk"] is None
    assert result["conversion_rule"] == expected_rule


def _prediction(
    tool: str,
    endpoint: str,
    raw_endpoint: str,
    value,
    *,
    label=None,
    semantics="toxic_probability",
    confidence=None,
):
    return {
        "tool": tool,
        "endpoint": endpoint,
        "confidence": confidence,
        "details": {
            "tool_status": "live",
            "raw_endpoint": raw_endpoint,
            "label": label,
            "value": value,
            "unit": "probability" if semantics == "toxic_probability" else "confidence",
            "raw_score_semantics": semantics,
        },
    }


def test_endpoint_aggregation_prefers_exact_and_uses_max_only_for_subendpoints():
    predictions = [
        _prediction("tool-a", "dili", "DILI", 0.2),
        _prediction("tool-a", "hepatotoxicity", "hepatotoxicity", 0.9),
        _prediction("tool-b", "hepatotoxicity_i", "liver injury I", 0.3),
        _prediction("tool-b", "hepatotoxicity_ii", "liver injury II", 0.7),
    ]

    endpoint = build_toxicity_summary(predictions)["endpoints"]["dili"]

    assert endpoint["endpoint_score"] == pytest.approx(0.45)
    assert endpoint["final_tool_roster"] == ["tool-a", "tool-b"]
    assert endpoint["tool_votes"] == {"tool-a": pytest.approx(0.2), "tool-b": pytest.approx(0.7)}
    assert endpoint["aggregation_method"] == "median(valid tool risks); minimum_valid_tools=2"
    audit_by_raw_endpoint = {row["raw_endpoint"]: row for row in endpoint["audit_records"]}
    assert audit_by_raw_endpoint["DILI"]["inclusion_reason"] == "exact_endpoint_selected"
    assert audit_by_raw_endpoint["hepatotoxicity"]["exclusion_reason"] == "superseded_by_exact_endpoint"
    assert audit_by_raw_endpoint["liver injury I"]["exclusion_reason"] == "lower_risk_subendpoint"
    assert audit_by_raw_endpoint["liver injury II"]["inclusion_reason"] == "max_risk_subendpoint_selected"


def test_overall_requires_all_five_complete_endpoint_scores():
    predictions = []
    expected_scores = {}
    for index, endpoint in enumerate(
        ("dili", "herg", "ames", "carcinogenicity", "respiratory_toxicity"),
        start=1,
    ):
        left = index / 10
        right = (index + 2) / 10
        predictions.extend(
            [
                _prediction("tool-a", endpoint, endpoint, left),
                _prediction("tool-b", endpoint, endpoint, right),
            ]
        )
        expected_scores[endpoint] = (left + right) / 2

    complete = build_toxicity_summary(predictions)
    assert complete["status"] == "complete"
    assert complete["overall_normalized_toxicity_score"] == pytest.approx(
        sum(expected_scores.values()) / 5
    )
    assert complete["overall_aggregation_method"] == "mean(five endpoint scores); equal endpoint weights"

    incomplete_predictions = [
        item
        for item in predictions
        if not (item["endpoint"] == "respiratory_toxicity" and item["tool"] == "tool-b")
    ]
    incomplete = build_toxicity_summary(incomplete_predictions)
    assert incomplete["status"] == "incomplete"
    assert incomplete["overall_normalized_toxicity_score"] is None
    assert incomplete["incomplete_endpoints"] == ["respiratory_toxicity"]


def test_not_calculated_and_ambiguous_outputs_are_audited_but_not_voted():
    predictions = [
        _prediction(
            "toxCSM",
            "ames",
            "AMES",
            0.91,
            label="Not Calculated",
            semantics="class_confidence",
            confidence=0.91,
        ),
        _prediction("tool-b", "ames", "AMES", 0.2),
    ]

    endpoint = build_toxicity_summary(predictions)["endpoints"]["ames"]

    assert endpoint["endpoint_score"] is None
    assert endpoint["valid_tool_count"] == 1
    assert endpoint["final_tool_roster"] == ["tool-b"]
    excluded = next(row for row in endpoint["audit_records"] if row["tool"] == "toxCSM")
    assert excluded["normalized_risk"] is None
    assert excluded["exclusion_reason"] == "not_calculated_to_na"


def test_missing_direct_probability_does_not_fall_back_to_model_confidence():
    predictions = [
        _prediction(
            "ADMETlab 3.0",
            "dili",
            "DILI",
            None,
            semantics="toxic_probability",
            confidence=0.91,
        ),
        _prediction("tool-b", "dili", "DILI", 0.2),
    ]

    endpoint = build_toxicity_summary(predictions)["endpoints"]["dili"]

    assert endpoint["endpoint_score"] is None
    assert endpoint["tool_votes"] == {"tool-b": pytest.approx(0.2)}
    excluded = next(row for row in endpoint["audit_records"] if row["tool"] == "ADMETlab 3.0")
    assert excluded["raw_score"] is None
    assert excluded["model_confidence"] == pytest.approx(0.91)
    assert excluded["conversion_rule"] == "missing_score_to_na"


def test_herg_exact_endpoint_beats_higher_risk_inhibitor_subendpoint():
    predictions = [
        _prediction("tool-a", "herg", "hERG", 0.2),
        _prediction("tool-a", "herg", "hERG inhibitor 10 uM", 0.9),
        _prediction("tool-b", "herg", "hERG-II", 0.4),
    ]

    endpoint = build_toxicity_summary(predictions)["endpoints"]["herg"]

    assert endpoint["tool_votes"] == {
        "tool-a": pytest.approx(0.2),
        "tool-b": pytest.approx(0.4),
    }
    inhibitor = next(
        row for row in endpoint["audit_records"] if row["raw_endpoint"] == "hERG inhibitor 10 uM"
    )
    assert inhibitor["component_tier"] == "subendpoint"
    assert inhibitor["exclusion_reason"] == "superseded_by_exact_endpoint"


def test_failed_or_unavailable_sources_are_audited_but_never_vote():
    error_prediction = _prediction("tool-a", "dili", "DILI", 0.2)
    unavailable_prediction = _prediction("tool-b", "dili", "DILI", 0.4)
    error_prediction["details"]["tool_status"] = "error"
    unavailable_prediction["details"]["tool_status"] = "unavailable"

    endpoint = build_toxicity_summary(
        [error_prediction, unavailable_prediction]
    )["endpoints"]["dili"]

    assert endpoint["endpoint_score"] is None
    assert endpoint["valid_tool_count"] == 0
    assert endpoint["final_tool_roster"] == []
    by_tool = {row["tool"]: row for row in endpoint["audit_records"]}
    assert by_tool["tool-a"]["normalized_risk"] is None
    assert by_tool["tool-a"]["conversion_rule"] == "source_status_error_to_na"
    assert by_tool["tool-b"]["conversion_rule"] == "source_status_unavailable_to_na"


def test_tool_formatting_preserves_class_semantics_and_builds_formal_summary():
    formatted = format_prediction_results(
        [
            {
                "tool": "ADMETlab 3.0",
                "status": "live",
                "endpoint_predictions": {
                    "dili": {"label": "low", "value": 0.4, "unit": "probability"},
                },
            },
            {
                "tool": "ProTox-3.0",
                "status": "live",
                "endpoint_predictions": {
                    "hepatotoxicity": {
                        "label": "low",
                        "value": 0.8,
                        "unit": "probability",
                        "confidence_score": 0.8,
                        "raw_prediction": "Safe",
                    },
                },
            },
            {
                "tool": "toxCSM",
                "status": "live",
                "endpoint_predictions": {
                    "hepatotoxicity_i": {
                        "label": "low",
                        "value": 0.9,
                        "unit": "probability",
                        "confidence_score": 0.9,
                        "prediction": "Toxic",
                        "interpretation": "Low Toxicity",
                    },
                },
            },
            {
                "tool": "DeepToxLab",
                "status": "live",
                "endpoint_predictions": {
                    "dili": {
                        "label": "Not Calculated",
                        "value": 0.99,
                        "unit": "probability",
                    },
                },
            },
        ],
        requested_endpoints=["dili"],
    )

    endpoint = formatted["toxicity_summary"]["endpoints"]["dili"]
    assert endpoint["tool_votes"] == {
        "ADMETlab 3.0": pytest.approx(0.4),
        "ProTox-3.0": pytest.approx(0.2),
        "toxCSM": pytest.approx(0.9),
    }
    assert endpoint["endpoint_score"] == pytest.approx(0.4)
    by_tool = {row["tool"]: row for row in endpoint["audit_records"]}
    assert by_tool["ProTox-3.0"]["raw_score_semantics"] == "class_confidence"
    assert by_tool["ProTox-3.0"]["model_confidence"] == pytest.approx(0.8)
    assert by_tool["ProTox-3.0"]["conversion_rule"] == "safe_or_inactive_one_minus_confidence"
    assert by_tool["toxCSM"]["raw_label"] == "Toxic"
    assert by_tool["toxCSM"]["normalized_risk"] == pytest.approx(0.9)
    assert by_tool["toxCSM"]["raw_interpretation"] == "Low Toxicity"
    assert by_tool["DeepToxLab"]["normalized_risk"] is None
    assert by_tool["DeepToxLab"]["included"] is False
    compatibility = formatted["aggregated_predictions"]["dili"]
    assert compatibility["mean_score"] == pytest.approx(0.4)
    assert compatibility["tool_count"] == 3
    assert compatibility["aggregation_method"] == endpoint["aggregation_method"]


def test_toxcsm_toxic_prediction_is_not_downgraded_by_low_interpretation():
    endpoint_predictions, _ = normalize_toxcsm_response(
        {
            "Liver Injury I": {
                "Task": "Classification",
                "Prediction": "Toxic",
                "Interpretation": "Low Toxicity",
                "Confidence Score": 0.88,
            }
        },
        requested_endpoints=["dili"],
    )

    result = endpoint_predictions["liver_injury_i"]
    assert result["label"] != "low"
    assert result["raw_prediction"] == "Toxic"
    assert result["value"] == pytest.approx(0.88)
    assert result["unit"] == "confidence"
    assert result["raw_score_semantics"] == "class_confidence"


def test_reports_expose_formal_summary_and_separate_risk_from_model_confidence():
    predictions = []
    for endpoint in ("dili", "herg", "ames", "carcinogenicity", "respiratory_toxicity"):
        predictions.extend(
            [
                _prediction("tool-a", endpoint, endpoint, 0.2),
                _prediction(
                    "toxCSM",
                    endpoint,
                    endpoint,
                    0.8,
                    label="Safe",
                    semantics="class_confidence",
                    confidence=0.8,
                ),
            ]
        )
    summary = build_toxicity_summary(predictions)
    state = {
        "run_id": "report-1",
        "smiles": "CCO",
        "drug_name": "test",
        "target_endpoints": ["DILI"],
        "toxicity_summary": summary,
        "final_toxicity_assessment": {"verdict": "non-toxic", "confidence": 0.7},
    }

    from main import format_report

    cli_report = format_report(state)
    web_conclusion = _build_conclusion(state)

    assert cli_report["toxicity_summary"] == summary
    assert cli_report["overall_normalized_toxicity_score"] == pytest.approx(0.2)
    assert cli_report["toxicity_summary_status"] == "complete"
    assert web_conclusion["overall_normalized_toxicity_score"] == pytest.approx(0.2)
    assert web_conclusion["toxicity_summary_status"] == "complete"
    dili = web_conclusion["per_endpoint"]["dili"]
    assert dili["standardized_toxicity_risk"] == pytest.approx(0.2)
    assert dili["model_confidence_by_tool"] == {"tool-a": None, "toxCSM": pytest.approx(0.8)}
    assert dili["audit_records"] == summary["endpoints"]["dili"]["audit_records"]
    assert "confidence" not in dili


def test_web_report_does_not_fall_back_to_partial_overall_when_panel_is_incomplete():
    state = {
        "toxicity_summary": {
            "status": "incomplete",
            "overall_normalized_toxicity_score": None,
            "incomplete_endpoints": ["herg", "ames", "carcinogenicity", "respiratory_toxicity"],
            "overall_aggregation_method": "mean(five endpoint scores); equal endpoint weights",
            "endpoints": {
                "dili": {
                    "status": "complete",
                    "endpoint_score": 0.4,
                    "final_tool_roster": ["tool-a", "tool-b"],
                    "audit_records": [],
                    "aggregation_method": "median(valid tool risks); minimum_valid_tools=2",
                }
            },
        },
        "aggregated_predictions": {"dili": {"mean_score": 0.4, "tool_count": 2}},
        "final_toxicity_assessment": {"verdict": "inconclusive"},
    }

    conclusion = _build_conclusion(state)

    assert conclusion["overall_normalized_toxicity_score"] is None
    assert conclusion["overall_risk_index"] is None
    assert conclusion["overall_probability"] is None


def test_consensus_uses_formal_overall_and_never_averages_incomplete_panel():
    complete_state = {
        "toxicity_summary": {
            "status": "complete",
            "overall_normalized_toxicity_score": 0.31,
        },
        "aggregated_predictions": {"dili": {"mean_score": 0.99, "tool_count": 4}},
    }
    incomplete_state = {
        "toxicity_summary": {
            "status": "incomplete",
            "overall_normalized_toxicity_score": None,
            "incomplete_endpoints": ["respiratory_toxicity"],
        },
        "aggregated_predictions": {"dili": {"mean_score": 0.99, "tool_count": 4}},
    }

    assert _compute_overall_risk_index(complete_state) == pytest.approx(0.31)
    assert _compute_overall_risk_index(incomplete_state) is None
