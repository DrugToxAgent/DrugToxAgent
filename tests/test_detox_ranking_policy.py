from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from agents import graph
from agents.toxicity_agent import _structure_predictions_from_formatted
from tools.toxicity_tools import format_prediction_results
from utils.detox_ranking_policy import (
    PolicyValidationError,
    load_ranking_policy,
    optional_policy_endpoints,
    policy_content_hash,
    resolve_target_endpoints,
    source_contract_requirements,
    validate_ranking_policy,
)


POLICY_PATH = Path(__file__).parents[1] / "configs" / "detox_ranking_policy.yaml"


def _contract(source_id: str, *, route: str = "/predict", schema: str = "schema-v1"):
    return {
        "source_id": source_id,
        "provider_model_version": "provider-unreported",
        "adapter_contract_version": "toxicity-agent-v1",
        "route": route,
        "response_schema_hash": schema,
        "raw_payload_ref": f"raw://{source_id}/payload-v1",
    }


def _prediction(source_id: str, endpoint: str, risk: float, component: str):
    return {
        "source_id": source_id,
        "canonical_endpoint": endpoint,
        "component_id": component,
        "status": "live",
        "applicability_domain_status": "in_domain",
        "raw_class_label": None,
        "class_confidence": None,
        "reported_toxic_probability": risk,
        "raw_value": risk,
        "raw_unit": "probability",
        "raw_payload_ref": f"raw://{source_id}/{endpoint}",
        "normalized_risk": risk,
        "risk_transform_id": "probability_identity",
        "exclusion_reason": None,
    }


def _result(role: str, risks: dict[str, float], *, contracts=None, extras=None):
    sources = list(risks)
    return {
        "optimization_run_id": "opt-1",
        "subject_id": role,
        "candidate_id": None if role == "baseline" else "cand-1",
        "evaluation_contract_hash": "eval-1",
        "evaluation_run_id": f"eval-{role}",
        "subject_role": role,
        "status": "completed",
        "requested_endpoints": ["hepatotoxicity"],
        "predictions": [
            _prediction(source, "hepatotoxicity", risk, "dili")
            for source, risk in risks.items()
        ],
        "source_status": {
            "__live_source_roster__": {"status": "frozen", "sources": sources},
            **{source: {"status": "live"} for source in sources},
        },
        "source_contracts": contracts or {
            source: _contract(source) for source in sources
        },
        "out_of_domain_endpoints": [],
        "errors": [],
        **(extras or {}),
    }


def _add_endpoint(
    result: dict,
    endpoint: str,
    components: dict[str, str],
    risks: dict[str, float],
):
    result["requested_endpoints"].append(endpoint)
    result["predictions"].extend(
        _prediction(source, endpoint, risk, components[source])
        for source, risk in risks.items()
    )
    return result


def _state():
    return {
        "target_endpoints": ["DILI"],
        "resolved_mandatory_endpoints": ["hepatotoxicity"],
        "config": {
            "detox_optimization": {
                "policy": {
                    "path": "configs/detox_ranking_policy.yaml",
                    "expected_policy_id": "detox-ranking-v1",
                },
                "ranking": {
                    "lambda_disagreement": 0.5,
                    "weights": {
                        "toxicity_improvement": 0.5,
                        "efficacy_proxy": 0.3,
                        "developability": 0.2,
                    },
                },
            }
        },
    }


def test_policy_loads_with_stable_hash_and_expected_seed():
    policy = load_ranking_policy(POLICY_PATH, expected_policy_id="detox-ranking-v1")

    assert policy["policy_id"] == "detox-ranking-v1"
    assert policy["calibration_status"] == "uncalibrated_engineering_seed"
    assert policy_content_hash(policy) == policy_content_hash(dict(reversed(policy.items())))
    assert policy_content_hash(policy) == policy_content_hash(policy)
    assert policy["fixed_endpoints"] == [
        "hepatotoxicity",
        "herg",
        "ames",
        "carcinogenicity",
        "respiratory_toxicity",
    ]


def test_policy_resolves_endpoint_aliases_and_rejects_unknown_targets():
    policy = load_ranking_policy(POLICY_PATH)

    assert resolve_target_endpoints(policy, ["DILI", "hERG", "Ames"]) == [
        "hepatotoxicity",
        "herg",
        "ames",
    ]
    with pytest.raises(ValueError, match="unsupported endpoint"):
        resolve_target_endpoints(policy, ["nephrotoxicity"])


def test_compare_freezes_baseline_roster_and_uses_fixed_weights():
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4, "toxCSM": 0.1},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2, "toxCSM": 0.0},
    )
    for result, risks in (
        (baseline, {"ADMETlab 3.0": 0.3, "DeepToxLab": 0.2, "toxCSM": 0.1}),
        (candidate, {"ADMETlab 3.0": 0.3, "DeepToxLab": 0.2, "toxCSM": 0.1}),
    ):
        _add_endpoint(
            result,
            "herg",
            {"ADMETlab 3.0": "herg", "DeepToxLab": "herg_i", "toxCSM": "herg_i"},
            risks,
        )
        _add_endpoint(
            result,
            "ames",
            {"ADMETlab 3.0": "ames", "DeepToxLab": "ames_ta97", "toxCSM": "ames"},
            risks,
        )

    comparison = graph._compare_structure_results(_state(), baseline, candidate)
    endpoint = comparison["endpoint_comparisons"]["hepatotoxicity"]

    assert endpoint["roster"] == ["ADMETlab 3.0", "DeepToxLab"]
    assert endpoint["final_tool_roster"] == endpoint["roster"]
    assert endpoint["source_weights"] == {
        "ADMETlab 3.0": pytest.approx(0.5),
        "DeepToxLab": pytest.approx(0.5),
    }
    assert endpoint["parent_mean_risk"] == pytest.approx(0.6)
    assert endpoint["candidate_mean_risk"] == pytest.approx(0.3)
    assert endpoint["delta"] == pytest.approx(0.3)
    assert len(endpoint["raw_evidence"]["candidate"]) == 3
    excluded_toxcsm = next(
        row
        for row in endpoint["raw_evidence"]["candidate"]
        if row["source_id"] == "toxCSM"
    )
    assert excluded_toxcsm["aggregation_included"] is False
    assert excluded_toxcsm["aggregation_exclusion_reason"] == "not_in_parent_roster"
    assert excluded_toxcsm["included"] is False
    assert excluded_toxcsm["exclusion_reason"] == "not_in_parent_roster"
    assert excluded_toxcsm["raw_score"] == excluded_toxcsm["raw_value"]
    assert excluded_toxcsm["conversion_rule"] == excluded_toxcsm["risk_transform_id"]
    assert comparison["status"] == "completed"


def test_compare_uses_all_valid_tools_median_and_complete_five_endpoint_overall():
    state = _state()
    state["resolved_mandatory_endpoints"] = [
        "hepatotoxicity",
        "herg",
        "ames",
        "carcinogenicity",
        "respiratory_toxicity",
    ]
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.9, "DeepToxLab": 0.4, "toxCSM": 0.1},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.5, "DeepToxLab": 0.2, "toxCSM": 0.0},
    )
    for result in (baseline, candidate):
        for item in result["predictions"]:
            if item["source_id"] == "toxCSM":
                item.update(
                    {
                        "component_id": "liver_injury_i",
                        "raw_class_label": "toxic",
                        "class_confidence": item["normalized_risk"],
                        "reported_toxic_probability": None,
                        "raw_value": item["normalized_risk"],
                        "raw_unit": None,
                        "risk_transform_id": "binary_label_confidence_to_risk",
                    }
                )
    for endpoint, components in {
        "herg": {"ADMETlab 3.0": "herg", "DeepToxLab": "herg_i"},
        "ames": {"ADMETlab 3.0": "ames", "DeepToxLab": "ames_ta98"},
        "carcinogenicity": {
            "ADMETlab 3.0": "carcinogenicity",
            "DeepToxLab": "carcinogenicity",
        },
        "respiratory_toxicity": {
            "ADMETlab 3.0": "respiratory_toxicity",
            "DeepToxLab": "respiratory_toxicity",
        },
    }.items():
        _add_endpoint(
            baseline,
            endpoint,
            components,
            {"ADMETlab 3.0": 0.6, "DeepToxLab": 0.4},
        )
        _add_endpoint(
            candidate,
            endpoint,
            components,
            {"ADMETlab 3.0": 0.2, "DeepToxLab": 0.4},
        )

    comparison = graph._compare_structure_results(state, baseline, candidate)
    dili = comparison["endpoint_comparisons"]["hepatotoxicity"]
    overall = comparison["overall_normalized_toxicity"]

    assert dili["roster"] == ["ADMETlab 3.0", "DeepToxLab", "toxCSM"]
    assert dili["parent_endpoint_score"] == pytest.approx(0.4)
    assert dili["candidate_endpoint_score"] == pytest.approx(0.2)
    assert dili["delta_toxicity"] == pytest.approx(0.2)
    assert dili["aggregation_method"] == "median(fixed-roster tool risks)"
    assert overall == {
        "status": "complete",
        "parent_score": pytest.approx(0.48),
        "candidate_score": pytest.approx(0.28),
        "delta_toxicity": pytest.approx(0.2),
        "incomplete_endpoints": [],
        "aggregation_method": "mean(five endpoint scores); equal endpoint weights",
    }


def test_compare_prefers_exact_dili_over_generic_hepatotoxicity_per_tool():
    baseline = _result("baseline", {"ADMETlab 3.0": 0.2, "DeepToxLab": 0.4})
    candidate = _result("candidate", {"ADMETlab 3.0": 0.1, "DeepToxLab": 0.3})
    baseline["predictions"].append(
        _prediction("ADMETlab 3.0", "hepatotoxicity", 0.95, "hepatotoxicity")
    )
    candidate["predictions"].append(
        _prediction("ADMETlab 3.0", "hepatotoxicity", 0.85, "hepatotoxicity")
    )

    comparison = graph._compare_structure_results(_state(), baseline, candidate)
    endpoint = comparison["endpoint_comparisons"]["hepatotoxicity"]

    assert endpoint["parent_endpoint_score"] == pytest.approx(0.3)
    assert endpoint["candidate_endpoint_score"] == pytest.approx(0.2)
    parent_audit = endpoint["raw_evidence"]["parent"]
    generic = next(item for item in parent_audit if item["component_id"] == "hepatotoxicity")
    assert generic["aggregation_exclusion_reason"] == "superseded_by_exact_endpoint"


def test_compare_reduces_multiple_raw_components_by_policy_max_risk():
    baseline = _result("baseline", {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4})
    baseline["predictions"].append(_prediction("ADMETlab 3.0", "hepatotoxicity", 0.9, "dili"))
    candidate = _result("candidate", {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2})
    candidate["predictions"][0]["raw_unit"] = "invalid-unit"
    candidate["predictions"].append(_prediction("ADMETlab 3.0", "hepatotoxicity", 0.5, "hepatotoxicity"))

    comparison = graph._compare_structure_results(_state(), baseline, candidate)
    endpoint = comparison["endpoint_comparisons"]["hepatotoxicity"]

    assert endpoint["parent_mean_risk"] == pytest.approx(0.65)
    assert endpoint["candidate_mean_risk"] == pytest.approx(0.35)
    assert len(endpoint["raw_evidence"]["parent"]) == 3
    assert len(endpoint["raw_evidence"]["candidate"]) == 3


def test_comparison_preserves_the_frozen_evaluation_contract_hash():
    baseline = _result("baseline", {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4})
    candidate = _result("candidate", {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2})
    first = graph._compare_structure_results(_state(), baseline, candidate)

    baseline["source_contracts"]["ADMETlab 3.0"]["response_schema_hash"] = "schema-v2"
    candidate["source_contracts"]["ADMETlab 3.0"]["response_schema_hash"] = "schema-v2"
    second = graph._compare_structure_results(_state(), baseline, candidate)

    assert first["evaluation_contract_hash"] == "eval-1"
    assert second["evaluation_contract_hash"] == "eval-1"


def test_compare_rejects_candidate_contract_mismatch_and_missing_roster_source():
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.4},
        contracts={"ADMETlab 3.0": _contract("ADMETlab 3.0", route="/other")},
    )

    comparison = graph._compare_structure_results(_state(), baseline, candidate)
    failures = comparison["comparison_failures"]
    endpoint = comparison["endpoint_comparisons"]["hepatotoxicity"]

    assert comparison["status"] == "incomplete"
    assert "missing_source::hepatotoxicity::DeepToxLab" in failures
    assert "source_contract_mismatch::hepatotoxicity::ADMETlab 3.0" in failures
    assert endpoint["candidate_mean_risk"] is None
    assert endpoint["coverage"] == pytest.approx(0.0)


def test_compare_reports_unit_and_applicability_domain_contract_failures():
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2},
    )
    candidate["predictions"][0]["raw_unit"] = "log10(molar)"
    candidate["predictions"][1]["applicability_domain_status"] = "out_of_domain"

    comparison = graph._compare_structure_results(_state(), baseline, candidate)

    assert "unit_domain_mismatch::hepatotoxicity::ADMETlab 3.0" in comparison["comparison_failures"]
    assert "out_of_domain::hepatotoxicity::DeepToxLab" in comparison["comparison_failures"]
    assert comparison["endpoint_comparisons"]["hepatotoxicity"]["candidate_mean_risk"] is None


def test_contract_rejects_label_only_numeric_and_checks_binary_label_confidence():
    policy = load_ranking_policy(POLICY_PATH)
    requirements = {
        "accepted_components": {"toxCSM": ["liver_injury_i"]},
    }
    binary_source = {"id": "toxCSM", "transform": "binary_label_confidence_to_risk"}
    label_only = _prediction("toxCSM", "hepatotoxicity", 0.8, "liver_injury_i")
    label_only["risk_transform_id"] = "binary_label_confidence_to_risk"
    label_only["raw_class_label"] = None
    label_only["class_confidence"] = None
    assert not graph._prediction_contract_ok(label_only, "toxCSM", requirements, binary_source, policy)

    positive = dict(label_only)
    positive["raw_class_label"] = "toxic"
    positive["class_confidence"] = 0.8
    assert graph._prediction_contract_ok(positive, "toxCSM", requirements, binary_source, policy)


def test_structure_adapter_preserves_native_probability_and_rejects_label_only_score():
    formatted = {
        "toxicity_predictions": [
            {
                "tool": "ADMETlab 3.0",
                "endpoint": "DILI",
                "score": 0.7,
                "confidence": None,
                "details": {
                    "raw_endpoint": "dili",
                    "label": None,
                    "value": 0.7,
                    "unit": "probability",
                    "tool_status": "live",
                },
            },
            {
                "tool": "toxCSM",
                "endpoint": "DILI",
                "score": 0.85,
                "confidence": None,
                "details": {
                    "raw_endpoint": "liver_injury_i",
                    "label": "toxic",
                    "value": 0.85,
                    "unit": None,
                    "tool_status": "live",
                },
            },
            {
                "tool": "toxCSM",
                "endpoint": "DILI",
                "score": 0.85,
                "confidence": 0.85,
                "details": {
                    "raw_endpoint": "liver_injury_i",
                    "label": "toxic",
                    "value": None,
                    "unit": None,
                    "tool_status": "live",
                },
            },
        ]
    }

    components = _structure_predictions_from_formatted(formatted)

    assert components[0]["reported_toxic_probability"] == pytest.approx(0.7)
    assert components[0]["risk_transform_id"] == "probability_identity"
    assert components[1]["reported_toxic_probability"] is None
    assert components[1]["risk_transform_id"] == "unrecognized_raw_output"
    assert components[1]["exclusion_reason"] == "binary_confidence_missing"
    assert components[2]["risk_transform_id"] == "binary_label_confidence_to_risk"
    assert components[2]["normalized_risk"] == pytest.approx(0.85)


def test_structure_adapter_inverts_safe_class_confidence_and_ignores_toxcsm_interpretation():
    formatted = {
        "toxicity_predictions": [
            {
                "tool": "ProTox-3.0",
                "endpoint": "hepatotoxicity",
                "confidence": 0.8,
                "details": {
                    "raw_endpoint": "hepatotoxicity",
                    "raw_prediction": "Safe",
                    "raw_score_semantics": "class_confidence",
                    "raw_interpretation": None,
                    "label": "low",
                    "value": 0.8,
                    "unit": "probability",
                    "tool_status": "live",
                },
            },
            {
                "tool": "toxCSM",
                "endpoint": "hepatotoxicity_i",
                "confidence": 0.9,
                "details": {
                    "raw_endpoint": "liver injury I",
                    "raw_prediction": "Toxic",
                    "raw_score_semantics": "class_confidence",
                    "raw_interpretation": "Low Toxicity",
                    "label": "low",
                    "value": 0.9,
                    "unit": "probability",
                    "tool_status": "live",
                },
            },
        ]
    }

    components = _structure_predictions_from_formatted(formatted)

    assert components[0]["raw_class_label"] == "Safe"
    assert components[0]["raw_score_semantics"] == "class_confidence"
    assert components[0]["normalized_risk"] == pytest.approx(0.2)
    assert components[0]["risk_transform_id"] == "binary_label_confidence_to_risk"
    assert components[1]["raw_class_label"] == "Toxic"
    assert components[1]["normalized_risk"] == pytest.approx(0.9)
    assert components[1]["raw_interpretation"] == "Low Toxicity"


def test_formatted_protox_dili_component_enters_paired_roster():
    formatted = format_prediction_results(
        [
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
                        "applicability_domain_status": "in_domain",
                    },
                },
            }
        ],
        requested_endpoints=["dili"],
    )
    component = _structure_predictions_from_formatted(formatted)[0]
    policy = load_ranking_policy(POLICY_PATH)
    requirements = graph.source_contract_requirements(policy, "hepatotoxicity")
    source_entry = next(
        row for row in requirements["source_candidates"] if row["id"] == "ProTox-3.0"
    )
    result = {
        "predictions": [component],
        "source_status": {"ProTox-3.0": {"status": "live"}},
    }

    accepted = graph._accepted_predictions_for_source(
        result,
        "hepatotoxicity",
        "ProTox-3.0",
        requirements,
        source_entry,
        policy,
    )

    assert component["component_id"] == "hepatotoxicity"
    assert component["normalized_risk"] == pytest.approx(0.2)
    assert accepted == [component]


def test_pair_audit_retains_not_calculated_source_excluded_from_roster():
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4, "ProTox-3.0": 0.5},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2, "ProTox-3.0": 0.3},
    )
    for result in (baseline, candidate):
        protox = next(
            row for row in result["predictions"] if row["source_id"] == "ProTox-3.0"
        )
        protox.update(
            {
                "component_id": "hepatotoxicity",
                "raw_class_label": "Not Calculated",
                "class_confidence": None,
                "reported_toxic_probability": None,
                "raw_value": None,
                "raw_unit": "confidence",
                "normalized_risk": None,
                "risk_transform_id": "unrecognized_raw_output",
                "exclusion_reason": "not_calculated_to_na",
            }
        )

    comparison = graph._compare_structure_results(_state(), baseline, candidate)
    endpoint = comparison["endpoint_comparisons"]["hepatotoxicity"]
    parent_protox = next(
        row for row in endpoint["raw_evidence"]["parent"] if row["source_id"] == "ProTox-3.0"
    )
    candidate_protox = next(
        row for row in endpoint["raw_evidence"]["candidate"] if row["source_id"] == "ProTox-3.0"
    )

    assert "ProTox-3.0" not in endpoint["roster"]
    assert parent_protox["aggregation_included"] is False
    assert parent_protox["aggregation_exclusion_reason"] == "not_calculated_to_na"
    assert candidate_protox["aggregation_included"] is False
    assert candidate_protox["aggregation_exclusion_reason"] == "not_in_parent_roster"


def test_policy_defaults_fixed_panel_for_legacy_policy_documents():
    policy = load_ranking_policy(POLICY_PATH)
    legacy = deepcopy(policy)
    legacy.pop("fixed_endpoints")
    for endpoint in ("carcinogenicity", "respiratory_toxicity"):
        legacy["endpoints"].pop(endpoint)
        legacy["composite_resolver"]["endpoint_components"].pop(endpoint)

    validated = validate_ranking_policy(legacy)

    assert validated["fixed_endpoints"] == [
        "hepatotoxicity",
        "herg",
        "ames",
        "carcinogenicity",
        "respiratory_toxicity",
    ]
    assert "carcinogenicity" in validated["endpoints"]
    assert "respiratory_toxicity" in validated["endpoints"]
    assert "hepatotoxicity" in validated["composite_resolver"]["endpoint_components"][
        "hepatotoxicity"
    ]["ProTox-3.0"]
    assert resolve_target_endpoints(validated, ["hepatotoxicity_i"]) == [
        "hepatotoxicity"
    ]


def test_structure_adapter_preserves_provider_applicability_domain_status():
    formatted = format_prediction_results(
        [
            {
                "tool": "ADMETlab 3.0",
                "status": "live",
                "endpoint_predictions": {
                    "dili": {
                        "value": 0.2,
                        "unit": "probability",
                        "applicability_domain_status": "in_domain",
                        "applicability_domain_evidence": {
                            "provider_field": "AD",
                            "value": True,
                        },
                    }
                },
                "warnings": [],
                "raw": {"route": "/predict"},
            }
        ],
        requested_endpoints=["hepatotoxicity"],
    )

    component = _structure_predictions_from_formatted(formatted)[0]

    assert component["applicability_domain_status"] == "in_domain"
    assert component["applicability_domain_evidence"] == {
        "provider_field": "AD",
        "value": True,
    }


def test_structure_adapter_uses_selected_composite_component_identity():
    formatted = {
        "toxicity_predictions": [
            {
                "endpoint": "ames",
                "tool": "DeepToxLab",
                "confidence": 0.85,
                "details": {
                    "raw_endpoint": "TA97_S9",
                    "composite_raw_endpoints": ["TA97", "TA97_S9", "TA98"],
                    "alias_reduction": "max_risk",
                    "value": 0.8,
                    "unit": "probability",
                    "tool_status": "live",
                },
            },
            {
                "endpoint": "ames",
                "tool": "toxCSM",
                "confidence": 0.7,
                "details": {
                    "raw_endpoint": "AMES Mutagenesis",
                    "value": 0.7,
                    "unit": "probability",
                    "tool_status": "live",
                },
            },
        ]
    }

    components = _structure_predictions_from_formatted(formatted)

    assert components[0]["component_id"] == "ames_ta97_plus_s9"
    assert components[0]["composite_raw_endpoints"] == ["TA97", "TA97_S9", "TA98"]
    assert components[0]["alias_reduction"] == "max_risk"
    assert components[1]["component_id"] == "ames"


def test_unknown_applicability_domain_never_enters_baseline_roster():
    baseline = _result("baseline", {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4})
    baseline["predictions"][0]["applicability_domain_status"] = "unknown"
    candidate = _result("candidate", {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2})

    comparison = graph._compare_structure_results(_state(), baseline, candidate)

    assert "applicability_domain_unknown::hepatotoxicity::ADMETlab 3.0" not in comparison["comparison_failures"]
    assert comparison["endpoint_comparisons"]["hepatotoxicity"]["baseline_source_rejections"]["ADMETlab 3.0"] == "applicability_domain_unknown"
    assert comparison["endpoint_comparisons"]["hepatotoxicity"]["roster"] == ["DeepToxLab"]


def test_explicit_unknown_domain_waiver_is_hashed_and_keeps_raw_status():
    state = _state()
    state.update(
        {
            "resolved_target_endpoints": ["hepatotoxicity"],
            "resolved_mandatory_endpoints": ["hepatotoxicity"],
            "config": {
                "detox_optimization": {
                    **state["config"]["detox_optimization"],
                    "toxicity_evaluation": {
                        "applicability_domain_waiver": {
                            "approved": True,
                            "waiver_id": "test-waiver-v1",
                            "approval_reference": "test-policy",
                            "rationale": "test only",
                            "allowed_statuses": ["unknown"],
                            "sources": ["ADMETlab 3.0", "DeepToxLab"],
                        }
                    },
                }
            },
        }
    )
    baseline = _result("baseline", {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4})
    candidate = _result("candidate", {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2})
    baseline["predictions"] = [
        {**item, "applicability_domain_status": "unknown"}
        for item in baseline["predictions"]
    ]
    candidate["predictions"] = [
        {**item, "applicability_domain_status": "unknown"}
        for item in candidate["predictions"]
    ]

    graph._validate_detox_ranking_config(state["config"]["detox_optimization"])
    comparison = graph._compare_structure_results(state, baseline, candidate)

    assert comparison["status"] == "completed"
    assert comparison["endpoint_comparisons"]["hepatotoxicity"]["roster"] == [
        "ADMETlab 3.0",
        "DeepToxLab",
    ]
    assert all(
        item["applicability_domain_status"] == "unknown"
        for item in baseline["predictions"]
    )


def test_unselected_unknown_source_does_not_poison_valid_roster():
    state = _state()
    state.update(
        {
            "resolved_target_endpoints": ["hepatotoxicity"],
            "resolved_mandatory_endpoints": ["hepatotoxicity"],
        }
    )
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4, "ProTox-3.0": 0.5},
    )
    candidate = _result(
        "candidate",
        {"ADMETlab 3.0": 0.4, "DeepToxLab": 0.2, "ProTox-3.0": 0.3},
    )
    for result in (baseline, candidate):
        for item in result["predictions"]:
            if item["source_id"] == "ADMETlab 3.0":
                item["applicability_domain_status"] = "unknown"
            if item["source_id"] == "ProTox-3.0":
                item.update(
                    {
                        "raw_class_label": "toxic",
                        "class_confidence": item["normalized_risk"],
                        "reported_toxic_probability": None,
                        "raw_value": None,
                        "raw_unit": None,
                        "risk_transform_id": "binary_label_confidence_to_risk",
                    }
                )

    comparison = graph._compare_structure_results(state, baseline, candidate)

    assert comparison["status"] == "completed"
    assert comparison["endpoint_comparisons"]["hepatotoxicity"]["roster"] == [
        "DeepToxLab",
        "ProTox-3.0",
    ]
    assert "applicability_domain_unknown::hepatotoxicity::ADMETlab 3.0" not in comparison["comparison_failures"]


def test_baseline_freezes_resolved_rosters_and_source_contracts_into_final_hash():
    state = _state()
    state.update(
        {
            "smiles": "CCO",
            "optimization_run_id": "opt-1",
            "evaluation_contract_hash": "configured-hash",
            "resolved_target_endpoints": ["hepatotoxicity"],
            "resolved_mandatory_endpoints": ["hepatotoxicity", "herg", "ames"],
        }
    )
    baseline = _result(
        "baseline",
        {"ADMETlab 3.0": 0.8, "DeepToxLab": 0.4},
    )
    baseline["evaluation_contract_hash"] = "configured-hash"
    _add_endpoint(
        baseline,
        "herg",
        {"ADMETlab 3.0": "herg", "DeepToxLab": "herg_i"},
        {"ADMETlab 3.0": 0.3, "DeepToxLab": 0.2},
    )
    _add_endpoint(
        baseline,
        "ames",
        {"ADMETlab 3.0": "ames", "DeepToxLab": "ames_ta97"},
        {"ADMETlab 3.0": 0.2, "DeepToxLab": 0.1},
    )

    frozen, snapshot, status = graph._freeze_evaluation_contract_with_baseline(
        state, baseline
    )

    assert status == "ready"
    assert frozen["evaluation_contract_hash"] != "configured-hash"
    assert snapshot["configured_evaluation_contract_hash"] == "configured-hash"
    assert snapshot["resolved_source_rosters"]["hepatotoxicity"] == [
        "ADMETlab 3.0",
        "DeepToxLab",
    ]
    assert set(snapshot["resolved_source_contracts"]) == {
        "ADMETlab 3.0",
        "DeepToxLab",
    }


def test_policy_validation_rejects_incomplete_source_contract_and_weights():
    policy = load_ranking_policy(POLICY_PATH)
    broken = {**policy, "endpoints": {key: dict(value) for key, value in policy["endpoints"].items()}}
    broken["endpoints"]["ames"]["source_candidates"] = [
        {"id": "ADMETlab 3.0", "transform": "missing_transform"},
        {"id": "DeepToxLab", "transform": "probability_identity"},
    ]
    broken["endpoints"]["ames"]["source_weights"] = {"ADMETlab 3.0": -1.0}

    with pytest.raises(ValueError, match="transform"):
        validate_ranking_policy(broken)

    broken["endpoints"]["ames"]["source_candidates"] = [
        {"id": "ADMETlab 3.0", "transform": "probability_identity"},
        {"id": "DeepToxLab", "transform": "probability_identity"},
    ]
    with pytest.raises(ValueError, match="weights"):
        validate_ranking_policy(broken)


def test_prepare_node_persists_resolved_policy_and_config_hashes():
    state = _state()
    state["smiles"] = "CCO"
    state["config"]["detox_optimization"]["admetopt"] = {"mode": "manual_import"}

    prepared = graph._prepare_admetopt_request_node(state)

    assert len(prepared["policy_hash"]) == 64
    assert len(prepared["config_hash"]) == 64
    assert prepared["resolved_target_endpoints"] == ["hepatotoxicity"]


def test_prepare_node_builds_readable_ranking_audit():
    state = _state()
    state["smiles"] = "CCO"
    state["config"]["detox_optimization"].update(
        {
            "admetopt": {"mode": "manual_import"},
            "preselection": {"evaluation_k": 5},
            "ranking": {
                "recommendation_k": 2,
                "utility_tie_tolerance": 0.000001,
                "portfolio_quality_weight": 0.75,
                "portfolio_similarity_ceiling": 0.85,
                "weights": {
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.3,
                    "developability": 0.2,
                },
            },
        }
    )

    prepared = graph._prepare_admetopt_request_node(state)
    audit = prepared["detox_ranking_audit"]

    assert audit["policy_id"] == "detox-ranking-v1"
    assert audit["effective_config"]["ranking"]["recommendation_k"] == 2
    assert audit["resolver"]["resolver_id"] == "detox-default-composites-v1"
    assert len(audit["resolver"]["resolver_hash"]) == 64
    assert "dili" in audit["resolver"]["resolved_component_sets"]["hepatotoxicity"]["ADMETlab 3.0"]
    assert audit["endpoint_weights"] == {"hepatotoxicity": 3.0}
    assert audit["thresholds"]["portfolio_similarity_ceiling"] == 0.85
    assert audit["efficacy_evidence_type"] == "structural_proxy"
    assert "not activity evidence" in audit["efficacy_evidence_statement"]


def test_prepare_contract_and_audit_include_registry_snapshot():
    state = _state()
    state["smiles"] = "CCO"
    state["config"]["detox_optimization"]["admetopt"] = {"mode": "manual_import"}

    prepared = graph._prepare_admetopt_request_node(state)
    audit = prepared["detox_ranking_audit"]

    assert audit["endpoint_registry_snapshot_id"] == "toxicity-endpoint-registry-v1"
    assert len(audit["endpoint_registry_snapshot_hash"]) == 64
    assert "dili" in audit["endpoint_registry_snapshot"]
    assert len(prepared["evaluation_contract_hash"]) == 64


def test_registry_snapshot_is_part_of_evaluation_contract(monkeypatch):
    state = _state()
    original_hash = graph._build_evaluation_contract_hash(state)

    monkeypatch.setattr(
        graph,
        "endpoint_registry_snapshot",
        lambda: {"synthetic": {"canonical_name": "synthetic"}},
    )
    changed_hash = graph._build_evaluation_contract_hash(state)
    assert changed_hash != original_hash

    monkeypatch.setattr(graph, "endpoint_registry_snapshot", lambda: {})
    with pytest.raises(PolicyValidationError, match="snapshot required"):
        graph._build_evaluation_contract_hash(state)


def test_prepare_rejects_invalid_ranking_group_weight_contract():
    state = _state()
    state["smiles"] = "CCO"
    state["config"]["detox_optimization"].update(
        {
            "admetopt": {"mode": "manual_import"},
            "ranking": {
                "weights": {
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.5,
                    "developability": 0.5,
                }
            },
        }
    )

    with pytest.raises(ValueError, match="sum to 1"):
        graph._prepare_admetopt_request_node(state)

    state["config"]["detox_optimization"]["ranking"]["weights"] = {
        "toxicity_improvement": 0.5,
        "efficacy_proxy": 0.5,
    }
    with pytest.raises(ValueError, match="exactly"):
        graph._prepare_admetopt_request_node(state)


# ── Extended policy: fixed panel + optional endpoints ────────────────────


EXTENDED_POLICY_PATH = (
    Path(__file__).parents[1] / "configs" / "detox_ranking_policy_extended.yaml"
)


def test_extended_policy_loads_and_keeps_fixed_panel_hashes_stable():
    extended = load_ranking_policy(
        EXTENDED_POLICY_PATH, expected_policy_id="detox-ranking-v2-extended"
    )
    base = load_ranking_policy(POLICY_PATH, expected_policy_id="detox-ranking-v1")

    assert optional_policy_endpoints(extended) == [
        "reproductive_toxicity",
        "developmental_toxicity",
        "neurotoxicity",
    ]
    for endpoint in base["fixed_endpoints"]:
        assert extended["endpoints"][endpoint] == base["endpoints"][endpoint]
    assert extended["composite_resolver"]["endpoint_components"][
        "hepatotoxicity"
    ] == base["composite_resolver"]["endpoint_components"]["hepatotoxicity"]


def test_extended_policy_resolves_optional_targets_and_aliases():
    policy = load_ranking_policy(
        EXTENDED_POLICY_PATH, expected_policy_id="detox-ranking-v2-extended"
    )

    assert resolve_target_endpoints(policy, ["生殖毒性"]) == ["reproductive_toxicity"]
    assert resolve_target_endpoints(policy, ["reprotox"]) == ["reproductive_toxicity"]
    assert resolve_target_endpoints(policy, ["发育毒性"]) == ["developmental_toxicity"]
    source_req = source_contract_requirements(policy, "reproductive_toxicity")
    assert source_req["required_source_count"] == 1
    assert [item["id"] for item in source_req["source_candidates"]] == ["DeepToxLab"]


def test_base_policy_still_rejects_optional_endpoints():
    policy = load_ranking_policy(POLICY_PATH, expected_policy_id="detox-ranking-v1")

    with pytest.raises(PolicyValidationError, match="unsupported endpoint"):
        resolve_target_endpoints(policy, ["reproductive_toxicity"])


def test_optional_endpoints_validation_rejects_bad_declarations():
    base = load_ranking_policy(POLICY_PATH, expected_policy_id="detox-ranking-v1")

    duplicate = deepcopy(base)
    duplicate["optional_endpoints"] = ["hepatotoxicity", "hepatotoxicity"]
    with pytest.raises(PolicyValidationError, match="non-empty unique"):
        validate_ranking_policy(duplicate)

    unknown = deepcopy(base)
    unknown["optional_endpoints"] = ["nephrotoxicity"]
    with pytest.raises(PolicyValidationError, match="reference endpoint rows"):
        validate_ranking_policy(unknown)

    overlaps_fixed = deepcopy(base)
    overlaps_fixed["optional_endpoints"] = ["herg"]
    with pytest.raises(PolicyValidationError, match="duplicate fixed"):
        validate_ranking_policy(overlaps_fixed)

    critical = deepcopy(base)
    critical["composite_resolver"]["endpoint_components"]["carcinogenicity_critical"] = (
        deepcopy(
            critical["composite_resolver"]["endpoint_components"]["carcinogenicity"]
        )
    )
    critical["endpoints"]["carcinogenicity_critical"] = {
        **critical["endpoints"]["carcinogenicity"],
        "critical_when_not_targeted": True,
    }
    critical["optional_endpoints"] = ["carcinogenicity_critical"]
    with pytest.raises(PolicyValidationError, match="critical_when_not_targeted"):
        validate_ranking_policy(critical)

    missing = deepcopy(base)
    with pytest.raises(PolicyValidationError, match="exactly five"):
        validate_ranking_policy({**missing, "fixed_endpoints": ["herg"]})
