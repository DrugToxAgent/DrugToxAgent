from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import ANY, patch

import pytest
import yaml

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents import graph  # noqa: E402
from main import format_report  # noqa: E402


def _detox_state() -> dict:
    return {
        "run_id": "detox-run-1",
        "smiles": "CCO",
        "drug_name": "ethanol",
        "target_endpoints": ["DILI"],
        "config": {
            "detox_optimization": {
                "enabled": True,
                "auto_accept_consensus_review": True,
                "ranking": {
                    "weights": {
                        "toxicity_improvement": 0.5,
                        "efficacy_proxy": 0.3,
                        "developability": 0.2,
                    }
                },
            }
        },
        "final_toxicity_assessment": {
            "verdict": "toxic",
            "summary": "requires detox optimization",
        },
        "agent_status": {},
    }


def test_graph_registers_detox_topk_nodes():
    compiled = graph.create_drugtox_graph()
    node_names = set(compiled.nodes.keys())
    assert graph.PREPARE_ADMETOPT in node_names
    assert graph.RUN_ADMETOPT in node_names
    assert graph.EVALUATE_STRUCTURE_BASELINE in node_names
    assert graph.EVALUATE_ADMETOPT_CANDIDATES in node_names
    assert graph.REDUCE_CANDIDATE_EVALUATIONS in node_names
    assert graph.ENRICH_SOLUBILITY in node_names
    assert graph.RANK_ADMETOPT_CANDIDATES in node_names
    assert graph.PUBLISH_CANDIDATE_PORTFOLIO in node_names
    assert graph.FINALIZE_RUN_AUDIT in node_names
    assert any(
        edge.source == graph.CONSENSUS_REVIEW
        and edge.target == graph.FINALIZE_RUN_AUDIT
        for edge in compiled.get_graph().edges
    )


def test_resolved_target_endpoints_rejects_targets_missing_from_policy():
    policy = graph.load_ranking_policy("configs/detox_ranking_policy.yaml")

    with pytest.raises(ValueError, match="unsupported endpoint"):
        graph._resolved_target_endpoints(
            {"target_endpoints": ["neurotoxicity"]},
            policy,
        )


def test_consensus_review_routes_to_detox_path_without_interrupt_when_enabled():
    state = _detox_state()

    with patch.object(graph, "interrupt", side_effect=AssertionError("interrupt should be skipped")):
        result = graph._consensus_review_node(state)

    assert result.goto == graph.PREPARE_ADMETOPT


def test_consensus_next_node_prefers_detox_path_when_enabled():
    state = _detox_state()

    next_node = graph._consensus_next_node(state, state["final_toxicity_assessment"])

    assert next_node == graph.PREPARE_ADMETOPT


def test_non_detox_run_finalizes_disabled_solubility_audit_without_provider_call():
    state = _detox_state()
    state["optimization_context"] = {
        "solubility_enabled": False,
        "solubility_intent_audit": {"selection_channel": "api_default"},
    }

    with patch.object(
        graph,
        "predict_solubility_run",
        side_effect=AssertionError("provider must not be called"),
    ):
        finalized = graph._finalize_run_audit_node(state)

    audit = finalized["solubility_audit"]
    assert audit["enabled"] is False
    assert audit["status_statement_zh"] == "未启用、未计算、未参与排序"
    assert audit["intent_audit"] == {"selection_channel": "api_default"}


def test_non_detox_run_records_enabled_but_not_applicable_without_provider_call():
    state = _detox_state()
    state["optimization_context"] = {
        "solubility_enabled": True,
        "solubility_intent_audit": {"selection_channel": "api_explicit"},
    }

    with patch.object(
        graph,
        "predict_solubility_run",
        side_effect=AssertionError("provider must not be called"),
    ):
        finalized = graph._finalize_run_audit_node(state)

    audit = finalized["solubility_audit"]
    assert audit["enabled"] is True
    assert audit["status"] == "not_applicable_no_detox_ranking"
    assert audit["actual_provider"] is None
    assert audit["provider_attempts"] == {}
    assert audit["intent_audit"] == {"selection_channel": "api_explicit"}


def test_detox_blocked_run_does_not_fallback_to_legacy_bioisostere():
    state = _detox_state()
    state["optimization_candidates"] = []
    state["candidate_ranking_results"] = []
    state["final_toxicity_assessment"] = {
        "verdict": "toxic",
        "summary": "requires detox optimization",
    }

    published = graph._publish_candidate_portfolio_node(state)

    assert published["final_toxicity_assessment"]["recommendation"] == "No validated recommendation."
    assert "bioisostere" not in published["final_toxicity_assessment"]["summary"].lower()


def test_publish_ignores_historical_ranking_rows_from_other_contracts():
    state = _detox_state()
    state.update(
        {
            "optimization_run_id": "new-run",
            "evaluation_contract_hash": "new-contract",
            "candidate_ranking_results": [
                {
                    "optimization_run_id": "old-run",
                    "evaluation_contract_hash": "old-contract",
                    "candidate_id": "old-candidate",
                    "final_rank": 1,
                    "portfolio_position": 1,
                },
                {
                    "optimization_run_id": "new-run",
                    "evaluation_contract_hash": "new-contract",
                    "candidate_id": "new-candidate",
                    "final_rank": 1,
                    "portfolio_position": 1,
                },
            ],
        }
    )

    published = graph._publish_candidate_portfolio_node(state)

    assert "new-candidate" in published["final_toxicity_assessment"]["recommendation"]
    assert "old-candidate" not in published["final_toxicity_assessment"]["recommendation"]


def test_format_report_ignores_historical_ranking_rows_from_other_contracts():
    report = format_report(
        {
            "run_id": "run-new",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "optimization_run_id": "new-run",
            "evaluation_contract_hash": "new-contract",
            "final_toxicity_assessment": {"verdict": "requires_modification"},
            "candidate_ranking_results": [
                {
                    "optimization_run_id": "old-run",
                    "evaluation_contract_hash": "old-contract",
                    "candidate_id": "old-candidate",
                    "final_rank": 1,
                    "portfolio_position": 1,
                },
                {
                    "optimization_run_id": "new-run",
                    "evaluation_contract_hash": "new-contract",
                    "candidate_id": "new-candidate",
                    "final_rank": 1,
                    "portfolio_position": 1,
                },
            ],
            "paired_candidate_comparisons": [
                {
                    "optimization_run_id": "old-run",
                    "evaluation_contract_hash": "old-contract",
                    "candidate_id": "old-candidate",
                },
                {
                    "optimization_run_id": "new-run",
                    "evaluation_contract_hash": "new-contract",
                    "candidate_id": "new-candidate",
                },
            ],
            "detox_ranking_diagnostics": {},
        }
    )

    detox = report["detox_optimization"]
    assert [item["candidate_id"] for item in detox["candidate_ranking_results"]] == [
        "new-candidate"
    ]
    assert [
        item["candidate_id"] for item in detox["paired_candidate_comparisons"]
    ] == ["new-candidate"]


def test_run_admetopt_job_accepts_manual_import_runtime_path(tmp_path: pathlib.Path):
    artifact = tmp_path / "admetopt_download.csv"
    artifact.write_text(
        ",smi,qed,sa,sca\n0,CCN,0.64,3.1,[*]c1ccccc1[*]\n",
        encoding="utf-8",
    )
    state = _detox_state()
    state["config"]["detox_optimization"]["admetopt"] = {
        "mode": "manual_import",
        "manual_import_artifact_path": str(artifact),
    }
    state["detox_request"] = {
        "request_payload": {"query_mol": "CCO", "query_prop": {}, "opt": {}},
        "selected_scaffold": "CC",
        "protected_substructures": ["O"],
        "protected_scaffold_source": "explicit",
    }

    result = graph._run_admetopt_job_node(state)

    assert result["admetopt_job"]["artifact_path"] == str(artifact)
    assert result["optimization_candidates"][0]["canonical_smiles"] == "CCN"


def test_run_admetopt_job_resumes_matching_http_job_without_resubmission():
    state = _detox_state()
    state["config"]["detox_optimization"]["admetopt"] = {
        "mode": "experimental_http",
        "allow_external_submission": True,
    }
    state["detox_request"] = {
        "request_payload": {
            "query_mol": "CCO",
            "query_prop": {"DILI": "non-toxic"},
            "opt": {"beam_size": 4},
        },
        "selected_scaffold": "[*]CC[*]",
        "protected_substructures": ["O"],
        "protected_scaffold_source": "explicit",
    }
    expected_request = {
        "query_mol": {"smi": "CCO", "sca": "[*]CC[*]", "id": [1, 2]},
        "query_prop": {"DILI": "non-toxic"},
        "opt": {"beam_size": 4},
    }
    state["admetopt_job"] = {
        "source_mode": "experimental_http",
        "job_id": "job-existing",
        "request_hash": graph.build_admetopt_request_hash(expected_request),
        "request_payload": expected_request,
        "submit_raw_payload_ref": "raw://submit-existing",
    }
    poll_payload = {
        "job_id": "job-existing",
        "status": "completed",
        "rec_sca": [{"smi": "CCN", "qed": 0.6, "sa": 3.0}],
        "raw_payload_ref": "raw://poll-existing",
    }

    with (
        patch.object(
            graph,
            "discover_scaffolds",
            return_value={
                "scaffolds": ["[*]CC[*]"],
                "entries": [{"smi": "[*]CC[*]", "id": [1, 2]}],
            },
        ) as discover,
        patch.object(graph, "submit_admetopt_job") as submit,
        patch.object(graph, "poll_admetopt_job", return_value=poll_payload) as poll,
        patch.object(
            graph,
            "download_admetopt_job",
            return_value={
                "job_id": "job-existing",
                "payload_text": ",smi,qed,sa\n0,CCN,0.6,3.0\n",
                "raw_payload_ref": "raw://download-existing",
            },
        ),
        patch.object(
            graph,
            "_preselect_normalized_candidates",
            return_value={
                "status": "complete",
                "enriched_candidates": [],
                "cohort": [],
                "protected_region": {},
            },
        ),
    ):
        result = graph._run_admetopt_job_node(state)

    submit.assert_not_called()
    discover.assert_not_called()
    poll.assert_called_once_with("job-existing", config=ANY)
    assert result["admetopt_job"]["job_id"] == "job-existing"
    assert result["admetopt_job"]["resumed"] is True


def test_run_admetopt_job_preserves_submission_metadata_when_polling_fails():
    state = _detox_state()
    state["config"]["detox_optimization"]["admetopt"] = {
        "mode": "experimental_http",
        "allow_external_submission": True,
    }
    state["detox_request"] = {
        "request_payload": {
            "query_mol": "CCO",
            "query_prop": {"DILI": "non-toxic"},
            "opt": {"beam_size": 4},
        },
        "selected_scaffold": "[*]CC[*]",
        "protected_substructures": ["O"],
        "protected_scaffold_source": "explicit",
    }
    with (
        patch.object(
            graph,
            "discover_scaffolds",
            return_value={
                "scaffolds": ["[*]CC[*]"],
                "entries": [{"smi": "[*]CC[*]", "id": [1, 2]}],
            },
        ),
        patch.object(
            graph,
            "submit_admetopt_job",
            return_value={
                "job_id": "job-new",
                "request_payload": {
                    "query_mol": {"smi": "CCO", "sca": "[*]CC[*]", "id": [1, 2]},
                    "query_prop": {"DILI": "non-toxic"},
                    "opt": {"beam_size": 4},
                },
                "request_hash": "request-new",
                "raw_payload_ref": "raw://submit-new",
            },
        ),
        patch.object(
            graph,
            "poll_admetopt_job",
            side_effect=graph.ADMEToptError("admetopt_unavailable"),
        ),
    ):
        result = graph._run_admetopt_job_node(state)

    assert result["admetopt_job"]["status"] == "blocked"
    assert result["admetopt_job"]["source_mode"] == "experimental_http"
    assert result["admetopt_job"]["job_id"] == "job-new"
    assert result["admetopt_job"]["request_hash"] == "request-new"
    assert result["admetopt_job"]["submit_raw_payload_ref"] == "raw://submit-new"


def test_candidate_evaluation_respects_evaluation_k_limit():
    state = _detox_state()
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"
    state["config"]["detox_optimization"]["preselection"] = {"evaluation_k": 1}
    state["optimization_candidates"] = [
        {"candidate_id": "cand-1", "candidate_smiles": "CCN", "canonical_smiles": "CCN"},
        {"candidate_id": "cand-2", "candidate_smiles": "CCC", "canonical_smiles": "CCC"},
    ]
    state["candidate_evaluation_cohort"] = [state["optimization_candidates"][0]]

    seen = []

    def _fake_toxicity(candidate_state):
        seen.append({
            "candidate_id": candidate_state["candidate_evaluation"]["candidate_id"],
            "requested_endpoints": candidate_state["candidate_evaluation"]["requested_endpoints"],
            "run_id": candidate_state["run_id"],
        })
        return {
            "structure_toxicity_results": [
                {
                    "optimization_run_id": "opt-1",
                    "subject_id": candidate_state["candidate_evaluation"]["subject_id"],
                    "candidate_id": candidate_state["candidate_evaluation"]["candidate_id"],
                    "evaluation_contract_hash": "eval-1",
                    "evaluation_run_id": f"run-{candidate_state['candidate_evaluation']['candidate_id']}",
                    "subject_role": "candidate",
                    "status": "completed",
                    "requested_endpoints": ["DILI"],
                    "predictions": [],
                    "source_status": {},
                    "source_contracts": {},
                    "out_of_domain_endpoints": [],
                    "errors": [],
                }
            ]
        }

    with patch.object(graph, "toxicity_agent_node", side_effect=_fake_toxicity):
        result = graph._evaluate_admetopt_candidates_node(state)

    assert seen[0]["candidate_id"] == "cand-1"
    assert seen[0]["requested_endpoints"] == [
        "hepatotoxicity",
        "herg",
        "ames",
        "carcinogenicity",
        "respiratory_toxicity",
    ]
    assert seen[0]["run_id"] == graph.build_evaluation_run_id(
        "opt-1", "cand-1", "eval-1", "candidate"
    )
    assert len(result["structure_toxicity_results"]) == 1


def test_candidate_evaluation_uses_bounded_concurrency_and_isolates_failures():
    state = _detox_state()
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"
    state["config"]["detox_optimization"]["toxicity_evaluation"] = {"concurrency": 2}
    state["candidate_evaluation_cohort"] = [
        {"candidate_id": "failed", "canonical_smiles": "CCN"},
        {"candidate_id": "completed", "canonical_smiles": "CCC"},
    ]

    def _fake_toxicity(candidate_state):
        candidate_id = candidate_state["candidate_evaluation"]["candidate_id"]
        if candidate_id == "failed":
            raise RuntimeError("synthetic candidate failure")
        return {
            "structure_toxicity_results": [{
                "optimization_run_id": "opt-1",
                "subject_id": candidate_id,
                "candidate_id": candidate_id,
                "evaluation_contract_hash": "eval-1",
                "evaluation_run_id": f"run-{candidate_id}",
                "subject_role": "candidate",
                "status": "completed",
                "requested_endpoints": ["hepatotoxicity", "herg", "ames"],
                "predictions": [],
                "source_status": {},
                "source_contracts": {},
                "out_of_domain_endpoints": [],
                "errors": [],
            }]
        }

    with (
        patch.object(graph, "toxicity_agent_node", side_effect=_fake_toxicity),
        patch.object(graph, "ThreadPoolExecutor", wraps=ThreadPoolExecutor) as executor,
    ):
        result = graph._evaluate_admetopt_candidates_node(state)

    executor.assert_called_once_with(max_workers=2)
    by_id = {
        item["candidate_id"]: item
        for item in result["structure_toxicity_results"]
    }
    assert by_id["failed"]["status"] == "failed"
    assert by_id["completed"]["status"] == "completed"
    assert by_id["failed"]["evaluation_run_id"] != by_id["completed"]["evaluation_run_id"]
    assert "failed" in result["warnings"][0]


def test_zero_eligible_candidates_do_not_invoke_toxicity(tmp_path: pathlib.Path):
    artifact = tmp_path / "admetopt_parent_only.csv"
    artifact.write_text(
        ",smi,qed,sa,sca\n0,CCO,0.4,2.0,CC\n",
        encoding="utf-8",
    )
    state = _detox_state()
    state["config"]["detox_optimization"].update(
        {
            "admetopt": {
                "mode": "manual_import",
                "manual_import_artifact_path": str(artifact),
            },
            "preselection": {
                "evaluation_k": 1,
                "min_parent_similarity": 0.0,
                "max_sa": 10.0,
            },
        }
    )
    state["detox_request"] = {
        "request_payload": {"query_mol": "CCO", "query_prop": {}, "opt": {}},
        "selected_scaffold": "CC",
        "protected_substructures": ["O"],
        "protected_scaffold_source": "explicit",
    }

    run_result = graph._run_admetopt_job_node(state)
    evaluation_state = {**state, **run_result, "evaluation_contract_hash": "eval-1"}

    assert run_result["admetopt_job"]["preselection_status"] == "no_eligible_candidates"
    assert len(run_result["optimization_candidates"]) == 1
    assert run_result["candidate_evaluation_cohort"] == []
    with patch.object(graph, "toxicity_agent_node", side_effect=AssertionError("toxicity must not run")):
        assert graph._evaluate_structure_only_baseline_node(evaluation_state) == {
            "structure_toxicity_results": []
        }
        assert graph._evaluate_admetopt_candidates_node(evaluation_state) == {
            "structure_toxicity_results": []
        }


def test_format_report_exposes_detox_ranking_summary():
    report = format_report(
        {
            "run_id": "detox-run-2",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {
                "verdict": "requires_modification",
                "summary": "Top-K generated no validated recommendation",
                "recommendation": "No validated recommendation.",
            },
            "optimization_run_id": "opt-1",
            "policy_hash": "policy-1",
            "config_hash": "config-1",
            "evaluation_contract_hash": "eval-1",
            "paired_candidate_comparisons": [{
                "optimization_run_id": "opt-1",
                "evaluation_contract_hash": "eval-1",
                "candidate_id": "cand-1",
                "raw_evidence": {"DILI": [0.8, 0.4]},
            }],
            "detox_ranking_audit": {
                "policy_id": "detox-ranking-v1",
                "efficacy_evidence_statement": "Structural retention is a proxy, not activity evidence.",
                "resolved_target_endpoints": ["hepatotoxicity"],
            },
            "candidate_ranking_results": [
                {
                    "optimization_run_id": "opt-1",
                    "candidate_id": "cand-1",
                    "evaluation_contract_hash": "eval-1",
                    "constraint_status": "passed",
                    "constraint_violations": [],
                    "efficacy_evidence_type": "structural_proxy",
                    "raw_objectives": {"toxicity::DILI": 0.4},
                    "robust_objectives": {"toxicity::DILI": 0.3},
                    "desirabilities": {"toxicity::DILI": 0.3, "efficacy_proxy": 0.8},
                    "pareto_front": 1,
                    "weighted_geometric_utility": 0.42,
                    "crowding_distance": 1.0,
                    "final_rank": 1,
                    "portfolio_position": 1,
                    "decision_status": "eligible",
                }
            ],
        }
    )

    assert "detox_optimization" in report
    assert report["detox_optimization"]["optimization_run_id"] == "opt-1"
    assert report["detox_optimization"]["ranked_candidates"] == 1
    assert report["detox_optimization"]["portfolio_candidates"] == 1
    assert report["detox_optimization"]["policy_hash"] == "policy-1"
    assert report["detox_optimization"]["config_hash"] == "config-1"
    assert report["detox_optimization"]["evaluation_contract_hash"] == "eval-1"
    assert report["detox_optimization"]["paired_candidate_comparisons"][0]["candidate_id"] == "cand-1"
    assert report["detox_optimization"]["audit"]["policy_id"] == "detox-ranking-v1"
    assert "not activity evidence" in report["detox_optimization"]["audit"]["efficacy_evidence_statement"]


def test_rank_node_reports_no_eligible_candidates_diagnostic():
    state = _detox_state()
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"
    state["optimization_candidates"] = [
        {
            "optimization_run_id": "opt-1",
            "candidate_id": "blocked",
            "canonical_smiles": "CCN",
            "scaffold_retention": 0.9,
            "parent_similarity": 0.8,
            "qed": 0.8,
            "sa_score": 3.0,
            "eligibility_failures": ["protected_scaffold_undefined"],
        }
    ]
    state["candidate_evaluation_cohort"] = list(state["optimization_candidates"])
    state["paired_candidate_comparisons"] = [
        {
            "optimization_run_id": "opt-1",
            "candidate_id": "blocked",
            "evaluation_contract_hash": "eval-1",
            "status": "completed",
            "comparison_failures": [],
            "mandatory_coverage": 1.0,
            "endpoint_comparisons": {
                "DILI": {"delta": 0.4, "robust_delta": 0.3, "aggregate_disagreement": 0.1}
            },
        }
    ]

    result = graph._rank_admetopt_candidates_node(state)

    assert result["detox_ranking_diagnostics"]["status"] == "no_eligible_candidates"
    assert result["candidate_ranking_results"][0]["final_rank"] is None
    assert "protected_scaffold_undefined" in result["candidate_ranking_results"][0]["constraint_violations"]


def test_rank_node_uses_resolved_endpoint_instead_of_raw_alias():
    state = _detox_state()
    state.update(
        {
            "target_endpoints": ["DILI"],
            "resolved_target_endpoints": ["hepatotoxicity"],
            "optimization_candidates": [
                {
                    "optimization_run_id": "opt-1",
                    "candidate_id": "cand-1",
                    "canonical_smiles": "CCN",
                    "scaffold_retention": 0.9,
                    "parent_similarity": 0.8,
                    "qed": 0.8,
                    "sa_score": 3.0,
                    "eligibility_failures": [],
                }
            ],
            "paired_candidate_comparisons": [
                {
                    "optimization_run_id": "opt-1",
                    "candidate_id": "cand-1",
                    "evaluation_contract_hash": "eval-1",
                    "status": "completed",
                    "comparison_failures": [],
                    "mandatory_coverage": 1.0,
                    "aggregate_disagreement": 0.1,
                    "endpoint_comparisons": {
                        "hepatotoxicity": {
                            "delta": 0.4,
                            "robust_delta": 0.3,
                            "aggregate_disagreement": 0.1,
                        },
                        "herg": {"delta": 0.0, "robust_delta": 0.0, "aggregate_disagreement": 0.1},
                        "ames": {"delta": 0.0, "robust_delta": 0.0, "aggregate_disagreement": 0.1},
                        "carcinogenicity": {
                            "delta": 0.0,
                            "robust_delta": 0.0,
                            "aggregate_disagreement": 0.1,
                        },
                        "respiratory_toxicity": {
                            "delta": 0.0,
                            "robust_delta": 0.0,
                            "aggregate_disagreement": 0.1,
                        },
                    },
                }
            ],
        }
    )
    state["candidate_evaluation_cohort"] = list(state["optimization_candidates"])
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"

    result = graph._rank_admetopt_candidates_node(state)

    row = result["candidate_ranking_results"][0]
    assert row["final_rank"] == 1
    assert "toxicity::hepatotoxicity" in row["raw_objectives"]
    assert "toxicity::DILI" not in row["raw_objectives"]


def test_rank_node_excludes_generated_candidates_outside_evaluation_cohort():
    state = _detox_state()
    evaluated = {
        "optimization_run_id": "opt-1",
        "candidate_id": "evaluated",
        "canonical_smiles": "CCN",
        "scaffold_retention": 0.9,
        "parent_similarity": 0.8,
        "qed": 0.8,
        "sa_score": 3.0,
    }
    state["optimization_candidates"] = [
        evaluated,
        {**evaluated, "candidate_id": "generation-only", "canonical_smiles": "CCC"},
    ]
    state["candidate_evaluation_cohort"] = [evaluated]
    state["paired_candidate_comparisons"] = [{
        "optimization_run_id": "opt-1",
        "candidate_id": "evaluated",
        "evaluation_contract_hash": "eval-1",
        "status": "completed",
        "comparison_failures": [],
        "mandatory_coverage": 1.0,
        "aggregate_disagreement": 0.0,
        "endpoint_comparisons": {
            "hepatotoxicity": {"delta": 0.2, "robust_delta": 0.2},
            "herg": {"delta": 0.0, "robust_delta": 0.0},
            "ames": {"delta": 0.0, "robust_delta": 0.0},
        },
    }]
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"

    result = graph._rank_admetopt_candidates_node(state)

    assert [item["candidate_id"] for item in result["candidate_ranking_results"]] == [
        "evaluated"
    ]
    assert result["candidate_ranking_results"][0]["evaluation_contract_hash"] == "eval-1"


def test_ranker_config_uses_policy_objective_priorities():
    state = _detox_state()
    state["resolved_target_endpoints"] = ["hepatotoxicity", "ames"]

    config = graph._hybrid_ranker_config(state)

    assert config.endpoint_weights == {"hepatotoxicity": 3.0, "ames": 3.0}


def test_prepare_rejects_recommendation_k_above_evaluation_k():
    state = _detox_state()
    state["smiles"] = "CCO"
    state["config"]["detox_optimization"].update(
        {
            "preselection": {"evaluation_k": 2},
            "ranking": {
                "recommendation_k": 3,
                "weights": {
                    "toxicity_improvement": 0.5,
                    "efficacy_proxy": 0.3,
                    "developability": 0.2,
                },
            },
        }
    )

    with pytest.raises(ValueError, match="recommendation_k"):
        graph._prepare_admetopt_request_node(state)


def test_prepare_rejects_invalid_concurrency_and_mandatory_endpoint_source():
    state = _detox_state()
    state["config"]["detox_optimization"]["toxicity_evaluation"] = {"concurrency": 0}

    with pytest.raises(ValueError, match="concurrency"):
        graph._prepare_admetopt_request_node(state)

    state["config"]["detox_optimization"]["toxicity_evaluation"] = {"concurrency": 1}
    state["config"]["detox_optimization"]["ranking"]["mandatory_endpoints_source"] = "targets_only"
    with pytest.raises(ValueError, match="mandatory_endpoints_source"):
        graph._prepare_admetopt_request_node(state)


def test_solubility_disabled_skips_provider_and_preserves_frozen_cohort():
    state = _detox_state()
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"
    state["candidate_evaluation_cohort"] = [
        {"candidate_id": "cand-1", "canonical_smiles": "CCN"}
    ]

    with patch.object(
        graph,
        "predict_solubility_run",
        side_effect=AssertionError("disabled runs must not invoke a provider"),
    ):
        result = graph._enrich_solubility_node(state)

    assert result["candidate_evaluation_cohort"] == state["candidate_evaluation_cohort"]
    assert result["solubility_audit"]["status"] == "disabled"
    assert result["solubility_audit"]["status_statement_zh"] == "未启用、未计算、未参与排序"


def test_solubility_enrichment_uses_only_frozen_cohort_and_hashes_actual_provider():
    state = _detox_state()
    state["config"]["detox_optimization"]["solubility"] = {
        "enabled": True,
        "raw_response_cache_dir": "data/solubility_cache",
        "normalization": {"c_abs": -3.0, "s_abs": 1.0, "s_delta": 1.0, "d_floor": 0.1},
        "enabled_group_weights": {
            "toxicity_improvement": 0.5,
            "efficacy_proxy": 0.3,
            "developability": 0.15,
            "solubility": 0.05,
        },
        "within_group_weights": {"absolute_logS": 0.8, "delta_logS": 0.2},
        "hard_min_logS": None,
    }
    state["optimization_run_id"] = "opt-1"
    state["evaluation_contract_hash"] = "eval-1"
    state["config_hash"] = "before-provider"
    state["optimization_candidates"] = [
        {"candidate_id": "cand-1", "canonical_smiles": "CCN"},
        {"candidate_id": "excluded", "canonical_smiles": "CCC"},
    ]
    state["candidate_evaluation_cohort"] = [state["optimization_candidates"][0]]
    provider_result = {
        "enabled": True,
        "status": "complete",
        "actual_provider": "rdkit_esol",
        "fallback_occurred": True,
        "fallback_reason": "admetsar_contract_invalid::unit::0",
        "parent": {"parent_logS": -1.2, "rdkit_version": "2025.09.1"},
        "candidates": {
            "cand-1": {
                "candidate_id": "cand-1",
                "provider": "rdkit_esol",
                "parent_logS": -1.2,
                "candidate_logS": -1.0,
                "delta_logS": 0.2,
                "candidate_provider_record": {"formula_version": "esol_rdkit_refit_v1"},
            }
        },
        "provider_attempts": {
            "rdkit_esol": {
                "rdkit_version": "2025.09.1",
                "formula_version": "esol_rdkit_refit_v1",
            }
        },
        "missing_subject_ids": [],
    }

    with patch.object(graph, "predict_solubility_run", return_value=provider_result) as predict:
        result = graph._enrich_solubility_node(state)

    predict.assert_called_once()
    assert predict.call_args.kwargs["parent_smiles"] == "CCO"
    assert predict.call_args.kwargs["candidate_smiles"] == {"cand-1": "CCN"}
    assert [item["candidate_id"] for item in result["candidate_evaluation_cohort"]] == ["cand-1"]
    assert result["candidate_evaluation_cohort"][0]["solubility"]["delta_logS"] == 0.2
    assert result["config_hash"] != "before-provider"
    assert result["solubility_audit"]["actual_provider"] == "rdkit_esol"
    assert result["solubility_audit"]["fallback_occurred"] is True
    assert result["solubility_audit"]["rdkit_version"] == "2025.09.1"
    assert result["solubility_audit"]["formula_version"] == "esol_rdkit_refit_v1"


def test_enabled_solubility_rejects_incomplete_frozen_normalization():
    state = _detox_state()
    state["config"]["detox_optimization"]["solubility"] = {
        "enabled": True,
        "enabled_group_weights": {
            "toxicity_improvement": 0.5,
            "efficacy_proxy": 0.3,
            "developability": 0.15,
            "solubility": 0.05,
        },
        "within_group_weights": {"absolute_logS": 0.8, "delta_logS": 0.2},
        "normalization": {"c_abs": -3.0, "s_abs": 1.0, "s_delta": 1.0},
        "hard_min_logS": None,
    }

    with pytest.raises(ValueError, match="normalization must match"):
        graph._hybrid_ranker_config(state)


def test_enabled_solubility_accepts_frozen_system_yaml_contract():
    state = _detox_state()
    system_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "system_config.yaml").read_text(encoding="utf-8")
    )
    state["config"] = system_config
    state["config"]["detox_optimization"]["solubility"]["enabled"] = True

    ranker_config = graph._hybrid_ranker_config(state)

    assert ranker_config.solubility_enabled is True
    assert ranker_config.solubility_normalization.c_abs == -3.0


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("endpoint", "other", "endpoint must be ws"),
        ("base_url", "https://example.invalid/", "base_url is frozen"),
    ],
)
def test_solubility_rejects_nonfrozen_http_contract(key, value, message):
    state = _detox_state()
    solubility = {
        "enabled": False,
        "provider": "admetsar2",
        "endpoint": "ws",
        "base_url": "https://lmmd.ecust.edu.cn/admetsar2/result/",
    }
    solubility[key] = value
    state["config"]["detox_optimization"]["solubility"] = solubility

    with pytest.raises(ValueError, match=message):
        graph._hybrid_ranker_config(state)


def test_solubility_actual_provider_changes_config_hash():
    state = _detox_state()
    state["config"]["detox_optimization"]["solubility"] = {"enabled": True}
    admet_hash = graph._config_hash_with_solubility_execution(
        state,
        {"enabled": True, "actual_provider": "admetsar2", "fallback_occurred": False},
    )
    esol_hash = graph._config_hash_with_solubility_execution(
        state,
        {
            "enabled": True,
            "actual_provider": "rdkit_esol",
            "fallback_occurred": True,
            "rdkit_version": "2025.09.1",
            "formula_version": "esol_rdkit_refit_v1",
        },
    )

    assert admet_hash != esol_hash


def test_incomplete_solubility_prevents_final_ranking_and_publication():
    state = _detox_state()
    state["config"]["detox_optimization"]["solubility"] = {
        "enabled": True,
        "enabled_group_weights": {
            "toxicity_improvement": 0.5,
            "efficacy_proxy": 0.3,
            "developability": 0.15,
            "solubility": 0.05,
        },
        "within_group_weights": {"absolute_logS": 0.8, "delta_logS": 0.2},
        "normalization": {"c_abs": -3.0, "s_abs": 1.0, "s_delta": 1.0, "d_floor": 0.1},
        "hard_min_logS": None,
    }
    state.update(
        {
            "optimization_run_id": "opt-1",
            "evaluation_contract_hash": "eval-1",
            "candidate_evaluation_cohort": [
                {
                    "candidate_id": "cand-1",
                    "canonical_smiles": "CCN",
                    "scaffold_retention": 0.9,
                    "parent_similarity": 0.8,
                    "qed": 0.8,
                    "sa_score": 3.0,
                }
            ],
            "paired_candidate_comparisons": [
                {
                    "optimization_run_id": "opt-1",
                    "candidate_id": "cand-1",
                    "evaluation_contract_hash": "eval-1",
                    "status": "completed",
                    "comparison_failures": [],
                    "mandatory_coverage": 1.0,
                    "aggregate_disagreement": 0.1,
                    "endpoint_comparisons": {
                        "hepatotoxicity": {"delta": 0.4, "robust_delta": 0.3},
                        "herg": {"delta": 0.0, "robust_delta": 0.0},
                        "ames": {"delta": 0.0, "robust_delta": 0.0},
                    },
                }
            ],
            "solubility_audit": {
                "enabled": True,
                "status": "incomplete",
                "actual_provider": "rdkit_esol",
                "missing_subject_ids": ["cand-1"],
            },
        }
    )

    ranked = graph._rank_admetopt_candidates_node(state)
    published = graph._publish_candidate_portfolio_node({**state, **ranked})

    assert ranked["detox_ranking_diagnostics"]["status"] == "solubility_incomplete"
    assert ranked["candidate_ranking_results"][0]["final_rank"] is None
    assert "solubility_result_missing" in ranked["candidate_ranking_results"][0]["constraint_violations"]
    assert published["final_toxicity_assessment"]["recommendation"] == (
        "No validated recommendation; required solubility results unavailable."
    )
    assert published["final_toxicity_assessment"]["summary"] == (
        "Detox ranking incomplete; required solubility results were unavailable. "
        "No ranking or recommendation was published."
    )


def test_prepare_empty_target_stops_before_admetopt():
    state = _detox_state()
    state["target_endpoints"] = []

    prepared = graph._prepare_admetopt_request_node(state)

    assert prepared["detox_ranking_diagnostics"]["status"] == "no_optimization_target"
    assert prepared["candidate_evaluation_cohort"] == []
    assert graph._route_after_prepare_admetopt(prepared) == graph.FINALIZE_RUN_AUDIT


def test_prepare_contract_hash_includes_effective_toxicity_provider_config():
    first = _detox_state()
    first["config"]["admetlab"] = {
        "enabled": True,
        "base_url": "https://provider-a.example/",
    }
    second = _detox_state()
    second["config"]["admetlab"] = {
        "enabled": False,
        "base_url": "https://provider-b.example/",
    }

    first_hash = graph._prepare_admetopt_request_node(first)["evaluation_contract_hash"]
    second_hash = graph._prepare_admetopt_request_node(second)["evaluation_contract_hash"]

    assert first_hash != second_hash


def test_reduce_uses_only_current_optimization_and_contract_identity(monkeypatch):
    state = _detox_state()
    state.update(
        {
            "optimization_run_id": "new-run",
            "evaluation_contract_hash": "new-contract",
            "candidate_evaluation_cohort": [{"candidate_id": "new-candidate"}],
            "structure_toxicity_results": [
                {
                    "optimization_run_id": "old-run",
                    "evaluation_contract_hash": "old-contract",
                    "evaluation_run_id": "old-baseline-eval",
                    "subject_id": "old-baseline",
                    "candidate_id": None,
                    "subject_role": "baseline",
                    "status": "completed",
                },
                {
                    "optimization_run_id": "new-run",
                    "evaluation_contract_hash": "new-contract",
                    "evaluation_run_id": "new-baseline-eval",
                    "subject_id": "new-baseline",
                    "candidate_id": None,
                    "subject_role": "baseline",
                    "status": "completed",
                },
                {
                    "optimization_run_id": "old-run",
                    "evaluation_contract_hash": "old-contract",
                    "evaluation_run_id": "old-candidate-eval",
                    "subject_id": "old-candidate",
                    "candidate_id": "old-candidate",
                    "subject_role": "candidate",
                    "status": "completed",
                },
                {
                    "optimization_run_id": "new-run",
                    "evaluation_contract_hash": "new-contract",
                    "evaluation_run_id": "new-candidate-eval",
                    "subject_id": "new-candidate",
                    "candidate_id": "new-candidate",
                    "subject_role": "candidate",
                    "status": "completed",
                },
            ],
        }
    )
    joined = []

    def _capture_compare(_state, baseline, candidate):
        joined.append((baseline["subject_id"], candidate["candidate_id"]))
        return {
            "optimization_run_id": candidate["optimization_run_id"],
            "candidate_id": candidate["candidate_id"],
            "evaluation_contract_hash": candidate["evaluation_contract_hash"],
        }

    monkeypatch.setattr(graph, "_compare_structure_results", _capture_compare)

    result = graph._reduce_candidate_evaluations_node(state)

    assert joined == [("new-baseline", "new-candidate")]
    assert [item["candidate_id"] for item in result["paired_candidate_comparisons"]] == [
        "new-candidate"
    ]


# ── LLM target selection + group-weight override (opt-in) ────────────────


def _llm_selection_state() -> dict:
    state = _detox_state()
    state["config"]["detox_optimization"]["ranking"]["target_endpoints_source"] = (
        "llm_from_consensus"
    )
    state["config"]["detox_optimization"]["policy"] = {
        "path": "configs/detox_ranking_policy_extended.yaml",
        "expected_policy_id": "detox-ranking-v2-extended",
    }
    state["final_toxicity_assessment"] = {
        "verdict": "toxic",
        "summary": "reproductive risk dominates",
    }
    state["consensus_adjusted_predictions"] = {
        "hepatotoxicity": {"fused_score": 0.4},
        "reproductive_toxicity": {"fused_score": 0.6},
    }
    return state


def test_llm_target_selection_disabled_by_default():
    state = _detox_state()

    assert graph._apply_llm_target_selection(state) == {}


def test_llm_target_selection_applies_targets_and_weights(monkeypatch):
    state = _llm_selection_state()

    class _FakeClient:
        def extract_structured(self, prompt, system_prompt, temperature):
            return {
                "target_endpoints": ["reproductive_toxicity", "生殖毒性"],
                "group_weights": {
                    "toxicity_improvement": 2.0,
                    "efficacy_proxy": 1.0,
                    "developability": 1.0,
                },
            }

    monkeypatch.setattr(graph, "get_llm_client", lambda: _FakeClient())

    update = graph._apply_llm_target_selection(state)

    assert update["resolved_target_endpoints"] == [
        "reproductive_toxicity"
    ]
    assert update["ranking_group_weights_override"] == {
        "toxicity_improvement": 0.5,
        "efficacy_proxy": 0.25,
        "developability": 0.25,
    }
    assert update["ranking_target_selection_audit"]["status"] == "applied"


def test_llm_target_selection_invalid_output_falls_back(monkeypatch):
    state = _llm_selection_state()

    class _FakeClient:
        def extract_structured(self, prompt, system_prompt, temperature):
            return {"target_endpoints": ["nephrotoxicity"], "group_weights": {}}

    monkeypatch.setattr(graph, "get_llm_client", lambda: _FakeClient())

    update = graph._apply_llm_target_selection(state)

    assert "resolved_target_endpoints" not in update
    assert update["ranking_target_selection_audit"]["status"] == (
        "fallback_configured_targets"
    )
    assert len(update["warnings"]) == 1


def test_llm_target_selection_llm_failure_falls_back(monkeypatch):
    state = _llm_selection_state()

    def _boom():
        raise RuntimeError("provider down")

    monkeypatch.setattr(graph, "get_llm_client", _boom)

    update = graph._apply_llm_target_selection(state)

    assert "resolved_target_endpoints" not in update
    assert update["ranking_target_selection_audit"]["status"] == (
        "fallback_configured_targets"
    )


def test_prepare_node_applies_llm_selection_end_to_end(monkeypatch):
    state = _llm_selection_state()

    class _FakeClient:
        def extract_structured(self, prompt, system_prompt, temperature):
            return {"target_endpoints": ["reproductive_toxicity"]}

    monkeypatch.setattr(graph, "get_llm_client", lambda: _FakeClient())

    prepared = graph._prepare_admetopt_request_node(state)

    assert prepared["resolved_target_endpoints"] == ["reproductive_toxicity"]
    assert prepared["ranking_target_selection_audit"]["status"] == "applied"
    mandatory = prepared["resolved_mandatory_endpoints"]
    assert "reproductive_toxicity" in mandatory
    # Fixed-panel critical endpoints always join the mandatory set.
    assert "hepatotoxicity" in mandatory
    assert prepared["detox_ranking_audit"]["resolved_target_endpoints"] == [
        "reproductive_toxicity"
    ]


def test_prepare_node_without_selection_keeps_configured_targets():
    state = _llm_selection_state()
    state["config"]["detox_optimization"]["ranking"].pop("target_endpoints_source")

    prepared = graph._prepare_admetopt_request_node(state)

    assert prepared["resolved_target_endpoints"] == ["hepatotoxicity"]
    assert "ranking_target_selection_audit" not in prepared


def test_group_weight_override_feeds_ranker_config():
    state = _llm_selection_state()
    state["ranking_group_weights_override"] = {
        "toxicity_improvement": 0.6,
        "efficacy_proxy": 0.3,
        "developability": 0.1,
    }

    config = graph._hybrid_ranker_config(state)

    assert config.group_weights == {
        "toxicity_improvement": 0.6,
        "efficacy_proxy": 0.3,
        "developability": 0.1,
    }


def test_group_weight_override_ignored_when_solubility_enabled():
    state = _llm_selection_state()
    state["ranking_group_weights_override"] = {
        "toxicity_improvement": 0.6,
        "efficacy_proxy": 0.3,
        "developability": 0.1,
    }
    system_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "system_config.yaml").read_text(encoding="utf-8")
    )
    state["config"] = system_config
    state["config"]["detox_optimization"]["ranking"]["target_endpoints_source"] = (
        "llm_from_consensus"
    )
    state["config"]["detox_optimization"]["policy"] = {
        "path": "configs/detox_ranking_policy_extended.yaml",
        "expected_policy_id": "detox-ranking-v2-extended",
    }
    state["config"]["detox_optimization"]["solubility"]["enabled"] = True
    state["optimization_context"] = {"solubility_enabled": True}

    config = graph._hybrid_ranker_config(state)

    assert config.group_weights["toxicity_improvement"] == 0.5


def test_normalize_group_weights_rejects_invalid_then_normalizes():
    assert graph._normalize_group_weights_override(None) is None
    assert graph._normalize_group_weights_override({"toxicity_improvement": 0.5}) is None
    assert graph._normalize_group_weights_override(
        {
            "toxicity_improvement": 0.0,
            "efficacy_proxy": 0.5,
            "developability": 0.5,
        }
    ) is None
    assert graph._normalize_group_weights_override(
        {
            "toxicity_improvement": float("nan"),
            "efficacy_proxy": 0.5,
            "developability": 0.5,
        }
    ) is None
    normalized = graph._normalize_group_weights_override(
        {
            "toxicity_improvement": 1.0,
            "efficacy_proxy": 1.0,
            "developability": 2.0,
        }
    )
    assert normalized == {
        "toxicity_improvement": 0.25,
        "efficacy_proxy": 0.25,
        "developability": 0.5,
    }


def test_publish_candidate_portfolio_persists_bioisostere_blackboard(tmp_path, monkeypatch):
    from utils.blackboard import TOPIC_ALL, TOPIC_BIOISOSTERE, _FILE_PATHS, query, snapshot

    for topic in TOPIC_ALL:
        monkeypatch.setitem(_FILE_PATHS, topic, str(tmp_path / f"{topic}.json"))
    state = _detox_state()
    state["run_id"] = "bioisostere-bb-run-1"
    state["optimization_run_id"] = "opt-run-1"
    state["evaluation_contract_hash"] = "contract-hash-1"
    state["policy_hash"] = "policy-hash-1"
    state["config_hash"] = "config-hash-1"
    state["resolved_target_endpoints"] = ["dili"]
    state["resolved_mandatory_endpoints"] = ["dili", "herg", "ames", "carcinogenicity", "respiratory_toxicity"]
    state["candidate_ranking_results"] = [
        {
            "optimization_run_id": "opt-run-1",
            "evaluation_contract_hash": "contract-hash-1",
            "candidate_id": "cand-001",
            "final_rank": 1,
            "portfolio_position": 1,
        }
    ]
    state["detox_ranking_diagnostics"] = {
        "status": "complete",
        "eligible_candidates": 1,
        "portfolio_candidates": 1,
        "recommendation_k": 5,
    }

    result = graph._publish_candidate_portfolio_node(state)

    assert "Top detox candidate cand-001" in result["final_toxicity_assessment"]["recommendation"]
    entries = query(TOPIC_BIOISOSTERE, run_id="bioisostere-bb-run-1")
    assert len(entries) == 1
    record = entries[0]["bioisostere_optimization"]
    assert record["optimization_run_id"] == "opt-run-1"
    assert record["portfolio_count"] == 1
    assert record["policy_hash"] == "policy-hash-1"
    snap = snapshot("bioisostere-bb-run-1")
    assert "bioisostere_optimization" in snap
    assert snap["bioisostere_optimization"]["eligible_count"] == 1
