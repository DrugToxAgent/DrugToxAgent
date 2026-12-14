"""Tests for web.backend.derive state-to-derived transformations."""

from utils.blackboard import TOPIC_DEBATES, _FILE_PATHS, publish
from web.backend.derive import (
    _build_conflict_narratives,
    _build_debate_matrix,
    _build_timeline,
    _fetch_debates_from_blackboard,
    derive_case,
)


def test_build_timeline_basic():
    agent_status = {
        "structure": {
            "status": "completed",
            "started_at": "2026-06-22T08:14:32.00Z",
            "completed_at": "2026-06-22T08:14:32.84Z",
        },
        "toxicity": {
            "status": "completed",
            "started_at": "2026-06-22T08:14:32.05Z",
            "completed_at": "2026-06-22T08:14:33.37Z",
        },
    }

    timeline = _build_timeline(agent_status)

    assert len(timeline) == 2
    assert timeline[0]["agent"] == "structure"
    assert timeline[0]["t0"] == 0.0
    assert timeline[0]["t1"] > 0
    assert timeline[0]["status"] == "completed"


def test_build_timeline_empty():
    assert _build_timeline({}) == []
    assert _build_timeline(None) == []


def test_build_timeline_missing_timestamps():
    agent_status = {
        "structure": {"status": "completed"},
        "toxicity": {
            "status": "completed",
            "started_at": "2026-06-22T08:14:32.05Z",
            "completed_at": "2026-06-22T08:14:33.37Z",
        },
    }

    timeline = _build_timeline(agent_status)

    assert len(timeline) == 1
    assert timeline[0]["agent"] == "toxicity"


def test_build_debate_matrix_from_argument_strength():
    arbitration_result = {
        "endpoint_assessments": {
            "DILI": {
                "argument_strength": {
                    "structure": {
                        "evidence_quality": 0.6,
                        "specificity": 0.8,
                        "convergence": 1.0,
                    },
                    "toxicity": {
                        "evidence_quality": 0.7,
                        "specificity": 0.9,
                        "convergence": 0.33,
                    },
                },
            },
            "hERG": {
                "argument_strength": {
                    "literature": {
                        "evidence_quality": 0.4,
                        "specificity": 0.5,
                        "convergence": 0.6,
                    },
                },
            },
        },
    }

    matrix = _build_debate_matrix(arbitration_result)

    assert matrix["endpoints"] == ["DILI", "hERG"]
    assert matrix["advocates"] == ["literature", "structure", "toxicity"]
    assert matrix["cells"]["DILI"]["structure"]["score"] == 0.78
    assert matrix["cells"]["DILI"]["structure"]["ev"] == 6
    assert matrix["cells"]["DILI"]["structure"]["sp"] == 8
    assert matrix["cells"]["DILI"]["structure"]["cv"] == 10


def test_build_debate_matrix_accepts_advocate_scores_alias():
    arbitration_result = {
        "endpoint_assessments": {
            "DILI": {
                "advocate_scores": {
                    "structure": {
                        "score": 0.82,
                        "evidence_quality": 7,
                        "specificity": 8,
                        "convergence": 9,
                    },
                },
            },
        },
    }

    matrix = _build_debate_matrix(arbitration_result)

    assert matrix["cells"]["DILI"]["structure"]["score"] == 0.82
    assert matrix["cells"]["DILI"]["structure"]["ev"] == 7


def test_build_debate_matrix_empty():
    assert _build_debate_matrix({}) == {"endpoints": [], "advocates": [], "cells": {}}
    assert _build_debate_matrix(None)["cells"] == {}


def test_build_conflict_narratives_basic():
    arbitration_result = {
        "endpoint_assessments": {
            "DILI": {
                "ruling": "high_risk",
                "rationale": "Structure and toxicity evidence converge.",
            },
        },
        "conflicts": [
            {
                "endpoint": "DILI",
                "sources": ["structure", "literature"],
                "summary": "Structure flags toxic; Literature questions clinical relevance.",
            },
        ],
    }

    narratives = _build_conflict_narratives(arbitration_result)

    assert len(narratives) == 1
    assert narratives[0]["endpoint"] == "DILI"
    assert "structure" in narratives[0]["advocates"]["for"]
    assert "literature" in narratives[0]["advocates"]["against"]
    assert narratives[0]["ruling"] == "toxic"
    assert narratives[0]["rationale"] == "Structure and toxicity evidence converge."


def test_build_conflict_narratives_conflict_resolution_preferred():
    arbitration_result = {
        "conflicts": [
            {
                "endpoint": "DILI",
                "sources": ["structure", "literature"],
                "summary": "conflict",
                "resolution": "requires_modification",
                "resolved_by": "judge",
            },
        ],
    }

    narratives = _build_conflict_narratives(arbitration_result)

    assert narratives[0]["ruling"] == "requires_modification"
    assert narratives[0]["rationale"] == "judge"


def test_build_conflict_narratives_empty():
    assert _build_conflict_narratives({}) == []
    assert _build_conflict_narratives({"conflicts": []}) == []
    assert _build_conflict_narratives(None) == []


def test_fetch_debates_returns_list(monkeypatch, tmp_path):
    monkeypatch.setitem(_FILE_PATHS, TOPIC_DEBATES, str(tmp_path / "debates.json"))

    publish(
        run_id="test-fetch-1",
        topic=TOPIC_DEBATES,
        payload={"debates": [{"round": 1, "phase": "opening"}]},
        agent="consensus_agent",
    )

    result = _fetch_debates_from_blackboard("test-fetch-1")

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["phase"] == "opening"


def test_fetch_debates_missing_run_id(monkeypatch, tmp_path):
    monkeypatch.setitem(_FILE_PATHS, TOPIC_DEBATES, str(tmp_path / "debates.json"))

    assert _fetch_debates_from_blackboard("nonexistent-run-id") == []
    assert _fetch_debates_from_blackboard("") == []


def test_derive_case_full(monkeypatch):
    monkeypatch.setattr("web.backend.derive._fetch_debates_from_blackboard", lambda run_id: [])
    state = {
        "run_id": "test-1",
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "structure_features": {
            "toxicophores": [
                {
                    "smarts": "Oc1ccc(N)cc1",
                    "atom_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                },
            ],
        },
        "bioisostere_suggestions": [
            {
                "original_smiles": "CC(=O)Nc1ccc(O)cc1",
                "replacement_smiles": "CC(=O)Nc1ccc(F)cc1",
            },
        ],
        "agent_status": {
            "structure": {
                "status": "completed",
                "started_at": "2026-06-22T08:14:32.00Z",
                "completed_at": "2026-06-22T08:14:32.84Z",
            },
        },
        "arbitration_result": {
            "endpoint_assessments": {},
            "conflicts": [],
        },
    }

    derived = derive_case({"case_id": "test"}, state)

    assert "molecule_svg_original" in derived
    assert "<svg" in derived["molecule_svg_original"]
    assert "molecule_svg_highlighted" in derived
    assert "<svg" in derived["molecule_svg_highlighted"]
    assert len(derived["bioisostere_svgs"]) == 1
    assert "<svg" in derived["bioisostere_svgs"][0]
    assert len(derived["timeline"]) == 1
    assert derived["timeline"][0]["agent"] == "structure"
    assert derived["debate_matrix"]["endpoints"] == []
    assert derived["conflict_narratives"] == []
    assert derived["multi_round_steps"] == []


def test_derive_case_minimal_state(monkeypatch):
    monkeypatch.setattr("web.backend.derive._fetch_debates_from_blackboard", lambda run_id: [])

    derived = derive_case({"case_id": "x"}, {"run_id": "x", "smiles": "CCO"})

    assert "molecule_svg_original" in derived
    assert "<svg" in derived["molecule_svg_original"]
    assert derived["bioisostere_svgs"] == []
    assert derived["timeline"] == []


def test_derive_case_includes_detox_ranking_fields(monkeypatch):
    monkeypatch.setattr("web.backend.derive._fetch_debates_from_blackboard", lambda run_id: [])

    derived = derive_case(
        {"case_id": "detox-case"},
        {
            "run_id": "detox-case",
            "smiles": "CCO",
            "candidate_ranking_results": [
                {
                    "candidate_id": "cand-1",
                    "pareto_front": 1,
                    "weighted_geometric_utility": 0.42,
                    "crowding_distance": 1.0,
                    "final_rank": 1,
                    "portfolio_position": 1,
                    "constraint_violations": [],
                    "decision_status": "eligible",
                },
                {
                    "candidate_id": "cand-2",
                    "pareto_front": None,
                    "weighted_geometric_utility": None,
                    "crowding_distance": None,
                    "final_rank": None,
                    "portfolio_position": None,
                    "constraint_violations": ["sa_above_maximum"],
                    "decision_status": "ineligible",
                },
            ],
        },
    )

    assert "detox_ranking" in derived
    assert len(derived["detox_ranking"]["ranked"]) == 2
    assert derived["detox_ranking"]["ranked"][0]["final_rank"] == 1
    assert derived["detox_ranking"]["ranked"][0]["portfolio_position"] == 1
    assert derived["detox_ranking"]["ranked"][1]["constraint_violations"] == ["sa_above_maximum"]


def test_derive_case_preserves_solubility_ranking_audit(monkeypatch):
    monkeypatch.setattr("web.backend.derive._fetch_debates_from_blackboard", lambda run_id: [])

    derived = derive_case(
        {"case_id": "solubility-case"},
        {
            "run_id": "solubility-case",
            "smiles": "CCO",
            "solubility_audit": {
                "enabled": True,
                "status": "complete",
                "actual_provider": "rdkit_esol",
                "fallback_occurred": True,
                "fallback_reason": "admetsar_contract_invalid::compound_count",
                "normalization": {"method": "decimal_logistic_v1"},
                "group_weights": {"solubility": 0.05},
                "within_group_weights": {"absolute_logS": 0.8, "delta_logS": 0.2},
                "limitations": ["Model-derived estimates; not measured values."],
            },
            "detox_ranking_audit": {
                "pareto_contract": "Solubility is excluded from Pareto objectives.",
            },
            "optimization_candidates": [
                {
                    "candidate_id": "cand-1",
                    "eligibility_status": "selected_for_evaluation",
                    "eligibility_failures": [],
                },
                {
                    "candidate_id": "cand-excluded",
                    "eligibility_status": "excluded",
                    "eligibility_failures": ["parent_similarity_below_minimum"],
                },
            ],
            "candidate_evaluation_cohort": [{"candidate_id": "cand-1"}],
            "candidate_ranking_results": [
                {
                    "candidate_id": "cand-1",
                    "pareto_front": 1,
                    "weighted_geometric_utility": 0.42,
                    "final_rank": 1,
                    "portfolio_score": 0.37,
                    "decision_status": "eligible",
                    "constraint_violations": [],
                    "solubility": {
                        "provider": "rdkit_esol",
                        "candidate_logS": -0.8,
                        "delta_logS": 0.2,
                        "absolute_logS_desirability": 0.9,
                        "delta_logS_desirability": 0.6,
                    },
                    "utility_weights": {
                        "solubility::absolute_logS": 0.04,
                        "solubility::delta_logS": 0.01,
                    },
                    "log_utility_contributions": {
                        "solubility::absolute_logS": -0.0042,
                        "solubility::delta_logS": -0.0051,
                    },
                    "pareto_objective_names": ["toxicity::DILI", "efficacy_proxy"],
                    "utility_objective_names": [
                        "toxicity::DILI",
                        "efficacy_proxy",
                        "solubility::absolute_logS",
                        "solubility::delta_logS",
                    ],
                    "chemistry_audit": {
                        "scaffold_retention": 0.9,
                        "parent_similarity": 0.7,
                        "qed": 0.8,
                        "sa_score": 3.0,
                    },
                }
            ],
        },
    )

    audit = derived["detox_ranking"]
    assert audit["solubility"]["actual_provider"] == "rdkit_esol"
    assert audit["contract"]["pareto_contract"].startswith("Solubility is excluded")
    assert audit["ranked"][0]["solubility"]["candidate_logS"] == -0.8
    assert audit["ranked"][0]["utility_weights"]["solubility::absolute_logS"] == 0.04
    assert audit["ranked"][0]["chemistry_audit"]["sa_score"] == 3.0
    assert audit["ranked"][0]["portfolio_score"] == 0.37
    assert [row["candidate_id"] for row in audit["preselection_roster"]] == [
        "cand-1",
        "cand-excluded",
    ]
    assert audit["preselection_roster"][1]["eligibility_failures"] == [
        "parent_similarity_below_minimum"
    ]
    assert audit["evaluation_cohort_candidate_ids"] == ["cand-1"]
