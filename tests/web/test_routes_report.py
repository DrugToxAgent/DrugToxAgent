"""Tests for /api/cases/{id}/report route."""
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from simg_worker.contract import empty_result
from web.backend.app import app


client = TestClient(app)


def _make_full_case(tmp_path: Path, case_id: str = "fostamatinib") -> Path:
    case = {
        "meta": {"case_id": case_id, "drug_name": "Fostamatinib", "smiles": "CCO"},
        "state": {
            "run_id": case_id,
            "smiles": "CCO",
            "drug_name": "Fostamatinib",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {
                "verdict": "toxic",
                "clinical_verdict": "toxic",
                "ecotox_verdict": "high_risk",
                "ecotox_concern": True,
                "summary": "test",
                "overall_risk_index": 0.74,
                "confidence": 0.7,
                "observed_toxicity_score": 0.74,
            },
            "aggregated_predictions": {
                "DILI": {"mean_score": 0.74, "predictions": []},
            },
            "literature_evidence": [],
            "arbitration_result": {
                "endpoint_assessments": {
                    "DILI": {
                        "ruling": "high_risk",
                        "rationale": "Structure and toxicity evidence converge.",
                        "argument_strength": {
                            "structure": {
                                "evidence_quality": 0.6,
                                "specificity": 0.8,
                                "convergence": 1.0,
                            },
                        },
                    },
                },
                "conflicts": [
                    {
                        "endpoint": "DILI",
                        "sources": ["structure", "literature"],
                        "summary": "Structure flags toxic; literature questions clinical relevance.",
                    },
                ],
                "overall_assessment": "",
                "evidence_summary": "",
            },
            "bioisostere_suggestions": [],
            "structure_features": {"toxicophores": []},
        },
        "derived": {
            "multi_round_steps": [],
            "bioisostere_svgs": [],
            "molecule_svg_highlighted": "<svg/>",
        },
    }
    path = tmp_path / f"{case_id}.json"
    path.write_text(json.dumps(case), encoding="utf-8")
    return path


def test_get_report(tmp_path):
    _make_full_case(tmp_path)

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    report = response.json()
    assert report["case_id"] == "fostamatinib"
    assert "sections" in report

    sections = report["sections"]
    assert "conclusion" in sections
    assert "literature" in sections
    assert "structure_interpretation" in sections
    assert "bioisostere_result" in sections
    assert "multi_round_steps" in sections

    assert sections["conclusion"]["verdict"] == "toxic"
    assert sections["conclusion"]["clinical_verdict"] == "toxic"
    assert sections["conclusion"]["ecotox_verdict"] == "high_risk"
    assert sections["conclusion"]["ecotox_concern"] is True
    assert sections["conclusion"]["overall_risk_index"] == 0.74
    assert sections["conclusion"]["confidence"] == 0.7
    assert "overall_probability" in sections["conclusion"]
    assert sections["conclusion"]["overall_probability"] == sections["conclusion"]["overall_risk_index"]
    assert sections["multi_round_steps"]["debate_matrix"]["cells"]["DILI"]["structure"]["ev"] == 6
    assert sections["multi_round_steps"]["conflict_narratives"][0]["ruling"] == "toxic"


def test_get_report_missing_case(tmp_path):
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/nonexistent/report")

    assert response.status_code == 404


def test_get_report_preserves_simg_reference_figures_contract(tmp_path):
    path = _make_full_case(tmp_path)
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        baseline_conclusion = client.get(
            "/api/cases/fostamatinib/report"
        ).json()["sections"]["conclusion"]
    case = json.loads(path.read_text(encoding="utf-8"))
    simg = {
        "contract_version": "1.0.0",
        "status": "ready",
        "input_smiles": "CCO",
        "canonical_smiles": "CCO",
        "atoms": [
            {
                "atom_index": 0,
                "symbol": "H",
                "xyz": [0.0, 0.0, 0.0],
                "layout": [0.0, 0.0],
            }
        ],
        "connectivity": [],
        "figures": [],
        "runtime": {
            "worker_version": "test",
            "device": "cpu",
            "requested_device": "cpu",
            "python": "3.10.20",
            "torch": "2.11.0+cu128",
            "torch_geometric": "2.7.0",
            "pytorch_lightning": "2.5.2",
            "rdkit": "2025.3.5",
        },
        "provenance": {
            "repository": "https://github.com/gomesgroup/simg",
            "repository_remote": "https://github.com/gomesgroup/simg.git",
            "repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "configured_repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "source_verification": "git_head_clean",
            "lp_checkpoint": {"sha256": "a" * 64},
            "nbo_checkpoint": {"sha256": "b" * 64},
            "geometry_method": "ETKDGv3+MMFF94",
            "conformer_seed": 12648430,
        },
        "warnings": ["learned approximation"],
        "errors": [],
        "timing": {
            "chemistry_ms": 2.0,
            "inference_ms": 8.0,
            "serialization_ms": 2.0,
            "total_ms": 12.0,
        },
    }
    case["state"]["structure_features"]["simg_analysis"] = simg
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    sections = response.json()["sections"]
    structure = sections["structure_interpretation"]
    assert structure["simg"] == simg
    assert sections["conclusion"] == baseline_conclusion


def test_get_report_discards_invalid_optional_figures_but_preserves_simg_evidence(tmp_path):
    path = _make_full_case(tmp_path)
    simg = empty_result(
        "CCO",
        "ready",
        canonical_smiles="CCO",
        runtime={
            "worker_version": "test",
            "device": "cpu",
            "requested_device": "cpu",
            "python": "3.10.20",
            "torch": "2.11.0+cu128",
            "torch_geometric": "2.7.0",
            "pytorch_lightning": "2.5.2",
            "rdkit": "2025.3.5",
        },
        provenance={
            "repository": "https://github.com/gomesgroup/simg",
            "repository_remote": "https://github.com/gomesgroup/simg.git",
            "repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "configured_repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "source_verification": "git_head_clean",
            "lp_checkpoint": {"sha256": "a" * 64},
            "nbo_checkpoint": {"sha256": "b" * 64},
            "geometry_method": "ETKDGv3+MMFF94",
            "conformer_seed": 12648430,
        },
        timing={"chemistry_ms": 2.0, "inference_ms": 8.0, "serialization_ms": 2.0, "total_ms": 12.0},
    )
    simg["atoms"] = [{"atom_index": 0, "symbol": "H", "xyz": [0.0, 0.0, 0.0], "layout": [0.0, 0.0]}]
    simg["figures"] = [{"figure_id": "interaction_matrix", "data_base64": "broken"}]
    case = json.loads(path.read_text(encoding="utf-8"))
    case["state"]["structure_features"]["simg_analysis"] = simg
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    saved = response.json()["sections"]["structure_interpretation"]["simg"]
    assert saved["status"] == "ready"
    assert saved["figures"] == []
    assert any("reference figures were discarded" in warning for warning in saved["warnings"])


def test_get_report_degrades_malformed_saved_simg_without_failing_report(tmp_path):
    path = _make_full_case(tmp_path)
    case = json.loads(path.read_text(encoding="utf-8"))
    case["state"]["structure_features"]["simg_analysis"] = {
        "status": "ready",
        "figures": [],
    }
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    simg = response.json()["sections"]["structure_interpretation"]["simg"]
    assert simg["status"] == "error"
    assert simg["errors"][0]["code"] == "invalid_saved_contract"


def test_get_report_keeps_toxicity_conclusion_when_simg_worker_is_unavailable(tmp_path):
    path = _make_full_case(tmp_path)
    case = json.loads(path.read_text(encoding="utf-8"))
    case["state"]["structure_features"]["simg_analysis"] = empty_result(
        "CCO",
        "unavailable",
        warnings=["SIMG* worker is offline"],
        errors=[{"code": "worker_unavailable", "message": "connection refused"}],
    )
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    report = response.json()
    assert report["sections"]["conclusion"]["verdict"] == "toxic"
    assert report["sections"]["structure_interpretation"]["simg"]["status"] == "unavailable"


def test_get_report_renders_historical_bioisostere_payload(tmp_path):
    path = _make_full_case(tmp_path)
    case = json.loads(path.read_text(encoding="utf-8"))
    case["state"]["bioisostere_suggestions"] = [
        {
            "original_smiles": "CCO",
            "replacement_smiles": "CCN",
            "estimated_toxicity_reduction": 0.25,
            "efficacy_preservation_score": 0.8,
        }
    ]
    case["derived"]["bioisostere_svgs"] = ["<svg>historical</svg>"]
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    result = response.json()["sections"]["bioisostere_result"]
    assert result["title"] == "Historical Optimization Replay"
    assert result["result_svg"] == "<svg>historical</svg>"
    assert "25%" in result["summary"]


def test_get_report_preserves_complete_solubility_ranking_audit(tmp_path):
    path = _make_full_case(tmp_path)
    case = json.loads(path.read_text(encoding="utf-8"))
    case["state"].update(
        {
            "solubility_audit": {
                "enabled": True,
                "status": "complete",
                "actual_provider": "rdkit_esol",
                "group_weights": {"solubility": 0.05},
            },
            "detox_ranking_audit": {
                "pareto_contract": "Solubility is excluded from Pareto objectives.",
            },
            "optimization_candidates": [
                {"candidate_id": "cand-1", "eligibility_status": "selected_for_evaluation"},
                {
                    "candidate_id": "cand-excluded",
                    "eligibility_status": "excluded",
                    "eligibility_failures": ["sa_above_maximum"],
                },
            ],
            "candidate_evaluation_cohort": [{"candidate_id": "cand-1"}],
            "candidate_ranking_results": [
                {
                    "candidate_id": "cand-1",
                    "solubility": {"candidate_logS": -0.8, "delta_logS": 0.2},
                    "raw_objectives": {"toxicity::DILI": 0.3},
                    "utility_weights": {"solubility::absolute_logS": 0.04},
                    "log_utility_contributions": {"solubility::absolute_logS": -0.0042},
                    "final_rank": 1,
                }
            ],
        }
    )
    path.write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    result = response.json()["sections"]["bioisostere_result"]
    assert result["solubility_audit"]["actual_provider"] == "rdkit_esol"
    assert result["ranking_contract"]["pareto_contract"].startswith("Solubility is excluded")
    assert result["candidate_ranking_results"][0]["raw_objectives"]["toxicity::DILI"] == 0.3
    assert result["optimization_candidates"][1]["candidate_id"] == "cand-excluded"
    assert result["candidate_evaluation_cohort"][0]["candidate_id"] == "cand-1"
