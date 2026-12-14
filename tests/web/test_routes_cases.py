"""Tests for /api/cases routes."""
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from web.backend.app import app


client = TestClient(app)


def _make_case(tmp_path: Path, case_id: str) -> None:
    case = {
        "meta": {"case_id": case_id, "drug_name": case_id.title(), "smiles": "CCO"},
        "state": {"run_id": case_id, "smiles": "CCO"},
        "derived": {},
    }
    (tmp_path / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")


def test_get_cases_list(tmp_path):
    _make_case(tmp_path, "acetaminophen")
    _make_case(tmp_path, "fostamatinib")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2
    case_ids = [c["case_id"] for c in data]
    assert "acetaminophen" in case_ids
    assert "fostamatinib" in case_ids


def test_get_case_by_id(tmp_path):
    _make_case(tmp_path, "fostamatinib")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib")

    assert response.status_code == 200
    case = response.json()
    assert case["meta"]["case_id"] == "fostamatinib"
    assert "state" in case
    assert "derived" in case


def test_get_case_missing_returns_404(tmp_path):
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases/nonexistent")

    assert response.status_code == 404


def test_get_case_enriches_aggregated_registry_metadata(tmp_path):
    case_id = "registrycase"
    case = {
        "meta": {"case_id": case_id, "drug_name": "Registry Case", "smiles": "CCO"},
        "state": {
            "run_id": case_id,
            "smiles": "CCO",
            "final_toxicity_assessment": {"verdict": "toxic", "summary": "registry test"},
            "aggregated_predictions": {
                "hepatotoxicity_i": {
                    "mean_score": 0.77,
                    "tool_count": 2,
                    "predictions": [],
                }
            },
        },
        "derived": {},
    }
    (tmp_path / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get(f"/api/cases/{case_id}")

    assert response.status_code == 200
    result = response.json()["state"]["aggregated_predictions"]["hepatotoxicity_i"]
    assert result["canonical_endpoint"] == "hepatotoxicity_i"
    assert result["display_name"] == "Hepatotoxicity I"
    assert result["label"] == "Hepatotoxicity I"
    assert result["category"] == "organ_toxicity"
    assert result["endpoint_class"] == "primary"
    assert result["endpoint_weight"] == 3.0
    assert result["tool_count"] == 2


def test_get_case_enriches_aggregated_metadata_without_assessment(tmp_path):
    case_id = "noassessment"
    case = {
        "meta": {"case_id": case_id, "drug_name": "No Assessment", "smiles": "CCO"},
        "state": {
            "run_id": case_id,
            "smiles": "CCO",
            "aggregated_predictions": {
                "Hepatotoxicity I": {
                    "mean_score": 0.61,
                    "tool_count": 1,
                }
            },
        },
        "derived": {},
    }
    (tmp_path / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get(f"/api/cases/{case_id}")

    assert response.status_code == 200
    state = response.json()["state"]
    result = state["aggregated_predictions"]["Hepatotoxicity I"]
    assert result["canonical_endpoint"] == "hepatotoxicity_i"
    assert result["display_name"] == "Hepatotoxicity I"
    assert "final_toxicity_assessment" not in state


def test_get_case_preserves_existing_aggregated_metadata_defaults(tmp_path):
    case_id = "existingmetadata"
    case = {
        "meta": {"case_id": case_id, "drug_name": "Existing Metadata", "smiles": "CCO"},
        "state": {
            "run_id": case_id,
            "smiles": "CCO",
            "final_toxicity_assessment": {"verdict": "toxic"},
            "aggregated_predictions": {
                "hepatotoxicity_i": {
                    "mean_score": 0.77,
                    "tool_count": 2,
                    "label": "Existing Label",
                    "category": "existing_category",
                    "endpoint_class": "existing_class",
                    "endpoint_weight": 9.0,
                }
            },
        },
        "derived": {},
    }
    (tmp_path / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get(f"/api/cases/{case_id}")

    assert response.status_code == 200
    result = response.json()["state"]["aggregated_predictions"]["hepatotoxicity_i"]
    assert result["label"] == "Existing Label"
    assert result["category"] == "existing_category"
    assert result["endpoint_class"] == "existing_class"
    assert result["endpoint_weight"] == 9.0
    assert result["display_name"] == "Hepatotoxicity I"


def test_get_case_preserves_non_dict_aggregated_values(tmp_path):
    case_id = "scalarexisting"
    case = {
        "meta": {"case_id": case_id, "drug_name": "Scalar Existing", "smiles": "CCO"},
        "state": {
            "run_id": case_id,
            "smiles": "CCO",
            "final_toxicity_assessment": {"verdict": "toxic"},
            "aggregated_predictions": {
                "hepatotoxicity_i": 0.42,
            },
        },
        "derived": {},
    }
    (tmp_path / f"{case_id}.json").write_text(json.dumps(case), encoding="utf-8")

    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get(f"/api/cases/{case_id}")

    assert response.status_code == 200
    result = response.json()["state"]["aggregated_predictions"]["hepatotoxicity_i"]
    assert result == 0.42


def test_get_cases_empty_dir(tmp_path):
    with patch("web.backend.replay.CASES_DIR", tmp_path):
        response = client.get("/api/cases")

    assert response.status_code == 200
    assert response.json() == []
