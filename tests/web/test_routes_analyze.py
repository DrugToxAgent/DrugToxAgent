"""Tests for POST /api/analyze."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from web.backend.app import app
from web.backend.runner import _RUNS

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_runs(monkeypatch: pytest.MonkeyPatch):
    def mock_run(
        smiles: str,
        drug_name: str,
        endpoints: list[str],
        run_id: str,
        optimization_context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "smiles": smiles,
            "drug_name": drug_name,
            "target_endpoints": endpoints,
            "optimization_context": optimization_context,
            "final_toxicity_assessment": {"verdict": "inconclusive"},
        }

    _RUNS.clear()
    monkeypatch.setattr("web.backend.runner._execute_run_sync", mock_run)
    yield
    _RUNS.clear()


def test_analyze_returns_run_id():
    response = client.post(
        "/api/analyze",
        json={
            "input": "CCO",
            "endpoints": ["DILI"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "run_id" in data
    assert isinstance(data["run_id"], str)
    assert data["status_url"] == f"/api/runs/{data['run_id']}/status"
    assert data["stream_url"] == f"/api/runs/{data['run_id']}/stream"


def test_analyze_missing_input_returns_422():
    response = client.post("/api/analyze", json={"endpoints": ["DILI"]})
    assert response.status_code == 422


def test_analyze_default_endpoints():
    response = client.post("/api/analyze", json={"input": "CCO"})

    assert response.status_code == 200
    run_id = response.json()["run_id"]
    assert _RUNS[run_id]["endpoints"] == ["DILI", "hERG", "Ames"]


def test_analyze_resolves_toxicity_query(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "web.backend.runner._lookup_pubchem_smiles",
        lambda name: "CC(=O)Oc1ccccc1C(=O)O" if name == "Aspirin" else "",
    )

    response = client.post(
        "/api/analyze",
        json={"input": "Aspirin toxicity", "endpoints": ["DILI"]},
    )

    assert response.status_code == 200
    run_id = response.json()["run_id"]
    assert _RUNS[run_id]["drug_name"] == "Aspirin"
    assert _RUNS[run_id]["smiles"] == "CC(=O)Oc1ccccc1C(=O)O"


def test_analyze_defaults_solubility_to_strict_false():
    response = client.post("/api/analyze", json={"input": "CCO", "endpoints": ["DILI"]})

    assert response.status_code == 200
    context = _RUNS[response.json()["run_id"]]["optimization_context"]
    assert context["solubility_enabled"] is False
    assert context["solubility_intent_audit"]["structured_response"] == {
        "decision": "disabled"
    }
    assert context["solubility_intent_audit"]["selection_channel"] == "api_default"


def test_analyze_rejects_non_boolean_solubility_flag():
    response = client.post(
        "/api/analyze",
        json={
            "input": "CCO",
            "optimization_context": {"solubility_enabled": "true"},
        },
    )

    assert response.status_code == 422


def test_analyze_freezes_solubility_choice_and_intent_audit():
    audit = {
        "prompt_id": "solubility-intent-v1",
        "model": "response/model",
        "raw_response": '{"decision":"enabled"}',
        "structured_response": {"decision": "enabled"},
        "manual_fallback": False,
        "fallback_reason": None,
    }
    response = client.post(
        "/api/analyze",
        json={
            "input": "CCO",
            "optimization_context": {
                "solubility_enabled": True,
                "solubility_intent_audit": audit,
            },
        },
    )

    assert response.status_code == 200
    context = _RUNS[response.json()["run_id"]]["optimization_context"]
    assert context["solubility_enabled"] is True
    assert context["solubility_intent_audit"]["prompt_id"] == audit["prompt_id"]
    assert context["solubility_intent_audit"]["raw_response"] == audit["raw_response"]
    assert context["solubility_intent_audit"]["selection_channel"] == "client_supplied_audit"


def test_analyze_completes_audit_for_explicit_api_choice_without_llm_audit():
    response = client.post(
        "/api/analyze",
        json={
            "input": "CCO",
            "optimization_context": {"solubility_enabled": True},
        },
    )

    assert response.status_code == 200
    context = _RUNS[response.json()["run_id"]]["optimization_context"]
    audit = context["solubility_intent_audit"]
    assert audit["prompt_id"] == "api-solubility-choice-v1"
    assert audit["structured_response"] == {"decision": "enabled"}
    assert audit["selection_channel"] == "api_explicit"
    assert audit["manual_fallback"] is False


def test_analyze_repairs_incomplete_client_audit_without_losing_raw_fields():
    response = client.post(
        "/api/analyze",
        json={
            "input": "CCO",
            "optimization_context": {
                "solubility_enabled": False,
                "solubility_intent_audit": {"client_note": "direct integration"},
            },
        },
    )

    assert response.status_code == 200
    audit = _RUNS[response.json()["run_id"]]["optimization_context"][
        "solubility_intent_audit"
    ]
    assert audit["client_note"] == "direct integration"
    assert audit["structured_response"] == {"decision": "disabled"}
    assert audit["model"] == "not_applicable"
    assert audit["selection_channel"] == "client_supplied_audit"


def test_solubility_intent_endpoint_returns_decision_and_audit(monkeypatch: pytest.MonkeyPatch):
    result = {
        "decision": "unclear",
        "audit": {
            "prompt_id": "solubility-intent-v1",
            "model": "model",
            "raw_response": '{"decision":"unclear"}',
            "structured_response": {"decision": "unclear"},
            "manual_fallback": False,
            "fallback_reason": None,
        },
    }
    monkeypatch.setattr(
        "web.backend.routes.analyze.classify_solubility_intent",
        lambda reply: result,
    )

    response = client.post(
        "/api/analyze/solubility-intent",
        json={"reply": "I am not sure"},
    )

    assert response.status_code == 200
    assert response.json() == result
