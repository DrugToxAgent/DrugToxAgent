"""Tests for live run status, stream, and report routes."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from simg_worker.contract import empty_result
from web.backend.app import app
from web.backend.runner import _RUNS

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_runs():
    _RUNS.clear()
    yield
    _RUNS.clear()


def _setup_run(run_id: str, phase: str = "completed") -> None:
    _RUNS[run_id] = {
        "run_id": run_id,
        "phase": phase,
        "events": [],
        "state": {
            "run_id": run_id,
            "smiles": "CCO",
            "drug_name": "test",
            "target_endpoints": ["DILI"],
            "agent_status": {},
            "final_toxicity_assessment": {"verdict": "toxic", "summary": "test"},
        }
        if phase == "completed"
        else None,
        "error": None,
        "started_at": None,
        "completed_at": None,
        "input": "CCO",
        "drug_name": "test",
        "endpoints": ["DILI"],
    }


def test_get_run_status():
    _setup_run("test-status-1", "completed")

    response = client.get("/api/runs/test-status-1/status")

    assert response.status_code == 200
    data = response.json()
    assert data["run_id"] == "test-status-1"
    assert data["phase"] == "completed"


def test_get_run_status_unknown():
    response = client.get("/api/runs/nonexistent/status")
    assert response.status_code == 404


def test_get_run_report_completed():
    _setup_run("test-report-1", "completed")

    response = client.get("/api/runs/test-report-1/report")

    assert response.status_code == 200
    data = response.json()
    assert data["meta"]["case_id"] == "test-report-1"
    assert data["meta"]["phase"] == "live"
    assert data["state"]["smiles"] == "CCO"
    assert "derived" in data


def test_get_run_report_preserves_simg_state_for_live_reports():
    _setup_run("test-report-simg", "completed")
    simg = empty_result(
        "CCO",
        "unavailable",
        warnings=["worker offline"],
        errors=[{"code": "worker_unavailable", "message": "offline"}],
    )
    _RUNS["test-report-simg"]["state"]["structure_features"] = {
        "simg_analysis": simg,
    }

    response = client.get("/api/runs/test-report-simg/report")

    assert response.status_code == 200
    data = response.json()
    assert data["state"]["structure_features"]["simg_analysis"] == simg


def test_get_run_report_includes_detox_ranking_payload():
    _setup_run("test-report-detox", "completed")
    _RUNS["test-report-detox"]["state"]["candidate_ranking_results"] = [
        {
            "candidate_id": "cand-1",
            "pareto_front": 1,
            "weighted_geometric_utility": 0.33,
            "crowding_distance": 1.0,
            "final_rank": 1,
            "portfolio_position": 1,
            "constraint_violations": [],
            "decision_status": "eligible",
        }
    ]

    response = client.get("/api/runs/test-report-detox/report")

    assert response.status_code == 200
    data = response.json()
    assert data["derived"]["detox_ranking"]["ranked"][0]["candidate_id"] == "cand-1"


def test_get_run_report_not_completed():
    _setup_run("test-report-2", "running")

    response = client.get("/api/runs/test-report-2/report")

    assert response.status_code == 409


def test_get_run_stream_returns_sse():
    _setup_run("test-stream-1", "completed")

    response = client.get("/api/runs/test-stream-1/stream")

    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
