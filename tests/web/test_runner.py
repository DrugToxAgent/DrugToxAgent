"""Tests for web.backend.runner live run registry."""
from __future__ import annotations

import time
from typing import Any

import pytest

from web.backend.runner import _RUNS, get_run_state, get_run_status, start_run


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
            "final_toxicity_assessment": {"verdict": "toxic"},
        }

    _RUNS.clear()
    monkeypatch.setattr("web.backend.runner._execute_run_sync", mock_run)
    yield
    _RUNS.clear()


def _wait_for_terminal(run_id: str, timeout: float = 1.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if get_run_status(run_id)["phase"] in {"completed", "failed"}:
            return
        time.sleep(0.01)
    raise AssertionError(f"run did not finish within {timeout}s")


def test_start_run_returns_run_id():
    run_id = start_run("CCO", ["DILI"])
    assert isinstance(run_id, str)
    assert len(run_id) > 0


def test_get_run_status_initial():
    run_id = start_run("CCO", ["DILI"])
    status = get_run_status(run_id)
    assert status["phase"] in ("pending", "running", "completed", "failed")
    assert "events" in status
    assert isinstance(status["events"], list)


def test_get_run_status_unknown_returns_404():
    with pytest.raises(KeyError):
        get_run_status("nonexistent-run-id")


def test_get_run_state_completed():
    run_id = start_run("CCO", ["DILI"])
    _wait_for_terminal(run_id)
    state = get_run_state(run_id)
    assert state is not None
    assert state.get("smiles") == "CCO"


def test_start_run_freezes_a_copy_of_optimization_context():
    context = {
        "solubility_enabled": True,
        "solubility_intent_audit": {"manual_fallback": True},
    }

    run_id = start_run("CCO", ["DILI"], optimization_context=context)
    context["solubility_enabled"] = False
    context["solubility_intent_audit"]["manual_fallback"] = False

    assert _RUNS[run_id]["optimization_context"] == {
        "solubility_enabled": True,
        "solubility_intent_audit": {"manual_fallback": True},
    }
