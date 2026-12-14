"""Tests for web.backend.stream SSE event generation."""
from __future__ import annotations

import json

import pytest

from web.backend.runner import _RUNS
from web.backend.stream import generate_events


@pytest.fixture(autouse=True)
def reset_runs():
    _RUNS.clear()
    yield
    _RUNS.clear()


def _event_names(events: list[str]) -> list[str]:
    names: list[str] = []
    for event in events:
        for line in event.splitlines():
            if line.startswith("event: "):
                names.append(line.removeprefix("event: ").strip())
    return names


def _payloads(events: list[str]) -> list[dict[str, object]]:
    payloads: list[dict[str, object]] = []
    for event in events:
        for line in event.splitlines():
            if line.startswith("data: "):
                payloads.append(json.loads(line.removeprefix("data: ")))
    return payloads


def test_generate_events_yields_done_for_completed_run():
    run_id = "test-completed"
    _RUNS[run_id] = {
        "run_id": run_id,
        "phase": "completed",
        "events": [{"type": "agent_completed", "agent": "structure"}],
        "state": {
            "smiles": "CCO",
            "final_toxicity_assessment": {"verdict": "toxic", "confidence": 0.82},
        },
        "started_at": None,
        "completed_at": None,
        "error": None,
    }

    events = list(generate_events(run_id, max_iterations=1, poll_interval=0.01))

    assert _event_names(events) == ["agent_completed", "done"]
    assert _payloads(events)[-1]["verdict"] == "toxic"


def test_generate_events_unknown_run_yields_error():
    events = list(generate_events("nonexistent", max_iterations=1, poll_interval=0.01))

    assert _event_names(events) == ["error"]
    assert "Unknown run_id" in str(_payloads(events)[0]["message"])


def test_generate_events_failed_run_yields_error_event():
    run_id = "test-failed"
    _RUNS[run_id] = {
        "run_id": run_id,
        "phase": "failed",
        "error": "OpenRouter API timeout",
        "events": [],
        "state": None,
        "started_at": None,
        "completed_at": None,
    }

    events = list(generate_events(run_id, max_iterations=1, poll_interval=0.01))

    assert _event_names(events) == ["error"]
    assert _payloads(events)[0]["message"] == "OpenRouter API timeout"
