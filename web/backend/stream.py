"""Server-Sent Events generator for live run streaming."""
from __future__ import annotations

import json
import time
from collections.abc import Generator
from typing import Any

from .runner import _RUNS, _RUNS_LOCK


def _format_sse(event_type: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, default=str)
    return f"event: {event_type}\ndata: {payload}\n\n"


def generate_events(
    run_id: str,
    max_iterations: int = 600,
    poll_interval: float = 1.0,
) -> Generator[str, None, None]:
    """Yield SSE-formatted events for a run registry entry."""
    with _RUNS_LOCK:
        known = run_id in _RUNS
    if not known:
        yield _format_sse("error", {"message": f"Unknown run_id: {run_id}"})
        return

    last_event_count = 0
    for _ in range(max_iterations):
        with _RUNS_LOCK:
            run = _RUNS[run_id]
            phase = run["phase"]
            current_events = list(run.get("events", []))
            state = run.get("state") if isinstance(run.get("state"), dict) else {}
            error = run.get("error")

        for event in current_events[last_event_count:]:
            if not isinstance(event, dict):
                continue
            event_type = str(event.get("type") or "progress")
            yield _format_sse(event_type, event)
        last_event_count = len(current_events)

        if phase == "completed":
            assessment = state.get("final_toxicity_assessment") or {}
            if not isinstance(assessment, dict):
                assessment = {}
            yield _format_sse(
                "done",
                {
                    "run_id": run_id,
                    "verdict": assessment.get("verdict"),
                    "overall_confidence": assessment.get("confidence"),
                },
            )
            return

        if phase == "failed":
            yield _format_sse(
                "error",
                {
                    "run_id": run_id,
                    "message": error or "Run failed",
                },
            )
            return

        time.sleep(poll_interval)

    yield _format_sse("error", {"run_id": run_id, "message": "Stream timeout: run took too long"})
