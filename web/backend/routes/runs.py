"""Live run status, SSE stream, and report endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..derive import derive_case
from ..runner import _RUNS, _RUNS_LOCK, get_run_status
from ..stream import generate_events

router = APIRouter()


@router.get("/runs/{run_id}/status")
async def run_status(run_id: str):
    with _RUNS_LOCK:
        if run_id not in _RUNS:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
    return get_run_status(run_id)


@router.get("/runs/{run_id}/stream")
async def run_stream(run_id: str):
    """Return an SSE stream of run progress events."""
    with _RUNS_LOCK:
        if run_id not in _RUNS:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")

    return StreamingResponse(
        generate_events(run_id, max_iterations=600, poll_interval=1.0),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@router.get("/runs/{run_id}/report")
async def run_report(run_id: str):
    """Return final live case JSON after a run completes."""
    with _RUNS_LOCK:
        if run_id not in _RUNS:
            raise HTTPException(status_code=404, detail=f"Unknown run: {run_id}")
        run = dict(_RUNS[run_id])

    if run["phase"] != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Run not completed (phase: {run['phase']})",
        )

    state = _as_dict(run.get("state"))
    assessment = _as_dict(state.get("final_toxicity_assessment"))
    drug_name = run.get("drug_name") or state.get("drug_name") or state.get("smiles") or "unknown"
    endpoints = run.get("endpoints") or state.get("target_endpoints") or []

    meta = {
        "case_id": run_id,
        "drug_name": drug_name,
        "smiles": state.get("smiles", ""),
        "target_endpoints": endpoints,
        "verdict": assessment.get("verdict", "inconclusive"),
        "top_score": 0.0,
        "computed_at": run.get("completed_at"),
        "run_id": run_id,
        "phase": "live",
    }
    return {"meta": meta, "state": state, "derived": derive_case(meta, state)}
