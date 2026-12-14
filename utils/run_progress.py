"""Thread-safe 6-step Agent progress journal for real-time web status updates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

STEP_DEFINITIONS: tuple[tuple[str, str], ...] = (
    ("input_resolution", "Input & intent resolution"),
    ("structure_analysis", "Molecular descriptors & structural alerts"),
    ("simg_attribution", "SIMG* atomic attribution"),
    ("toxicity_models", "Multi-model toxicity prediction"),
    ("literature_consensus", "Literature RAG & consensus arbitration"),
    ("detox_optimization", "ADMETopt candidate optimization"),
)

_TERMINAL_STEP_STATES = frozenset({"done", "skipped", "warning"})
_LOCK = threading.Lock()
_STATE: dict[str, Any] | None = None
_PROGRESS_PATH: Path | None = None


def _default_steps() -> list[dict[str, Any]]:
    return [
        {
            "id": step_id,
            "index": idx,
            "title": title,
            "status": "pending",
            "detail": "",
            "started_at": None,
            "elapsed_s": None,
        }
        for idx, (step_id, title) in enumerate(STEP_DEFINITIONS, start=1)
    ]


def _resolve_target_path(path: str | Path | None = None) -> Path | None:
    if path is not None:
        return Path(path)
    if _PROGRESS_PATH is not None:
        return _PROGRESS_PATH
    env_path = os.getenv("DRUGTOX_PROGRESS_FILE", "").strip()
    return Path(env_path) if env_path else None


def init_run_progress(
    path: str | Path | None = None,
    *,
    raw_input: str = "",
) -> None:
    """Initialize a fresh 6-step progress file for the current prediction run."""
    global _STATE, _PROGRESS_PATH
    target = _resolve_target_path(path)
    with _LOCK:
        _PROGRESS_PATH = target
        if target is None:
            _STATE = None
            return
        now = time.time()
        _STATE = {
            "started_at": now,
            "total_steps": len(STEP_DEFINITIONS),
            "completed_steps": 0,
            "current_step": 1,
            "active_headline": "Resolving molecule and analysis switches (Step 1 of 6)...",
            "elapsed_s": 0.0,
            "parsed_intent": {"raw_input": raw_input} if raw_input else {},
            "steps": _default_steps(),
        }
        _flush_locked(target)


def record_parsed_intent(intent: dict[str, Any]) -> None:
    """Attach structured NL / compound intent switches to the progress journal."""
    with _LOCK:
        target = _resolve_target_path()
        if target is None or _STATE is None:
            return
        merged = dict(_STATE.get("parsed_intent") or {})
        merged.update(intent)
        _STATE["parsed_intent"] = merged
        _flush_locked(target)


def update_run_step(
    step_id: str,
    status: str,
    detail: str = "",
) -> None:
    """Atomically update one step's status, detail text, and headline."""
    with _LOCK:
        target = _resolve_target_path()
        if target is None or _STATE is None:
            return
        now = time.time()
        for step in _STATE["steps"]:
            if step["id"] != step_id:
                continue
            if status == "running" and step["started_at"] is None:
                step["started_at"] = now
            elif status in _TERMINAL_STEP_STATES:
                started = step["started_at"] if step["started_at"] is not None else now
                step["elapsed_s"] = round(max(0.0, now - float(started)), 2)
            step["status"] = status
            if detail:
                step["detail"] = detail
            break
        _recompute_summary_locked(now)
        _flush_locked(target)


def _recompute_summary_locked(now: float) -> None:
    if _STATE is None:
        return
    steps = _STATE["steps"]
    completed = sum(1 for step in steps if step["status"] in _TERMINAL_STEP_STATES)
    running = [step for step in steps if step["status"] == "running"]
    pending = [step for step in steps if step["status"] == "pending"]
    _STATE["completed_steps"] = completed
    _STATE["elapsed_s"] = round(max(0.0, now - float(_STATE["started_at"])), 1)
    if running:
        primary = running[0]
        _STATE["current_step"] = primary["index"]
        if len(running) > 1:
            names = ", ".join(f"Step {item['index']}" for item in running)
            _STATE["active_headline"] = f"Running {len(running)} agent branches in parallel ({names})..."
        else:
            _STATE["active_headline"] = (
                f"{primary['title']} (Step {primary['index']} of {len(steps)})..."
            )
    elif pending:
        nxt = pending[0]
        _STATE["current_step"] = nxt["index"]
        _STATE["active_headline"] = f"Preparing {nxt['title'].lower()} (Step {nxt['index']} of {len(steps)})..."
    else:
        _STATE["current_step"] = len(steps)
        _STATE["active_headline"] = f"Completed all {len(steps)} agent steps in {_STATE['elapsed_s']}s"


def _flush_locked(target: Path) -> None:
    if _STATE is None:
        return
    public_steps = [
        {
            "id": step["id"],
            "index": step["index"],
            "title": step["title"],
            "status": step["status"],
            "detail": step["detail"],
            "elapsed_s": step["elapsed_s"],
        }
        for step in _STATE["steps"]
    ]
    payload = {
        "total_steps": _STATE["total_steps"],
        "completed_steps": _STATE["completed_steps"],
        "current_step": _STATE["current_step"],
        "active_headline": _STATE["active_headline"],
        "elapsed_s": _STATE["elapsed_s"],
        "parsed_intent": _STATE["parsed_intent"],
        "steps": public_steps,
    }
    temp_name: str | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=".progress-", suffix=".tmp", dir=str(target.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, allow_nan=False)
        os.replace(temp_name, target)
    except OSError:
        if temp_name and os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass
