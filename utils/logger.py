"""
Human-readable execution logging and provenance summary.

This module handles TERMINAL OUTPUT and LOG FILE formatting (operational logging).
For structured data persistence and agent-to-agent communication, use blackboard.py.

Boundary
--------
| Concern                | Module         |
|------------------------|----------------|
| Terminal / log output  | logger.py      |
| Structured persistence | blackboard.py  |
| Agent communication    | blackboard.py  |
| Run reproducibility    | blackboard.py  |
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_log_file_path: Path | None = None


def setup_logger(log_file_path):
    """
    Initializes and configures the system logger.
    Writes log output to the specified file path.
    """
    path = Path(str(log_file_path))
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    global _log_file_path
    with _lock:
        _log_file_path = path
    return str(_log_file_path)


def log_agent_execution(agent_name, input_data, output_data):
    """
    Logs the execution details of a specific agent (human-readable).
    Writes to the runtime log; does NOT persist to the blackboard.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    record = {
        "type": "agent_execution",
        "timestamp": timestamp,
        "agent": agent_name,
        "input": input_data,
        "output": output_data,
    }
    _emit(record)


def record_provenance(claim, source, confidence=None):
    """
    Produces a human-readable provenance summary for a mechanistic claim.
    For structured persistence (audit trail), use blackboard.publish() instead.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    record = {
        "type": "provenance",
        "timestamp": timestamp,
        "source": source,
        "claim": claim,
    }
    if confidence is not None:
        record["confidence"] = confidence
    _emit(record)


def generate_provenance_trace(state_log):
    """
    Compiles the execution log into a human-readable provenance trace
    for the final report.
    """
    lines = []
    for item in state_log or []:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "provenance":
            lines.append(
                f"[{item.get('timestamp','')}] ({item.get('source','')}) "
                f"confidence={item.get('confidence','')}: {item.get('claim','')}"
            )
        elif item_type == "agent_execution":
            lines.append(f"[{item.get('timestamp','')}] agent={item.get('agent','')}")
    return "\n".join(lines)


def safe_call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        try:
            timestamp = datetime.now(timezone.utc).isoformat()
            record = {
                "type": "safe_call_error",
                "timestamp": timestamp,
                "function": getattr(func, "__name__", str(func)),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            _emit(record)
        except Exception:
            pass
        return None


def safe_tool_call(agent_name: str, tool_name: str, tool_fn, fallback, *args, **kwargs):
    """Call a tool function with structured error logging.

    fallback: static value returned on error, or callable(exc) for dynamic fallback.
    """
    try:
        return tool_fn(*args, **kwargs)
    except Exception as exc:
        _emit({
            "type": "tool_call_error",
            "agent": agent_name,
            "tool": tool_name,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        if callable(fallback):
            return fallback(exc)
        return fallback


_lock = threading.Lock()
_log_file_path: Path | None = None


def _emit(record: dict[str, Any]) -> None:
    """Write a JSON record to the log file and (for errors/warnings) to stderr.

    Non-error records are only written to the log file, keeping stderr clean
    for batch output and user-facing messages.
    """
    line = json.dumps(record, ensure_ascii=False)
    record_type = record.get("type", "")
    is_error = record_type in ("safe_call_error", "tool_call_error")

    with _lock:
        print(line, file=sys.stderr)
        if _log_file_path is None:
            return
        with _log_file_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.write("\n")
