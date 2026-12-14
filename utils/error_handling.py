"""
Error handling utilities: safe function calls with structured fallback.

Separated from logger.py to keep concerns distinct:
  - logger.py   → terminal output / log file formatting
  - error_handling.py → exception swallowing with structured recovery
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from utils.logger import _emit


def safe_call(func, *args, **kwargs):
    """Call *func* and return its result, or ``None`` on any exception.

    Intended for side-effect functions (logging, publishing) where the
    caller does not depend on the return value.  Do NOT use for data-
    returning tool calls — use :func:`safe_tool_call` instead.
    """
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
