"""Load baked case JSON files from data/cases."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .case_enrichment import enrich_case
from .config import CASES_DIR


def _case_path(case_id: str) -> Path:
    """Return the JSON path for a case id without allowing path traversal."""
    if Path(case_id).name != case_id:
        raise FileNotFoundError(f"Case not found: {case_id}")
    return CASES_DIR / f"{case_id}.json"


def case_exists(case_id: str) -> bool:
    """Return True if data/cases/{case_id}.json exists."""
    try:
        return _case_path(case_id).is_file()
    except FileNotFoundError:
        return False


def list_cases() -> list[dict[str, Any]]:
    """Return sorted case metadata for all baked cases."""
    cases: list[dict[str, Any]] = []
    if not CASES_DIR.is_dir():
        return cases

    for path in sorted(CASES_DIR.glob("*.json")):
        try:
            with path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, OSError):
            continue

        meta = data.get("meta")
        if isinstance(meta, dict):
            cases.append(meta)

    return cases


def get_case(case_id: str) -> dict[str, Any]:
    """Load a full baked case JSON artifact."""
    path = _case_path(case_id)
    if not path.is_file():
        raise FileNotFoundError(f"Case not found: {case_id}")

    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Case JSON must be an object: {case_id}")
    return enrich_case(data)
