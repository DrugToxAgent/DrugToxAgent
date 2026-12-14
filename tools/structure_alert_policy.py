"""
Structure alert -> endpoint mapping policy.

Loads configs/structure_alert_policy.yaml and resolves SMARTS pattern
matches to (toxicity_type, severity) pairs. Mirrors the design contract of
tools/literature_fusion.py: labels come only from the curated,
citation-backed table — no LLM in the loop.

Ablation switch: STRUCTURE_ALERT_MAPPING_DISABLED=1 restores the legacy
behavior (every match -> toxicity_type="unknown", severity="low"), which is
inert in consensus conflict detection.
"""

import hashlib
import os
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = _PROJECT_ROOT / "configs" / "structure_alert_policy.yaml"

DISABLED = bool(os.getenv("STRUCTURE_ALERT_MAPPING_DISABLED", "").strip())

_LEGACY_TYPE = "unknown"
_LEGACY_SEVERITY = "low"

_policy_cache: dict[str, Any] | None = None


def load_policy() -> dict[str, Any]:
    global _policy_cache
    if _policy_cache is None:
        try:
            with open(POLICY_PATH, encoding="utf-8") as fh:
                _policy_cache = yaml.safe_load(fh) or {}
        except OSError:
            # Missing/unreadable policy degrades to the legacy inert labeling
            # rather than crashing the structure agent.
            _policy_cache = {"policy_id": "unavailable", "mappings": {}}
    return _policy_cache


def policy_identity() -> dict[str, Any]:
    """Return the policy id and content hash for audit trails."""
    try:
        raw = POLICY_PATH.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
    except OSError:
        digest = ""
    return {
        "policy_id": load_policy().get("policy_id", ""),
        "policy_sha256": digest,
        "policy_path": str(POLICY_PATH),
        "disabled": DISABLED,
    }


def labels_for_pattern(pattern_name: str) -> tuple[str, str]:
    """Resolve a SMARTS pattern name to (toxicity_type, severity).

    Returns the legacy ("unknown", "low") placeholder when the pattern is
    unmapped or the mapping switch is disabled, so the output contract of
    _toxicophore_matches stays unchanged either way.
    """
    if DISABLED:
        return _LEGACY_TYPE, _LEGACY_SEVERITY
    mappings = load_policy().get("mappings") or {}
    entry = mappings.get(str(pattern_name))
    if not isinstance(entry, dict):
        return _LEGACY_TYPE, _LEGACY_SEVERITY
    endpoints = entry.get("endpoints") or []
    # Highest-severity endpoint wins for the compact toxicophore label.
    severity_rank = {"high": 2, "moderate": 1, "low": 0}
    best = max(
        (e for e in endpoints if isinstance(e, dict) and e.get("endpoint")),
        key=lambda e: severity_rank.get(str(e.get("severity", "low")).lower(), 0),
        default=None,
    )
    if best is None:
        return _LEGACY_TYPE, _LEGACY_SEVERITY
    return str(best["endpoint"]), str(best.get("severity", "low")).lower()


def endpoints_for_pattern(pattern_name: str) -> list[dict[str, str]]:
    """Return all {endpoint, severity} pairs for a pattern ([] when unmapped)."""
    if DISABLED:
        return []
    entry = (load_policy().get("mappings") or {}).get(str(pattern_name))
    if not isinstance(entry, dict):
        return []
    pairs = []
    for e in entry.get("endpoints") or []:
        if isinstance(e, dict) and e.get("endpoint"):
            pairs.append(
                {
                    "endpoint": str(e["endpoint"]),
                    "severity": str(e.get("severity", "low")).lower(),
                }
            )
    return pairs
