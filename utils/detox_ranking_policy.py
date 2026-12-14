"""Versioned policy loading and endpoint/source contract helpers.

The policy is deliberately independent from the endpoint taxonomy.  The
taxonomy can describe many endpoints; this module only accepts endpoints and
source contracts that have an explicit detox-ranking policy row.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "detox_ranking_policy.yaml"
DEFAULT_POLICY_ID = "detox-ranking-v1"
DEFAULT_FIXED_ENDPOINTS = (
    "hepatotoxicity",
    "herg",
    "ames",
    "carcinogenicity",
    "respiratory_toxicity",
)

_LEGACY_ENDPOINT_ALIASES = {
    "hepatotoxicity_i": "hepatotoxicity",
    "hepatotoxicity_ii": "hepatotoxicity",
    "liver_injury_i": "hepatotoxicity",
    "liver_injury_ii": "hepatotoxicity",
    "herg_inhibitor_10_um": "herg",
    "herg_i": "herg",
    "herg_ii": "herg",
    "herg_iii": "herg",
    "carcinogenesis": "carcinogenicity",
    "carcinogen": "carcinogenicity",
    "respiratory toxicity": "respiratory_toxicity",
    "respiratory disease": "respiratory_toxicity",
    "respiratory_disorders": "respiratory_toxicity",
}

_LEGACY_ENDPOINT_COMPONENTS = {
    "carcinogenicity": {
        "ADMETlab 3.0": ["carcinogenicity"],
        "DeepToxLab": ["carcinogenicity"],
        "ProTox-3.0": ["carcinogenicity"],
        "toxCSM": ["carcinogenicity", "carcinogenesis"],
    },
    "respiratory_toxicity": {
        "ADMETlab 3.0": ["respiratory_toxicity"],
        "DeepToxLab": ["respiratory_toxicity", "respiratory_disorders"],
        "ProTox-3.0": ["respiratory_toxicity"],
        "toxCSM": ["respiratory_toxicity", "respiratory_disease"],
    },
}

_LEGACY_ENDPOINT_ROWS = {
    "carcinogenicity": {
        "source_candidates": [
            {"id": "ADMETlab 3.0", "transform": "probability_identity"},
            {"id": "DeepToxLab", "transform": "probability_identity"},
            {"id": "ProTox-3.0", "transform": "binary_label_confidence_to_risk"},
            {"id": "toxCSM", "transform": "binary_label_confidence_to_risk"},
        ],
        "required_source_count": 2,
        "source_weights": "equal",
        "profile": "probability_delta",
        "objective_priority": 3.0,
        "critical_when_not_targeted": True,
    },
    "respiratory_toxicity": {
        "source_candidates": [
            {"id": "ADMETlab 3.0", "transform": "probability_identity"},
            {"id": "DeepToxLab", "transform": "probability_identity"},
            {"id": "ProTox-3.0", "transform": "binary_label_confidence_to_risk"},
            {"id": "toxCSM", "transform": "binary_label_confidence_to_risk"},
        ],
        "required_source_count": 2,
        "source_weights": "equal",
        "profile": "probability_delta",
        "objective_priority": 3.0,
        "critical_when_not_targeted": True,
    },
}


class PolicyValidationError(ValueError):
    """Raised when a ranking policy is absent or violates its schema."""


def _upgrade_legacy_fixed_panel(policy: Mapping[str, Any]) -> dict[str, Any]:
    upgraded = deepcopy(dict(policy))
    if "fixed_endpoints" in upgraded or upgraded.get("policy_id") != DEFAULT_POLICY_ID:
        return upgraded
    upgraded["fixed_endpoints"] = list(DEFAULT_FIXED_ENDPOINTS)
    aliases = upgraded.setdefault("endpoint_aliases", {})
    resolver = upgraded.get("composite_resolver", {})
    components = resolver.get("endpoint_components", {}) if isinstance(resolver, dict) else {}
    endpoints = upgraded.get("endpoints", {})
    if isinstance(aliases, dict):
        for alias, endpoint in _LEGACY_ENDPOINT_ALIASES.items():
            aliases.setdefault(alias, endpoint)
    if isinstance(components, dict):
        for endpoint, row in _LEGACY_ENDPOINT_COMPONENTS.items():
            components.setdefault(endpoint, deepcopy(row))
        hepatotoxicity = components.get("hepatotoxicity")
        if isinstance(hepatotoxicity, dict):
            protox_components = hepatotoxicity.get("ProTox-3.0")
            if isinstance(protox_components, list):
                for component in (
                    "hepatotoxicity",
                    "hepatotoxicity_i",
                    "hepatotoxicity_ii",
                ):
                    if component not in protox_components:
                        protox_components.append(component)
    if isinstance(endpoints, dict):
        for endpoint, row in _LEGACY_ENDPOINT_ROWS.items():
            endpoints.setdefault(endpoint, deepcopy(row))
    return upgraded


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def policy_content_hash(policy: Mapping[str, Any]) -> str:
    """Return a key-order-independent hash of policy content."""
    return _stable_hash(dict(policy))


def validate_ranking_policy(policy: Mapping[str, Any], *, expected_policy_id: str | None = None) -> dict[str, Any]:
    if not isinstance(policy, Mapping):
        raise PolicyValidationError("ranking policy must be a mapping")
    normalized_policy = _upgrade_legacy_fixed_panel(policy)
    required = ("policy_id", "calibration_status", "model_identity", "composite_resolver", "score_contract", "source_transforms", "endpoints")
    missing = [key for key in required if key not in normalized_policy]
    if missing:
        raise PolicyValidationError(f"ranking policy missing keys: {', '.join(missing)}")
    policy_id = str(normalized_policy.get("policy_id") or "")
    if expected_policy_id and policy_id != expected_policy_id:
        raise PolicyValidationError(f"ranking policy id mismatch: expected {expected_policy_id}, got {policy_id}")
    endpoints = normalized_policy.get("endpoints")
    if not isinstance(endpoints, Mapping) or not endpoints:
        raise PolicyValidationError("ranking policy endpoints must be non-empty")
    fixed_endpoints = normalized_policy.get("fixed_endpoints")
    if not isinstance(fixed_endpoints, list) or len(fixed_endpoints) != 5:
        raise PolicyValidationError("ranking policy must define exactly five fixed_endpoints")
    if len(set(str(item) for item in fixed_endpoints)) != 5:
        raise PolicyValidationError("ranking policy fixed_endpoints must be unique")
    if any(str(item) not in endpoints for item in fixed_endpoints):
        raise PolicyValidationError("ranking policy fixed_endpoints must reference endpoint rows")
    resolver = normalized_policy.get("composite_resolver")
    components = resolver.get("endpoint_components") if isinstance(resolver, Mapping) else None
    if not isinstance(components, Mapping):
        raise PolicyValidationError("ranking policy must define composite endpoint components")
    for endpoint, row in endpoints.items():
        if not isinstance(row, Mapping):
            raise PolicyValidationError(f"endpoint policy row is not a mapping: {endpoint}")
        sources = row.get("source_candidates")
        required_count = row.get("required_source_count")
        if not isinstance(sources, list) or not sources or not isinstance(required_count, int):
            raise PolicyValidationError(f"endpoint policy row has invalid source roster: {endpoint}")
        if required_count < 1 or required_count > len(sources):
            raise PolicyValidationError(f"endpoint policy row has invalid required_source_count: {endpoint}")
        source_ids: list[str] = []
        for source_entry in sources:
            if not isinstance(source_entry, Mapping) or not str(source_entry.get("id") or "").strip():
                raise PolicyValidationError(f"endpoint policy source entry missing id: {endpoint}")
            source_id = str(source_entry.get("id"))
            transform = str(source_entry.get("transform") or "")
            if not transform or transform not in (normalized_policy.get("source_transforms") or {}):
                raise PolicyValidationError(f"endpoint policy source entry has invalid transform: {endpoint}/{source_id}")
            source_ids.append(source_id)
        if not isinstance(row.get("source_weights"), (str, Mapping)):
            raise PolicyValidationError(f"endpoint policy row has invalid source weights: {endpoint}")
        weights = row.get("source_weights")
        if isinstance(weights, Mapping):
            if set(str(key) for key in weights) != set(source_ids):
                raise PolicyValidationError(f"endpoint policy weights do not cover source roster: {endpoint}")
            if any(float(value) < 0.0 for value in weights.values()):
                raise PolicyValidationError(f"endpoint policy weights contain negative value: {endpoint}")
            if sum(float(value) for value in weights.values()) <= 0.0:
                raise PolicyValidationError(f"endpoint policy weights must sum to a positive value: {endpoint}")
        elif weights != "equal":
            raise PolicyValidationError(f"endpoint policy weights must be equal or a complete mapping: {endpoint}")
        if str(endpoint) not in components:
            raise PolicyValidationError(f"endpoint has no component resolver row: {endpoint}")
        component_row = components.get(str(endpoint), {})
        if not isinstance(component_row, Mapping):
            raise PolicyValidationError(f"endpoint component resolver row is invalid: {endpoint}")
        for source_id in source_ids:
            if source_id not in component_row or not component_row[source_id]:
                raise PolicyValidationError(f"endpoint component resolver missing source: {endpoint}/{source_id}")
    aliases = normalized_policy.get("endpoint_aliases", {})
    if not isinstance(aliases, Mapping):
        raise PolicyValidationError("endpoint_aliases must be a mapping")
    optional_endpoints = normalized_policy.get("optional_endpoints")
    if optional_endpoints is not None:
        if (
            not isinstance(optional_endpoints, list)
            or not optional_endpoints
            or len(set(str(item) for item in optional_endpoints)) != len(optional_endpoints)
        ):
            raise PolicyValidationError(
                "ranking policy optional_endpoints must be a non-empty unique list"
            )
        for item in optional_endpoints:
            if str(item) not in endpoints:
                raise PolicyValidationError(
                    "ranking policy optional_endpoints must reference endpoint rows"
                )
            if str(item) in fixed_endpoints:
                raise PolicyValidationError(
                    "ranking policy optional_endpoints must not duplicate fixed_endpoints"
                )
            row = endpoints[str(item)]
            if not isinstance(row, Mapping) or bool(
                row.get("critical_when_not_targeted", False)
            ):
                raise PolicyValidationError(
                    "optional_endpoints rows must set critical_when_not_targeted: false"
                )
    return normalized_policy


def load_ranking_policy(path: str | Path | None = None, *, expected_policy_id: str | None = DEFAULT_POLICY_ID) -> dict[str, Any]:
    """Load and validate one YAML policy using the configured file path."""
    policy_path = Path(path) if path else DEFAULT_POLICY_PATH
    if not policy_path.is_absolute():
        policy_path = Path.cwd() / policy_path
    if not policy_path.exists():
        raise PolicyValidationError(f"ranking policy file not found: {policy_path}")
    try:
        import yaml
        with policy_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    except ImportError as exc:
        raise PolicyValidationError("PyYAML is required to load ranking policy") from exc
    except Exception as exc:
        raise PolicyValidationError(f"ranking policy could not be parsed: {policy_path}") from exc
    return validate_ranking_policy(payload, expected_policy_id=expected_policy_id)


def resolve_target_endpoints(policy: Mapping[str, Any], requested: list[str] | tuple[str, ...]) -> list[str]:
    """Resolve user/taxonomy aliases to policy-canonical endpoint IDs."""
    aliases = {
        str(key).strip().lower(): str(value)
        for key, value in (policy.get("endpoint_aliases", {}) or {}).items()
    }
    canonical = set(str(key) for key in (policy.get("endpoints", {}) or {}))
    resolved: list[str] = []
    for raw in requested or []:
        token = str(raw).strip().lower()
        endpoint = aliases.get(token, token)
        if endpoint not in canonical:
            raise PolicyValidationError(f"unsupported endpoint for detox ranking: {raw}")
        if endpoint not in resolved:
            resolved.append(endpoint)
    return resolved


def optional_policy_endpoints(policy: Mapping[str, Any]) -> list[str]:
    """Return the policy-declared optional endpoints in declared order."""
    optional = policy.get("optional_endpoints")
    if not isinstance(optional, list):
        return []
    return [str(item) for item in optional]


def endpoint_policy(policy: Mapping[str, Any], endpoint: str) -> dict[str, Any]:
    resolved = resolve_target_endpoints(policy, [endpoint])
    return dict((policy.get("endpoints") or {})[resolved[0]])


def source_contract_requirements(policy: Mapping[str, Any], endpoint: str) -> dict[str, Any]:
    """Return explicit source candidates and accepted raw component IDs."""
    canonical = resolve_target_endpoints(policy, [endpoint])[0]
    row = endpoint_policy(policy, canonical)
    component_rows = (policy.get("composite_resolver") or {}).get("endpoint_components", {})
    accepted_components = {
        str(source): [str(item) for item in values]
        for source, values in (component_rows.get(canonical, {}) or {}).items()
    }
    return {
        "endpoint": canonical,
        "source_candidates": [dict(item) for item in row.get("source_candidates", [])],
        "required_source_count": int(row.get("required_source_count", 0)),
        "source_weights": row.get("source_weights", "equal"),
        "accepted_components": accepted_components,
    }
