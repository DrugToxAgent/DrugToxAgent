"""Auditable normalization and aggregation for the fixed toxicity panel."""

from __future__ import annotations

from statistics import median
from typing import Any


FIXED_TOXICITY_ENDPOINTS = (
    "dili",
    "herg",
    "ames",
    "carcinogenicity",
    "respiratory_toxicity",
)

_POSITIVE_LABELS = {"toxic", "active"}
_NEGATIVE_LABELS = {"safe", "inactive"}
_NON_VOTING_SOURCE_STATUSES = {
    "disabled",
    "error",
    "failed",
    "failure",
    "skipped",
    "unavailable",
}
_NOT_CALCULATED_LABELS = {
    "na",
    "n/a",
    "not calculated",
    "not_calculated",
    "not available",
    "missing",
    "none",
    "null",
}

_ENDPOINT_COMPONENTS = {
    "dili": {
        "exact": {"dili"},
        "sub": {
            "hepatotoxicity",
            "human_hepatotoxicity",
            "hepatotoxicity_i",
            "hepatotoxicity_ii",
            "liver_injury",
            "liver_injury_i",
            "liver_injury_ii",
        },
    },
    "herg": {
        "exact": {"herg"},
        "sub": {
            "herg_i",
            "herg_ii",
            "herg_iii",
            "herg_inhibitor",
            "herg_inhibitor_10_um",
        },
    },
    "ames": {
        "exact": {"ames", "ames_mutagenicity", "mutagenicity"},
        "sub": set(),
    },
    "carcinogenicity": {
        "exact": {"carcinogenicity"},
        "sub": {"carcinogenesis", "carcinogen", "tumors"},
    },
    "respiratory_toxicity": {
        "exact": {"respiratory_toxicity"},
        "sub": {"respiratory_disease", "respiratory_disorders"},
    },
}


def _bounded_score(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if 0.0 <= numeric <= 1.0 else None


def normalize_toxicity_risk(
    *,
    raw_label: Any,
    raw_score: Any,
    raw_score_semantics: str | None,
) -> dict[str, Any]:
    """Convert one declared provider score to the [0, 1] toxicity direction."""
    label = str(raw_label or "").strip().lower()
    semantics = str(raw_score_semantics or "").strip().lower()
    score = _bounded_score(raw_score)
    normalized_risk: float | None = None

    if label in _NOT_CALCULATED_LABELS and raw_label is not None:
        rule = "not_calculated_to_na"
    elif score is None:
        rule = "missing_score_to_na"
    elif semantics == "toxic_probability":
        normalized_risk = score
        rule = "direct_toxic_probability"
    elif semantics == "class_confidence" and label in _POSITIVE_LABELS:
        normalized_risk = score
        rule = "toxic_or_active_confidence"
    elif semantics == "class_confidence" and label in _NEGATIVE_LABELS:
        normalized_risk = 1.0 - score
        rule = "safe_or_inactive_one_minus_confidence"
    else:
        rule = "ambiguous_semantics_to_na"

    return {
        "raw_label": raw_label,
        "raw_score": raw_score,
        "raw_score_semantics": raw_score_semantics,
        "conversion_rule": rule,
        "normalized_risk": normalized_risk,
    }


def _normalize_component(value: Any) -> str:
    import re

    component = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    if component.startswith("ta") and component[2:3].isdigit():
        return f"ames_{component}"
    return component


def endpoint_component_tier(endpoint: str, component: Any) -> str | None:
    """Return exact/subendpoint membership for one fixed endpoint."""
    normalized = _normalize_component(component)
    rules = _ENDPOINT_COMPONENTS.get(endpoint, {})
    if normalized in rules.get("exact", set()):
        return "exact"
    if normalized in rules.get("sub", set()):
        return "subendpoint"
    if endpoint == "ames" and normalized.startswith("ames_ta"):
        return "subendpoint"
    return None


def _declared_semantics(prediction: dict[str, Any]) -> tuple[Any, Any, str]:
    details = prediction.get("details", {}) if isinstance(prediction.get("details"), dict) else {}
    raw_prediction = details.get("raw_prediction")
    label = raw_prediction if raw_prediction not in {None, ""} else details.get("label")
    confidence = prediction.get("confidence")
    semantics = str(details.get("raw_score_semantics") or "").strip().lower()
    if semantics:
        if semantics == "class_confidence":
            score = details.get("value") if details.get("value") is not None else confidence
        else:
            score = details.get("value")
        return label, score, semantics
    if str(label or "").strip().lower() in _POSITIVE_LABELS | _NEGATIVE_LABELS:
        return label, confidence, "class_confidence"
    if str(details.get("unit") or "").strip().lower() == "probability":
        return label, details.get("value"), "toxic_probability"
    return label, details.get("value"), "ambiguous_score"


def _audit_record(prediction: dict[str, Any], endpoint: str, tier: str) -> dict[str, Any]:
    details = prediction.get("details", {}) if isinstance(prediction.get("details"), dict) else {}
    raw_label, raw_score, semantics = _declared_semantics(prediction)
    normalized = normalize_toxicity_risk(
        raw_label=raw_label,
        raw_score=raw_score,
        raw_score_semantics=semantics,
    )
    source_status = str(details.get("tool_status") or "").strip().lower()
    score_conversion_rule = normalized["conversion_rule"]
    if source_status in _NON_VOTING_SOURCE_STATUSES:
        normalized["conversion_rule"] = f"source_status_{source_status}_to_na"
        normalized["normalized_risk"] = None
    invalid_reason = normalized["conversion_rule"] if normalized["normalized_risk"] is None else None
    return {
        "tool": str(prediction.get("tool") or "unknown"),
        "endpoint": endpoint,
        "raw_endpoint": details.get("raw_endpoint") or prediction.get("endpoint"),
        "component_tier": tier,
        **normalized,
        "score_conversion_rule": score_conversion_rule,
        "model_confidence": prediction.get("confidence"),
        "raw_interpretation": details.get("raw_interpretation"),
        "source_status": details.get("tool_status"),
        "included": False,
        "inclusion_reason": None,
        "exclusion_reason": invalid_reason,
    }


def _records_for_endpoint(predictions: list[dict[str, Any]], endpoint: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        details = prediction.get("details", {}) if isinstance(prediction.get("details"), dict) else {}
        component = details.get("raw_endpoint") or prediction.get("endpoint")
        tier = endpoint_component_tier(endpoint, component)
        if tier is None:
            tier = endpoint_component_tier(endpoint, prediction.get("endpoint"))
        if tier is not None:
            records.append(_audit_record(prediction, endpoint, tier))
    return records


def _select_tool_vote(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [row for row in records if row.get("normalized_risk") is not None]
    exact = [row for row in valid if row.get("component_tier") == "exact"]
    pool = exact or [row for row in valid if row.get("component_tier") == "subendpoint"]
    if not pool:
        return None
    selected = max(pool, key=lambda row: (float(row["normalized_risk"]), str(row["raw_endpoint"])))
    selected["included"] = True
    selected["inclusion_reason"] = (
        "exact_endpoint_selected" if exact else "max_risk_subendpoint_selected"
    )
    for row in valid:
        if row is selected:
            continue
        if exact and row.get("component_tier") != "exact":
            row["exclusion_reason"] = "superseded_by_exact_endpoint"
        elif row.get("component_tier") == "subendpoint":
            row["exclusion_reason"] = "lower_risk_subendpoint"
        else:
            row["exclusion_reason"] = "lower_risk_duplicate_exact_endpoint"
    return selected


def _aggregate_endpoint(
    predictions: list[dict[str, Any]],
    endpoint: str,
    *,
    min_valid_tools: int = 2,
) -> dict[str, Any]:
    records = _records_for_endpoint(predictions, endpoint)
    by_tool: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_tool.setdefault(record["tool"], []).append(record)
    selected = [vote for tool in sorted(by_tool) if (vote := _select_tool_vote(by_tool[tool]))]
    tool_votes = {row["tool"]: float(row["normalized_risk"]) for row in selected}
    required_tools = max(1, int(min_valid_tools))
    endpoint_score = (
        float(median(tool_votes.values())) if len(tool_votes) >= required_tools else None
    )
    return {
        "status": "complete" if endpoint_score is not None else "incomplete",
        "endpoint_score": endpoint_score,
        "valid_tool_count": len(tool_votes),
        "final_tool_roster": list(tool_votes),
        "tool_votes": tool_votes,
        "audit_records": records,
        "aggregation_method": f"median(valid tool risks); minimum_valid_tools={required_tools}",
    }


def build_toxicity_summary(
    predictions: list[dict[str, Any]],
    *,
    endpoints: tuple[str, ...] | list[str] | None = None,
    min_valid_tools: int = 2,
) -> dict[str, Any]:
    """Aggregate the audited toxicity panel with full audit records.

    Parameters
    ----------
    endpoints
        Panel members to summarize. Defaults to :data:`FIXED_TOXICITY_ENDPOINTS`
        (the five-endpoint default panel). Target-only runs pass only the
        endpoints the caller asked for.
    min_valid_tools
        Minimum number of tools that must vote before a median score is
        produced. Defaults to 2 so a single tool cannot define a panel score.
    """
    endpoint_ids = tuple(endpoints) if endpoints is not None else FIXED_TOXICITY_ENDPOINTS
    endpoint_results = {
        endpoint: _aggregate_endpoint(
            predictions,
            endpoint,
            min_valid_tools=min_valid_tools,
        )
        for endpoint in endpoint_ids
    }
    incomplete = [
        endpoint
        for endpoint, result in endpoint_results.items()
        if result["endpoint_score"] is None
    ]
    overall = None
    if endpoint_results and not incomplete:
        overall = sum(
            float(result["endpoint_score"]) for result in endpoint_results.values()
        ) / len(endpoint_results)
    if endpoints is None:
        overall_method = "mean(five endpoint scores); equal endpoint weights"
        status = "incomplete" if incomplete else "complete"
    else:
        overall_method = (
            f"mean({len(endpoint_results)} endpoint scores); equal endpoint weights"
        )
        status = "incomplete" if incomplete else ("complete" if endpoint_results else "empty")
    return {
        "fixed_endpoints": list(endpoint_ids),
        "status": status,
        "endpoints": endpoint_results,
        "overall_normalized_toxicity_score": overall,
        "incomplete_endpoints": incomplete,
        "overall_aggregation_method": overall_method,
        "minimum_valid_tools": max(1, int(min_valid_tools)),
    }
