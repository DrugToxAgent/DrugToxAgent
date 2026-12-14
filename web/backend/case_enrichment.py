"""Backward-compatible enrichment for baked case artifacts."""
from __future__ import annotations

from typing import Any

from utils.endpoint_taxonomy import (
    PRIMARY_ENDPOINTS,
    classify_endpoint,
    get_endpoint_metadata,
    get_endpoint_weight,
    get_source_weight,
    is_placeholder,
    normalize_endpoint,
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _risk_value(mean_score: Any) -> int:
    if not isinstance(mean_score, (int, float)):
        return 0
    if mean_score >= 0.5:
        return 3
    if mean_score >= 0.3:
        return 2
    return 1


def _verdict_from_risk(risk: int, has_any: bool) -> str:
    if risk >= 3:
        return "toxic"
    if risk == 2:
        return "requires_modification"
    if has_any:
        return "non-toxic"
    return "inconclusive"


def _overall_risk_index(aggregated: dict[str, Any], fused_scores: dict[str, float] | None = None) -> float | None:
    # Fused layer preferred; fall back to tools-only mean_score per endpoint.
    fused_scores = fused_scores or {}
    numerator = 0.0
    denominator = 0.0
    for endpoint, raw_result in aggregated.items():
        result = _as_dict(raw_result)
        if is_placeholder(result):
            continue
        score = fused_scores.get(str(endpoint), result.get("mean_score"))
        if not isinstance(score, (int, float)):
            continue
        weight = get_endpoint_weight(endpoint) * get_source_weight(result.get("tool_count", 0))
        numerator += weight * float(score)
        denominator += weight
    return numerator / denominator if denominator > 0 else None


def _confidence(aggregated: dict[str, Any]) -> float:
    covered = {
        normalize_endpoint(endpoint)
        for endpoint, raw_result in aggregated.items()
        for result in [_as_dict(raw_result)]
        if result.get("tool_count", 0) >= 1
        and normalize_endpoint(endpoint) in PRIMARY_ENDPOINTS
        and not is_placeholder(result)
    }
    return len(covered) / len(PRIMARY_ENDPOINTS) * 0.7


def _fused_scores(state: dict[str, Any]) -> dict[str, float]:
    """Return {endpoint: fused_score} from consensus_adjusted_predictions."""
    fused = _as_dict(state.get("consensus_adjusted_predictions"))
    scores: dict[str, float] = {}
    for endpoint, entry in fused.items():
        if not isinstance(entry, dict):
            continue
        score = entry.get("fused_score")
        if isinstance(score, (int, float)):
            scores[str(endpoint)] = float(score)
    return scores


def _dual_track_verdicts(aggregated: dict[str, Any], fused_scores: dict[str, float] | None = None) -> dict[str, Any]:
    clinical_max = 0
    ecotox_max = 0
    clinical_seen = False
    fused_scores = fused_scores or {}
    for endpoint, raw_result in aggregated.items():
        result = _as_dict(raw_result)
        # Fused layer preferred (tools + literature vote); fall back to mean_score.
        risk_value = fused_scores.get(str(endpoint), result.get("mean_score"))
        risk = _risk_value(risk_value)
        ep_class = classify_endpoint(endpoint)
        if ep_class in ("primary", "secondary_human"):
            clinical_seen = True
            clinical_max = max(clinical_max, risk)
        elif ep_class == "ecotox":
            ecotox_max = max(ecotox_max, risk)
    ecotox_verdict = {3: "high_risk", 2: "moderate_risk"}.get(ecotox_max, "low_risk")
    clinical_verdict = _verdict_from_risk(clinical_max, clinical_seen or ecotox_max > 0)
    return {
        "verdict": clinical_verdict,
        "clinical_verdict": clinical_verdict,
        "ecotox_verdict": ecotox_verdict,
        "ecotox_concern": ecotox_max >= 2,
    }


def _enrich_aggregated_predictions(aggregated: dict[str, Any]) -> dict[str, Any]:
    enriched: dict[str, Any] = {}
    for endpoint, raw_result in aggregated.items():
        if not isinstance(raw_result, dict):
            enriched[endpoint] = raw_result
            continue

        result = dict(raw_result)
        metadata = get_endpoint_metadata(endpoint)
        result.setdefault("endpoint", endpoint)
        result.setdefault("canonical_endpoint", metadata["canonical_name"])
        result.setdefault("display_name", metadata["display_name"])
        result.setdefault("label", metadata["display_name"])
        result.setdefault("category", metadata["category"])
        result.setdefault("endpoint_class", metadata["endpoint_class"])
        result.setdefault("endpoint_weight", metadata["endpoint_weight"])
        enriched[endpoint] = result
    return enriched


def enrich_case(data: dict[str, Any]) -> dict[str, Any]:
    """Fill derived assessment fields for older baked case JSON files."""
    state = _as_dict(data.get("state"))
    assessment = _as_dict(state.get("final_toxicity_assessment"))
    aggregated = _as_dict(state.get("aggregated_predictions"))
    if not aggregated:
        return data

    enriched_aggregated = _enrich_aggregated_predictions(aggregated)
    enriched_state = {
        **state,
        "aggregated_predictions": enriched_aggregated,
    }
    # Surface the fused quantitative layer to the frontend when present.
    fused_entries = _as_dict(state.get("consensus_adjusted_predictions"))
    if fused_entries:
        enriched_state["consensus_adjusted_predictions"] = fused_entries
    fused_scores = _fused_scores(state)

    if assessment:
        verdicts = _dual_track_verdicts(aggregated, fused_scores)
        enriched_assessment = dict(assessment)
        if not isinstance(enriched_assessment.get("clinical_verdict"), str):
            enriched_assessment.update(verdicts)
        else:
            enriched_assessment["verdict"] = enriched_assessment["clinical_verdict"]
            enriched_assessment.setdefault("ecotox_verdict", verdicts["ecotox_verdict"])
            enriched_assessment.setdefault("ecotox_concern", verdicts["ecotox_concern"])
        risk_index = assessment.get("overall_risk_index")
        if not isinstance(risk_index, (int, float)):
            risk_index = _overall_risk_index(aggregated, fused_scores)
        if risk_index is not None:
            enriched_assessment["overall_risk_index"] = risk_index
            if not isinstance(enriched_assessment.get("observed_toxicity_score"), (int, float)):
                enriched_assessment["observed_toxicity_score"] = risk_index
            if not isinstance(enriched_assessment.get("overall_probability"), (int, float)):
                enriched_assessment["overall_probability"] = risk_index

        confidence = assessment.get("confidence")
        if not isinstance(confidence, (int, float)):
            enriched_assessment["confidence"] = _confidence(aggregated)

        enriched_state["final_toxicity_assessment"] = enriched_assessment

    return {
        **data,
        "state": enriched_state,
    }
