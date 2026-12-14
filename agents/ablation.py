"""Consensus-free assessment for the consensus ablation (``--no-consensus``).

When the Consensus Agent is ablated the pipeline still has to emit the same
report fields (verdict / confidence / summary / overall risk). This module turns
the toxicity panel straight into those fields with the same risk thresholds the
consensus agent uses, without any conflict detection, debate or fusion:

    mean_score >= 0.5 -> high, >= 0.3 -> moderate, otherwise low
    verdict = worst clinical endpoint (3 -> toxic, 2 -> requires_modification,
              1 -> non-toxic, 0 -> inconclusive)

Nothing here calls an LLM and nothing is written to the blackboard.
"""

from __future__ import annotations

from typing import Any

from utils.endpoint_taxonomy import classify_endpoint, normalize_endpoint

_RISK_HIGH = 0.5
_RISK_MODERATE = 0.3
_VERDICT_BY_RISK = {3: "toxic", 2: "requires_modification", 1: "non-toxic", 0: "inconclusive"}
_RECOMMENDATION = {
    "toxic": "High toxicity risk from the tool panel. Consider structural optimization.",
    "requires_modification": "Moderate risk from the tool panel. Consider targeted optimization.",
    "non-toxic": "No significant toxicity signal from the tool panel.",
    "inconclusive": "Tool panel produced no usable score.",
}


def _endpoint_scores(aggregated: dict[str, Any]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for endpoint, entry in (aggregated or {}).items():
        if not isinstance(entry, dict) or entry.get("compatibility_alias_for"):
            continue
        value = entry.get("endpoint_score")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            value = entry.get("mean_score")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            scores[normalize_endpoint(str(endpoint))] = float(value)
    return scores


def _risk_level(score: float) -> tuple[int, str]:
    if score >= _RISK_HIGH:
        return 3, "high"
    if score >= _RISK_MODERATE:
        return 2, "moderate"
    return 1, "low"


def tool_only_assessment_node(state) -> dict[str, Any]:
    """Build the report assessment directly from ``aggregated_predictions``."""
    aggregated = state.get("aggregated_predictions") or {}
    scores = _endpoint_scores(aggregated if isinstance(aggregated, dict) else {})

    clinical_max = 0
    highlighted: list[str] = []
    endpoint_lines: list[str] = []
    for endpoint, score in sorted(scores.items()):
        risk_value, risk_label = _risk_level(score)
        endpoint_lines.append(f"  {endpoint}: {risk_label} (score {score:.3f})")
        if classify_endpoint(endpoint) in ("primary", "secondary_human"):
            clinical_max = max(clinical_max, risk_value)
        if risk_value >= 2 and endpoint not in highlighted:
            highlighted.append(endpoint)

    verdict = _VERDICT_BY_RISK.get(clinical_max, "inconclusive")
    if not scores:
        verdict = "inconclusive"

    target = [
        normalize_endpoint(str(item))
        for item in (state.get("target_endpoints") or [])
        if isinstance(item, str) and str(item).strip()
    ]
    covered = [item for item in target if item in scores]
    coverage = (len(covered) / len(target)) if target else (1.0 if scores else 0.0)
    confidence = round(min(1.0, coverage * 0.8), 4)

    overall = round(sum(scores.values()) / len(scores), 4) if scores else None
    identifier = state.get("drug_name") or state.get("smiles") or "unknown compound"
    summary_lines = [
        f"Tools-only assessment for {identifier} (consensus agent ablated):",
        f"  Verdict: {verdict} (endpoints scored: {len(scores)})",
        *endpoint_lines,
    ]

    assessment = {
        "verdict": verdict,
        "clinical_verdict": verdict,
        "ecotox_verdict": "not_assessed",
        "ecotox_concern": False,
        "confidence": confidence,
        "summary": "\n".join(summary_lines),
        "recommendation": _RECOMMENDATION.get(verdict, _RECOMMENDATION["inconclusive"]),
        "highlighted_endpoints": highlighted,
        "overall_risk_index": overall,
        "observed_toxicity_score": overall,
        "ablation": "consensus",
        "assessment_source": "tools_only",
    }
    return {
        "final_toxicity_assessment": assessment,
        "conflict_detected": False,
        "arbitration_result": None,
        "consensus_adjusted_predictions": {},
    }
