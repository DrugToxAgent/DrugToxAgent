"""Structured report endpoint for baked cases."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from simg_worker.contract import ContractError, empty_result, validate_result
from ..derive import _build_conflict_narratives, _build_debate_matrix
from ..replay import case_exists, get_case
from utils.endpoint_taxonomy import (
    PRIMARY_ENDPOINTS,
    get_endpoint_weight,
    get_source_weight,
    is_placeholder,
    normalize_endpoint,
)

router = APIRouter()


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _extract_probability(value: Any) -> float:
    if isinstance(value, (int, float)):
        return round(float(value), 3)
    if not isinstance(value, dict):
        return 0.0

    for key in ("mean_score", "probability", "score", "risk_score"):
        score = value.get(key)
        if isinstance(score, (int, float)):
            return round(float(score), 3)
    return 0.0


def _confidence_label(value: Any, probability: float) -> str:
    if isinstance(value, dict):
        confidence = value.get("confidence") or value.get("confidence_label")
        if isinstance(confidence, str) and confidence:
            return confidence
    return "not_reported"


def _compute_overall_risk_index(
    aggregated: dict[str, Any],
    fused_scores: dict[str, float] | None = None,
) -> float | None:
    fused_scores = fused_scores or {}
    numerator = 0.0
    denominator = 0.0
    for endpoint, raw_result in aggregated.items():
        result = _as_dict(raw_result)
        if not isinstance(result, dict) or is_placeholder(result):
            continue
        score = fused_scores.get(str(endpoint), result.get("mean_score"))
        if not isinstance(score, (int, float)):
            continue
        weight = get_endpoint_weight(endpoint) * get_source_weight(result.get("tool_count", 0))
        numerator += weight * float(score)
        denominator += weight
    return numerator / denominator if denominator > 0 else None


def _compute_confidence(aggregated: dict[str, Any]) -> float:
    covered = {
        normalize_endpoint(endpoint)
        for endpoint, raw_result in aggregated.items()
        for result in [_as_dict(raw_result)]
        if result.get("tool_count", 0) >= 1
        and normalize_endpoint(endpoint) in PRIMARY_ENDPOINTS
        and not is_placeholder(result)
    }
    return len(covered) / len(PRIMARY_ENDPOINTS) * 0.7


def _build_conclusion(state: dict[str, Any]) -> dict[str, Any]:
    assessment = _as_dict(state.get("final_toxicity_assessment"))
    aggregated = _as_dict(state.get("aggregated_predictions"))
    toxicity_summary = _as_dict(state.get("toxicity_summary"))
    # Fused quantitative layer (tools + literature vote); empty when fusion
    # was disabled, in which case everything falls back to tools-only values.
    fused_entries = _as_dict(state.get("consensus_adjusted_predictions"))
    fused_scores = {
        str(endpoint): float(entry.get("fused_score"))
        for endpoint, entry in fused_entries.items()
        if isinstance(entry, dict) and isinstance(entry.get("fused_score"), (int, float))
    }

    per_endpoint: dict[str, dict[str, Any]] = {}
    if toxicity_summary:
        for endpoint, raw_result in _as_dict(toxicity_summary.get("endpoints")).items():
            result = _as_dict(raw_result)
            model_confidences = {
                str(item.get("tool") or "unknown"): item.get("model_confidence")
                for item in _as_list(result.get("audit_records"))
                if isinstance(item, dict) and item.get("included")
            }
            per_endpoint[endpoint] = {
                "status": result.get("status", "incomplete"),
                "standardized_toxicity_risk": result.get("endpoint_score"),
                "fused_score": fused_scores.get(str(endpoint)),
                "model_confidence_by_tool": model_confidences,
                "final_tool_roster": _as_list(result.get("final_tool_roster")),
                "aggregation_method": result.get("aggregation_method"),
                "audit_records": _as_list(result.get("audit_records")),
            }
    else:
        for endpoint, result in aggregated.items():
            probability = fused_scores.get(str(endpoint), _extract_probability(result))
            per_endpoint[endpoint] = {
                "probability": probability,
                "confidence": _confidence_label(result, probability),
            }

    if toxicity_summary:
        overall = toxicity_summary.get("overall_normalized_toxicity_score")
        if not isinstance(overall, (int, float)):
            overall = None
    else:
        overall = assessment.get("overall_risk_index")
        if not isinstance(overall, (int, float)):
            overall = _compute_overall_risk_index(aggregated, fused_scores)
        if overall is None:
            overall = _extract_probability(
                assessment.get("observed_toxicity_score")
                or assessment.get("overall_probability")
                or assessment.get("risk_score")
            )
    confidence = assessment.get("confidence")
    if not isinstance(confidence, (int, float)):
        confidence = _compute_confidence(aggregated)

    clinical_verdict = assessment.get("clinical_verdict")
    if not isinstance(clinical_verdict, str):
        clinical_verdict = assessment.get("verdict", "inconclusive")

    rounded_overall = round(float(overall), 3) if isinstance(overall, (int, float)) else None
    return {
        "verdict": clinical_verdict,
        "clinical_verdict": clinical_verdict,
        "ecotox_verdict": assessment.get("ecotox_verdict", "not_assessed"),
        "ecotox_concern": assessment.get("ecotox_concern", False),
        "overall_risk_index": rounded_overall,
        "confidence": round(float(confidence), 3),
        # DEPRECATED: use overall_risk_index
        "overall_probability": rounded_overall,
        "toxicity_summary_status": toxicity_summary.get("status", "not_available"),
        "overall_normalized_toxicity_score": toxicity_summary.get(
            "overall_normalized_toxicity_score"
        ),
        "toxicity_aggregation_method": toxicity_summary.get(
            "overall_aggregation_method"
        ),
        "incomplete_toxicity_endpoints": _as_list(
            toxicity_summary.get("incomplete_endpoints")
        ),
        "per_endpoint": per_endpoint,
        "summary": assessment.get("summary", ""),
        "recommendation": assessment.get("recommendation", ""),
    }


def _format_literature_citation(evidence: dict[str, Any]) -> str:
    title = evidence.get("title") or evidence.get("source") or "Untitled"
    pmid = evidence.get("pmid") or evidence.get("PMID")
    doi = evidence.get("doi") or evidence.get("DOI")

    if pmid:
        return f"{title} [PMID: {pmid}]"
    if doi:
        return f"{title} [DOI: {doi}]"
    return str(title)


def _evidence_text(evidence: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("title", "summary", "abstract", "stance", "direction"):
        value = evidence.get(key)
        if isinstance(value, str):
            parts.append(value)

    findings = evidence.get("key_findings")
    if isinstance(findings, list):
        parts.extend(str(item) for item in findings)
    elif isinstance(findings, str):
        parts.append(findings)

    return " ".join(parts).lower()


def _build_literature(state: dict[str, Any]) -> dict[str, list[str]]:
    left_column: list[str] = []
    right_column: list[str] = []

    toxic_keywords = (
        "adverse",
        "black-box",
        "hepatotoxic",
        "injury",
        "risk",
        "toxicity",
        "toxic",
    )
    mitigating_keywords = ("benign", "low risk", "mitigat", "non-toxic", "reversible", "safe")

    for raw_evidence in _as_list(state.get("literature_evidence")):
        evidence = _as_dict(raw_evidence)
        if not evidence:
            continue

        text = _evidence_text(evidence)
        citation = _format_literature_citation(evidence)
        if any(keyword in text for keyword in toxic_keywords) and not any(
            keyword in text for keyword in mitigating_keywords
        ):
            left_column.append(citation)
        else:
            right_column.append(citation)

    return {"left_column": left_column, "right_column": right_column}


def _build_structure_interpretation(
    state: dict[str, Any],
    derived: dict[str, Any],
) -> dict[str, Any]:
    structure_features = _as_dict(state.get("structure_features"))
    toxicophores = _as_list(structure_features.get("toxicophores"))
    simg = _as_dict(structure_features.get("simg_analysis"))
    if not simg:
        simg = empty_result(
            str(state.get("smiles") or ""),
            "unavailable",
            warnings=["No SIMG* result was recorded for this report."],
        )
    else:
        try:
            validate_result(simg)
        except (ContractError, TypeError, ValueError) as exc:
            # A corrupted optional PNG must not discard otherwise valid figure
            # and audit evidence from an archived report.
            salvaged = None
            if isinstance(simg, dict) and "figures" in simg:
                candidate = dict(simg)
                candidate["figures"] = []
                candidate.setdefault("warnings", [])
                candidate["warnings"] = [
                    *(_as_list(candidate["warnings"])),
                    f"Saved SIMG* reference figures were discarded after validation failed: {exc}",
                ]
                try:
                    validate_result(candidate)
                    salvaged = candidate
                except (ContractError, TypeError, ValueError):
                    salvaged = None
            if salvaged is not None:
                simg = salvaged
            else:
                message = f"Saved SIMG* evidence failed contract validation: {exc}"
                simg = empty_result(
                    str(state.get("smiles") or ""),
                    "error",
                    warnings=[message, "The toxicity report remains available without SIMG* evidence."],
                    errors=[
                        {
                            "code": "invalid_saved_contract",
                            "message": message,
                            "stage": "report_derivation",
                        }
                    ],
                    provenance={"invalid_saved_contract": True},
                )
    figures: list[dict[str, Any]] = []

    highlighted_svg = derived.get("molecule_svg_highlighted")
    if isinstance(highlighted_svg, str) and highlighted_svg:
        labels = []
        for toxicophore in toxicophores:
            item = _as_dict(toxicophore)
            label = item.get("name") or item.get("smarts") or item.get("pattern")
            if label:
                labels.append(str(label))
        figures.append(
            {
                "id": "toxicophore",
                "title": f"Toxicophore alerts ({len(toxicophores)} matches)",
                "svg": highlighted_svg,
                "caption": "; ".join(labels),
            }
        )

    for index, raw_score in enumerate(_as_list(structure_features.get("docking_scores"))):
        docking_score = _as_dict(raw_score)
        pose_svg = docking_score.get("binding_pose") or docking_score.get("pose_svg")
        if not pose_svg:
            continue
        target = docking_score.get("target") or f"target_{index + 1}"
        figures.append(
            {
                "id": f"docking_{target}",
                "title": f"{target} docking pose",
                "svg": pose_svg,
                "caption": (
                    f"Score: {docking_score.get('score', '?')} "
                    f"{docking_score.get('score_unit', '')}".strip()
                ),
            }
        )

    if toxicophores:
        narrative = f"Structural analysis identified {len(toxicophores)} toxicophore alert(s)."
    elif figures:
        narrative = "Structural analysis completed with available molecular figures."
    else:
        narrative = "No structural figures available."

    return {"figures": figures, "narrative": narrative, "simg": simg}


def _format_percent(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "0%"
    if 0 <= value <= 1:
        return f"{value:.0%}"
    return f"{value:.0f}%"


def _build_bioisostere_result(
    state: dict[str, Any],
    derived: dict[str, Any],
) -> dict[str, Any]:
    suggestions = _as_list(state.get("bioisostere_suggestions"))
    svgs = _as_list(derived.get("bioisostere_svgs"))

    result_svg = svgs[0] if svgs and isinstance(svgs[0], str) else ""
    if not suggestions:
        summary = "No historical optimization candidates were stored in this replay."
    else:
        best = _as_dict(suggestions[0])
        reduction = (
            best.get("estimated_toxicity_reduction")
            or best.get("toxicity_reduction")
            or best.get("predicted_toxicity_reduction")
            or 0
        )
        efficacy = (
            best.get("efficacy_preservation_score")
            or best.get("efficacy_score")
            or best.get("preservation_score")
            or 0
        )
        replacement = best.get("replacement_name") or best.get("replacement_smiles") or "rank-1"
        summary = (
            f"{replacement} candidate estimates toxicity reduction of "
            f"{_format_percent(reduction)} with efficacy preservation {efficacy:.2f}."
            if isinstance(efficacy, (int, float))
            else f"{replacement} candidate identified."
        )

    return {
        "title": "Historical Optimization Replay",
        "result_svg": result_svg,
        "summary": summary,
        "solubility_audit": (
            state.get("solubility_audit")
            if isinstance(state.get("solubility_audit"), dict)
            else None
        ),
        "ranking_contract": (
            state.get("detox_ranking_audit")
            if isinstance(state.get("detox_ranking_audit"), dict)
            else {}
        ),
        "candidate_ranking_results": [
            item
            for item in _as_list(state.get("candidate_ranking_results"))
            if isinstance(item, dict)
        ],
        "optimization_candidates": [
            item
            for item in _as_list(state.get("optimization_candidates"))
            if isinstance(item, dict)
        ],
        "candidate_evaluation_cohort": [
            item
            for item in _as_list(state.get("candidate_evaluation_cohort"))
            if isinstance(item, dict)
        ],
    }


def _build_multi_round_steps(
    state: dict[str, Any],
    derived: dict[str, Any],
) -> dict[str, Any]:
    arbitration_result = _as_dict(state.get("arbitration_result"))
    return {
        "rounds": _as_list(derived.get("multi_round_steps")),
        "debate_matrix": derived.get("debate_matrix") or _build_debate_matrix(arbitration_result),
        "conflict_narratives": (
            derived.get("conflict_narratives") or _build_conflict_narratives(arbitration_result)
        ),
    }


@router.get("/cases/{case_id}/report")
async def get_case_report(case_id: str):
    """Return the five-section report payload for a baked case."""
    if not case_exists(case_id):
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")

    case = get_case(case_id)
    state = _as_dict(case.get("state"))
    derived = _as_dict(case.get("derived"))

    return {
        "case_id": case_id,
        "sections": {
            "conclusion": _build_conclusion(state),
            "literature": _build_literature(state),
            "structure_interpretation": _build_structure_interpretation(state, derived),
            "bioisostere_result": _build_bioisostere_result(state, derived),
            "multi_round_steps": _build_multi_round_steps(state, derived),
        },
    }
