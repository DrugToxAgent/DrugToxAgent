"""
Consensus Agent — Evidence Debate Consensus for DrugToxAgent.

Multi-stage pipeline:
  1. detect_conflicts  — pure code, per-endpoint cross-source risk comparison
  2. arbitrate_evidence — multi-round LLM debate (advocates + judge)
  3. assign_confidence_score — pure code, Argument Strength Matrix

Inspired by Google Co-Scientist (Nature 2026, doi:10.1038/s41586-026-10644-y).
"""

import json
import logging
import os
import re
from typing import Any

from utils.logger import log_agent_execution, record_provenance
from utils.error_handling import safe_call
from utils.blackboard import publish, TOPIC_CONSENSUS, TOPIC_DEBATES
from utils.endpoint_taxonomy import (
    PRIMARY_ENDPOINTS,
    classify_endpoint,
    get_endpoint_weight,
    get_source_weight,
    is_placeholder,
    normalize_endpoint,
)
from tools.literature_fusion import (
    QUANTITATIVE_TIERS,
    _evidence_tier,
    fuse_endpoint_scores,
    policy_identity,
)
from .state import DrugToxState, ConflictRecord

logger = logging.getLogger(__name__)

# ── Fusion & conflict switches (ablation controls) ─────────────────────
# LITERATURE_FUSION_DISABLED: literature records are ignored in fusion.
# CONSENSUS_FUSION_DISABLED: consensus_adjusted_predictions is not written
# (evaluation falls back to tools-only aggregated_predictions).
# INTER_TOOL_CONFLICT_DISABLED: disable intra-panel tool disagreement debate trigger.
LITERATURE_FUSION_DISABLED = bool(os.getenv("LITERATURE_FUSION_DISABLED", "").strip())
CONSENSUS_FUSION_DISABLED = bool(os.getenv("CONSENSUS_FUSION_DISABLED", "").strip())
INTER_TOOL_CONFLICT_DISABLED = bool(os.getenv("INTER_TOOL_CONFLICT_DISABLED", "").strip())
try:
    _INTER_TOOL_SPREAD_THRESHOLD = float(os.getenv("INTER_TOOL_CONFLICT_SPREAD", "0.45"))
except ValueError:
    _INTER_TOOL_SPREAD_THRESHOLD = 0.45

STRATEGY_SELECTION_SYSTEM = """You are the arbitration judge selecting how to fuse conflicting toxicity predictions.

For each endpoint you receive candidate fused scores computed by code from the
participating sources (prediction tools + literature evidence). Pick the
candidate key you judge most reliable given the debate outcome. You MUST pick
from the provided candidate keys — never invent a strategy or a number.

Return ONLY a JSON object mapping endpoint name -> chosen candidate key, e.g.
{"hERG": "trimmed_mean_with_literature"}. If unsure for an endpoint, choose
its "plain_mean" candidate key."""

# ── Risk level thresholds ──────────────────────────────────────────────
_RISK_HIGH_THRESHOLD = 0.5
_RISK_MODERATE_THRESHOLD = 0.3
_SEVERITY_TO_RISK = {"high": "high", "moderate": "moderate", "low": "low", "none": "low"}
_RISK_ORDER = {"low": 0, "moderate": 1, "high": 2}
_NO_DEBATE_ASM_FACTOR = 0.7
_VERDICT_MAP = {3: "toxic", 2: "requires_modification", 1: "non-toxic", 0: "inconclusive"}
_ECOTOX_VERDICT_MAP = {3: "high_risk", 2: "moderate_risk", 1: "low_risk", 0: "low_risk"}
_CONSENSUS_STRUCTURE_FIELDS = (
    "descriptors",
    "toxicophores",
    "conformers",
    "docking_scores",
)


def _aggregated_predictions(state: DrugToxState) -> dict[str, Any]:
    aggregated = state.get("aggregated_predictions") or {}
    if not isinstance(aggregated, dict):
        return {}
    return {
        endpoint: result
        for endpoint, result in aggregated.items()
        if not isinstance(result, dict) or not result.get("compatibility_alias_for")
    }


def _fused_scores(state: DrugToxState) -> dict[str, float]:
    """Return {endpoint: fused_score} from consensus_adjusted_predictions."""
    fused = state.get("consensus_adjusted_predictions") or {}
    if not isinstance(fused, dict):
        return {}
    scores: dict[str, float] = {}
    for endpoint, entry in fused.items():
        if not isinstance(entry, dict):
            continue
        score = entry.get("fused_score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            scores[str(endpoint)] = float(score)
    return scores


def _compute_overall_risk_index(state: DrugToxState) -> float | None:
    toxicity_summary = state.get("toxicity_summary")
    if isinstance(toxicity_summary, dict):
        value = toxicity_summary.get("overall_normalized_toxicity_score")
        return float(value) if isinstance(value, (int, float)) else None
    # Fused layer preferred: overall risk index reflects the primary
    # quantitative output (tools + literature vote). Falls back to the
    # tools-only aggregation when fusion was disabled or produced nothing.
    fused_scores = _fused_scores(state)
    if fused_scores:
        numerator = 0.0
        denominator = 0.0
        aggregated = _aggregated_predictions(state)
        for endpoint, score in fused_scores.items():
            result = aggregated.get(endpoint)
            if not isinstance(result, dict) or is_placeholder(result):
                continue
            w_endpoint = get_endpoint_weight(endpoint)
            w_source = get_source_weight(result.get("tool_count", 0))
            numerator += w_endpoint * w_source * score
            denominator += w_endpoint * w_source
        return numerator / denominator if denominator > 0 else None
    numerator = 0.0
    denominator = 0.0
    for endpoint, result in _aggregated_predictions(state).items():
        if not isinstance(result, dict) or is_placeholder(result):
            continue
        mean_score = result.get("mean_score")
        if not isinstance(mean_score, (int, float)):
            continue
        w_endpoint = get_endpoint_weight(endpoint)
        w_source = get_source_weight(result.get("tool_count", 0))
        numerator += w_endpoint * w_source * float(mean_score)
        denominator += w_endpoint * w_source
    return numerator / denominator if denominator > 0 else None


def _primary_coverage(state: DrugToxState) -> float:
    target_primary = {
        normalize_endpoint(endpoint)
        for endpoint in state.get("target_endpoints", [])
        if isinstance(endpoint, str) and normalize_endpoint(endpoint) in PRIMARY_ENDPOINTS
    }
    observed_primary = {
        normalize_endpoint(endpoint)
        for endpoint in _aggregated_predictions(state)
        if normalize_endpoint(endpoint) in PRIMARY_ENDPOINTS
    }
    expected_primary = target_primary or observed_primary
    if not expected_primary:
        return 1.0

    covered = set()
    for endpoint, result in _aggregated_predictions(state).items():
        if not isinstance(result, dict) or is_placeholder(result):
            continue
        normalized = normalize_endpoint(endpoint)
        if normalized not in expected_primary:
            continue
        tool_count = result.get("tool_count")
        has_source = tool_count >= 1 if isinstance(tool_count, (int, float)) else True
        if has_source:
            covered.add(normalized)
    return len(covered) / len(expected_primary)


def _placeholder_fraction(state: DrugToxState) -> float:
    aggregated = _aggregated_predictions(state)
    if not aggregated:
        return 0.0
    placeholders = sum(
        1
        for result in aggregated.values()
        if isinstance(result, dict) and is_placeholder(result)
    )
    return placeholders / len(aggregated)


def _convergence_score(conflicts: list[dict], n_endpoints: int) -> float:
    if not conflicts:
        return 1.0
    conflict_ratio = len(conflicts) / max(n_endpoints, 1)
    return max(0.0, 1.0 - conflict_ratio * 0.3)


def _assessment_confidence(
    state: DrugToxState,
    conflicts: list[dict],
    n_endpoints: int,
    asm_factor: float,
) -> float:
    confidence = _primary_coverage(state) * _convergence_score(conflicts, n_endpoints) * asm_factor
    return min(1.0, confidence)


def _maybe_equivocal(
    verdict: str,
    state: DrugToxState,
    conflicts: list[dict],
    n_endpoints: int,
    *,
    unresolved_conflicts: bool = True,
) -> str:
    if verdict == "inconclusive" or not _aggregated_predictions(state):
        return verdict
    if _primary_coverage(state) < 0.5 or _placeholder_fraction(state) > 0.3:
        return "equivocal"
    if unresolved_conflicts and conflicts and len(conflicts) > n_endpoints * 0.3:
        return "equivocal"
    return verdict


def _risk_index_or_zero(state: DrugToxState) -> float:
    risk_index = _compute_overall_risk_index(state)
    return risk_index if risk_index is not None else 0.0


def _assessment_metrics(
    state: DrugToxState,
    conflicts: list[dict],
    n_endpoints: int,
    asm_factor: float,
) -> dict[str, Any]:
    toxicity_summary = state.get("toxicity_summary")
    risk_index = _compute_overall_risk_index(state)
    if risk_index is None and not isinstance(toxicity_summary, dict):
        risk_index = 0.0
    metrics = {
        "overall_risk_index": risk_index,
        "confidence": _assessment_confidence(state, conflicts, n_endpoints, asm_factor),
        # DEPRECATED: use overall_risk_index
        "observed_toxicity_score": risk_index,
    }
    if isinstance(toxicity_summary, dict):
        metrics["toxicity_summary_status"] = toxicity_summary.get("status", "incomplete")
        metrics["overall_normalized_toxicity_score"] = risk_index
    return metrics


def _verdict_fields(
    clinical_max_risk: int,
    ecotox_max_risk: int,
    state: DrugToxState,
    conflicts: list[dict],
    n_endpoints: int,
    *,
    unresolved_conflicts: bool = False,
) -> dict[str, Any]:
    clinical_base = _VERDICT_MAP.get(clinical_max_risk, "inconclusive")
    if clinical_max_risk == 0 and ecotox_max_risk > 0:
        clinical_base = "non-toxic"
    clinical_verdict = _maybe_equivocal(
        clinical_base,
        state,
        conflicts,
        n_endpoints,
        unresolved_conflicts=unresolved_conflicts,
    )
    ecotox_verdict = _ECOTOX_VERDICT_MAP.get(ecotox_max_risk, "low_risk")
    return {
        "verdict": clinical_verdict,
        "clinical_verdict": clinical_verdict,
        "ecotox_verdict": ecotox_verdict,
        "ecotox_concern": ecotox_max_risk >= 2,
    }


# ═══════════════════════════════════════════════════════════════════════
# Stage 0: Risk extraction helpers (pure code)
# ═══════════════════════════════════════════════════════════════════════

def _extract_structure_risks(state: DrugToxState) -> dict[str, str]:
    """Map toxicophore alerts to {endpoint_name: risk_level}.

    Keys are normalized so mapped alerts (e.g. "dili") join the
    aggregated_predictions namespace (anchored to "hepatotoxicity").
    When multiple toxicophores target the same endpoint, keep the
    highest severity.
    """
    features = state.get("structure_features")
    if not features:
        return {}
    toxicophores = features.get("toxicophores") or []
    risks: dict[str, str] = {}
    for tox in toxicophores:
        if not isinstance(tox, dict):
            continue
        endpoint = tox.get("toxicity_type")
        severity = tox.get("severity", "low")
        if not endpoint:
            continue
        risk = _SEVERITY_TO_RISK.get(severity, "low")
        # Legacy placeholder alerts ("unknown") stay inert: normalization
        # cannot map them onto a real endpoint key, so they never join a
        # conflict.
        endpoint = normalize_endpoint(str(endpoint))
        if endpoint not in risks or _RISK_ORDER.get(risk, 0) > _RISK_ORDER.get(risks[endpoint], 0):
            risks[endpoint] = risk
    return risks


def _extract_toxicity_risks(state: DrugToxState) -> dict[str, str]:
    """Map aggregated_predictions to {endpoint_name: risk_level}.

    Keys are normalized onto the same canonical namespace as
    _extract_structure_risks. Formal panel entries (carrying ``endpoint_score``)
    take precedence over subendpoint component keys (e.g. ``herg_i``) that
    normalize onto the same canonical anchor.
    """
    aggregated = _aggregated_predictions(state)
    if not aggregated:
        return {}
    risks: dict[str, str] = {}
    formal_locked: set[str] = set()
    for endpoint, result in aggregated.items():
        if not isinstance(result, dict):
            continue
        is_formal = "endpoint_score" in result
        norm_ep = normalize_endpoint(str(endpoint))
        if norm_ep in formal_locked and not is_formal:
            continue
        raw_val = result.get("endpoint_score") if is_formal else result.get("mean_score")
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            raw_val = result.get("mean_score")
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            continue
        score = float(raw_val)
        if score >= _RISK_HIGH_THRESHOLD:
            level = "high"
        elif score >= _RISK_MODERATE_THRESHOLD:
            level = "moderate"
        else:
            level = "low"
        if is_formal:
            risks[norm_ep] = level
            formal_locked.add(norm_ep)
        elif norm_ep not in risks or _RISK_ORDER.get(level, 0) > _RISK_ORDER.get(risks[norm_ep], 0):
            risks[norm_ep] = level
    return risks


def _extract_literature_risks(state: DrugToxState) -> dict[str, str]:
    """Map literature evidence (qualitative + quantitative) to {endpoint_name: risk_level}.

    Qualitative ``toxicity_mentions`` default to ``"moderate"``. When
    ``literature_quantitative_evidence`` is available (and literature fusion is
    not disabled), quantitative/clinical signals elevate the endpoint to
    ``"high"``, explicit negated findings map to ``"low"``, and mention-only
    records map to ``"moderate"``.
    """
    evidence = state.get("literature_evidence") or []
    risks: dict[str, str] = {}
    for record in evidence:
        if not isinstance(record, dict):
            continue
        mentions = record.get("toxicity_mentions")
        if not isinstance(mentions, dict):
            continue
        for endpoint in mentions:
            if not endpoint or endpoint in risks:
                continue
            # Guard: skip flat {"endpoint": "hERG", ...} legacy structures
            value = mentions[endpoint]
            if not isinstance(value, dict):
                logger.warning(
                    "toxicity_mentions key %r has non-dict value %r — "
                    "expected {endpoint: {details}}; skipping",
                    endpoint, value,
                )
                continue
            risks[normalize_endpoint(str(endpoint))] = "moderate"

    merged: dict[str, str] = {}
    for endpoint, risk in risks.items():
        if endpoint not in merged or _RISK_ORDER.get(risk, 0) > _RISK_ORDER.get(merged[endpoint], 0):
            merged[endpoint] = risk

    if not LITERATURE_FUSION_DISABLED:
        quant_records = state.get("literature_quantitative_evidence") or []
        by_endpoint: dict[str, list[dict[str, Any]]] = {}
        for rec in quant_records:
            if not isinstance(rec, dict):
                continue
            raw_ep = str(rec.get("endpoint") or "").strip()
            if not raw_ep:
                continue
            by_endpoint.setdefault(normalize_endpoint(raw_ep), []).append(rec)

        for ep, ep_records in by_endpoint.items():
            tiers = [tier for rec in ep_records if (tier := _evidence_tier(rec))]
            if not tiers:
                continue
            if any(t in QUANTITATIVE_TIERS for t in tiers):
                merged[ep] = "high"
            elif any(t == "mention_only" for t in tiers):
                if ep not in merged or _RISK_ORDER["moderate"] > _RISK_ORDER.get(merged[ep], 0):
                    merged[ep] = "moderate"
            elif all(t == "negative" for t in tiers):
                # Explicit negated findings override generic keyword mentions
                merged[ep] = "low"

    return merged


# ═══════════════════════════════════════════════════════════════════════
# Stage 1: Conflict detection (pure code)
# ═══════════════════════════════════════════════════════════════════════

_NON_VOTING_STATUSES = frozenset({"error", "skipped", "unavailable", "failed", "failure", "disabled"})


def _extract_endpoint_tool_votes(agg_entry: dict[str, Any]) -> dict[str, float]:
    """Extract deduplicated {tool_name: score} for live predictors on one endpoint."""
    if not isinstance(agg_entry, dict):
        return {}
    raw_votes = agg_entry.get("tool_votes")
    if isinstance(raw_votes, dict) and raw_votes:
        votes = {
            str(tool): float(val)
            for tool, val in raw_votes.items()
            if tool and isinstance(val, (int, float)) and not isinstance(val, bool)
        }
        if votes:
            return votes

    votes = {}
    for pred in agg_entry.get("predictions") or []:
        if not isinstance(pred, dict):
            continue
        status = str((pred.get("details") or {}).get("tool_status", "")).strip().lower()
        if status in _NON_VOTING_STATUSES:
            continue
        tool = str(pred.get("tool") or "").strip()
        score = pred.get("score")
        if not tool or not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        fscore = float(score)
        if tool not in votes or fscore > votes[tool]:
            votes[tool] = fscore
    return votes


def _extract_inter_tool_conflicts(state: DrugToxState) -> dict[str, dict[str, Any]]:
    """Detect substantial intra-panel disagreement across distinct toxicity tools.

    Triggers when >= 2 tools vote on an endpoint, at least one predicts high
    risk (>= 0.5), at least one predicts low risk (< 0.3), and their score
    spread reaches ``_INTER_TOOL_SPREAD_THRESHOLD`` (default 0.45).
    """
    if INTER_TOOL_CONFLICT_DISABLED:
        return {}
    found: dict[str, dict[str, Any]] = {}
    for raw_ep, entry in _aggregated_predictions(state).items():
        if not isinstance(entry, dict):
            continue
        votes = _extract_endpoint_tool_votes(entry)
        if len(votes) < 2:
            continue
        hi_val = max(votes.values())
        lo_val = min(votes.values())
        spread = hi_val - lo_val
        if (
            hi_val >= _RISK_HIGH_THRESHOLD
            and lo_val < _RISK_MODERATE_THRESHOLD
            and spread >= _INTER_TOOL_SPREAD_THRESHOLD
        ):
            norm_ep = normalize_endpoint(str(raw_ep))
            existing = found.get(norm_ep)
            if existing is None or spread > existing["spread"]:
                high_tools = [f"{t}={v:.2f}" for t, v in sorted(votes.items()) if v >= _RISK_HIGH_THRESHOLD]
                low_tools = [f"{t}={v:.2f}" for t, v in sorted(votes.items()) if v < _RISK_MODERATE_THRESHOLD]
                found[norm_ep] = {
                    "tool_votes": votes,
                    "spread": round(spread, 4),
                    "detail": (
                        f"inter-tool disagreement (spread={spread:.2f}: "
                        f"high=[{', '.join(high_tools)}] vs low=[{', '.join(low_tools)}])"
                    ),
                }
    return found


def _has_conflict(positions: dict[str, str]) -> bool:
    """Return True if the set of risk levels constitutes a conflict.

    Conflict criteria:
      - Any two sources differ by >= 2 risk levels (e.g. high vs low), OR
      - All three sources give different risk levels.
    """
    levels = set(positions.values())
    levels.discard("none")
    if len(levels) <= 1:
        return False
    numeric = sorted(_RISK_ORDER.get(l, 0) for l in levels)
    return (numeric[-1] - numeric[0]) >= 2 or len(levels) >= 3


def _summarize_conflict(endpoint: str, positions: dict[str, str]) -> str:
    """Build a human-readable conflict summary."""
    parts = [f"{endpoint}: conflicting risk assessments —"]
    for source, level in positions.items():
        parts.append(f"  {source}: {level}")
    return "\n".join(parts)


def detect_conflicts(state: DrugToxState) -> list[dict[str, Any]]:
    """Identify per-endpoint disagreements across sources and within the tool panel."""
    structure_risks = _extract_structure_risks(state)
    toxicity_risks = _extract_toxicity_risks(state)
    literature_risks = _extract_literature_risks(state)
    inter_tool = _extract_inter_tool_conflicts(state)

    all_endpoints = (
        set(structure_risks)
        | set(toxicity_risks)
        | set(literature_risks)
        | set(inter_tool)
    )

    conflicts: list[dict[str, Any]] = []
    for endpoint in sorted(all_endpoints):
        positions: dict[str, str] = {}
        if endpoint in structure_risks:
            positions["structure"] = structure_risks[endpoint]
        if endpoint in toxicity_risks:
            positions["toxicity"] = toxicity_risks[endpoint]
        if endpoint in literature_risks:
            positions["literature"] = literature_risks[endpoint]

        cross_conflict = _has_conflict(positions)
        intra_info = inter_tool.get(endpoint)
        if not cross_conflict and intra_info is None:
            continue

        sources = list(positions.keys()) or ["toxicity"]
        if cross_conflict:
            summary = _summarize_conflict(endpoint, positions)
            if intra_info is not None:
                summary = f"{summary}\n  panel: {intra_info['detail']}"
        else:
            summary = f"{endpoint}: {intra_info['detail']}"
            if len(positions) > 1:
                summary = f"{summary}\n{_summarize_conflict(endpoint, positions)}"

        record: dict[str, Any] = {
            "endpoint": endpoint,
            "sources": sources,
            "summary": summary,
        }
        if intra_info is not None:
            record["inter_tool_conflict"] = True
            record["tool_votes"] = dict(intra_info["tool_votes"])
        conflicts.append(record)

    return conflicts


# ═══════════════════════════════════════════════════════════════════════
# JSON parsing utility
# ═══════════════════════════════════════════════════════════════════════

def _parse_consensus_response(raw: str) -> dict[str, Any] | None:
    """Parse a JSON dict from an LLM response string.

    Tries, in order: raw JSON, ```json fenced, ``` fenced, regex {…}.
    Returns None if no valid JSON dict is found.
    """
    if not raw:
        return None

    def _try_parse(text: str) -> dict | None:
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None

    result = _try_parse(raw)
    if result:
        return result

    if "```json" in raw:
        block = raw.split("```json", 1)[1].split("```", 1)[0]
        result = _try_parse(block)
        if result:
            return result

    if "```" in raw:
        block = raw.split("```", 1)[1].split("```", 1)[0]
        result = _try_parse(block)
        if result:
            return result

    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        return _try_parse(match.group(0))

    return None


# ═══════════════════════════════════════════════════════════════════════
# Stage 2 helpers: Debate round execution
# ═══════════════════════════════════════════════════════════════════════

def _get_source_evidence(state: DrugToxState, source: str) -> dict:
    """Extract the raw evidence dict for a given source."""
    if source == "structure":
        features = state.get("structure_features") or {}
        if not isinstance(features, dict):
            return {}
        # SIMG* is phase-one visualization evidence and must never enter
        # advocate prompts or alter consensus arbitration.
        return {
            field: features[field]
            for field in _CONSENSUS_STRUCTURE_FIELDS
            if field in features
        }
    if source == "toxicity":
        return state.get("aggregated_predictions") or {}
    if source == "literature":
        payload: dict[str, Any] = {"records": state.get("literature_evidence") or []}
        quant = state.get("literature_quantitative_evidence")
        if quant:
            payload["quantitative_records"] = quant
        return payload
    return {}


def _run_advocate_round(
    source: str,
    endpoints: list[str],
    evidence: dict,
    prompt_builder_name: str = "opening",
    **prompt_kwargs,
) -> dict | None:
    """Execute one advocate LLM call and return parsed JSON, or None on failure."""
    from models.llm_client import get_llm_client
    from utils.prompts import (
        build_opening_prompt,
        build_rebuttal_prompt,
        build_clarification_prompt,
    )

    try:
        if prompt_builder_name == "opening":
            prompt = build_opening_prompt(source, endpoints, evidence)
            temperature = 0.3
        elif prompt_builder_name == "rebuttal":
            prompt = build_rebuttal_prompt(source, endpoints, **prompt_kwargs)
            temperature = 0.3
        elif prompt_builder_name == "clarification":
            prompt = build_clarification_prompt(source, **prompt_kwargs)
            temperature = 0.2
        else:
            return None

        client = get_llm_client()
        response = client.chat(
            prompt=prompt["user"],
            system_prompt=prompt["system"],
            temperature=temperature,
            max_tokens=2048,
            json_mode=True,
        )
        return _parse_consensus_response(response.content)
    except Exception as exc:
        logger.warning("Advocate %s round %s failed: %s", source, prompt_builder_name, exc)
        return None


def _run_judge_sufficiency(openings: dict, rebuttals: dict) -> dict | None:
    """Execute Judge Phase 1: assess information sufficiency."""
    from models.llm_client import get_llm_client
    from utils.prompts import build_sufficiency_prompt

    try:
        prompt = build_sufficiency_prompt(openings, rebuttals)
        client = get_llm_client()
        response = client.chat(
            prompt=prompt["user"],
            system_prompt=prompt["system"],
            temperature=0.1,
            max_tokens=2048,
            json_mode=True,
        )
        return _parse_consensus_response(response.content)
    except Exception as exc:
        logger.warning("Judge sufficiency assessment failed: %s", exc)
        return None


def _run_clarification_round(
    sufficiency_result: dict,
    state: DrugToxState,
) -> dict:
    """Execute conditional Round 3 clarification for flagged endpoints."""
    needs = sufficiency_result.get("needs_clarification", {})
    if not needs:
        return {}

    clarifications: dict[str, list[dict]] = {}
    for endpoint, info in needs.items():
        target_advocates = info.get("target_advocates", [])
        question = info.get("question", "")
        if not question or not target_advocates:
            continue

        endpoint_clarifications = []
        for advocate in target_advocates:
            evidence = _get_source_evidence(state, advocate)
            result = _run_advocate_round(
                source=advocate,
                endpoints=[endpoint],
                evidence=evidence,
                prompt_builder_name="clarification",
                question=question,
                context=f"Endpoint: {endpoint}",
            )
            if result:
                endpoint_clarifications.append({"advocate": advocate, **result})
        if endpoint_clarifications:
            clarifications[endpoint] = endpoint_clarifications
    return clarifications


def _run_judge_ruling(
    openings: dict,
    rebuttals: dict,
    clarifications: dict | None = None,
) -> dict | None:
    """Execute Judge Phase 2: produce the final ruling."""
    from models.llm_client import get_llm_client
    from utils.prompts import build_ruling_prompt

    try:
        prompt = build_ruling_prompt(openings, rebuttals, clarifications)
        client = get_llm_client()
        response = client.chat(
            prompt=prompt["user"],
            system_prompt=prompt["system"],
            temperature=0.1,
            max_tokens=2048,
            json_mode=True,
        )
        return _parse_consensus_response(response.content)
    except Exception as exc:
        logger.warning("Judge ruling failed: %s", exc)
        return None


def _weighted_vote_fallback(
    conflicts: list[dict],
    state: DrugToxState,
) -> dict:
    """Deterministic fallback when Judge LLM fails: weighted voting.

    Weights: toxicity=3, structure=2, literature=1.
    """
    SOURCE_WEIGHTS = {"toxicity": 3, "structure": 2, "literature": 1}
    RISK_NUMERIC = {"high": 2, "moderate": 1, "low": 0}

    toxicity_risks = _extract_toxicity_risks(state)
    structure_risks = _extract_structure_risks(state)
    literature_risks = _extract_literature_risks(state)

    endpoint_assessments: dict[str, dict] = {}
    for conflict in conflicts:
        # Risk maps are keyed on the normalized namespace, so the conflict
        # endpoint must be normalized before lookup too.
        endpoint = normalize_endpoint(str(conflict["endpoint"]))
        positions: dict[str, str] = {}
        if endpoint in toxicity_risks:
            positions["toxicity"] = toxicity_risks[endpoint]
        if endpoint in structure_risks:
            positions["structure"] = structure_risks[endpoint]
        if endpoint in literature_risks:
            positions["literature"] = literature_risks[endpoint]

        weighted_sum = sum(
            RISK_NUMERIC.get(level, 0) * SOURCE_WEIGHTS.get(source, 1)
            for source, level in positions.items()
        )
        total_weight = sum(SOURCE_WEIGHTS.get(s, 1) for s in positions)
        avg = weighted_sum / total_weight if total_weight else 0

        if avg >= 1.5:
            ruling = "high_risk"
        elif avg >= 0.5:
            ruling = "moderate_risk"
        else:
            ruling = "low_risk"

        endpoint_assessments[endpoint] = {
            "ruling": ruling,
            "rationale": f"Weighted voting fallback (avg={avg:.2f})",
            "final_confidence": 0.4,
            "resolved_by": "heuristic",
        }

    return {
        "endpoint_assessments": endpoint_assessments,
        "overall_assessment": "heuristic_arbitration",
        "conflicts": conflicts,
        "evidence_summary": "Arbitration via weighted voting (LLM unavailable).",
    }


def arbitrate_evidence(
    state: DrugToxState,
    conflicts: list[dict],
) -> dict:
    """Orchestrate the multi-round Delphi-Debate for conflicting endpoints.

    Returns an ArbitrationResult dict.
    """
    if not conflicts:
        return {
            "endpoint_assessments": {},
            "overall_assessment": "no_conflicts",
            "conflicts": [],
            "evidence_summary": "No conflicting evidence detected.",
        }

    conflicting_endpoints = [c["endpoint"] for c in conflicts]

    # -- Round 1: Opening arguments --
    openings: dict[str, dict] = {}
    for source in ("structure", "toxicity", "literature"):
        evidence = _get_source_evidence(state, source)
        result = _run_advocate_round(
            source=source,
            endpoints=conflicting_endpoints,
            evidence=evidence,
            prompt_builder_name="opening",
        )
        if result:
            openings[source] = result

    if not openings:
        return _weighted_vote_fallback(conflicts, state)

    # -- Round 2: Belief-updated rebuttals --
    rebuttals: dict[str, dict] = {}
    for source in ("structure", "toxicity", "literature"):
        own = openings.get(source, {})
        others = {k: v for k, v in openings.items() if k != source}
        if not own or not others:
            continue
        evidence = _get_source_evidence(state, source)
        result = _run_advocate_round(
            source=source,
            endpoints=conflicting_endpoints,
            evidence=evidence,
            prompt_builder_name="rebuttal",
            own_opening=own,
            others_openings=others,
        )
        if result:
            rebuttals[source] = result

    # -- Judge Phase 1: Sufficiency assessment --
    sufficiency = _run_judge_sufficiency(openings, rebuttals)

    # -- Conditional Round 3: Clarification --
    clarifications = None
    if sufficiency and sufficiency.get("needs_clarification"):
        clarifications = _run_clarification_round(sufficiency, state)

    # -- Judge Phase 2: Final ruling --
    ruling = _run_judge_ruling(openings, rebuttals, clarifications)
    if not ruling:
        return _weighted_vote_fallback(conflicts, state)

    run_id = state.get("run_id", "unknown")
    debates_log = [
        {
            "round": 1,
            "phase": "opening",
            "advocates": [
                {
                    "agent": source,
                    "stance": response.get("stance"),
                    "argument": response.get("argument"),
                    "endpoint_positions": response.get("endpoint_positions", {}),
                    "response": response,
                }
                for source, response in openings.items()
            ],
        },
        {
            "round": 2,
            "phase": "rebuttal",
            "advocates": [
                {
                    "agent": source,
                    "stance": response.get("stance"),
                    "argument": response.get("argument"),
                    "endpoint_positions": response.get("endpoint_positions", {}),
                    "response": response,
                }
                for source, response in rebuttals.items()
            ],
        },
    ]
    if sufficiency:
        debates_log.append({
            "round": len(debates_log) + 1,
            "phase": "sufficiency",
            **sufficiency,
        })
    if clarifications:
        debates_log.append({
            "round": len(debates_log) + 1,
            "phase": "clarification",
            "clarifications": clarifications,
        })
    debates_log.append({
        "round": len(debates_log) + 1,
        "phase": "ruling",
        "verdict": ruling.get("verdict"),
        "overall_confidence": ruling.get("overall_confidence"),
        **ruling,
    })

    if not state.get("target_only"):
        safe_call(
            publish,
            run_id=run_id,
            topic=TOPIC_DEBATES,
            payload={"debates": debates_log},
            agent="consensus_agent",
        )

    # Merge ruling into ArbitrationResult shape
    endpoint_assessments = ruling.get("endpoint_assessments", {})
    return {
        "endpoint_assessments": endpoint_assessments,
        "overall_assessment": "debate_resolved",
        "conflicts": conflicts,
        "evidence_summary": "Resolved via multi-round Delphi-Debate.",
    }


# ═══════════════════════════════════════════════════════════════════════
# Stage 2b: Evidence fusion (tools + literature vote -> primary scores)
# ═══════════════════════════════════════════════════════════════════════

def _endpoint_tool_scores(agg_entry: dict[str, Any]) -> list[float]:
    """Collect valid per-tool scores from an aggregated_predictions entry.

    Prefers deduplicated per-tool ``tool_votes`` when available so multi-subendpoint
    predictors contribute one vote per tool. Falls back to valid ``predictions``
    and then ``[mean_score]`` when the formal panel votes dict is absent.
    """
    raw_votes = agg_entry.get("tool_votes")
    if isinstance(raw_votes, dict) and raw_votes:
        voted = [
            float(val)
            for _tool, val in sorted(raw_votes.items())
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        ]
        if voted:
            return voted

    scores: list[float] = []
    for prediction in agg_entry.get("predictions") or []:
        if not isinstance(prediction, dict):
            continue
        status = str((prediction.get("details") or {}).get("tool_status", "")).lower()
        if status in {"error", "skipped", "unavailable"}:
            continue
        score = prediction.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            scores.append(float(score))
    if not scores:
        mean_score = agg_entry.get("mean_score")
        if isinstance(mean_score, (int, float)) and not isinstance(mean_score, bool):
            scores.append(float(mean_score))
    return scores


def _endpoint_literature_records(
    state: DrugToxState,
    endpoint: str,
) -> list[dict[str, Any]]:
    """Return literature quantitative records tagged for this endpoint."""
    if LITERATURE_FUSION_DISABLED:
        return []
    records = state.get("literature_quantitative_evidence") or []
    normalized = normalize_endpoint(endpoint)
    matched: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        record_endpoint = str(record.get("endpoint") or "").strip()
        if not record_endpoint:
            continue  # untagged records never vote (could inflate every endpoint)
        if normalize_endpoint(record_endpoint) == normalized:
            matched.append(record)
    return matched


def _run_strategy_selection(
    candidates_by_endpoint: dict[str, dict[str, Any]],
    rulings: dict[str, dict],
) -> dict[str, str]:
    """Ask the judge to pick a fusion candidate key per conflict endpoint.

    Candidates are code-computed; the judge only SELECTS, never computes.
    Returns {endpoint: candidate_key} with validated keys; failures -> {}.
    """
    if not candidates_by_endpoint:
        return {}
    try:
        from models.llm_client import get_llm_client

        ruling_bits = [
            f"{endpoint}: ruling={rulings.get(endpoint, {}).get('ruling', 'unknown')}"
            for endpoint in candidates_by_endpoint
        ]
        user = (
            "Debate ruling summary:\n  " + "\n  ".join(ruling_bits) + "\n\n"
            "Candidate fused scores (endpoint -> {candidate_key: score}):\n"
            + json.dumps(candidates_by_endpoint, indent=2)
        )
        client = get_llm_client()
        resp = client.chat(
            prompt=user,
            system_prompt=STRATEGY_SELECTION_SYSTEM,
            temperature=0.2,
            max_tokens=800,
            json_mode=True,
        )
        parsed = json.loads(resp.content)
        if not isinstance(parsed, dict):
            return {}
        validated: dict[str, str] = {}
        for endpoint, candidates in candidates_by_endpoint.items():
            chosen = str(parsed.get(endpoint) or "").strip()
            if chosen in candidates:
                validated[endpoint] = chosen
        return validated
    except Exception as exc:
        logger.warning("Strategy selection failed, using defaults: %s", exc)
        return {}


def _fuse_predictions(
    state: DrugToxState,
    conflicts: list[dict],
    arbitration_result: dict | None,
) -> dict[str, dict[str, Any]]:
    """Fuse tool scores with the literature virtual vote per endpoint.

    No conflict -> deterministic default candidate (plain mean, literature
    vote included when available). Conflict -> the judge selects from the
    code-computed candidates; debate/heuristic failure falls back to default.

    Returns {endpoint: fused_entry}; empty when fusion is disabled.
    """
    if CONSENSUS_FUSION_DISABLED:
        return {}

    aggregated = _aggregated_predictions(state)
    conflict_endpoints = {str(c.get("endpoint")) for c in conflicts if c.get("endpoint")}
    conflict_endpoints.discard("None")
    conflict_norm_endpoints = {normalize_endpoint(ep) for ep in conflict_endpoints}

    # First pass: compute candidates everywhere, judge-select on conflicts.
    fusions: dict[str, dict[str, Any]] = {}
    candidates_by_endpoint: dict[str, dict[str, Any]] = {}
    conflict_flagged_keys: set[str] = set()
    for endpoint, agg_entry in aggregated.items():
        tool_scores = _endpoint_tool_scores(agg_entry)
        if not tool_scores:
            continue
        records = _endpoint_literature_records(state, endpoint)
        fusion = fuse_endpoint_scores(tool_scores, records)
        fusions[endpoint] = {
            "tool_scores": fusion["tool_scores"],
            "literature_vote": fusion["literature_vote"],
            "candidates": fusion["candidates"],
            "default_key": fusion["default"],
            "default_score": fusion["default_score"],
        }
        is_conflict_ep = (
            endpoint in conflict_endpoints
            or normalize_endpoint(str(endpoint)) in conflict_norm_endpoints
        )
        if is_conflict_ep:
            conflict_flagged_keys.add(endpoint)
            if len(set(fusion["candidates"].values())) > 1:
                candidates_by_endpoint[endpoint] = fusion["candidates"]

    selected: dict[str, str] = {}
    judge_available = (
        arbitration_result is not None
        and arbitration_result.get("overall_assessment") != "heuristic_arbitration"
    )
    if candidates_by_endpoint and judge_available:
        raw_rulings = (arbitration_result or {}).get("endpoint_assessments") or {}
        norm_rulings = {
            normalize_endpoint(str(k)): v
            for k, v in raw_rulings.items()
            if isinstance(v, dict)
        }
        aligned_rulings: dict[str, dict] = {}
        for endpoint in candidates_by_endpoint:
            ruling_obj = raw_rulings.get(endpoint)
            if not isinstance(ruling_obj, dict):
                ruling_obj = norm_rulings.get(normalize_endpoint(str(endpoint)), {})
            aligned_rulings[endpoint] = ruling_obj if isinstance(ruling_obj, dict) else {}
        selected = _run_strategy_selection(candidates_by_endpoint, aligned_rulings)

    output: dict[str, dict[str, Any]] = {}
    policy = policy_identity()
    for endpoint, fusion in fusions.items():
        chosen_key = selected.get(endpoint)
        # Defense in depth: a selected key that is not in this endpoint's
        # candidate set (buggy judge output, upstream mock, race) must never
        # become the strategy — fall back to the code-computed default.
        judge_selected = chosen_key is not None and chosen_key in fusion["candidates"]
        if not judge_selected:
            chosen_key = fusion["default_key"]
        chosen_score = fusion["candidates"].get(chosen_key, fusion["default_score"])
        selected_by = "judge" if judge_selected else "default"
        output[endpoint] = {
            "endpoint": endpoint,
            "fused_score": chosen_score,
            "strategy": chosen_key,
            "selected_by": selected_by,
            "raw_mean_score": fusion["candidates"].get("plain_mean_tools_only"),
            "tool_scores": fusion["tool_scores"],
            "literature_vote": fusion["literature_vote"],
            "candidates": fusion["candidates"] if endpoint in conflict_flagged_keys else None,
            "policy": policy,
        }
    return output


# ═══════════════════════════════════════════════════════════════════════
# Stage 3: Confidence scoring and final assessment assembly
# ═══════════════════════════════════════════════════════════════════════

def assign_confidence_score(arbitration_result: dict) -> float:
    """Compute overall confidence (0.0-1.0) from the arbitration result.

    Based on:
      1. Per-endpoint Argument Strength Matrix weighted average
      2. Consistency bonus (fewer conflicts -> higher score)
    """
    endpoint_assessments = arbitration_result.get("endpoint_assessments", {})
    if not endpoint_assessments:
        return 0.0

    asm_scores: list[float] = []
    for assessment in endpoint_assessments.values():
        arg_strengths = assessment.get("argument_strength", {})
        if not arg_strengths:
            continue
        source_scores = [
            s.get("evidence_quality", 0.5) * 0.4
            + s.get("specificity", 0.5) * 0.3
            + s.get("convergence", 0.5) * 0.3
            for s in arg_strengths.values()
            if isinstance(s, dict)
        ]
        if source_scores:
            asm_scores.append(sum(source_scores) / len(source_scores))

    n_endpoints = len(endpoint_assessments)
    n_conflicts = len(arbitration_result.get("conflicts", []))
    conflict_ratio = n_conflicts / max(n_endpoints, 1)
    consistency_bonus = 1.0 - conflict_ratio * 0.3

    base_score = sum(asm_scores) / len(asm_scores) if asm_scores else 0.5
    return min(1.0, base_score * consistency_bonus)


def _generate_recommendation(verdict: str, highlighted: list[str]) -> str:
    """Generate a human-readable recommendation based on verdict."""
    if verdict == "toxic" and highlighted:
        return (
            f"High toxicity risk detected for {', '.join(highlighted)}. "
            "Continue with the ADMETopt Top-K optimization pipeline."
        )
    if verdict == "requires_modification":
        return "Moderate risk -- consider targeted structural optimization."
    if verdict == "non-toxic":
        return "No significant toxicity concerns identified from available predictions."
    return "Insufficient data for a recommendation. Provide a valid SMILES or drug name."


def _classify_assessment_risk(ruling: str) -> int:
    risk_level_str = ruling.replace("_risk", "")
    return {"high": 3, "moderate": 2, "low": 1}.get(risk_level_str, 0)


def _split_verdict_risks(endpoint_assessments: dict[str, dict]) -> tuple[int, int]:
    clinical_max_risk = 0
    ecotox_max_risk = 0
    for endpoint, assessment in endpoint_assessments.items():
        risk_val = _classify_assessment_risk(str(assessment.get("ruling", "low_risk")))
        ep_class = classify_endpoint(endpoint)
        if ep_class in ("primary", "secondary_human"):
            clinical_max_risk = max(clinical_max_risk, risk_val)
        elif ep_class == "ecotox":
            ecotox_max_risk = max(ecotox_max_risk, risk_val)
    return clinical_max_risk, ecotox_max_risk


def _build_final_assessment(
    state: DrugToxState,
    arbitration: dict,
    confidence: float,
) -> dict[str, Any]:
    """Assemble the FinalToxicityAssessment from arbitration results."""
    endpoint_assessments = dict(arbitration.get("endpoint_assessments", {}) or {})
    covered_norm = {normalize_endpoint(str(ep)) for ep in endpoint_assessments}

    # Preserve non-conflicting agreed endpoints so uncontested high/moderate
    # endpoints still contribute to the overall clinical/ecotox verdict.
    if endpoint_assessments:
        agreed, _c_max, _e_max, _hl = _agreement_endpoint_assessments(
            _extract_structure_risks(state),
            _extract_toxicity_risks(state),
            _extract_literature_risks(state),
        )
        for ep, agreed_entry in agreed.items():
            norm_ep = normalize_endpoint(str(ep))
            if norm_ep not in covered_norm:
                endpoint_assessments[ep] = agreed_entry
                covered_norm.add(norm_ep)

    highlighted: list[str] = []

    for endpoint, assessment in endpoint_assessments.items():
        ruling = assessment.get("ruling", "low_risk")
        if ruling in ("high_risk", "moderate_risk"):
            highlighted.append(endpoint)

    clinical_max_risk, ecotox_max_risk = _split_verdict_risks(endpoint_assessments)
    verdict_fields = _verdict_fields(
        clinical_max_risk,
        ecotox_max_risk,
        state,
        arbitration.get("conflicts", []),
        len(endpoint_assessments),
    )
    verdict = verdict_fields["verdict"]

    # Build summary from arbitration data
    summary_parts = [f"Consensus verdict: {verdict} (confidence: {confidence:.2f})"]
    for endpoint, assessment in endpoint_assessments.items():
        ruling = assessment.get("ruling", "unknown")
        rationale = assessment.get("rationale", "")
        summary_parts.append(f"  {endpoint}: {ruling} -- {rationale}")

    drug_name = state.get("drug_name", "")
    smiles = state.get("smiles", "")
    identifier = drug_name or smiles or "unknown compound"
    summary_parts.insert(0, f"Toxicity assessment for {identifier}:")

    return {
        **verdict_fields,
        "summary": "\n".join(summary_parts),
        "recommendation": _generate_recommendation(verdict, highlighted),
        "highlighted_endpoints": highlighted,
        **_assessment_metrics(state, arbitration.get("conflicts", []), len(endpoint_assessments), confidence),
    }


# ═══════════════════════════════════════════════════════════════════════
# Heuristic fallback (full deterministic path when LLM unavailable)
# ═══════════════════════════════════════════════════════════════════════

_SEVERITY_SCORES = {"high": 0.8, "moderate": 0.5, "low": 0.2, "none": 0.0}


def _compute_heuristic_endpoint_score(
    endpoint: str,
    toxicity_risks: dict[str, float],
    structure_risks: dict[str, str],
    literature_risks: dict[str, str],
) -> float:
    """Compute a conservative endpoint risk score from available evidence."""
    scores = []
    if endpoint in toxicity_risks:
        scores.append(toxicity_risks[endpoint])
    if endpoint in structure_risks:
        risk_level = structure_risks[endpoint]
        scores.append(_SEVERITY_SCORES.get(risk_level, 0.0))
    if endpoint in literature_risks:
        scores.append(0.5)
    return max(scores) if scores else 0.0


def _risk_level_from_score(score: float) -> str:
    """Map a weighted score to a risk level string."""
    if score >= _RISK_HIGH_THRESHOLD:
        return "high_risk"
    if score >= _RISK_MODERATE_THRESHOLD:
        return "moderate_risk"
    return "low_risk"


def _heuristic_endpoint_assessments(
    endpoints: set[str],
    toxicity_scores: dict[str, float],
    structure_risks: dict[str, str],
    literature_risks: dict[str, str],
) -> tuple[dict[str, dict], float, list[str]]:
    endpoint_assessments: dict[str, dict] = {}
    max_score = 0.0
    highlighted: list[str] = []
    for endpoint in endpoints:
        endpoint_score = _compute_heuristic_endpoint_score(
            endpoint,
            toxicity_scores,
            structure_risks,
            literature_risks,
        )
        risk_level = _risk_level_from_score(endpoint_score)
        endpoint_assessments[endpoint] = {
            "ruling": risk_level,
            "rationale": f"Endpoint score: {endpoint_score:.3f}",
            "final_confidence": 0.4,
            "resolved_by": "heuristic",
        }
        max_score = max(max_score, endpoint_score)
        if risk_level in ("high_risk", "moderate_risk"):
            highlighted.append(endpoint)
    return endpoint_assessments, max_score, highlighted


def _verdict_from_score(score: float) -> str:
    if score >= _RISK_HIGH_THRESHOLD:
        return "toxic"
    if score >= _RISK_MODERATE_THRESHOLD:
        return "requires_modification"
    return "non-toxic"


def _numeric_toxicity_scores(state: DrugToxState) -> dict[str, float]:
    toxicity_scores: dict[str, float] = {}
    for endpoint, result in _aggregated_predictions(state).items():
        if isinstance(result, dict) and isinstance(result.get("mean_score"), (int, float)):
            toxicity_scores[endpoint] = float(result["mean_score"])
    return toxicity_scores


def _no_data_assessment(identifier: str) -> dict[str, Any]:
    return {
        "verdict": "inconclusive",
        "clinical_verdict": "inconclusive",
        "ecotox_verdict": "not_assessed",
        "ecotox_concern": False,
        "summary": f"No quantitative data available for {identifier}.",
        "recommendation": "Provide a valid SMILES string or enable toxicity prediction tools.",
        "confidence": 0.0,
        "risk_evidence_status": "unavailable",
    }


def _heuristic_consensus(state: DrugToxState) -> dict[str, Any]:
    """Full deterministic fallback when all LLM calls fail.

    Uses the same detect_conflicts for conflict identification, but resolves
    via weighted evidence table instead of debate.
    """
    drug_name = state.get("drug_name", "")
    smiles = state.get("smiles", "")
    identifier = drug_name or smiles or "unknown compound"

    structure_risks = _extract_structure_risks(state)
    literature_risks = _extract_literature_risks(state)
    toxicity_scores = _numeric_toxicity_scores(state)
    all_endpoints = set(structure_risks) | set(toxicity_scores) | set(literature_risks)

    if not all_endpoints:
        return _no_data_assessment(identifier)

    # Detect conflicts (still useful for reporting)
    conflicts = detect_conflicts(state)

    endpoint_assessments, max_score, highlighted = _heuristic_endpoint_assessments(
        all_endpoints,
        toxicity_scores,
        structure_risks,
        literature_risks,
    )
    clinical_max_risk, ecotox_max_risk = _split_verdict_risks(endpoint_assessments)
    verdict_fields = _verdict_fields(
        clinical_max_risk,
        ecotox_max_risk,
        state,
        conflicts,
        len(endpoint_assessments),
        unresolved_conflicts=True,
    )
    verdict = verdict_fields["verdict"]

    # Build summary
    summary_parts = [f"Heuristic consensus for {identifier}:"]
    summary_parts.append(f"  Endpoints assessed: {len(all_endpoints)}")
    summary_parts.append(f"  Conflicts detected: {len(conflicts)}")
    for ep, assessment in sorted(endpoint_assessments.items()):
        summary_parts.append(f"  {ep}: {assessment['ruling']} ({assessment['rationale']})")

    return {
        **verdict_fields,
        "summary": "\n".join(summary_parts),
        "recommendation": _generate_recommendation(verdict, highlighted),
        "highlighted_endpoints": highlighted,
        **_assessment_metrics(state, conflicts, len(endpoint_assessments), _NO_DEBATE_ASM_FACTOR),
    }


def _agreement_endpoint_assessments(
    structure_risks: dict[str, str],
    toxicity_risks: dict[str, str],
    literature_risks: dict[str, str],
) -> tuple[dict[str, dict], int, int, list[str]]:
    endpoint_assessments: dict[str, dict] = {}
    clinical_max_risk = 0
    ecotox_max_risk = 0
    highlighted: list[str] = []
    for endpoint in set(structure_risks) | set(toxicity_risks) | set(literature_risks):
        levels, sources_used = _agreement_levels(endpoint, structure_risks, toxicity_risks, literature_risks)
        if not levels:
            continue
        risk_level = max(levels, key=lambda level: {"high": 3, "moderate": 2, "low": 1}.get(level, 0))
        risk_val = {"high": 3, "moderate": 2, "low": 1}.get(risk_level, 0)
        endpoint_assessments[endpoint] = {
            "ruling": f"{risk_level}_risk",
            "rationale": f"All sources agree ({', '.join(sources_used)})",
            "final_confidence": 0.8,
            "resolved_by": "consensus",
        }
        ep_class = classify_endpoint(endpoint)
        if ep_class in ("primary", "secondary_human"):
            clinical_max_risk = max(clinical_max_risk, risk_val)
        elif ep_class == "ecotox":
            ecotox_max_risk = max(ecotox_max_risk, risk_val)
        if risk_level in ("high", "moderate"):
            highlighted.append(endpoint)
    return endpoint_assessments, clinical_max_risk, ecotox_max_risk, highlighted


def _agreement_levels(
    endpoint: str,
    structure_risks: dict[str, str],
    toxicity_risks: dict[str, str],
    literature_risks: dict[str, str],
) -> tuple[list[str], list[str]]:
    levels: list[str] = []
    sources_used: list[str] = []
    for source, risks in (
        ("toxicity", toxicity_risks),
        ("structure", structure_risks),
        ("literature", literature_risks),
    ):
        if endpoint in risks:
            levels.append(risks[endpoint])
            sources_used.append(source)
    return levels, sources_used


# ═══════════════════════════════════════════════════════════════════════
# Top-level LangGraph node
# ═══════════════════════════════════════════════════════════════════════

def _build_consensus_from_agreement(state: DrugToxState) -> dict[str, Any]:
    """Build assessment when all sources agree (no conflicts detected).

    Considers toxicity predictions, structure alerts, and literature evidence.
    When sources agree (no conflict), the highest agreed risk level wins.
    """
    structure_risks = _extract_structure_risks(state)
    toxicity_risks = _extract_toxicity_risks(state)
    literature_risks = _extract_literature_risks(state)
    endpoint_assessments, clinical_max_risk, ecotox_max_risk, highlighted = _agreement_endpoint_assessments(
        structure_risks,
        toxicity_risks,
        literature_risks,
    )
    verdict_fields = _verdict_fields(
        clinical_max_risk,
        ecotox_max_risk,
        state,
        [],
        len(endpoint_assessments),
    )
    verdict = verdict_fields["verdict"]

    drug_name = state.get("drug_name", "")
    smiles = state.get("smiles", "")
    identifier = drug_name or smiles or "unknown compound"

    summary_parts = [f"Consensus assessment for {identifier}:"]
    summary_parts.append(f"  Verdict: {verdict} (no conflicts)")
    summary_parts.append(f"  Endpoints: {len(endpoint_assessments)}")
    for ep, a in sorted(endpoint_assessments.items()):
        summary_parts.append(f"  {ep}: {a['ruling']}")

    return {
        **verdict_fields,
        "summary": "\n".join(summary_parts),
        "recommendation": _generate_recommendation(verdict, highlighted),
        "highlighted_endpoints": highlighted,
        **_assessment_metrics(state, [], len(endpoint_assessments), _NO_DEBATE_ASM_FACTOR),
    }


def _target_threshold(state: DrugToxState) -> float:
    """Binary cut-off for target-only records (mirrors the toxicity agent)."""
    config = state.get("config") if isinstance(state.get("config"), dict) else {}
    toxicity_cfg = config.get("toxicity") if isinstance(config.get("toxicity"), dict) else {}
    try:
        return float(toxicity_cfg.get("binary_threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5


def _enrich_target_predictions(
    state: DrugToxState,
    fused_predictions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fold the fused (tools + literature) score into the target-only records.

    The toxicity agent emits the tools-only median. Once consensus has built
    the literature virtual vote, the binary call is re-based on ``fused_score``
    so the literature branch keeps its say; ``basis`` records which layer won.
    """
    records = state.get("target_predictions") or []
    if not isinstance(records, list):
        return []
    threshold = _target_threshold(state)
    enriched: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        item = dict(record)
        endpoint = str(item.get("canonical_endpoint") or item.get("endpoint") or "")
        raw_ep = str(item.get("endpoint") or "")
        entry: Any = None
        if isinstance(fused_predictions, dict):
            for candidate_key in (raw_ep, raw_ep.lower(), endpoint, endpoint.lower()):
                if candidate_key and isinstance(fused_predictions.get(candidate_key), dict):
                    entry = fused_predictions.get(candidate_key)
                    break
            if not isinstance(entry, dict):
                normalized = normalize_endpoint(endpoint)
                summary_eps = set(
                    ((state.get("toxicity_summary") or {}).get("endpoints") or {}).keys()
                )
                for key, value in fused_predictions.items():
                    if key in summary_eps and isinstance(value, dict) and normalize_endpoint(str(key)) == normalized:
                        entry = value
                        break
            if not isinstance(entry, dict):
                normalized = normalize_endpoint(endpoint)
                for key, value in fused_predictions.items():
                    if isinstance(value, dict) and normalize_endpoint(str(key)) == normalized:
                        entry = value
                        break
        if not isinstance(entry, dict):
            item["basis"] = "tools_only"
            enriched.append(item)
            continue
        fused_score = entry.get("fused_score")
        literature_vote = entry.get("literature_vote")
        item["tool_score"] = item.get("score")
        item["fused_score"] = fused_score
        item["literature_vote"] = literature_vote
        item["fusion_strategy"] = entry.get("strategy")
        if entry.get("selected_by") is not None:
            item["selected_by"] = entry.get("selected_by")
        if isinstance(fused_score, (int, float)) and not isinstance(fused_score, bool):
            item["score"] = float(fused_score)
            item["prediction"] = "toxic" if float(fused_score) >= threshold else "non-toxic"
            item["basis"] = (
                "fused_tools_plus_literature" if literature_vote else "fused_tools"
            )
        else:
            item["basis"] = "tools_only"
        enriched.append(item)
    return enriched


def consensus_agent_node(state: DrugToxState) -> dict[str, Any]:
    """LangGraph node entry point for the Consensus Agent.

    Orchestrates:
      1. detect_conflicts (pure code)
      2. arbitrate_evidence (LLM debate for conflicts) or direct consensus
      3. evidence fusion -> consensus_adjusted_predictions (primary scores)
      4. assign_confidence_score (pure code) + _build_final_assessment

    Falls back to _heuristic_consensus when LLM is unavailable.
    """
    run_id = state.get("run_id", "unknown")

    # Stage 1: Detect conflicts (cross-source + inter-tool disagreement)
    conflicts = detect_conflicts(state)
    conflict_detected = len(conflicts) > 0

    arbitration_result = None
    debate_failed = False
    if conflict_detected:
        # Stage 2a: Run multi-round Delphi-Debate FIRST so _fuse_predictions
        # receives the Judge's per-endpoint rulings for strategy selection.
        try:
            arbitration_result = arbitrate_evidence(state, conflicts)
        except Exception as exc:
            logger.warning("Debate arbitration failed, using heuristic: %s", exc)
            arbitration_result = None
            debate_failed = True

    # Stage 2b: Evidence fusion -> primary quantitative layer.
    try:
        consensus_adjusted_predictions = _fuse_predictions(state, conflicts, arbitration_result)
    except Exception as exc:
        logger.warning("Evidence fusion failed, downstream falls back to tools-only: %s", exc)
        consensus_adjusted_predictions = {}

    fused_state: DrugToxState = {
        **state,
        "consensus_adjusted_predictions": consensus_adjusted_predictions,
    }

    if not conflict_detected:
        # No conflicts -- build assessment directly from agreed data
        assessment = _build_consensus_from_agreement(fused_state)
    else:
        assessment = None
        if not debate_failed and arbitration_result is not None:
            try:
                confidence = assign_confidence_score(arbitration_result)
                assessment = _build_final_assessment(fused_state, arbitration_result, confidence)
            except Exception as exc:
                logger.warning("Assessment assembly failed, using heuristic: %s", exc)
                arbitration_result = None
                assessment = None

        if assessment is None:
            assessment = _heuristic_consensus(fused_state)

    # Publish to blackboard (assessment + fused layer together). The
    # target-only fast path skips it: each publish rewrites the whole topic
    # file, which dominates large batches.
    if not state.get("target_only"):
        safe_call(
            publish,
            run_id=run_id,
            topic=TOPIC_CONSENSUS,
            payload={
                **assessment,
                "consensus_adjusted_predictions": consensus_adjusted_predictions,
            },
            agent="consensus_agent",
        )

    enriched_targets = (
        _enrich_target_predictions(state, consensus_adjusted_predictions)
        if state.get("target_only")
        else None
    )

    result = {
        "final_toxicity_assessment": assessment,
        "conflict_detected": conflict_detected,
        "arbitration_result": arbitration_result,
        "consensus_adjusted_predictions": consensus_adjusted_predictions,
    }
    if enriched_targets is not None:
        result["target_predictions"] = enriched_targets
    return result
