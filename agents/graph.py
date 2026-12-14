"""
LangGraph Workflow definition for DrugToxAgent.

This module defines the StateGraph and routing logic for the multi-agent system.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from dataclasses import fields
from math import isfinite
from statistics import median
from logging import getLogger
from typing import Any, Callable, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from .state import (
    DrugToxState,
    build_baseline_id,
    build_evaluation_run_id,
    stable_policy_hash,
)
from .structure_agent import light_structure_agent_node, structure_agent_node
from .toxicity_agent import toxicity_agent_node
from .literature_agent import literature_agent_node
from .consensus_agent import consensus_agent_node
from .ablation import tool_only_assessment_node
from tools.admetopt_client import (
    ADMEToptConfig,
    ADMEToptError,
    build_admetopt_request_hash,
    discover_scaffolds,
    download_admetopt_job,
    load_manual_import_artifact,
    normalize_admetopt_result,
    poll_admetopt_job,
    submit_admetopt_job,
)
from tools.toxicity_tools import toxicity_provider_config_snapshot
from tools.solubility_tools import (
    ADMET_SAR_ENDPOINT,
    ADMET_SAR_SERVICE,
    ADMET_SAR_UNIT,
    ESOL_FORMULA_VERSION,
    SOLUBILITY_LIMITATIONS,
    SolubilityConfig,
    predict_solubility_run,
    solubility_config_snapshot,
    solubility_disabled_audit,
)
from utils.chemistry_utils import canonicalize_smiles
from models.llm_client import get_llm_client
from utils.admetopt_preselection import PreselectionConfig, preselect_candidates
from utils.hybrid_pareto_ranker import (
    HybridParetoConfig,
    rank_candidates as rank_hybrid_pareto_candidates,
)
from utils.solubility_ranking import SolubilityNormalizationConfig
from utils.toxicity_summary import endpoint_component_tier
from utils.blackboard import TOPIC_BIOISOSTERE, publish, snapshot
from utils.logger import safe_call
from utils.run_progress import update_run_step
from tools.toxicity_endpoint_registry import endpoint_registry_snapshot
from utils.detox_ranking_policy import (
    DEFAULT_POLICY_PATH,
    PolicyValidationError,
    endpoint_policy,
    load_ranking_policy,
    optional_policy_endpoints,
    policy_content_hash,
    resolve_target_endpoints,
    source_contract_requirements,
)

logger = getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════�?
# Node name constants �?single source of truth for all edge definitions
# ══════════════════════════════════════════════════════════════════════�?
STRUCTURE = "structure_agent"
LITERATURE = "literature_agent"
TOXICITY = "toxicity_agent"
CONSENSUS = "consensus_agent"
CONSENSUS_REVIEW = "consensus_review"
PREPARE_ADMETOPT = "prepare_admetopt_request"
RUN_ADMETOPT = "run_admetopt_job"
EVALUATE_STRUCTURE_BASELINE = "evaluate_structure_only_baseline"
EVALUATE_ADMETOPT_CANDIDATES = "evaluate_admetopt_candidates"
REDUCE_CANDIDATE_EVALUATIONS = "reduce_candidate_evaluations"
ENRICH_SOLUBILITY = "enrich_solubility"
RANK_ADMETOPT_CANDIDATES = "rank_admetopt_candidates"
PUBLISH_CANDIDATE_PORTFOLIO = "publish_candidate_portfolio"
FINALIZE_RUN_AUDIT = "finalize_run_audit"

AGENT_STRUCTURE = "structure"
AGENT_TOXICITY = "toxicity"
AGENT_LITERATURE = "literature"
AGENT_CONSENSUS = "consensus"

ENDPOINT_REGISTRY_SNAPSHOT_ID = "toxicity-endpoint-registry-v1"
_RANKING_GROUP_WEIGHT_NAMES = (
    "toxicity_improvement",
    "efficacy_proxy",
    "developability",
)

# ══════════════════════════════════════════════════════════════════════�?
# Consensus verdicts accepted by the review node.
# ══════════════════════════════════════════════════════════════════════�?
VALID_VERDICTS = frozenset({"toxic", "non-toxic", "inconclusive", "requires_modification", "equivocal"})

# Backward-compatible aliases — these now live in their own modules.
def _detox_config(state: DrugToxState) -> dict[str, Any]:
    config = state.get("config", {}) if isinstance(state.get("config"), dict) else {}
    detox = config.get("detox_optimization")
    return dict(detox) if isinstance(detox, dict) else {}


def _detox_enabled(state: DrugToxState) -> bool:
    detox = _detox_config(state)
    return bool(detox.get("enabled", False))


def _detox_explicitly_disabled(state: DrugToxState) -> bool:
    return _detox_config(state).get("enabled") is False


def _auto_accept_consensus_review(state: DrugToxState) -> bool:
    detox = _detox_config(state)
    return bool(detox.get("auto_accept_consensus_review", False))


def _admetopt_config_dict(state: DrugToxState) -> dict[str, Any]:
    detox = _detox_config(state)
    admetopt = detox.get("admetopt")
    return dict(admetopt) if isinstance(admetopt, dict) else {}


def _solubility_config_dict(state: DrugToxState) -> dict[str, Any]:
    raw = _detox_config(state).get("solubility")
    return dict(raw) if isinstance(raw, dict) else {}


def _solubility_enabled(state: DrugToxState) -> bool:
    context = (
        state.get("optimization_context", {})
        if isinstance(state.get("optimization_context"), dict)
        else {}
    )
    if "solubility_enabled" in context:
        value = context["solubility_enabled"]
        if not isinstance(value, bool):
            raise ValueError("optimization_context.solubility_enabled must be boolean")
        return value
    value = _solubility_config_dict(state).get("enabled", False)
    if not isinstance(value, bool):
        raise ValueError("detox_optimization.solubility.enabled must be boolean")
    return value


def _solubility_provider_config(state: DrugToxState) -> SolubilityConfig:
    raw = _solubility_config_dict(state)
    accepted = {field.name for field in fields(SolubilityConfig)}
    return SolubilityConfig(**{key: value for key, value in raw.items() if key in accepted})


def _preselection_config(state: DrugToxState) -> PreselectionConfig:
    detox = _detox_config(state)
    raw = detox.get("preselection") if isinstance(detox.get("preselection"), dict) else {}
    return PreselectionConfig(
        evaluation_k=int(raw.get("evaluation_k", 10)),
        min_protected_heavy_atoms=int(raw.get("min_protected_heavy_atoms", 4)),
        min_inferred_scaffold_coverage=float(raw.get("min_inferred_scaffold_coverage", 0.8)),
        min_parent_similarity=float(raw.get("min_parent_similarity", 0.35)),
        max_sa=float(raw.get("max_sa", 6.0)),
    )


def _hybrid_ranker_config(state: DrugToxState) -> HybridParetoConfig:
    detox = _detox_config(state)
    _validate_detox_ranking_config(detox)
    preselection = detox.get("preselection") if isinstance(detox.get("preselection"), dict) else {}
    ranking = detox.get("ranking") if isinstance(detox.get("ranking"), dict) else {}
    solubility = _solubility_config_dict(state)
    solubility_enabled = _solubility_enabled(state)
    weights = (
        {
            name: float(value)
            for name, value in (solubility.get("enabled_group_weights", {}) or {}).items()
        }
        if solubility_enabled
        else _effective_ranking_group_weights(ranking)
    )
    weights_override = state.get("ranking_group_weights_override")
    if (
        not solubility_enabled
        and isinstance(weights_override, dict)
        and set(str(key) for key in weights_override) == set(_RANKING_GROUP_WEIGHT_NAMES)
    ):
        weights = {name: float(weights_override[name]) for name in _RANKING_GROUP_WEIGHT_NAMES}
    normalization = solubility.get("normalization", {})
    within_group = solubility.get("within_group_weights", {})
    policy = _ranking_policy_for_state(state)
    resolved_endpoints = _resolved_target_endpoints(state, policy)
    mandatory_endpoints = _resolved_mandatory_endpoints(state, policy)
    critical_endpoints = [
        endpoint
        for endpoint in mandatory_endpoints
        if endpoint not in resolved_endpoints
    ]
    return HybridParetoConfig(
        min_scaffold_retention=float(preselection.get("min_inferred_scaffold_coverage", 0.8) or 0.8),
        min_parent_similarity=float(preselection.get("min_parent_similarity", 0.35) or 0.35),
        max_sa=float(preselection.get("max_sa", 6.0) or 6.0),
        lambda_disagreement=float(ranking.get("lambda_disagreement", 0.5) or 0.5),
        recommendation_k=int(ranking.get("recommendation_k", 5) or 5),
        utility_tie_tolerance=float(ranking.get("utility_tie_tolerance", 0.000001) or 0.000001),
        portfolio_quality_weight=float(ranking.get("portfolio_quality_weight", 0.75) or 0.75),
        portfolio_similarity_ceiling=float(ranking.get("portfolio_similarity_ceiling", 0.85) or 0.85),
        endpoint_weights={
            endpoint: float(endpoint_policy(policy, endpoint).get("objective_priority", 1.0))
            for endpoint in resolved_endpoints
        },
        group_weights={
            name: float(value) for name, value in weights.items()
        },
        solubility_enabled=solubility_enabled,
        solubility_absolute_fraction=float(
            (within_group or {}).get("absolute_logS", 0.80)
        ),
        solubility_normalization=SolubilityNormalizationConfig(
            c_abs=float((normalization or {}).get("c_abs", -3.0)),
            s_abs=float((normalization or {}).get("s_abs", 1.0)),
            s_delta=float((normalization or {}).get("s_delta", 1.0)),
            d_floor=float((normalization or {}).get("d_floor", 0.10)),
            hard_min_logS=solubility.get("hard_min_logS"),
        ),
        critical_endpoints=frozenset(critical_endpoints),
        critical_worsening_tolerances={
            endpoint: _critical_worsening_tolerance(policy, endpoint)
            for endpoint in critical_endpoints
        },
    )


def _evaluation_cohort_candidates(state: DrugToxState) -> list[dict[str, Any]]:
    return [
        item
        for item in (state.get("candidate_evaluation_cohort", []) or [])
        if isinstance(item, dict)
    ]


def _resolved_target_endpoints(state: DrugToxState, policy: dict[str, Any]) -> list[str]:
    if "resolved_target_endpoints" in state:
        resolved = list(state.get("resolved_target_endpoints", []) or [])
        return resolve_target_endpoints(policy, resolved) if resolved else []
    return resolve_target_endpoints(policy, list(state.get("target_endpoints", []) or []))


def _mandatory_endpoints_for_targets(
    policy: dict[str, Any],
    target_endpoints: list[str],
) -> list[str]:
    """Append policy-critical non-target endpoints in stable policy order."""
    mandatory = list(target_endpoints)
    for endpoint in (policy.get("endpoints", {}) or {}):
        if endpoint in mandatory:
            continue
        if bool(endpoint_policy(policy, str(endpoint)).get("critical_when_not_targeted", False)):
            mandatory.append(str(endpoint))
    return mandatory


def _resolved_mandatory_endpoints(state: DrugToxState, policy: dict[str, Any]) -> list[str]:
    if "resolved_mandatory_endpoints" in state:
        resolved = list(state.get("resolved_mandatory_endpoints", []) or [])
        return resolve_target_endpoints(policy, resolved) if resolved else []
    ranking = _detox_config(state).get("ranking", {})
    source = (
        str(ranking.get("mandatory_endpoints_source") or "target_plus_critical_endpoints")
        if isinstance(ranking, dict)
        else "target_plus_critical_endpoints"
    )
    if source != "target_plus_critical_endpoints":
        raise ValueError(
            "mandatory_endpoints_source must be target_plus_critical_endpoints"
        )
    return _mandatory_endpoints_for_targets(policy, _resolved_target_endpoints(state, policy))


def _llm_target_selection_enabled(state: DrugToxState) -> bool:
    ranking = _detox_config(state).get("ranking", {})
    if not isinstance(ranking, dict):
        return False
    return str(ranking.get("target_endpoints_source") or "") == "llm_from_consensus"


_LLM_TARGET_SELECTION_SYSTEM = """\
You select detox optimization targets for DrugToxAgent.

Given a parent drug's initial toxicity consensus, choose which toxicity
endpoints the detoxified candidates should primarily improve, and optionally
rebalance the ranking group weights.

Rules:
1. "target_endpoints": choose ONLY from the provided candidate endpoint IDs.
   Prefer endpoints where the parent shows elevated risk; include endpoints
   the user explicitly requested even when consensus risk looks low.
2. "group_weights": keys exactly toxicity_improvement, efficacy_proxy,
   developability; each strictly between 0 and 1. Omit the key entirely to
   keep the configured defaults.
3. Do not invent endpoints, weights, or keys. Return ONLY JSON.

Return ONLY a JSON object: {"target_endpoints": [...], "group_weights": {...}}
"""


def _consensus_risk_snapshot(state: DrugToxState) -> dict[str, Any]:
    """Collect parent per-endpoint risk evidence for the selection prompt."""
    fused: dict[str, float] = {}
    for endpoint, entry in (state.get("consensus_adjusted_predictions") or {}).items():
        if isinstance(entry, dict):
            try:
                fused[str(endpoint)] = float(entry.get("fused_score"))
            except (TypeError, ValueError):
                continue
    assessment = state.get("final_toxicity_assessment") or {}
    return {
        "verdict": str(assessment.get("verdict") or "unknown"),
        "summary": str(assessment.get("summary") or ""),
        "fused_risk_by_endpoint": fused,
    }


def _normalize_group_weights_override(
    raw: Any,
) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    if set(str(key) for key in raw) != set(_RANKING_GROUP_WEIGHT_NAMES):
        return None
    weights: dict[str, float] = {}
    for name in _RANKING_GROUP_WEIGHT_NAMES:
        try:
            value = float(raw[name])
        except (TypeError, ValueError):
            return None
        if value <= 0.0 or not isfinite(value):
            return None
        weights[name] = value
    total = sum(weights.values())
    if not isfinite(total) or total <= 0.0:
        return None
    return {name: value / total for name, value in weights.items()}


def _llm_select_ranking_targets(
    state: DrugToxState,
    policy: dict[str, Any],
) -> dict[str, Any] | None:
    """Ask the LLM to pick detox ranking targets from the initial consensus.

    Returns an audit dict, or None when the LLM is unavailable or its output
    fails validation (callers fall back to the configured behaviour).
    """
    fixed = [str(item) for item in (policy.get("fixed_endpoints", []) or [])]
    selectable = fixed + optional_policy_endpoints(policy)
    if not selectable:
        return None
    snapshot = _consensus_risk_snapshot(state)
    fused_lines = "\n".join(
        f"- {endpoint}: {risk}"
        for endpoint, risk in sorted(snapshot["fused_risk_by_endpoint"].items())
    ) or "- (none recorded)"
    requested = ", ".join(str(item) for item in (state.get("target_endpoints", []) or [])) or "(none)"
    prompt = (
        "Parent drug toxicity consensus:\n"
        f"verdict: {snapshot['verdict']}\n"
        f"summary: {snapshot['summary']}\n"
        "fused risk per endpoint (0=low, 1=high):\n"
        f"{fused_lines}\n\n"
        f"User-requested endpoints: {requested}\n\n"
        "Selectable endpoint IDs (canonical):\n"
        + "\n".join(f"- {item}" for item in selectable)
        + "\n\nSelect the detox primary ranking endpoints and, if warranted, "
        "rebalanced group weights."
    )
    try:
        client = get_llm_client()
        result = client.extract_structured(
            prompt=prompt,
            system_prompt=_LLM_TARGET_SELECTION_SYSTEM,
            temperature=0.0,
        )
    except Exception as exc:
        logger.warning("LLM target selection failed: %s", exc)
        return None
    if not isinstance(result, dict):
        return None
    try:
        targets = resolve_target_endpoints(policy, list(result.get("target_endpoints", []) or []))
    except PolicyValidationError:
        return None
    if not targets:
        return None
    weights_override = _normalize_group_weights_override(result.get("group_weights"))
    return {
        "target_endpoints": targets,
        "group_weights_override": weights_override,
        "selectable_endpoints": selectable,
        "consensus_snapshot": snapshot,
    }


def _apply_llm_target_selection(state: DrugToxState) -> dict[str, Any]:
    """Run LLM target selection when enabled; otherwise return no update.

    Enabled only via ranking.target_endpoints_source == "llm_from_consensus".
    Any failure falls back to the configured behaviour with a warning.
    """
    if not _llm_target_selection_enabled(state):
        return {}
    policy = _ranking_policy_for_state(state)
    selection = _llm_select_ranking_targets(state, policy)
    if selection is None:
        return {
            "warnings": [
                "llm_from_consensus enabled but selection failed or was invalid; "
                "falling back to configured target endpoints"
            ],
            "ranking_target_selection_audit": {
                "status": "fallback_configured_targets",
                "configured_target_endpoints": list(state.get("target_endpoints", []) or []),
            },
        }
    update: dict[str, Any] = {
        "resolved_target_endpoints": selection["target_endpoints"],
        "ranking_target_selection_audit": {
            "status": "applied",
            "target_endpoints": selection["target_endpoints"],
            "group_weights_override": selection["group_weights_override"],
            "selectable_endpoints": selection["selectable_endpoints"],
            "consensus_snapshot": selection["consensus_snapshot"],
        },
    }
    if selection["group_weights_override"] is not None:
        update["ranking_group_weights_override"] = selection["group_weights_override"]
    return update


def _critical_worsening_tolerance(policy: dict[str, Any], endpoint: str) -> float:
    endpoint_row = endpoint_policy(policy, endpoint)
    profile_id = str(endpoint_row.get("profile") or "")
    profile = (policy.get("profiles", {}) or {}).get(profile_id, {})
    if not isinstance(profile, dict):
        return 0.0
    return float(profile.get("critical_worsening_tolerance", 0.0))


def _applicability_domain_status_allowed(
    state: DrugToxState,
    source_id: str,
    status: str,
) -> bool:
    normalized = str(status or "unknown").strip().lower()
    if normalized == "in_domain":
        return True
    evaluation = _detox_config(state).get("toxicity_evaluation", {})
    waiver = (
        evaluation.get("applicability_domain_waiver", {})
        if isinstance(evaluation, dict)
        and isinstance(evaluation.get("applicability_domain_waiver"), dict)
        else {}
    )
    return bool(
        waiver.get("approved") is True
        and str(waiver.get("waiver_id") or "").strip()
        and str(waiver.get("approval_reference") or "").strip()
        and str(waiver.get("rationale") or "").strip()
        and source_id in {str(item) for item in waiver.get("sources", []) or []}
        and normalized
        in {str(item).strip().lower() for item in waiver.get("allowed_statuses", []) or []}
    )


def _preselect_normalized_candidates(
    state: DrugToxState,
    normalized: dict[str, Any],
    *,
    parent_smiles: str,
    selected_scaffold: str,
    protected_substructures: list[str],
) -> dict[str, Any]:
    return preselect_candidates(
        parent_smiles=parent_smiles,
        candidates=list(normalized.get("candidates", []) or []),
        replaceable_scaffold=selected_scaffold,
        protected_substructures=protected_substructures,
        config=_preselection_config(state),
    )


def _validate_detox_ranking_config(detox: dict[str, Any]) -> None:
    preselection = detox.get("preselection") if isinstance(detox.get("preselection"), dict) else {}
    ranking = detox.get("ranking") if isinstance(detox.get("ranking"), dict) else {}
    toxicity_evaluation = (
        detox.get("toxicity_evaluation")
        if isinstance(detox.get("toxicity_evaluation"), dict)
        else {}
    )
    waiver = (
        toxicity_evaluation.get("applicability_domain_waiver", {})
        if isinstance(toxicity_evaluation, dict)
        and isinstance(toxicity_evaluation.get("applicability_domain_waiver"), dict)
        else {}
    )
    if waiver:
        if waiver.get("approved") is not True:
            raise ValueError("applicability_domain_waiver must be explicitly approved")
        if not str(waiver.get("waiver_id") or "").strip():
            raise ValueError("applicability_domain_waiver requires waiver_id")
        if not str(waiver.get("approval_reference") or "").strip():
            raise ValueError("applicability_domain_waiver requires approval_reference")
        if not str(waiver.get("rationale") or "").strip():
            raise ValueError("applicability_domain_waiver requires rationale")
        allowed_statuses = {
            str(item).strip().lower()
            for item in waiver.get("allowed_statuses", []) or []
        }
        if not allowed_statuses or not allowed_statuses.issubset(
            {"unknown", "out_of_domain"}
        ):
            raise ValueError(
                "applicability_domain_waiver allowed_statuses must contain unknown or out_of_domain"
            )
        if not waiver.get("sources"):
            raise ValueError("applicability_domain_waiver requires sources")
    raw_weights = ranking.get("weights") if isinstance(ranking.get("weights"), dict) else {}
    evaluation_k = int(preselection.get("evaluation_k", 10))
    recommendation_k = int(ranking.get("recommendation_k", 5))
    if evaluation_k < 1:
        raise ValueError("evaluation_k must be at least 1")
    if recommendation_k < 1 or recommendation_k > evaluation_k:
        raise ValueError("recommendation_k must be between 1 and evaluation_k")
    if int(toxicity_evaluation.get("concurrency", 1)) < 1:
        raise ValueError("toxicity_evaluation.concurrency must be at least 1")
    mandatory_source = str(
        ranking.get("mandatory_endpoints_source")
        or "target_plus_critical_endpoints"
    )
    if mandatory_source != "target_plus_critical_endpoints":
        raise ValueError(
            "mandatory_endpoints_source must be target_plus_critical_endpoints"
        )
    if set(raw_weights) != set(_RANKING_GROUP_WEIGHT_NAMES):
        raise ValueError(
            "ranking group weights must contain exactly "
            + ", ".join(_RANKING_GROUP_WEIGHT_NAMES)
        )
    weights = _effective_ranking_group_weights(ranking)
    for name, value in weights.items():
        numeric = float(value)
        if not 0.0 < numeric <= 1.0:
            raise ValueError(f"ranking group weight {name} must be in (0, 1]")
    if abs(sum(float(value) for value in weights.values()) - 1.0) > 1e-9:
        raise ValueError("ranking group weights must sum to 1")
    tolerance = float(ranking.get("utility_tie_tolerance", 0.000001))
    if not 0.0 < tolerance <= 1.0:
        raise ValueError("utility_tie_tolerance must be in (0, 1]")
    for name, default in (
        ("portfolio_quality_weight", 0.75),
        ("portfolio_similarity_ceiling", 0.85),
    ):
        numeric = float(ranking.get(name, default))
        if not 0.0 <= numeric <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    solubility = detox.get("solubility", {})
    if not isinstance(solubility, dict):
        raise ValueError("solubility configuration must be a mapping")
    if not isinstance(solubility.get("enabled", False), bool):
        raise ValueError("solubility.enabled must be boolean")
    if solubility.get("hard_min_logS") is not None:
        raise ValueError("solubility hard_min_logS is not approved")
    if str(solubility.get("provider", "admetsar2")) != "admetsar2":
        raise ValueError("solubility provider must be admetsar2")
    if str(solubility.get("endpoint", "ws")) != "ws":
        raise ValueError("solubility endpoint must be ws")
    if str(solubility.get("base_url", SolubilityConfig().base_url)) != SolubilityConfig().base_url:
        raise ValueError("solubility base_url is frozen to the admetSAR 2.0 result endpoint")
    if str(solubility.get("fallback_provider", "rdkit_esol")) != "rdkit_esol":
        raise ValueError("solubility fallback_provider must be rdkit_esol")
    if str(solubility.get("fallback_formula_version", ESOL_FORMULA_VERSION)) != ESOL_FORMULA_VERSION:
        raise ValueError("solubility fallback formula version is frozen")
    if bool(solubility.get("enabled", False)):
        enabled_weights = solubility.get("enabled_group_weights", {})
        expected_weights = {
            "toxicity_improvement": 0.50,
            "efficacy_proxy": 0.30,
            "developability": 0.15,
            "solubility": 0.05,
        }
        if not isinstance(enabled_weights, dict) or any(
            abs(float(enabled_weights.get(name, -1.0)) - value) > 1e-12
            for name, value in expected_weights.items()
        ) or set(enabled_weights) != set(expected_weights):
            raise ValueError("enabled solubility group weights must match the frozen policy")
        within = solubility.get("within_group_weights", {})
        if not isinstance(within, dict) or set(within) != {"absolute_logS", "delta_logS"}:
            raise ValueError("solubility within-group weights must be complete")
        if abs(float(within.get("absolute_logS", 0)) - 0.8) > 1e-12 or abs(
            float(within.get("delta_logS", 0)) - 0.2
        ) > 1e-12:
            raise ValueError("solubility within-group weights must be 0.8/0.2")
        normalization = solubility.get("normalization", {})
        frozen = {"c_abs": -3.0, "s_abs": 1.0, "s_delta": 1.0, "d_floor": 0.1}
        if (
            not isinstance(normalization, dict)
            or not set(frozen).issubset(normalization)
            or set(normalization) - set(frozen) - {"method"}
            or str(normalization.get("method", "decimal_logistic_v1"))
            != "decimal_logistic_v1"
            or any(
                not isfinite(float(normalization[name]))
                or abs(float(normalization[name]) - value) > 1e-12
                for name, value in frozen.items()
            )
        ):
            raise ValueError("solubility normalization must match the frozen policy")
    _solubility_provider_config({"config": {"detox_optimization": detox}})  # type: ignore[arg-type]


def _effective_ranking_group_weights(ranking: dict[str, Any]) -> dict[str, float]:
    raw_weights = ranking.get("weights") if isinstance(ranking.get("weights"), dict) else {}
    return {name: float(value) for name, value in raw_weights.items()}


def _endpoint_registry_contract(policy: dict[str, Any]) -> dict[str, Any]:
    snapshot = endpoint_registry_snapshot()
    required = bool(
        (policy.get("composite_resolver") or {}).get("registry_snapshot_required", False)
    )
    if required and not snapshot:
        raise PolicyValidationError("endpoint registry snapshot required by ranking policy")
    return {
        "id": ENDPOINT_REGISTRY_SNAPSHOT_ID,
        "hash": stable_policy_hash(snapshot),
        "snapshot": snapshot,
    }


def _build_detox_ranking_audit(
    state: DrugToxState,
    *,
    policy: dict[str, Any],
    resolved_endpoints: list[str],
    mandatory_endpoints: list[str] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    detox = _detox_config(state)
    preselection = detox.get("preselection") if isinstance(detox.get("preselection"), dict) else {}
    ranking = detox.get("ranking") if isinstance(detox.get("ranking"), dict) else {}
    resolver = policy.get("composite_resolver", {}) if isinstance(policy.get("composite_resolver"), dict) else {}
    registry = _endpoint_registry_contract(policy)
    evaluation_endpoints = mandatory_endpoints or resolved_endpoints
    comparison_rows = [item for item in (comparisons or []) if isinstance(item, dict)]
    endpoint_data = {
        endpoint: next(
            (
                item.get("endpoint_comparisons", {}).get(endpoint, {})
                for item in comparison_rows
                if isinstance(item.get("endpoint_comparisons"), dict)
                and isinstance(item.get("endpoint_comparisons", {}).get(endpoint), dict)
            ),
            {},
        )
        for endpoint in evaluation_endpoints
    }
    baseline = next(
        (
            item
            for item in (state.get("structure_toxicity_results", []) or [])
            if isinstance(item, dict)
            and item.get("subject_role") == "baseline"
            and str(item.get("optimization_run_id") or "")
            == str(state.get("optimization_run_id") or "")
            and str(item.get("evaluation_contract_hash") or "")
            == str(state.get("evaluation_contract_hash") or "")
        ),
        {},
    )
    baseline_contracts = baseline.get("source_contracts", {}) if isinstance(baseline.get("source_contracts"), dict) else {}
    baseline_status = baseline.get("source_status", {}) if isinstance(baseline.get("source_status"), dict) else {}
    source_rosters = {
        endpoint: list(endpoint_data[endpoint].get("roster", []) or [])
        for endpoint in evaluation_endpoints
    }
    source_ids = {
        source
        for roster in source_rosters.values()
        for source in roster
    }
    return {
        "policy_id": policy.get("policy_id"),
        "policy_hash": policy_content_hash(policy),
        "config_hash": state.get("config_hash"),
        "evaluation_contract_hash": state.get("evaluation_contract_hash"),
        "evaluation_contract_snapshot": state.get(
            "evaluation_contract_snapshot", {}
        ),
        "toxicity_provider_config": toxicity_provider_config_snapshot(
            state.get("config") if isinstance(state.get("config"), dict) else {}
        ),
        "applicability_domain_waiver": (
            (detox.get("toxicity_evaluation", {}) or {}).get(
                "applicability_domain_waiver", {}
            )
            if isinstance(detox.get("toxicity_evaluation", {}), dict)
            else {}
        ),
        "effective_config": detox,
        "resolved_target_endpoints": resolved_endpoints,
        "resolved_mandatory_endpoints": evaluation_endpoints,
        "endpoint_registry_snapshot_id": registry["id"],
        "endpoint_registry_snapshot_hash": registry["hash"],
        "endpoint_registry_snapshot": registry["snapshot"],
        "resolver": {
            "resolver_id": resolver.get("resolver_id"),
            "resolver_hash": stable_policy_hash(resolver),
            "resolved_component_sets": {
                endpoint: dict((resolver.get("endpoint_components", {}) or {}).get(endpoint, {}) or {})
                for endpoint in evaluation_endpoints
            },
        },
        "source_rules": {
            endpoint: source_contract_requirements(policy, endpoint)
            for endpoint in evaluation_endpoints
        },
        "source_contracts": {
            source: baseline_contracts.get(source, {})
            for source in sorted(source_ids)
        },
        "source_rosters": source_rosters,
        "source_weights": {
            endpoint: dict(endpoint_data[endpoint].get("source_weights", {}) or {})
            for endpoint in evaluation_endpoints
        },
        "source_transforms": {
            endpoint: {
                str(item.get("id")): item.get("transform")
                for item in endpoint_policy(policy, endpoint).get("source_candidates", [])
                if isinstance(item, dict)
            }
            for endpoint in evaluation_endpoints
        },
        "source_statuses": {
            source: baseline_status.get(source, {})
            for source in sorted(source_ids)
        },
        "thresholds": {
            "min_scaffold_retention": float(preselection.get("min_inferred_scaffold_coverage", 0.8)),
            "min_parent_similarity": float(preselection.get("min_parent_similarity", 0.35)),
            "max_sa": float(preselection.get("max_sa", 6.0)),
            "lambda_disagreement": float(ranking.get("lambda_disagreement", 0.5)),
            "utility_tie_tolerance": float(ranking.get("utility_tie_tolerance", 0.000001)),
            "portfolio_quality_weight": float(ranking.get("portfolio_quality_weight", 0.75)),
            "portfolio_similarity_ceiling": float(ranking.get("portfolio_similarity_ceiling", 0.85)),
            "evaluation_k": int(preselection.get("evaluation_k", 10)),
            "recommendation_k": int(ranking.get("recommendation_k", 5)),
            "toxicity_concurrency": int(
                (detox.get("toxicity_evaluation", {}) or {}).get("concurrency", 1)
            ),
            "critical_worsening_tolerances": {
                endpoint: _critical_worsening_tolerance(policy, endpoint)
                for endpoint in evaluation_endpoints
                if endpoint not in resolved_endpoints
            },
        },
        "endpoint_weights": {
            endpoint: float(endpoint_policy(policy, endpoint).get("objective_priority", 1.0))
            for endpoint in resolved_endpoints
        },
        "efficacy_evidence_type": "structural_proxy",
        "efficacy_evidence_statement": "Structural retention is a proxy, not activity evidence.",
        "pareto_objective_contract": "toxicity, efficacy proxy, and developability only",
        "utility_objective_contract": (
            "primary objectives plus frozen solubility secondary objectives"
            if _solubility_enabled(state)
            else "primary objectives only"
        ),
        "solubility": state.get("solubility_audit", solubility_disabled_audit()),
    }


def _config_hash_with_solubility_execution(
    state: DrugToxState,
    execution: dict[str, Any],
) -> str:
    policy = _ranking_policy_for_state(state)
    resolved_target_endpoints = _resolved_target_endpoints(state, policy)
    resolved_mandatory_endpoints = _resolved_mandatory_endpoints(state, policy)
    execution_snapshot = {
        key: execution.get(key)
        for key in (
            "enabled",
            "status",
            "actual_provider",
            "fallback_occurred",
            "fallback_reason",
            "rdkit_version",
            "formula_version",
        )
        if key in execution
    }
    return stable_policy_hash(
        {
            "detox_optimization": _detox_config(state),
            "resolved_target_endpoints": resolved_target_endpoints,
            "resolved_mandatory_endpoints": resolved_mandatory_endpoints,
            "policy_hash": policy_content_hash(policy),
            "solubility_execution": execution_snapshot,
        }
    )


def _consensus_next_node(state: DrugToxState, assessment: dict[str, Any]) -> str:
    if _detox_explicitly_disabled(state):
        return FINALIZE_RUN_AUDIT
    verdict = str(assessment.get("verdict") or "inconclusive")
    if verdict in ("toxic", "requires_modification"):
        return PREPARE_ADMETOPT
    return FINALIZE_RUN_AUDIT


def _build_evaluation_contract_hash(state: DrugToxState) -> str:
    detox = _detox_config(state)
    policy = _ranking_policy_for_state(state)
    resolved_target_endpoints = _resolved_target_endpoints(state, policy)
    resolved_mandatory_endpoints = _resolved_mandatory_endpoints(state, policy)
    registry = _endpoint_registry_contract(policy)
    payload = {
        "target_endpoints": resolved_target_endpoints,
        "mandatory_endpoints": resolved_mandatory_endpoints,
        "toxicity_evaluation": detox.get("toxicity_evaluation", {}),
        "policy_hash": policy_content_hash(policy),
        "policy_model_identity": policy.get("model_identity", {}),
        "policy_composite_resolver": policy.get("composite_resolver", {}),
        "endpoint_registry_snapshot": registry,
        "resolved_endpoint_contracts": {
            endpoint: source_contract_requirements(policy, endpoint)
            for endpoint in resolved_mandatory_endpoints
        },
        "toxicity_provider_config": toxicity_provider_config_snapshot(
            state.get("config") if isinstance(state.get("config"), dict) else {}
        ),
        "ranking": detox.get("ranking", {}),
    }
    return stable_policy_hash(payload)


def _ranking_policy_for_state(state: DrugToxState) -> dict[str, Any]:
    detox = _detox_config(state)
    policy_cfg = detox.get("policy") if isinstance(detox.get("policy"), dict) else {}
    path = policy_cfg.get("path") or DEFAULT_POLICY_PATH
    return load_ranking_policy(
        path,
        expected_policy_id=policy_cfg.get("expected_policy_id") or "detox-ranking-v1",
    )


def _source_status(result: dict[str, Any], source_id: str) -> str:
    status_map = result.get("source_status", {}) if isinstance(result.get("source_status"), dict) else {}
    source_entry = status_map.get(source_id, {})
    return str(source_entry.get("status") or "")


def _raw_predictions_for_source(result: dict[str, Any], endpoint: str, source_id: str, policy: dict[str, Any]) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for prediction in result.get("predictions", []) or []:
        if not isinstance(prediction, dict):
            continue
        if str(prediction.get("source_id") or "") != source_id:
            continue
        try:
            prediction_endpoint = resolve_target_endpoints(policy, [str(prediction.get("canonical_endpoint") or "")])[0]
        except (PolicyValidationError, ValueError):
            continue
        if prediction_endpoint != endpoint:
            continue
        matches.append(prediction)
    return matches


def _raw_prediction_for_source(result: dict[str, Any], endpoint: str, source_id: str, policy: dict[str, Any]) -> dict[str, Any] | None:
    matches = _raw_predictions_for_source(result, endpoint, source_id, policy)
    return matches[0] if matches else None


def _accepted_predictions_for_source(
    result: dict[str, Any],
    endpoint: str,
    source_id: str,
    requirements: dict[str, Any],
    source_entry: dict[str, Any],
    policy: dict[str, Any],
    *,
    allow_domain_statuses: set[str] | None = None,
) -> list[dict[str, Any]]:
    accepted: list[dict[str, Any]] = []
    for prediction in _raw_predictions_for_source(result, endpoint, source_id, policy):
        if str(prediction.get("status") or "") != "live":
            continue
        domain_status = str(
            prediction.get("applicability_domain_status") or "unknown"
        ).strip().lower()
        accepted_domains = {"in_domain", *(allow_domain_statuses or set())}
        if domain_status not in accepted_domains:
            continue
        try:
            risk = float(prediction.get("normalized_risk"))
        except (TypeError, ValueError):
            continue
        if not 0.0 <= risk <= 1.0:
            continue
        if not _prediction_contract_ok(prediction, source_id, requirements, source_entry, policy):
            continue
        accepted.append(prediction)
    fixed_endpoint = "dili" if endpoint == "hepatotoxicity" else endpoint
    tier_rank = {"exact": 0, "subendpoint": 1, None: 2}
    return sorted(
        accepted,
        key=lambda item: (
            tier_rank[endpoint_component_tier(fixed_endpoint, item.get("component_id"))],
            -float(item.get("normalized_risk") or 0.0),
            str(item.get("component_id") or ""),
        ),
    )


def _prediction_for_source(result: dict[str, Any], endpoint: str, source_id: str, policy: dict[str, Any]) -> dict[str, Any] | None:
    prediction = _raw_prediction_for_source(result, endpoint, source_id, policy)
    if prediction is None:
        return None
    if str(prediction.get("status") or "") != "live":
        return None
    if str(prediction.get("applicability_domain_status") or "") != "in_domain":
        return None
    try:
        risk = float(prediction.get("normalized_risk"))
    except (TypeError, ValueError):
        return None
    if not 0.0 <= risk <= 1.0:
        return None
    return prediction


def _contract_matches(left: dict[str, Any], right: dict[str, Any], policy: dict[str, Any]) -> bool:
    required_fields = ("source_id", "adapter_contract_version", "route", "response_schema_hash", "raw_payload_ref")
    if any(not str(left.get(field) or "").strip() for field in required_fields):
        return False
    if any(not str(right.get(field) or "").strip() for field in required_fields):
        return False
    if left.get("source_id") != right.get("source_id"):
        return False
    identity = policy.get("model_identity", {}) if isinstance(policy.get("model_identity"), dict) else {}
    if identity.get("require_same_adapter_contract_version", True) and left.get("adapter_contract_version") != right.get("adapter_contract_version"):
        return False
    if identity.get("require_same_route", True) and left.get("route") != right.get("route"):
        return False
    if identity.get("require_same_response_schema_hash", True) and left.get("response_schema_hash") != right.get("response_schema_hash"):
        return False
    if not identity.get("allow_unreported_upstream_model_version", True):
        return left.get("provider_model_version") == right.get("provider_model_version")
    versions = {str(left.get("provider_model_version") or "provider-unreported"), str(right.get("provider_model_version") or "provider-unreported")}
    return len({value for value in versions if value != "provider-unreported"}) <= 1


def _contract_is_usable(contract: dict[str, Any], source_id: str, policy: dict[str, Any]) -> bool:
    required_fields = ("source_id", "adapter_contract_version", "route", "response_schema_hash", "raw_payload_ref")
    if any(not str(contract.get(field) or "").strip() for field in required_fields):
        return False
    if str(contract.get("source_id")) != source_id:
        return False
    return True


def _prediction_contract_ok(prediction: dict[str, Any], source_id: str, requirements: dict[str, Any], source_entry: dict[str, Any], policy: dict[str, Any]) -> bool:
    accepted_components = requirements.get("accepted_components", {}).get(source_id, [])
    if str(prediction.get("component_id") or "").strip().lower() not in {
        str(component).strip().lower() for component in accepted_components
    }:
        return False
    expected_transform = str(source_entry.get("transform") or "")
    observed_transform = str(prediction.get("risk_transform_id") or "")
    if observed_transform != expected_transform:
        return False
    if expected_transform == "probability_identity":
        # Identity is valid only with an explicit source probability. A
        # display-layer score without its native probability provenance is
        # intentionally rejected.
        if prediction.get("reported_toxic_probability") is None:
            return False
    elif expected_transform == "binary_label_confidence_to_risk":
        labels = policy.get("source_transforms", {}).get(expected_transform, {})
        label = str(prediction.get("raw_class_label") or "").strip().lower()
        confidence = prediction.get("class_confidence")
        try:
            confidence = float(confidence)
            observed_risk = float(prediction.get("normalized_risk"))
        except (TypeError, ValueError):
            return False
        positive = {str(item).strip().lower() for item in labels.get("positive_labels", [])}
        negative = {str(item).strip().lower() for item in labels.get("negative_labels", [])}
        expected_risk = confidence if label in positive else (1.0 - confidence if label in negative else None)
        if expected_risk is None or not 0.0 <= confidence <= 1.0 or abs(observed_risk - expected_risk) > 1e-6:
            return False
    else:
        return False
    accepted_units = (policy.get("score_contract", {}) or {}).get("accepted_raw_units", [])
    raw_unit = prediction.get("raw_unit")
    if accepted_units and raw_unit not in accepted_units:
        return False
    if expected_transform == "probability_identity" and str(raw_unit or "").strip().lower() != "probability":
        return False
    return True


def _fixed_source_weights(row: dict[str, Any], roster: list[str]) -> dict[str, float]:
    raw = row.get("source_weights", "equal")
    if raw == "equal" or not isinstance(raw, dict):
        weight = 1.0 / len(roster) if roster else 0.0
        return {source: weight for source in roster}
    total = sum(float(raw.get(source, 0.0)) for source in roster)
    if total <= 0:
        return {source: 1.0 / len(roster) for source in roster} if roster else {}
    return {source: float(raw.get(source, 0.0)) / total for source in roster}


def _aggregation_audit_records(
    records: list[dict[str, Any]],
    selected: dict[str, Any] | None,
    endpoint: str,
    source_exclusion_reason: str | None = None,
) -> list[dict[str, Any]]:
    fixed_endpoint = "dili" if endpoint == "hepatotoxicity" else endpoint
    selected_tier = endpoint_component_tier(
        fixed_endpoint, selected.get("component_id") if selected else None
    )
    audited: list[dict[str, Any]] = []
    for record in records:
        item = dict(record)
        normalization_exclusion_reason = item.get("exclusion_reason")
        included = record is selected
        item["aggregation_included"] = included
        item["aggregation_inclusion_reason"] = None
        item["aggregation_exclusion_reason"] = item.get("exclusion_reason")
        if included:
            item["aggregation_inclusion_reason"] = (
                "exact_endpoint_selected"
                if selected_tier == "exact"
                else "max_risk_subendpoint_selected"
            )
            item["aggregation_exclusion_reason"] = None
        elif source_exclusion_reason:
            item["aggregation_exclusion_reason"] = source_exclusion_reason
        elif item.get("normalized_risk") is not None:
            tier = endpoint_component_tier(fixed_endpoint, item.get("component_id"))
            item["aggregation_exclusion_reason"] = (
                "superseded_by_exact_endpoint"
                if selected_tier == "exact" and tier != "exact"
                else "lower_risk_component"
            )
        item["raw_label"] = item.get("raw_class_label")
        item["raw_score"] = item.get("raw_value")
        item["conversion_rule"] = item.get("risk_transform_id")
        item["model_confidence"] = item.get("class_confidence")
        item["normalization_exclusion_reason"] = normalization_exclusion_reason
        item["included"] = item["aggregation_included"]
        item["inclusion_reason"] = item["aggregation_inclusion_reason"]
        item["exclusion_reason"] = item["aggregation_exclusion_reason"]
        audited.append(item)
    return audited


def _raw_source_exclusion_reason(
    records: list[dict[str, Any]],
    fallback: str,
) -> str:
    for record in records:
        reason = str(record.get("exclusion_reason") or "").strip()
        if reason:
            return reason
    return fallback


def _overall_fixed_panel_comparison(
    policy: dict[str, Any],
    endpoint_comparisons: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    fixed_endpoints = [str(item) for item in policy.get("fixed_endpoints", [])]
    incomplete = [
        endpoint
        for endpoint in fixed_endpoints
        if endpoint_comparisons.get(endpoint, {}).get("parent_endpoint_score") is None
        or endpoint_comparisons.get(endpoint, {}).get("candidate_endpoint_score") is None
    ]
    if incomplete:
        parent_score = candidate_score = delta = None
    else:
        parent_score = sum(
            float(endpoint_comparisons[endpoint]["parent_endpoint_score"])
            for endpoint in fixed_endpoints
        ) / len(fixed_endpoints)
        candidate_score = sum(
            float(endpoint_comparisons[endpoint]["candidate_endpoint_score"])
            for endpoint in fixed_endpoints
        ) / len(fixed_endpoints)
        delta = parent_score - candidate_score
    return {
        "status": "incomplete" if incomplete else "complete",
        "parent_score": parent_score,
        "candidate_score": candidate_score,
        "delta_toxicity": delta,
        "incomplete_endpoints": incomplete,
        "aggregation_method": "mean(five endpoint scores); equal endpoint weights",
    }


def _compare_structure_results(
    state: DrugToxState,
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    policy = _ranking_policy_for_state(state)
    mandatory_endpoints = _resolved_mandatory_endpoints(state, policy)
    evaluation_contract_hash = str(
        state.get("evaluation_contract_hash")
        or baseline.get("evaluation_contract_hash")
        or candidate.get("evaluation_contract_hash")
        or ""
    )
    endpoint_comparisons: dict[str, dict[str, Any]] = {}
    coverage_values: list[float] = []
    disagreement_values: list[float] = []
    failures: list[str] = []

    for role, result in (("baseline", baseline), ("candidate", candidate)):
        result_hash = str(result.get("evaluation_contract_hash") or "")
        if evaluation_contract_hash and result_hash != evaluation_contract_hash:
            failures.append(f"evaluation_contract_mismatch::{role}")

    for endpoint in mandatory_endpoints:
        requirements = source_contract_requirements(policy, endpoint)
        source_entries = {str(item.get("id")): item for item in requirements["source_candidates"]}
        baseline_contracts = baseline.get("source_contracts", {}) if isinstance(baseline.get("source_contracts"), dict) else {}
        candidate_contracts = candidate.get("source_contracts", {}) if isinstance(candidate.get("source_contracts"), dict) else {}
        roster: list[str] = []
        parent_predictions: dict[str, dict[str, Any]] = {}
        parent_raw_evidence: dict[str, list[dict[str, Any]]] = {}
        baseline_source_rejections: dict[str, str] = {}
        for source_entry in requirements["source_candidates"]:
            source_id = str(source_entry.get("id") or "")
            baseline_raw_predictions = _raw_predictions_for_source(
                baseline, endpoint, source_id, policy
            )
            parent_raw_evidence[source_id] = baseline_raw_predictions
            if _source_status(baseline, source_id) != "live":
                baseline_source_rejections[source_id] = "source_not_live"
                continue
            domain_statuses = {
                str(item.get("applicability_domain_status") or "unknown")
                .strip()
                .lower()
                for item in baseline_raw_predictions
            } or {"unknown"}
            allowed_domain_statuses = {
                status
                for status in domain_statuses
                if _applicability_domain_status_allowed(state, source_id, status)
            }
            if not allowed_domain_statuses:
                baseline_source_rejections[source_id] = (
                    "applicability_domain_" + "+".join(sorted(domain_statuses))
                )
                continue
            accepted = _accepted_predictions_for_source(
                baseline,
                endpoint,
                source_id,
                requirements,
                source_entry,
                policy,
                allow_domain_statuses=allowed_domain_statuses - {"in_domain"},
            )
            prediction = accepted[0] if accepted else None
            contract = baseline_contracts.get(source_id, {})
            if (
                not prediction
                or not isinstance(contract, dict)
                or not _contract_is_usable(contract, source_id, policy)
                or not _prediction_contract_ok(prediction, source_id, requirements, source_entry, policy)
            ):
                baseline_source_rejections[source_id] = (
                    _raw_source_exclusion_reason(
                        baseline_raw_predictions,
                        "source_contract_rejected",
                    )
                    if not prediction
                    else "source_contract_rejected"
                )
                continue
            roster.append(source_id)
            parent_predictions[source_id] = prediction
        if len(roster) < int(requirements["required_source_count"]):
            failures.append(f"baseline_roster_insufficient::{endpoint}")
        candidate_predictions: dict[str, dict[str, Any]] = {}
        candidate_raw_evidence = {
            source_id: _raw_predictions_for_source(candidate, endpoint, source_id, policy)
            for source_id in source_entries
        }
        candidate_source_rejections = {
            source_id: "not_in_parent_roster"
            for source_id in source_entries
            if source_id not in roster
        }
        endpoint_failures: list[str] = []
        candidate_endpoint_present = False
        for item in (candidate.get("predictions", []) or []):
            if not isinstance(item, dict):
                continue
            try:
                candidate_endpoint_present = (
                    resolve_target_endpoints(policy, [str(item.get("canonical_endpoint") or "")])[0] == endpoint
                )
            except (PolicyValidationError, ValueError):
                candidate_endpoint_present = False
            if candidate_endpoint_present:
                break
        if not candidate_endpoint_present:
            endpoint_failures.append(f"missing_endpoint::{endpoint}")
        for source_id in roster:
            source_entry = source_entries[source_id]
            raw_predictions = candidate_raw_evidence[source_id]
            accepted = _accepted_predictions_for_source(
                candidate,
                endpoint,
                source_id,
                requirements,
                source_entries[source_id],
                policy,
                allow_domain_statuses=(
                    {
                        str(item.get("applicability_domain_status") or "unknown")
                        .strip()
                        .lower()
                        for item in raw_predictions
                        if _applicability_domain_status_allowed(
                            state,
                            source_id,
                            str(item.get("applicability_domain_status") or "unknown"),
                        )
                    }
                    - {"in_domain"}
                ),
            )
            prediction = accepted[0] if accepted else None
            if not raw_predictions:
                endpoint_failures.append(f"missing_source::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "missing_source"
                continue
            candidate_contract = candidate_contracts.get(source_id, {})
            baseline_contract = baseline_contracts.get(source_id, {})
            if not isinstance(candidate_contract, dict) or not _contract_matches(baseline_contract, candidate_contract, policy):
                endpoint_failures.append(f"source_contract_mismatch::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "source_contract_mismatch"
                continue
            if prediction is not None:
                candidate_predictions[source_id] = prediction
                continue
            accepted_units = (policy.get("score_contract", {}) or {}).get("accepted_raw_units", [])
            statuses = {str(item.get("status") or "") for item in raw_predictions}
            domains = {str(item.get("applicability_domain_status") or "") for item in raw_predictions}
            if statuses != {"live"}:
                endpoint_failures.append(f"source_status_mismatch::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "source_status_mismatch"
            elif "unknown" in domains:
                endpoint_failures.append(f"applicability_domain_unknown::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "applicability_domain_unknown"
            elif "out_of_domain" in domains:
                endpoint_failures.append(f"out_of_domain::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "out_of_domain"
            elif accepted_units and any(item.get("raw_unit") not in accepted_units for item in raw_predictions):
                endpoint_failures.append(f"unit_domain_mismatch::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = "unit_domain_mismatch"
            else:
                endpoint_failures.append(f"component_contract_mismatch::{endpoint}::{source_id}")
                candidate_source_rejections[source_id] = _raw_source_exclusion_reason(
                    raw_predictions,
                    "component_contract_mismatch",
                )
        failures.extend(endpoint_failures)
        weights = _fixed_source_weights(endpoint_policy(policy, endpoint), roster)
        parent_values = {source: float(item["normalized_risk"]) for source, item in parent_predictions.items()}
        candidate_values = {source: float(item["normalized_risk"]) for source, item in candidate_predictions.items()}
        parent_complete = len(parent_values) == len(roster) and len(roster) >= int(requirements["required_source_count"])
        candidate_complete = len(candidate_values) == len(roster) and len(roster) >= int(requirements["required_source_count"])
        parent_score = float(median(parent_values.values())) if parent_complete else None
        candidate_score = float(median(candidate_values.values())) if candidate_complete else None
        parent_disagreement = (
            sum((parent_values[source] - parent_score) ** 2 for source in roster) ** 0.5 / len(roster) ** 0.5
            if parent_score is not None else 0.0
        )
        candidate_disagreement = (
            sum((candidate_values[source] - candidate_score) ** 2 for source in roster) ** 0.5 / len(roster) ** 0.5
            if candidate_score is not None else 0.0
        )
        coverage = len(candidate_values) / len(roster) if roster else 0.0
        coverage_values.append(coverage)
        disagreement_values.append(parent_disagreement + candidate_disagreement)
        delta = None
        robust_delta = None
        if parent_score is not None and candidate_score is not None:
            delta = parent_score - candidate_score
            robust_delta = delta
        else:
            failures.append(f"missing_endpoint_comparison::{endpoint}")
        endpoint_comparisons[endpoint] = {
            "parent_endpoint_score": parent_score,
            "candidate_endpoint_score": candidate_score,
            "delta_toxicity": delta,
            "aggregation_method": "median(fixed-roster tool risks)",
            "parent_mean_risk": parent_score,
            "candidate_mean_risk": candidate_score,
            "delta": delta,
            "robust_delta": robust_delta,
            "parent_disagreement": parent_disagreement,
            "candidate_disagreement": candidate_disagreement,
            "aggregate_disagreement": parent_disagreement + candidate_disagreement,
            "coverage": coverage,
            "roster": roster,
            "final_tool_roster": list(roster),
            "source_weights": weights,
            "raw_evidence": {
                "parent": [
                    item
                    for source in source_entries
                    for item in _aggregation_audit_records(
                        parent_raw_evidence.get(source, []),
                        parent_predictions.get(source),
                        endpoint,
                        baseline_source_rejections.get(source),
                    )
                ],
                "candidate": [
                    item
                    for source in source_entries
                    for item in _aggregation_audit_records(
                        candidate_raw_evidence.get(source, []),
                        candidate_predictions.get(source),
                        endpoint,
                        candidate_source_rejections.get(source),
                    )
                ],
            },
            "baseline_source_rejections": baseline_source_rejections,
            "candidate_source_rejections": candidate_source_rejections,
        }

    overall_normalized_toxicity = _overall_fixed_panel_comparison(
        policy, endpoint_comparisons
    )
    return {
        "optimization_run_id": candidate.get("optimization_run_id", ""),
        "candidate_id": candidate.get("candidate_id", ""),
        "baseline_id": baseline.get("subject_id", ""),
        "evaluation_contract_hash": evaluation_contract_hash,
        "policy_hash": policy_content_hash(policy),
        "status": "completed" if not failures else "incomplete",
        "endpoint_comparisons": endpoint_comparisons,
        "overall_normalized_toxicity": overall_normalized_toxicity,
        "mandatory_coverage": min(coverage_values) if coverage_values else 0.0,
        "source_coverage": {
            "frozen_live_roster": {
                endpoint: endpoint_comparisons[endpoint].get("roster", [])
                for endpoint in mandatory_endpoints
            },
            "candidate_subject_id": candidate.get("subject_id", ""),
        },
        "aggregate_disagreement": (
            sum(disagreement_values) / len(disagreement_values)
            if disagreement_values
            else 0.0
        ),
        "comparison_failures": failures,
    }


def _source_contract_identity(contract: dict[str, Any]) -> dict[str, Any]:
    """Keep stable provider/adapter identity while excluding subject payload IDs."""
    return {
        key: contract.get(key)
        for key in (
            "source_id",
            "provider_model_version",
            "adapter_contract_version",
            "route",
            "response_schema_hash",
        )
    }


def _freeze_evaluation_contract_with_baseline(
    state: DrugToxState,
    baseline: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Freeze baseline rosters/contracts into the candidate evaluation identity."""
    policy = _ranking_policy_for_state(state)
    mandatory_endpoints = _resolved_mandatory_endpoints(state, policy)
    configured_hash = str(state.get("evaluation_contract_hash") or "")
    probe = _compare_structure_results(state, baseline, baseline)
    frozen_rosters = dict(
        (probe.get("source_coverage", {}) or {}).get("frozen_live_roster", {})
        or {}
    )
    roster_sources = {
        str(source_id)
        for roster in frozen_rosters.values()
        for source_id in (roster or [])
    }
    source_contracts = (
        baseline.get("source_contracts", {})
        if isinstance(baseline.get("source_contracts"), dict)
        else {}
    )
    observed_contracts = {
        source_id: _source_contract_identity(source_contracts[source_id])
        for source_id in sorted(roster_sources)
        if isinstance(source_contracts.get(source_id), dict)
    }
    roster_ready = all(
        len(list(frozen_rosters.get(endpoint, []) or []))
        >= int(source_contract_requirements(policy, endpoint)["required_source_count"])
        for endpoint in mandatory_endpoints
    )
    snapshot = {
        "configured_evaluation_contract_hash": configured_hash,
        "resolved_source_rosters": {
            endpoint: list(frozen_rosters.get(endpoint, []) or [])
            for endpoint in mandatory_endpoints
        },
        "resolved_source_contracts": observed_contracts,
    }
    final_hash = stable_policy_hash(snapshot)
    frozen_baseline = dict(baseline)
    baseline_id = build_baseline_id(
        canonicalize_smiles(str(state.get("smiles") or "")),
        final_hash,
    )
    frozen_baseline.update(
        {
            "subject_id": baseline_id,
            "evaluation_contract_hash": final_hash,
            "evaluation_run_id": build_evaluation_run_id(
                str(state.get("optimization_run_id") or ""),
                baseline_id,
                final_hash,
                "baseline",
            ),
        }
    )
    return frozen_baseline, snapshot, "ready" if roster_ready else "insufficient"


def _merge_agent_status_update(
    state: DrugToxState,
    update: dict[str, Any],
    agent_name: str,
    **fields: Any,
) -> dict[str, Any]:
    """Merge agent-status fields while preserving existing state metadata."""
    merged_update = dict(update)
    current_agent_status = dict(state.get("agent_status", {}))
    update_agent_status = dict(merged_update.get("agent_status", {}))

    agent_record = dict(current_agent_status.get(agent_name, {}))
    agent_record.update(update_agent_status.get(agent_name, {}))
    agent_record.update(fields)

    update_agent_status[agent_name] = agent_record
    merged_update["agent_status"] = update_agent_status
    return merged_update


def _mark_agent_completed(
    state: DrugToxState,
    update: dict[str, Any],
    agent_name: str,
) -> dict[str, Any]:
    """Attach a completed execution marker without overwriting agent metadata."""
    return _merge_agent_status_update(
        state,
        update,
        agent_name,
        status="completed",
    )


def _agent_finished(state: DrugToxState, agent_name: str) -> bool:
    """Return whether an upstream agent has finished (completed or failed)."""
    status = state.get("agent_status", {}).get(agent_name, {}).get("status")
    return status in ("completed", "failed")


def _agent_completed(state: DrugToxState, agent_name: str) -> bool:
    """Return whether an upstream agent has finished its execution."""
    agent_status = state.get("agent_status", {})
    return agent_status.get(agent_name, {}).get("status") == "completed"


def _structure_has_descriptors(state: DrugToxState) -> bool:
    """Return whether structure analysis produced descriptors for toxicity scoring."""
    structure_features = state.get("structure_features")
    if structure_features is None:
        return False
    return bool(structure_features.get("descriptors"))


def _structure_completed_without_descriptors(state: DrugToxState) -> bool:
    """Return whether structure analysis completed but produced no descriptors."""
    if not _agent_completed(state, AGENT_STRUCTURE):
        return False
    return not _structure_has_descriptors(state)


def _state_has_literature_result(state: DrugToxState) -> bool:
    return "literature_evidence" in state


def _state_has_structure_result(state: DrugToxState) -> bool:
    return "structure_features" in state


def _state_has_toxicity_result(state: DrugToxState) -> bool:
    return bool(state.get("toxicity_predictions")) or bool(state.get("aggregated_predictions"))


def _attach_inferred_completed_statuses(
    state: DrugToxState,
    update: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(update)
    if _state_has_structure_result(state):
        merged = _merge_agent_status_update(state, merged, AGENT_STRUCTURE, status="completed")
    if _state_has_literature_result(state):
        merged = _merge_agent_status_update(state, merged, AGENT_LITERATURE, status="completed")
    if _state_has_toxicity_result(state):
        merged = _merge_agent_status_update(state, merged, AGENT_TOXICITY, status="completed")
    return merged


def _safe_agent_node(
    state: DrugToxState,
    agent_name: str,
    node_fn: Callable[[DrugToxState], dict[str, Any] | None],
    post_process: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute an agent node with structured error capture and status tracking.

    Parameters
    ----------
    post_process : callable | None
        Optional hook applied to the raw update *before* marking the
        agent as completed.  Used by specialised node wrappers that need
         to enrich the update before the status is recorded.
    """
    try:
        update = node_fn(state) or {}
        if post_process is not None:
            update = post_process(update)
        return _mark_agent_completed(state, update, agent_name)
    except Exception as exc:
        # NOTE: is_fatal is an observability flag — it marks errors that doom
        # the current rescue round (core re-evaluation agents failed).  Routing
        # is handled by downstream node status checks, not by this field.
        error_record: dict[str, Any] = {
            "node": agent_name,
            "message": str(exc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "exception_type": type(exc).__name__,
            "is_fatal": False,
        }
        return {
            **_merge_agent_status_update(state, {}, agent_name, status="failed"),
            "errors": [error_record],
        }


def _structure_node(state: DrugToxState) -> dict[str, Any]:
    """Run structure analysis and always mark the branch as completed."""
    return _safe_agent_node(state, AGENT_STRUCTURE, structure_agent_node)


def _literature_node(state: DrugToxState) -> dict[str, Any]:
    """Run literature retrieval and always mark the branch as completed."""
    return _safe_agent_node(state, AGENT_LITERATURE, literature_agent_node)


def _literature_graph_node(state: DrugToxState) -> dict[str, Any]:
    """Graph-safe literature node that avoids concurrent `agent_status` writes at START."""
    update_run_step(
        "literature_consensus",
        "running",
        "Querying PubMed, Europe PMC, and biomedical databases for mechanistic evidence...",
    )
    try:
        result = literature_agent_node(state) or {}
        lit_count = len(result.get("literature_evidence") or [])
        update_run_step(
            "literature_consensus",
            "running",
            f"Retrieved {lit_count} literature record(s); awaiting multi-source consensus arbitration...",
        )
        return result
    except Exception as exc:
        update_run_step(
            "literature_consensus",
            "warning",
            f"Literature retrieval encountered an issue: {type(exc).__name__}",
        )
        return {
            "errors": [{
                "node": AGENT_LITERATURE,
                "message": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(exc).__name__,
                "is_fatal": False,
            }]
        }


def _toxicity_node(state: DrugToxState) -> dict[str, Any]:
    """Run toxicity prediction and always mark the branch as completed."""
    return _safe_agent_node(state, AGENT_TOXICITY, toxicity_agent_node)


def _consensus_state_update_node(state: DrugToxState) -> dict[str, Any]:
    """Run consensus only after prerequisites are satisfied and record completion.

    With ``--no-consensus`` the same node runs the tools-only assessment instead:
    no conflict detection, no debate, no fusion.
    """
    if not state.get("consensus_enabled", True):
        return _safe_agent_node(state, AGENT_CONSENSUS, tool_only_assessment_node)
    return _safe_agent_node(
        state, AGENT_CONSENSUS, consensus_agent_node,
    )


# ══════════════════════════════════════════════════════════════════════�?
def route_agents(state: DrugToxState) -> str:
    """Conditional routing after *structure_agent* completes.

    Inspects ``structure_features`` to decide whether the workflow can
    proceed with quantitative toxicity prediction:

    - **toxicity_agent** ─ features are present (descriptors computed).
      This is the normal path: structure �?toxicity �?consensus.
    - **consensus_agent** ─ structure analysis failed or produced no
      descriptors.  Toxicity is skipped and the workflow jumps directly
      to consensus so a partial (literature-only) assessment can still
      be produced.

    Observability
    -------------
    A blackboard ``snapshot`` is recorded at this decision boundary so
    downstream analysis can inspect feature-extraction outcomes.

    Returns
    -------
    str
        ``"toxicity_agent"`` or ``"consensus_agent"``.
    """
    run_id = state.get("run_id")
    if run_id and not state.get("target_only"):
        try:
            snapshot(run_id)
        except Exception:
            pass  # snapshot failure must not block routing

    if _structure_has_descriptors(state):
        return TOXICITY
    return CONSENSUS


def _consensus_node(state: DrugToxState) -> dict | Command:
    """Consensus agent: state barrier + LLM call. Returns assessment to state.

    **State barrier** prevents premature trigger from LangGraph fan-in.
    ``add_edge(LITERATURE, CONSENSUS)`` and ``add_edge(TOXICITY, CONSENSUS)``
    fire independently. The barrier checks data-field presence and explicitly
    aborts the premature execution thread by returning Command(goto=END).

    Returns
    -------
    dict | Command
        ``{"final_toxicity_assessment": ...}`` or ``Command(goto=END)`` (barrier abort).
    """
    # ── State barrier: prevent premature fan-in trigger ────────────────
    literature_ready = _agent_finished(state, AGENT_LITERATURE) or _state_has_literature_result(state)
    structure_ready = _agent_finished(state, AGENT_STRUCTURE) or _state_has_structure_result(state)
    toxicity_ready = _agent_finished(state, AGENT_TOXICITY) or _state_has_toxicity_result(state)

    if not literature_ready:
        return Command(update={}, goto=END)

    # Wait until the structure branch has definitively resolved.
    if not structure_ready:
        return Command(update={}, goto=END)

    # If structure produced descriptors, toxicity must have finished.
    if _structure_has_descriptors(state) and not toxicity_ready:
        return Command(update={}, goto=END)

    # ── Guard: check if critical agents failed ──────────────────────
    #   If structure or toxicity failed, the LLM would receive no data
    #   and produce a garbage assessment. Return an error assessment instead.
    agent_status = state.get("agent_status", {})
    failed_agents = [
        name for name in (AGENT_LITERATURE, AGENT_STRUCTURE, AGENT_TOXICITY)
        if agent_status.get(name, {}).get("status") == "failed"
    ]
    if failed_agents:
        return {
            "final_toxicity_assessment": None,
            **_merge_agent_status_update(state, {}, AGENT_CONSENSUS, status="skipped"),
            "errors": [{
                "node": AGENT_CONSENSUS,
                "message": f"Consensus skipped: upstream agent(s) failed: {', '.join(failed_agents)}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "exception_type": "UpstreamAgentFailure",
                "is_fatal": False,
            }],
        }

    # ── LLM call — only reached when all prerequisites are met ─────────
    update_run_step(
        "literature_consensus",
        "running",
        "Synthesizing structure, toxicity, and literature evidence for swarm consensus...",
    )
    update = _consensus_state_update_node(state)
    verdict = str(
        ((update.get("final_toxicity_assessment") or {}).get("verdict") or "inconclusive")
    ).replace("_", " ")
    lit_count = len(state.get("literature_evidence") or [])
    update_run_step(
        "literature_consensus",
        "done",
        f"Retrieved {lit_count} literature record(s) · Consensus verdict: {verdict}",
    )
    return _attach_inferred_completed_statuses(state, update)


# ══════════════════════════════════════════════════════════════════════�?
# Consensus review node (HITL + Command routing �?resurrect-safe node)
# ══════════════════════════════════════════════════════════════════════�?

def _consensus_review_node(
    state: DrugToxState,
) -> Command[Literal["prepare_admetopt_request", "finalize_run_audit"]]:
    """Consensus review: read assessment from state, HITL, and route via Command.

    This node is split from ``_consensus_node`` so that on HITL resume
    (``interrupt()`` �?LangGraph re-executes the **entire** node from
    scratch), only this lightweight review node re-runs �?the expensive
    LLM call in ``_consensus_node`` is never repeated.
    
    Note: If `_consensus_node` aborted due to the state barrier, it routes
    directly to `END`, bypassing this node entirely to prevent state leakage.

    Dynamic HITL (``interrupt``)
    ----------------------------
    Unlike the older ``interrupt_before`` static breakpoint, this calls
    ``interrupt()`` **only** when the verdict is ``"toxic"`` or
    ``"requires_modification"``.  The human can optionally override the
    verdict, which short-circuits optimization.

    Resume payload
    ~~~~~~~~~~~~~~
    When interrupted, the caller resumes with ``Command(resume=...)``.
    Supported resume values:

    - ``None`` / ``"proceed"`` �?accept consensus and continue
    - ``{"override_verdict": "non-toxic"}`` �?override the verdict
    """
    assessment = state.get("final_toxicity_assessment")

    if not assessment:
        errors = state.get("errors", [])
        has_failures = any(
            state.get("agent_status", {}).get(name, {}).get("status") == "failed"
            for name in (AGENT_STRUCTURE, AGENT_TOXICITY, AGENT_LITERATURE)
        )
        if has_failures:
            return Command(
                update={"warnings": ["Consensus review: no assessment produced — one or more agents failed"]},
                goto=FINALIZE_RUN_AUDIT,
            )
        return Command(update={}, goto=FINALIZE_RUN_AUDIT)

    # ── Dynamic HITL: interrupt only for non-trivial verdicts ──────────
    if assessment.get("verdict") in ("toxic", "requires_modification") and not (
        _detox_explicitly_disabled(state)
        or (_detox_enabled(state) and _auto_accept_consensus_review(state))
    ):
        human_input = interrupt(
            {
                "type": "consensus_review",
                "verdict": assessment["verdict"],
                "summary": assessment.get("summary", ""),
            }
        )
        if isinstance(human_input, dict) and "override_verdict" in human_input:
            override = human_input["override_verdict"]
            if override not in VALID_VERDICTS:
                return Command(
                    update={"warnings": [f"Invalid override_verdict: {override!r}"]},
                    goto=FINALIZE_RUN_AUDIT,
                )
            assessment = {
                **assessment,
                "verdict": override,
                "overridden_by": "human",
            }
            return Command(
                update={"final_toxicity_assessment": assessment},
                goto=_consensus_next_node(state, assessment),
            )

    # ── Atomic routing via Command ─────────────────────────────────────
    goto = _consensus_next_node(state, assessment)
    if goto == FINALIZE_RUN_AUDIT:
        reason = (
            "Candidate optimization disabled for this run"
            if not _detox_enabled(state)
            else f"No structural detoxification required for verdict: {str(assessment.get('verdict') or 'inconclusive').replace('_', ' ')}"
        )
        update_run_step("detox_optimization", "skipped", reason)
    return Command(update={}, goto=goto)


def _prepare_admetopt_request_node(state: DrugToxState) -> dict[str, Any]:
    detox = _detox_config(state)
    _validate_detox_ranking_config(detox)
    selection_update = _apply_llm_target_selection(state)
    if selection_update:
        state = {**state, **selection_update}
    admetopt_cfg = _admetopt_config_dict(state)
    request_payload = {
        "query_mol": str(state.get("smiles") or ""),
        "query_prop": dict(detox.get("constraints", {}) or {}),
        "opt": dict(detox.get("options", {}) or {}),
    }
    selected_scaffold = str(
        detox.get("selected_scaffold")
        or request_payload["opt"].get("selected_scaffold")
        or ""
    )
    protected_substructures = list(detox.get("protected_substructures", []) or [])
    protected_scaffold_source = str(
        detox.get("preselection", {}).get("protected_scaffold_source")
        if isinstance(detox.get("preselection"), dict)
        else detox.get("protected_scaffold_source", "unknown")
    )
    policy = _ranking_policy_for_state(state)
    resolved_target_endpoints = _resolved_target_endpoints(state, policy)
    resolved_mandatory_endpoints = (
        _mandatory_endpoints_for_targets(policy, resolved_target_endpoints)
        if resolved_target_endpoints
        else []
    )
    contract_state = dict(state)
    contract_state["resolved_target_endpoints"] = resolved_target_endpoints
    contract_state["resolved_mandatory_endpoints"] = resolved_mandatory_endpoints
    evaluation_contract_hash = _build_evaluation_contract_hash(contract_state)
    policy_hash = policy_content_hash(policy)
    hash_state = dict(contract_state)
    hash_state["policy_hash"] = policy_hash
    config_hash = _config_hash_with_solubility_execution(
        hash_state,
        (
            {"enabled": True, "status": "pending", "actual_provider": None}
            if _solubility_enabled(state)
            else solubility_disabled_audit()
        ),
    )
    audit_state = dict(state)
    audit_state.update({
        "policy_hash": policy_hash,
        "config_hash": config_hash,
        "evaluation_contract_hash": evaluation_contract_hash,
        "resolved_target_endpoints": resolved_target_endpoints,
        "resolved_mandatory_endpoints": resolved_mandatory_endpoints,
    })
    prepared = {
        "evaluation_contract_hash": evaluation_contract_hash,
        "policy_hash": policy_hash,
        "config_hash": config_hash,
        "resolved_target_endpoints": resolved_target_endpoints,
        "resolved_mandatory_endpoints": resolved_mandatory_endpoints,
        "detox_ranking_audit": _build_detox_ranking_audit(
            audit_state,
            policy=policy,
            resolved_endpoints=resolved_target_endpoints,
            mandatory_endpoints=resolved_mandatory_endpoints,
        ),
        "detox_request": {
            "request_payload": request_payload,
            "selected_scaffold": selected_scaffold,
            "protected_substructures": protected_substructures,
            "protected_scaffold_source": protected_scaffold_source,
        },
    }
    if not resolved_target_endpoints:
        no_target_diagnostics = {
            "status": "no_optimization_target",
            "eligible_candidates": 0,
            "portfolio_candidates": 0,
            "recommendation_k": int(
                (detox.get("ranking", {}) or {}).get("recommendation_k", 5)
            ),
        }
        prepared.update(
            {
                "candidate_evaluation_cohort": [],
                "candidate_ranking_results": [],
                "detox_ranking_diagnostics": no_target_diagnostics,
            }
        )
        _publish_bioisostere_blackboard(
            {**state, **prepared},
            summary="No optimization target endpoints under active detox ranking policy.",
            recommendation="Skipped candidate optimization.",
            ranked=[],
            eligible=[],
            portfolio=[],
            diagnostics=no_target_diagnostics,
        )
    prepared.update(selection_update)
    return prepared


def _route_after_prepare_admetopt(state: DrugToxState) -> str:
    diagnostics = (
        state.get("detox_ranking_diagnostics", {})
        if isinstance(state.get("detox_ranking_diagnostics"), dict)
        else {}
    )
    if diagnostics.get("status") == "no_optimization_target":
        update_run_step(
            "detox_optimization",
            "skipped",
            "Requested endpoint(s) outside active detox ranking policy; skipping candidate optimization",
        )
        return FINALIZE_RUN_AUDIT
    return RUN_ADMETOPT


def _run_admetopt_job_node(state: DrugToxState) -> dict[str, Any]:
    detox_request = state.get("detox_request", {}) if isinstance(state.get("detox_request"), dict) else {}
    request_payload = detox_request.get("request_payload", {}) if isinstance(detox_request.get("request_payload"), dict) else {}
    selected_scaffold = str(detox_request.get("selected_scaffold") or "")
    protected_substructures = list(detox_request.get("protected_substructures", []) or [])
    protected_scaffold_source = str(detox_request.get("protected_scaffold_source") or "unknown")
    admetopt_cfg = _admetopt_config_dict(state)
    runtime_cfg = {
        key: value
        for key, value in admetopt_cfg.items()
        if key == "manual_import_artifact_path"
    }
    client_cfg = {
        key: value
        for key, value in admetopt_cfg.items()
        if key not in runtime_cfg
    }
    config = ADMEToptConfig(**client_cfg) if client_cfg else ADMEToptConfig()
    parent_smiles = str(state.get("smiles") or "")
    submission_context: dict[str, Any] = {}
    update_run_step(
        "detox_optimization",
        "running",
        "Submitting parent scaffold to ADMETopt for structural detoxification...",
    )

    try:
        if config.mode == "manual_import":
            artifact_path = runtime_cfg.get("manual_import_artifact_path")
            if not artifact_path:
                raise ADMEToptError("manual_import_invalid")
            loaded = load_manual_import_artifact(artifact_path)
            normalized = normalize_admetopt_result(
                raw_result=loaded["payload"],
                parent_smiles=parent_smiles,
                selected_scaffold=selected_scaffold,
                source_mode="manual_import",
                source_artifact_id=str(loaded["artifact_sha256"]),
                request_payload=request_payload,
                protected_substructures=protected_substructures,
                protected_scaffold_source=protected_scaffold_source,
            )
            preselection = _preselect_normalized_candidates(
                state,
                normalized,
                parent_smiles=parent_smiles,
                selected_scaffold=selected_scaffold,
                protected_substructures=protected_substructures,
            )
            return {
                "optimization_run_id": normalized["optimization_run_id"],
                "optimization_candidates": preselection["enriched_candidates"],
                "candidate_evaluation_cohort": preselection["cohort"],
                "admetopt_job": {
                    "source_mode": "manual_import",
                    "artifact_path": loaded["artifact_path"],
                    "artifact_sha256": loaded["artifact_sha256"],
                    "request_hash": normalized["request_hash"],
                    "raw_result": normalized["raw_result"],
                    "preselection_status": preselection["status"],
                    "protected_region": preselection.get("protected_region"),
                },
            }

        prior_job = (
            state.get("admetopt_job", {})
            if isinstance(state.get("admetopt_job"), dict)
            else {}
        )
        prior_request = (
            prior_job.get("request_payload", {})
            if isinstance(prior_job.get("request_payload"), dict)
            else {}
        )
        prior_query_mol = (
            prior_request.get("query_mol", {})
            if isinstance(prior_request.get("query_mol"), dict)
            else {}
        )
        resume_job_id = str(prior_job.get("job_id") or "")
        prior_request_hash = build_admetopt_request_hash(prior_request) if prior_request else ""
        resumed = bool(
            resume_job_id
            and prior_job.get("source_mode") == "experimental_http"
            and prior_request_hash
            and str(prior_job.get("request_hash") or "") == prior_request_hash
            and str(prior_query_mol.get("smi") or "") == parent_smiles
            and (
                not selected_scaffold
                or str(prior_query_mol.get("sca") or "") == selected_scaffold
            )
            and dict(prior_request.get("query_prop", {}) or {})
            == dict(request_payload.get("query_prop", {}) or {})
            and dict(prior_request.get("opt", {}) or {})
            == dict(request_payload.get("opt", {}) or {})
        )
        if resumed:
            selected = str(prior_query_mol.get("sca") or "")
            submission = {
                "job_id": resume_job_id,
                "request_payload": prior_request,
                "request_hash": prior_request_hash,
                "raw_payload_ref": prior_job.get("submit_raw_payload_ref"),
            }
        else:
            discovery = discover_scaffolds(parent_smiles, config=config)
            selected = selected_scaffold or (
                discovery["scaffolds"][0] if discovery.get("scaffolds") else ""
            )
            submission = submit_admetopt_job(
                parent_smiles,
                selected,
                request_payload.get("query_prop", {}),
                request_payload.get("opt", {}),
                config=config,
                discovery_result=discovery,
            )
        submission_context = {
            "source_mode": "experimental_http",
            "job_id": submission.get("job_id"),
            "request_hash": submission.get("request_hash"),
            "request_payload": submission.get("request_payload"),
            "submit_raw_payload_ref": submission.get("raw_payload_ref"),
        }
        poll_result = poll_admetopt_job(submission["job_id"], config=config)
        download = download_admetopt_job(submission["job_id"], config=config)
        normalized = normalize_admetopt_result(
            raw_result=poll_result,
            parent_smiles=parent_smiles,
            selected_scaffold=selected,
            source_mode="experimental_http",
            source_artifact_id=str(submission["job_id"]),
            request_payload=submission["request_payload"],
            protected_substructures=protected_substructures,
            protected_scaffold_source=protected_scaffold_source,
        )
        preselection = _preselect_normalized_candidates(
            state,
            normalized,
            parent_smiles=parent_smiles,
            selected_scaffold=selected,
            protected_substructures=protected_substructures,
        )
        update_run_step(
            "detox_optimization",
            "running",
            f"Generated {len(preselection['enriched_candidates'])} candidate(s); re-evaluating top {len(preselection['cohort'])} cohort...",
        )
        return {
            "optimization_run_id": normalized["optimization_run_id"],
            "optimization_candidates": preselection["enriched_candidates"],
            "candidate_evaluation_cohort": preselection["cohort"],
            "admetopt_job": {
                "source_mode": "experimental_http",
                "job_id": submission["job_id"],
                "resumed": resumed,
                "request_hash": submission["request_hash"],
                "request_payload": submission["request_payload"],
                "submit_raw_payload_ref": submission["raw_payload_ref"],
                "poll_raw_payload_ref": poll_result.get("raw_payload_ref"),
                "download_raw_payload_ref": download["raw_payload_ref"],
                "raw_result": normalized["raw_result"],
                "preselection_status": preselection["status"],
                "protected_region": preselection.get("protected_region"),
            },
        }
    except ADMEToptError as exc:
        err_text = str(exc)
        update_run_step(
            "detox_optimization",
            "warning",
            (
                "Upstream ADMETopt service unavailable (HTTP 503 maintenance); parent toxicity report preserved"
                if "admetopt_unavailable" in err_text
                else f"ADMETopt optimization did not complete ({err_text.partition(':')[0]})"
            ),
        )
        blocked_job = {
            "status": "blocked",
            "error": err_text,
        }
        blocked_job.update({key: value for key, value in submission_context.items() if value})
        return {
            "warnings": [f"ADMETopt execution blocked: {exc}"],
            "admetopt_job": blocked_job,
            "candidate_ranking_results": [],
        }


def _evaluate_structure_only_baseline_node(state: DrugToxState) -> dict[str, Any]:
    if not _evaluation_cohort_candidates(state):
        return {"structure_toxicity_results": []}
    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")
    mandatory_endpoints = _resolved_mandatory_endpoints(state, _ranking_policy_for_state(state))
    baseline_id = build_baseline_id(
        canonicalize_smiles(str(state.get("smiles") or "")),
        evaluation_contract_hash,
    )
    baseline_state = dict(state)
    baseline_state["candidate_evaluation"] = {
        "mode": "structure_only",
        "optimization_run_id": optimization_run_id,
        "evaluation_contract_hash": evaluation_contract_hash,
        "subject_id": baseline_id,
        "subject_role": "baseline",
        "candidate_id": None,
        "requested_endpoints": mandatory_endpoints,
    }
    baseline_state["run_id"] = build_evaluation_run_id(
        optimization_run_id,
        baseline_id,
        evaluation_contract_hash,
        "baseline",
    )
    result = toxicity_agent_node(baseline_state)
    baseline_results = list(result.get("structure_toxicity_results", []) or [])
    if len(baseline_results) != 1 or not isinstance(baseline_results[0], dict):
        return {
            "structure_toxicity_results": [],
            "baseline_evaluation_status": "failed",
            "warnings": ["structure-only baseline did not produce exactly one result"],
        }
    frozen_baseline, contract_snapshot, baseline_status = (
        _freeze_evaluation_contract_with_baseline(state, baseline_results[0])
    )
    update = {
        "evaluation_contract_hash": frozen_baseline["evaluation_contract_hash"],
        "evaluation_contract_snapshot": contract_snapshot,
        "baseline_evaluation_status": baseline_status,
        "structure_toxicity_results": [frozen_baseline],
    }
    if baseline_status != "ready":
        update["warnings"] = [
            "structure-only baseline could not establish every mandatory live in-domain roster"
        ]
    return update


def _evaluate_admetopt_candidates_node(state: DrugToxState) -> dict[str, Any]:
    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")
    candidates = _evaluation_cohort_candidates(state)
    if not candidates:
        return {"structure_toxicity_results": []}
    if state.get("baseline_evaluation_status") in {"failed", "insufficient"}:
        return {
            "structure_toxicity_results": [],
            "warnings": ["candidate evaluation skipped because baseline roster is unavailable"],
        }
    mandatory_endpoints = _resolved_mandatory_endpoints(state, _ranking_policy_for_state(state))
    evaluation = _detox_config(state).get("toxicity_evaluation", {})
    concurrency = max(1, int(evaluation.get("concurrency", 1))) if isinstance(evaluation, dict) else 1

    def evaluate_candidate(index: int, candidate: dict[str, Any]) -> tuple[int, list[dict[str, Any]], str | None]:
        candidate_state = dict(state)
        candidate_id = str(candidate.get("candidate_id") or "")
        candidate_state["smiles"] = str(candidate.get("canonical_smiles") or candidate.get("candidate_smiles") or "")
        candidate_state["candidate_evaluation"] = {
            "mode": "structure_only",
            "optimization_run_id": optimization_run_id,
            "evaluation_contract_hash": evaluation_contract_hash,
            "subject_id": candidate_id,
            "subject_role": "candidate",
            "candidate_id": candidate_id,
            "requested_endpoints": mandatory_endpoints,
        }
        candidate_state["run_id"] = build_evaluation_run_id(
            optimization_run_id,
            candidate_id,
            evaluation_contract_hash,
            "candidate",
        )
        try:
            result = toxicity_agent_node(candidate_state)
        except Exception as exc:
            candidate_id = str(candidate.get("candidate_id") or "unknown")
            warning = (
                f"candidate toxicity evaluation failed for {candidate_id}: "
                f"{type(exc).__name__}: {exc}"
            )
            failed_result = {
                "optimization_run_id": optimization_run_id,
                "subject_id": candidate_id,
                "candidate_id": candidate_id,
                "evaluation_contract_hash": evaluation_contract_hash,
                "evaluation_run_id": build_evaluation_run_id(
                    optimization_run_id,
                    candidate_id,
                    evaluation_contract_hash,
                    "candidate",
                ),
                "subject_role": "candidate",
                "status": "failed",
                "requested_endpoints": mandatory_endpoints,
                "predictions": [],
                "source_status": {},
                "source_contracts": {},
                "out_of_domain_endpoints": [],
                "errors": [{
                    "node": EVALUATE_ADMETOPT_CANDIDATES,
                    "message": str(exc),
                    "exception_type": type(exc).__name__,
                    "is_fatal": False,
                }],
            }
            return index, [failed_result], warning
        return index, list(result.get("structure_toxicity_results", []) or []), None

    results_by_index: dict[int, list[dict[str, Any]]] = {}
    warnings: list[str] = []
    with ThreadPoolExecutor(max_workers=min(concurrency, len(candidates))) as executor:
        futures = [
            executor.submit(evaluate_candidate, index, candidate)
            for index, candidate in enumerate(candidates)
        ]
        for future in as_completed(futures):
            index, candidate_results, warning = future.result()
            results_by_index[index] = candidate_results
            if warning:
                warnings.append(warning)
    results = [
        result
        for index in range(len(candidates))
        for result in results_by_index.get(index, [])
    ]
    update: dict[str, Any] = {"structure_toxicity_results": results}
    if warnings:
        update["warnings"] = warnings
    return update


def _reduce_candidate_evaluations_node(state: DrugToxState) -> dict[str, Any]:
    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")

    def matches_current_contract(item: dict[str, Any]) -> bool:
        return (
            str(item.get("optimization_run_id") or "") == optimization_run_id
            and str(item.get("evaluation_contract_hash") or "")
            == evaluation_contract_hash
        )

    baselines = [
        item
        for item in state.get("structure_toxicity_results", []) or []
        if isinstance(item, dict)
        and item.get("subject_role") == "baseline"
        and item.get("status") == "completed"
        and matches_current_contract(item)
    ]
    if len(baselines) != 1:
        return {"paired_candidate_comparisons": []}
    baseline = baselines[0]
    cohort_ids = {
        str(item.get("candidate_id") or "")
        for item in _evaluation_cohort_candidates(state)
        if item.get("candidate_id")
    }

    comparisons = []
    for candidate_result in state.get("structure_toxicity_results", []) or []:
        if (
            not isinstance(candidate_result, dict)
            or candidate_result.get("subject_role") != "candidate"
            or not matches_current_contract(candidate_result)
            or str(candidate_result.get("candidate_id") or "") not in cohort_ids
        ):
            continue
        comparisons.append(_compare_structure_results(state, baseline, candidate_result))
    return {"paired_candidate_comparisons": comparisons}


def _solubility_audit_envelope(
    state: DrugToxState,
    result: dict[str, Any],
    provider_config: SolubilityConfig,
) -> dict[str, Any]:
    solubility = _solubility_config_dict(state)
    normalization = dict(solubility.get("normalization", {}) or {})
    provider_attempts = (
        result.get("provider_attempts", {})
        if isinstance(result.get("provider_attempts"), dict)
        else {}
    )
    esol_attempt = (
        provider_attempts.get("rdkit_esol", {})
        if isinstance(provider_attempts.get("rdkit_esol"), dict)
        else {}
    )
    actual_provider = result.get("actual_provider")
    return {
        **result,
        "service": ADMET_SAR_SERVICE,
        "endpoint": ADMET_SAR_ENDPOINT,
        "endpoint_id": "ws",
        "unit": ADMET_SAR_UNIT,
        "provider_model_version": (
            "not_provided" if actual_provider == "admetsar2" else None
        ),
        "rdkit_version": (
            esol_attempt.get("rdkit_version")
            if actual_provider == "rdkit_esol"
            else None
        ),
        "formula_version": (
            esol_attempt.get("formula_version")
            if actual_provider == "rdkit_esol"
            else None
        ),
        "provider_config": solubility_config_snapshot(provider_config),
        "normalization": {
            "method": "decimal_logistic_v1",
            "c_abs": float(normalization.get("c_abs", -3.0)),
            "s_abs": float(normalization.get("s_abs", 1.0)),
            "s_delta": float(normalization.get("s_delta", 1.0)),
            "d_floor": float(normalization.get("d_floor", 0.10)),
        },
        "group_weights": dict(solubility.get("enabled_group_weights", {}) or {}),
        "within_group_weights": dict(solubility.get("within_group_weights", {}) or {}),
        "hard_min_logS": solubility.get("hard_min_logS"),
        "normalization_policy_statement": (
            "Normalization parameters are ranking policy, not experimental or regulatory thresholds."
        ),
        "limitations": list(SOLUBILITY_LIMITATIONS),
        "intent_audit": (
            state.get("optimization_context", {}).get("solubility_intent_audit")
            if isinstance(state.get("optimization_context"), dict)
            else None
        ),
    }


def _enrich_solubility_node(state: DrugToxState) -> dict[str, Any]:
    cohort = _evaluation_cohort_candidates(state)
    provider_config = _solubility_provider_config(state)
    if not _solubility_enabled(state):
        audit = _solubility_audit_envelope(
            state,
            solubility_disabled_audit(),
            provider_config,
        )
        return {
            "candidate_evaluation_cohort": cohort,
            "solubility_audit": audit,
            "config_hash": _config_hash_with_solubility_execution(state, audit),
        }
    if not cohort:
        result = {
            "enabled": True,
            "status": "not_applicable_no_candidates",
            "requested_provider": "admetsar2",
            "actual_provider": None,
            "fallback_occurred": False,
            "fallback_reason": None,
            "parent": None,
            "candidates": {},
            "provider_attempts": {},
            "missing_subject_ids": [],
        }
    else:
        result = predict_solubility_run(
            parent_smiles=canonicalize_smiles(str(state.get("smiles") or "")),
            candidate_smiles={
                str(candidate.get("candidate_id") or ""): str(
                    candidate.get("canonical_smiles") or ""
                )
                for candidate in cohort
            },
            enabled=True,
            config=provider_config,
        )
    audit = _solubility_audit_envelope(state, result, provider_config)
    config_hash = _config_hash_with_solubility_execution(state, audit)
    solubility_by_candidate = audit.get("candidates", {})
    enriched_cohort = []
    for candidate in cohort:
        enriched = dict(candidate)
        candidate_id = str(candidate.get("candidate_id") or "")
        if isinstance(solubility_by_candidate, dict) and candidate_id in solubility_by_candidate:
            enriched["solubility"] = solubility_by_candidate[candidate_id]
        enriched["config_hash"] = config_hash
        enriched_cohort.append(enriched)
    return {
        "candidate_evaluation_cohort": enriched_cohort,
        "solubility_audit": audit,
        "config_hash": config_hash,
    }


def _rank_admetopt_candidates_node(state: DrugToxState) -> dict[str, Any]:
    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")
    comparisons = [
        item
        for item in (state.get("paired_candidate_comparisons", []) or [])
        if isinstance(item, dict)
        and str(item.get("optimization_run_id") or "") == optimization_run_id
        and str(item.get("evaluation_contract_hash") or "")
        == evaluation_contract_hash
    ]
    compared_candidate_ids = {
        str(item.get("candidate_id") or "")
        for item in comparisons
        if isinstance(item, dict) and item.get("candidate_id")
    }
    candidates = []
    for candidate in _evaluation_cohort_candidates(state):
        if str(candidate.get("candidate_id") or "") not in compared_candidate_ids:
            continue
        enriched = dict(candidate)
        enriched["optimization_run_id"] = optimization_run_id
        enriched["evaluation_contract_hash"] = evaluation_contract_hash
        for key in ("policy_hash", "config_hash"):
            if state.get(key) is not None:
                enriched.setdefault(key, state.get(key))
        candidates.append(enriched)
    policy = _ranking_policy_for_state(state)
    resolved_endpoints = _resolved_target_endpoints(state, policy)
    ranked = rank_hybrid_pareto_candidates(
        candidates,
        comparisons,
        target_endpoints=resolved_endpoints,
        config=_hybrid_ranker_config(state),
    )
    eligible_count = sum(1 for item in ranked if item.get("final_rank") is not None)
    portfolio_count = sum(1 for item in ranked if item.get("portfolio_position") is not None)
    recommendation_k = _hybrid_ranker_config(state).recommendation_k
    solubility_audit = (
        state.get("solubility_audit", {})
        if isinstance(state.get("solubility_audit"), dict)
        else {}
    )
    if _solubility_enabled(state) and solubility_audit.get("status") == "incomplete":
        status = "solubility_incomplete"
    elif not eligible_count:
        status = "no_eligible_candidates"
    elif portfolio_count < recommendation_k:
        status = "portfolio_underfilled"
    else:
        status = "complete"
    return {
        "candidate_ranking_results": ranked,
        "detox_ranking_diagnostics": {
            "status": status,
            "eligible_candidates": eligible_count,
            "portfolio_candidates": portfolio_count,
            "recommendation_k": recommendation_k,
        },
        "detox_ranking_audit": _build_detox_ranking_audit(
            state,
            policy=policy,
            resolved_endpoints=resolved_endpoints,
            mandatory_endpoints=_resolved_mandatory_endpoints(state, policy),
            comparisons=comparisons,
        ),
    }


def _current_detox_records(
    state: DrugToxState,
    field: str,
) -> list[dict[str, Any]]:
    records = [
        item
        for item in (state.get(field, []) or [])
        if isinstance(item, dict)
    ]
    optimization_run_id = str(state.get("optimization_run_id") or "")
    evaluation_contract_hash = str(state.get("evaluation_contract_hash") or "")
    if not optimization_run_id or not evaluation_contract_hash:
        return records
    return [
        item
        for item in records
        if str(item.get("optimization_run_id") or "") == optimization_run_id
        and str(item.get("evaluation_contract_hash") or "")
        == evaluation_contract_hash
    ]


def _publish_bioisostere_blackboard(
    state: DrugToxState,
    *,
    summary: str,
    recommendation: str,
    ranked: list[dict[str, Any]],
    eligible: list[dict[str, Any]],
    portfolio: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> None:
    """Persist Bioisostere Agent optimization results and audit hashes to the blackboard."""
    run_id = str(state.get("run_id") or "").strip()
    if not run_id:
        return
    payload = {
        "bioisostere_optimization": {
            "optimization_run_id": state.get("optimization_run_id"),
            "policy_hash": state.get("policy_hash"),
            "config_hash": state.get("config_hash"),
            "evaluation_contract_hash": state.get("evaluation_contract_hash"),
            "resolved_target_endpoints": list(state.get("resolved_target_endpoints") or []),
            "resolved_mandatory_endpoints": list(state.get("resolved_mandatory_endpoints") or []),
            "admetopt_job": state.get("admetopt_job"),
            "candidate_count": len(_current_detox_records(state, "optimization_candidates")),
            "cohort_count": len(_evaluation_cohort_candidates(state)),
            "eligible_count": len(eligible),
            "portfolio_count": len(portfolio),
            "candidate_ranking_results": ranked,
            "detox_ranking_diagnostics": diagnostics,
            "detox_ranking_audit": state.get("detox_ranking_audit"),
            "solubility_audit": state.get("solubility_audit"),
            "summary": summary,
            "recommendation": recommendation,
        }
    }
    safe_call(
        publish,
        run_id=run_id,
        topic=TOPIC_BIOISOSTERE,
        payload=payload,
        agent="bioisostere_agent",
    )


def _publish_candidate_portfolio_node(state: DrugToxState) -> dict[str, Any]:
    ranked = _current_detox_records(state, "candidate_ranking_results")
    eligible = [item for item in ranked if item.get("final_rank") is not None]
    portfolio = [item for item in ranked if item.get("portfolio_position") is not None]
    diagnostics = (
        state.get("detox_ranking_diagnostics", {})
        if isinstance(state.get("detox_ranking_diagnostics"), dict)
        else {}
    )
    if diagnostics.get("status") == "solubility_incomplete":
        summary = (
            "Detox ranking incomplete; required solubility results were unavailable. "
            "No ranking or recommendation was published."
        )
        recommendation = (
            "No validated recommendation; required solubility results unavailable."
        )
    elif portfolio:
        best = min(portfolio, key=lambda item: int(item.get("portfolio_position") or 10**9))
        summary = (
            f"Detox ranking completed with {len(eligible)} ranked candidates; "
            f"portfolio size {len(portfolio)}."
        )
        recommendation = (
            f"Top detox candidate {best.get('candidate_id')} "
            f"(rank {best.get('final_rank')}, portfolio {best.get('portfolio_position')})."
        )
    else:
        summary = "Detox ranking completed with no validated recommendation."
        recommendation = "No validated recommendation."
    assessment = dict(state.get("final_toxicity_assessment") or {})
    assessment.setdefault("verdict", "requires_modification")
    assessment["summary"] = summary
    assessment["recommendation"] = recommendation
    admetopt_job = state.get("admetopt_job") if isinstance(state.get("admetopt_job"), dict) else {}
    if admetopt_job.get("status") != "blocked":
        if portfolio:
            update_run_step(
                "detox_optimization",
                "done",
                f"Ranked {len(eligible)} validated candidate(s); published top-{len(portfolio)} portfolio",
            )
        else:
            update_run_step(
                "detox_optimization",
                "done",
                "Candidate re-evaluation completed; no candidates met all Pareto constraints",
            )
    _publish_bioisostere_blackboard(
        state,
        summary=summary,
        recommendation=recommendation,
        ranked=ranked,
        eligible=eligible,
        portfolio=portfolio,
        diagnostics=diagnostics,
    )
    return {"final_toxicity_assessment": assessment}


def _finalize_run_audit_node(state: DrugToxState) -> dict[str, Any]:
    """Ensure every completed run exposes the frozen solubility choice audit."""
    if isinstance(state.get("solubility_audit"), dict):
        return {}
    provider_config = _solubility_provider_config(state)
    if _solubility_enabled(state):
        result = {
            "enabled": True,
            "status": "not_applicable_no_detox_ranking",
            "status_statement": "not calculated; this run did not enter detox ranking",
            "status_statement_zh": "未计算；本次运行未进入脱毒排序",
            "requested_provider": "admetsar2",
            "actual_provider": None,
            "fallback_occurred": False,
            "fallback_reason": None,
            "parent": None,
            "candidates": {},
            "provider_attempts": {},
            "missing_subject_ids": [],
        }
    else:
        result = solubility_disabled_audit()
    audit = _solubility_audit_envelope(state, result, provider_config)
    return {
        "solubility_audit": audit,
        "config_hash": _config_hash_with_solubility_execution(state, audit),
    }


# ══════════════════════════════════════════════════════════════════════�?
# Graph construction
# ══════════════════════════════════════════════════════════════════════�?

class _CompiledGraphWrapper:
    """Thin wrapper that validates ``thread_id`` before delegating to LangGraph."""

    def __init__(self, inner):
        self._inner = inner
        self.checkpointer = getattr(inner, "checkpointer", None)
        self.nodes = inner.nodes

    def invoke(self, input_value, config=None, **kwargs):
        if self.checkpointer is not None:
            thread_id = None
            if isinstance(config, dict):
                configurable = config.get("configurable")
                if isinstance(configurable, dict):
                    thread_id = configurable.get("thread_id")
            if not thread_id:
                raise ValueError("Missing required configurable key: thread_id")
        return self._inner.invoke(input_value, config=config, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _target_only_consensus_node(state: DrugToxState) -> dict[str, Any]:
    """Consensus for the target-only fast path.

    There is no parallel branch to synchronise, so the fan-in barrier, the HITL
    review node and the optimization routing are all absent; consensus only
    turns tool scores into an assessment and ends the run. Honours
    ``--no-consensus`` by switching to the tools-only assessment.
    """
    return _consensus_state_update_node(state)


def _light_structure_node(state: DrugToxState) -> dict[str, Any]:
    """Structure branch for the target-only fast path (descriptors + alerts)."""
    return _safe_agent_node(state, AGENT_STRUCTURE, light_structure_agent_node)


def _build_target_only_graph(checkpointer, *, literature_enabled: bool = True):
    """Compile the target-only graph.

    Kept: structure (light), literature, toxicity and the consensus agent,
    including the conflict debate and the literature fusion vote. Dropped:
    the HITL review interrupt, the ADMETopt optimization pipeline, the
    structure optics that cannot change an endpoint call (3D/docking/SIMG)
    and the blackboard writes.

    ``literature_enabled=False`` is the explicit max-speed opt-out: the
    literature branch (and therefore the literature vote) is absent.
    """
    builder = StateGraph(DrugToxState)
    builder.add_node(STRUCTURE, _light_structure_node)
    builder.add_node(TOXICITY, _toxicity_node)
    if literature_enabled:
        builder.add_node(LITERATURE, _literature_graph_node)
        builder.add_node(CONSENSUS, _consensus_node)  # barrier + assessment
    else:
        # Linear chain: no fan-in to synchronise, so no barrier is needed.
        builder.add_node(CONSENSUS, _target_only_consensus_node)

    builder.add_edge(START, STRUCTURE)
    builder.add_conditional_edges(
        STRUCTURE,
        route_agents,
        {TOXICITY: TOXICITY, CONSENSUS: CONSENSUS},
    )
    builder.add_edge(TOXICITY, CONSENSUS)
    if literature_enabled:
        builder.add_edge(START, LITERATURE)
        builder.add_edge(LITERATURE, CONSENSUS)
    builder.add_edge(CONSENSUS, END)
    return builder.compile(checkpointer=checkpointer)


def create_drugtox_graph(
    checkpointer=None,
    config=None,
    target_only: bool = False,
    literature_enabled: bool = True,
):
    """Build and compile the DrugToxAgent ``StateGraph``.

    Parameters
    ----------
    checkpointer : langgraph.checkpoint.BaseCheckpointSaver | None
        Checkpoint saver (required for ``interrupt()`` HITL to work).
        Defaults to ``MemorySaver`` when ``None``.
    config : dict | None
        Runtime configuration supplied by the caller.
    target_only : bool
        Build the target-only graph instead: same three agents (structure is
        cut down to descriptors + toxicophore alerts), no HITL review and no
        optimization pipeline.
    literature_enabled : bool
        Only used with ``target_only``. ``False`` drops the literature branch
        entirely (and with it the literature vote) as an explicit max-speed
        opt-out.

    The initial structure and literature branches join at consensus. Toxic or
    modification-required verdicts enter the ADMETopt evaluation pipeline;
    all other verdicts terminate.

    **ADMETopt optimization path**
        Toxic or modification-required consensus verdicts route through the
        ADMETopt request, isolated baseline/candidate toxicity evaluation,
        constrained Pareto ranking, and portfolio publication nodes.

    **Human-in-the-loop (dynamic ``interrupt()``)**
        HITL is placed in ``_consensus_review_node`` (``consensus_review``),
        NOT in ``_consensus_node``.  This split-node pattern ensures that
        on HITL resume (``interrupt()`` �?LangGraph re-executes the entire
        node from scratch), only the lightweight review node re-runs �?
        the expensive LLM call is never repeated.
        Unlike the older static ``interrupt_before`` pattern, the graph only
        pauses for toxic / borderline verdicts.  Non-toxic assessments pass
        through without interruption.

        Resume from interrupt::

            # Accept consensus and continue
            client.runs.wait(thread_id, assistant_id, Command(resume=None))

            # Override the verdict
            client.runs.wait(
                thread_id, assistant_id,
                Command(resume={"override_verdict": "non-toxic"})
            )

    Parameters
    ----------
    checkpointer : langgraph.checkpoint.BaseCheckpointSaver | None
        Checkpoint saver (required for ``interrupt()`` HITL to work).
        Defaults to ``MemorySaver`` when ``None`` so that ``interrupt()``
        does not crash at runtime.
        Use a persistent checkpointer for production deployments.

    Returns
    -------
    CompiledStateGraph
    """
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver
        checkpointer = MemorySaver()

    if target_only:
        return _CompiledGraphWrapper(
            _build_target_only_graph(checkpointer, literature_enabled=literature_enabled)
        )

    builder = StateGraph(DrugToxState)

    # ── Register agent nodes ──────────────────────────────────────────
    builder.add_node(STRUCTURE, _structure_node)
    builder.add_node(LITERATURE, _literature_graph_node)
    builder.add_node(TOXICITY, _toxicity_node)
    builder.add_node(CONSENSUS, _consensus_node)  # simple state-update node
    builder.add_node(CONSENSUS_REVIEW, _consensus_review_node)  # Command node
    builder.add_node(PREPARE_ADMETOPT, _prepare_admetopt_request_node)
    builder.add_node(RUN_ADMETOPT, _run_admetopt_job_node)
    builder.add_node(EVALUATE_STRUCTURE_BASELINE, _evaluate_structure_only_baseline_node)
    builder.add_node(EVALUATE_ADMETOPT_CANDIDATES, _evaluate_admetopt_candidates_node)
    builder.add_node(REDUCE_CANDIDATE_EVALUATIONS, _reduce_candidate_evaluations_node)
    builder.add_node(ENRICH_SOLUBILITY, _enrich_solubility_node)
    builder.add_node(RANK_ADMETOPT_CANDIDATES, _rank_admetopt_candidates_node)
    builder.add_node(PUBLISH_CANDIDATE_PORTFOLIO, _publish_candidate_portfolio_node)
    builder.add_node(FINALIZE_RUN_AUDIT, _finalize_run_audit_node)

    # ── Fan-out: parallel entry points from START ─────────────────────
    builder.add_edge(START, STRUCTURE)
    builder.add_edge(START, LITERATURE)

    # ── Conditional: structure_agent ──> route_agents ──> ? ──────────
    #   Normal case  ──> toxicity_agent
    #   Fallback     ──> consensus_agent (skip toxicity)
    builder.add_conditional_edges(
        STRUCTURE,
        route_agents,
        {TOXICITY: TOXICITY, CONSENSUS: CONSENSUS},
    )

    # ── Toxicity �?Consensus (sequential path) ────────────────────────
    builder.add_edge(TOXICITY, CONSENSUS)

    # ── Literature �?Consensus (fan-in join from parallel branch) ─────
    builder.add_edge(LITERATURE, CONSENSUS)

    # ── Consensus �?Review (split-node pattern for HITL safety) ───────
    #   _consensus_node is a simple state-update node (no interrupt).
    #   _consensus_review_node reads the assessment, calls interrupt(),
    #   and routes via Command(goto=...).
    #
    #   On HITL resume, LangGraph re-executes the **entire** node that
    #   contains interrupt().  By placing interrupt() in the *review* node
    #   rather than the *consensus* node, the expensive LLM call is never
    #   repeated �?only the cheap review node re-runs.
    builder.add_edge(CONSENSUS, CONSENSUS_REVIEW)

    # ── Review routes via Command ──────────────────────────────────────
    #   Targets: prepare_admetopt_request or finalize_run_audit.
    builder.add_conditional_edges(
        PREPARE_ADMETOPT,
        _route_after_prepare_admetopt,
        {RUN_ADMETOPT: RUN_ADMETOPT, FINALIZE_RUN_AUDIT: FINALIZE_RUN_AUDIT},
    )
    builder.add_edge(RUN_ADMETOPT, EVALUATE_STRUCTURE_BASELINE)
    builder.add_edge(EVALUATE_STRUCTURE_BASELINE, EVALUATE_ADMETOPT_CANDIDATES)
    builder.add_edge(EVALUATE_ADMETOPT_CANDIDATES, REDUCE_CANDIDATE_EVALUATIONS)
    builder.add_edge(REDUCE_CANDIDATE_EVALUATIONS, ENRICH_SOLUBILITY)
    builder.add_edge(ENRICH_SOLUBILITY, RANK_ADMETOPT_CANDIDATES)
    builder.add_edge(RANK_ADMETOPT_CANDIDATES, PUBLISH_CANDIDATE_PORTFOLIO)
    builder.add_edge(PUBLISH_CANDIDATE_PORTFOLIO, FINALIZE_RUN_AUDIT)
    builder.add_edge(FINALIZE_RUN_AUDIT, END)

    # ── Compile ───────────────────────────────────────────────────────
    compiled = builder.compile(checkpointer=checkpointer)
    return _CompiledGraphWrapper(compiled)
