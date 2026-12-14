"""Hybrid Pareto ranker for ADMETopt detox optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log, prod, sqrt
from typing import Any

from utils.chemistry_utils import canonicalize_smiles
from utils.solubility_ranking import (
    SolubilityNormalizationConfig,
    normalize_solubility,
    solubility_effective_weights,
)

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:  # pragma: no cover - availability is reported as a hard diagnostic
    Chem = None  # type: ignore[assignment]
    DataStructs = None  # type: ignore[assignment]
    rdFingerprintGenerator = None  # type: ignore[assignment]


_MORGAN_GENERATOR = (
    rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    if rdFingerprintGenerator is not None
    else None
)


@dataclass(frozen=True)
class HybridParetoConfig:
    min_scaffold_retention: float = 0.8
    min_parent_similarity: float = 0.35
    max_sa: float = 6.0
    lambda_disagreement: float = 0.5
    recommendation_k: int = 5
    utility_tie_tolerance: float = 0.000001
    portfolio_quality_weight: float = 0.75
    portfolio_similarity_ceiling: float = 0.85
    endpoint_weights: dict[str, float] = field(default_factory=dict)
    critical_endpoints: frozenset[str] = field(default_factory=frozenset)
    critical_worsening_tolerances: dict[str, float] = field(default_factory=dict)
    solubility_enabled: bool = False
    solubility_absolute_fraction: float = 0.80
    solubility_normalization: SolubilityNormalizationConfig = field(
        default_factory=SolubilityNormalizationConfig
    )
    group_weights: dict[str, float] = field(
        default_factory=lambda: {
            "toxicity_improvement": 0.50,
            "efficacy_proxy": 0.30,
            "developability": 0.20,
        }
    )


def clamp01(value: float | None) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, float(value)))


def sa_desirability(sa_score: float | None) -> float:
    if sa_score is None:
        return 0.0
    return clamp01((6.0 - float(sa_score)) / 5.0)


def efficacy_proxy(scaffold_retention: float | None, parent_similarity: float | None) -> float:
    if scaffold_retention is None or parent_similarity is None:
        return 0.0
    return sqrt(clamp01(scaffold_retention) * clamp01(parent_similarity))


def developability_proxy(qed: float | None, sa_score_value: float | None) -> float:
    if qed is None or sa_score_value is None:
        return 0.0
    return sqrt(clamp01(qed) * sa_desirability(sa_score_value))


def weighted_geometric_utility(
    desirabilities: dict[str, float],
    weights: dict[str, float],
) -> float:
    active = {
        name: float(weight)
        for name, weight in weights.items()
        if float(weight) > 0.0
    }
    if not active:
        return 0.0
    for name, weight in active.items():
        if desirabilities.get(name, 0.0) <= 0.0 and weight > 0.0:
            return 0.0
    return prod(desirabilities.get(name, 0.0) ** weight for name, weight in active.items())


def weighted_log_contributions(
    desirabilities: dict[str, float],
    weights: dict[str, float],
) -> dict[str, float | None]:
    """Expose additive geometric-utility contributions without smoothing zeros."""
    return {
        name: (float(weight) * log(float(desirabilities[name])) if desirabilities.get(name, 0.0) > 0 else None)
        for name, weight in weights.items()
        if float(weight) > 0
    }


def crowding_distance(points: list[dict[str, Any]], objective_names: list[str]) -> dict[str, float]:
    if not points:
        return {}
    distances = {point["candidate_id"]: 0.0 for point in points}
    if len(points) <= 2:
        for point in points:
            distances[point["candidate_id"]] = float("inf")
        return distances
    for objective in objective_names:
        ranked = sorted(points, key=lambda item: float(item["desirabilities"].get(objective, 0.0)))
        distances[ranked[0]["candidate_id"]] = float("inf")
        distances[ranked[-1]["candidate_id"]] = float("inf")
        minimum = float(ranked[0]["desirabilities"].get(objective, 0.0))
        maximum = float(ranked[-1]["desirabilities"].get(objective, 0.0))
        if maximum == minimum:
            continue
        for index in range(1, len(ranked) - 1):
            if distances[ranked[index]["candidate_id"]] == float("inf"):
                continue
            previous_value = float(ranked[index - 1]["desirabilities"].get(objective, 0.0))
            next_value = float(ranked[index + 1]["desirabilities"].get(objective, 0.0))
            distances[ranked[index]["candidate_id"]] += (next_value - previous_value) / (maximum - minimum)
    return distances


def complete_pareto_layers(points: list[dict[str, Any]], objective_names: list[str]) -> list[list[dict[str, Any]]]:
    remaining = list(points)
    fronts: list[list[dict[str, Any]]] = []
    while remaining:
        current_front: list[dict[str, Any]] = []
        for candidate in remaining:
            if not any(_dominates(other, candidate, objective_names) for other in remaining if other is not candidate):
                current_front.append(candidate)
        fronts.append(sorted(current_front, key=lambda item: item["candidate_id"]))
        front_ids = {item["candidate_id"] for item in current_front}
        remaining = [item for item in remaining if item["candidate_id"] not in front_ids]
    return fronts


def _dominates(left: dict[str, Any], right: dict[str, Any], objective_names: list[str]) -> bool:
    left_scores = left["desirabilities"]
    right_scores = right["desirabilities"]
    return (
        all(float(left_scores.get(name, 0.0)) >= float(right_scores.get(name, 0.0)) for name in objective_names)
        and any(float(left_scores.get(name, 0.0)) > float(right_scores.get(name, 0.0)) for name in objective_names)
    )


def build_pairwise_similarity_map(candidates: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    similarity_map: dict[tuple[str, str], float] = {}
    canonical_by_id = {
        item["candidate_id"]: canonicalize_smiles(str(item.get("canonical_smiles") or item.get("candidate_smiles") or ""))
        for item in candidates
    }
    fingerprints = {
        candidate_id: _ecfp4_fingerprint(smiles)
        for candidate_id, smiles in canonical_by_id.items()
    }
    for left_id, left_smiles in canonical_by_id.items():
        for right_id, right_smiles in canonical_by_id.items():
            key = tuple(sorted((left_id, right_id)))
            if left_id == right_id:
                similarity_map[key] = 1.0
            elif key not in similarity_map:
                left_fp = fingerprints.get(left_id)
                right_fp = fingerprints.get(right_id)
                if left_fp is not None and right_fp is not None:
                    similarity_map[key] = float(DataStructs.TanimotoSimilarity(left_fp, right_fp))
                else:
                    similarity_map[key] = (
                        1.0 if left_smiles and right_smiles and left_smiles == right_smiles else 0.0
                    )
    return similarity_map


def _ecfp4_fingerprint(smiles: str) -> Any:
    """Return the pinned local ECFP4 contract (Morgan radius 2, 2048 bits)."""
    if Chem is None or _MORGAN_GENERATOR is None:
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return _MORGAN_GENERATOR.GetFingerprint(molecule)


def rank_candidates(
    candidates: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    *,
    target_endpoints: list[str],
    config: HybridParetoConfig | None = None,
) -> list[dict[str, Any]]:
    active = config or HybridParetoConfig()
    comparisons_by_candidate: dict[str, list[dict[str, Any]]] = {}
    for item in comparisons:
        if not isinstance(item, dict) or not item.get("candidate_id"):
            continue
        comparisons_by_candidate.setdefault(str(item["candidate_id"]), []).append(item)
    ranking_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or "")
        candidate_comparisons = comparisons_by_candidate.get(candidate_id, [])
        comparison = candidate_comparisons[0] if len(candidate_comparisons) == 1 else {}
        endpoint_comparisons = comparison.get("endpoint_comparisons", {}) if isinstance(comparison, dict) else {}
        raw_objectives: dict[str, float | None] = {}
        robust_objectives: dict[str, float | None] = {}
        objective_uncertainty: dict[str, float | None] = {}
        desirabilities: dict[str, float] = {}
        violations: list[str] = []

        if not candidate_comparisons:
            violations.append("missing_paired_comparison")
        elif len(candidate_comparisons) > 1:
            violations.append("duplicate_paired_comparisons")
        if comparison:
            comparison_failures = list(comparison.get("comparison_failures", []) or [])
            if str(comparison.get("status") or "") != "completed":
                violations.append("comparison_incomplete")
            if comparison_failures:
                violations.append("comparison_failures_present")
            candidate_run_id = str(candidate.get("optimization_run_id") or "")
            comparison_run_id = str(comparison.get("optimization_run_id") or "")
            if candidate_run_id and comparison_run_id != candidate_run_id:
                violations.append("optimization_run_mismatch")
            expected_contract_hash = str(candidate.get("evaluation_contract_hash") or "")
            comparison_contract_hash = str(comparison.get("evaluation_contract_hash") or "")
            if expected_contract_hash and comparison_contract_hash != expected_contract_hash:
                violations.append("evaluation_contract_mismatch")
            if any(
                str(failure).startswith("evaluation_contract_mismatch::")
                for failure in comparison_failures
            ) and "evaluation_contract_mismatch" not in violations:
                violations.append("evaluation_contract_mismatch")

        scaffold_retention = _maybe_float(candidate.get("scaffold_retention"))
        parent_similarity = _maybe_float(candidate.get("parent_similarity"))
        qed = _maybe_float(candidate.get("qed"))
        sa_score_value = _maybe_float(candidate.get("sa_score"))
        coverage = float(comparison.get("mandatory_coverage", 0.0) or 0.0) if comparison else 0.0

        if not str(candidate.get("canonical_smiles") or ""):
            violations.append("invalid_canonical_smiles")
        if scaffold_retention is None or scaffold_retention < active.min_scaffold_retention:
            violations.append("protected_scaffold_retention_below_minimum")
        if parent_similarity is None or parent_similarity < active.min_parent_similarity:
            violations.append("parent_similarity_below_minimum")
        if sa_score_value is None or sa_score_value > active.max_sa:
            violations.append("sa_above_maximum")
        if coverage < 1.0:
            violations.append("missing_mandatory_endpoint_coverage")

        endpoint_names = list(target_endpoints)
        if not endpoint_names:
            violations.append("no_optimization_target")
        for endpoint in endpoint_names:
            endpoint_data = endpoint_comparisons.get(endpoint, {}) if isinstance(endpoint_comparisons, dict) else {}
            robust_delta = _maybe_float(endpoint_data.get("robust_delta"))
            disagreement = _maybe_float(endpoint_data.get("aggregate_disagreement")) or 0.0
            raw_delta = _maybe_float(endpoint_data.get("delta"))
            raw_objectives[f"toxicity::{endpoint}"] = raw_delta
            robust_objectives[f"toxicity::{endpoint}"] = robust_delta
            objective_uncertainty[f"toxicity::{endpoint}"] = _maybe_float(
                endpoint_data.get("aggregate_disagreement")
            )
            desirabilities[f"toxicity::{endpoint}"] = clamp01(max(robust_delta or 0.0, 0.0))
            if robust_delta is None or robust_delta <= 0.0:
                violations.append(f"target_endpoint_not_improved::{endpoint}")
            if disagreement > 1.0:
                violations.append(f"target_endpoint_high_disagreement::{endpoint}")

        for endpoint in sorted(set(active.critical_endpoints) - set(endpoint_names)):
            endpoint_data = endpoint_comparisons.get(endpoint, {}) if isinstance(endpoint_comparisons, dict) else {}
            robust_delta = _maybe_float(endpoint_data.get("robust_delta"))
            tolerance = float(active.critical_worsening_tolerances.get(endpoint, 0.0))
            if robust_delta is None:
                violations.append(f"critical_endpoint_missing::{endpoint}")
            elif robust_delta < -tolerance:
                violations.append(f"critical_endpoint_worsened::{endpoint}")

        raw_objectives["efficacy_proxy"] = efficacy_proxy(scaffold_retention, parent_similarity)
        robust_objectives["efficacy_proxy"] = raw_objectives["efficacy_proxy"]
        objective_uncertainty["efficacy_proxy"] = None
        desirabilities["efficacy_proxy"] = clamp01(raw_objectives["efficacy_proxy"])
        raw_objectives["developability"] = developability_proxy(qed, sa_score_value)
        robust_objectives["developability"] = raw_objectives["developability"]
        objective_uncertainty["developability"] = None
        desirabilities["developability"] = clamp01(raw_objectives["developability"])

        solubility_audit: dict[str, Any] | None = None
        if active.solubility_enabled:
            solubility = candidate.get("solubility")
            if not isinstance(solubility, dict):
                violations.append("solubility_result_missing")
            else:
                parent_log_s = _finite_float(solubility.get("parent_logS"))
                candidate_log_s = _finite_float(solubility.get("candidate_logS"))
                delta_log_s = _finite_float(solubility.get("delta_logS"))
                if parent_log_s is None or candidate_log_s is None or delta_log_s is None:
                    violations.append("solubility_result_invalid")
                else:
                    normalized = normalize_solubility(
                        candidate_log_s,
                        delta_log_s,
                        config=active.solubility_normalization,
                    )
                    absolute_name = "solubility::absolute_logS"
                    delta_name = "solubility::delta_logS"
                    raw_objectives[absolute_name] = candidate_log_s
                    raw_objectives[delta_name] = delta_log_s
                    robust_objectives[absolute_name] = candidate_log_s
                    robust_objectives[delta_name] = delta_log_s
                    objective_uncertainty[absolute_name] = None
                    objective_uncertainty[delta_name] = None
                    desirabilities[absolute_name] = float(
                        normalized["absolute_logS_desirability"]
                    )
                    desirabilities[delta_name] = float(
                        normalized["delta_logS_desirability"]
                    )
                    solubility_audit = {
                        **solubility,
                        **normalized,
                    }

        for diagnostic in _candidate_diagnostics(candidate):
            if diagnostic not in violations:
                violations.append(diagnostic)

        ranking_rows.append(
            {
                "optimization_run_id": candidate.get("optimization_run_id"),
                "candidate_id": candidate_id,
                "evaluation_contract_hash": comparison.get("evaluation_contract_hash"),
                "policy_hash": candidate.get("policy_hash"),
                "config_hash": candidate.get("config_hash"),
                "constraint_status": "passed" if not violations else "failed",
                "constraint_violations": violations,
                "efficacy_evidence_type": "structural_proxy",
                "raw_objectives": raw_objectives,
                "robust_objectives": robust_objectives,
                "objective_uncertainty": objective_uncertainty,
                "endpoint_evidence": endpoint_comparisons,
                "desirabilities": desirabilities,
                "solubility": solubility_audit,
                "chemistry_audit": {
                    "scaffold_retention": scaffold_retention,
                    "parent_similarity": parent_similarity,
                    "qed": qed,
                    "sa_score": sa_score_value,
                },
                "pareto_front": None,
                "weighted_geometric_utility": None,
                "crowding_distance": None,
                "final_rank": None,
                "portfolio_position": None,
                "portfolio_score": None,
                "decision_status": "eligible" if not violations else "ineligible",
                "mandatory_coverage": coverage,
                "aggregate_disagreement": float(comparison.get("aggregate_disagreement", 0.0) or 0.0),
                "canonical_smiles": candidate.get("canonical_smiles"),
            }
        )

    eligible = [row for row in ranking_rows if row["decision_status"] == "eligible"]
    utility_objective_names = sorted(
        {
            name
            for row in ranking_rows
            for name in row.get("desirabilities", {})
        }
        | (
            {"solubility::absolute_logS", "solubility::delta_logS"}
            if active.solubility_enabled
            else set()
        )
    )
    pareto_objective_names = [
        name for name in utility_objective_names if not name.startswith("solubility::")
    ]
    weight_map = _build_weight_map(utility_objective_names, active)
    for row in ranking_rows:
        row["pareto_objective_names"] = list(pareto_objective_names)
        row["utility_objective_names"] = list(utility_objective_names)
        row["utility_weights"] = dict(weight_map)
        row["log_utility_contributions"] = weighted_log_contributions(
            row["desirabilities"], weight_map
        )
    if eligible and pareto_objective_names:
        fronts = complete_pareto_layers(eligible, pareto_objective_names)
        crowding_by_candidate: dict[str, float] = {}
        ordered_rows: list[dict[str, Any]] = []
        for front_index, front in enumerate(fronts, start=1):
            for row in front:
                row["pareto_front"] = front_index
                row["weighted_geometric_utility"] = weighted_geometric_utility(row["desirabilities"], weight_map)
            crowding_by_candidate.update(crowding_distance(front, pareto_objective_names))
            for row in front:
                row["crowding_distance"] = crowding_by_candidate.get(row["candidate_id"])
            ordered_rows.extend(
                sorted(
                    front,
                    key=lambda item: (
                        item["pareto_front"],
                        -round(float(item["weighted_geometric_utility"] or 0.0) / active.utility_tie_tolerance),
                        -(float(item["crowding_distance"]) if item["crowding_distance"] not in (None, float("inf")) else 10**9),
                        -float(item["mandatory_coverage"]),
                        float(item["aggregate_disagreement"]),
                        str(item["candidate_id"]),
                    )
                )
            )
        for index, row in enumerate(ordered_rows, start=1):
            row["final_rank"] = index
        _assign_portfolio_positions(ordered_rows, active)

    return ranking_rows


def _assign_portfolio_positions(ordered_rows: list[dict[str, Any]], config: HybridParetoConfig) -> None:
    if not ordered_rows or config.recommendation_k <= 0:
        return
    similarity_map = build_pairwise_similarity_map(ordered_rows)
    selected: list[dict[str, Any]] = [ordered_rows[0]]
    ordered_rows[0]["portfolio_position"] = 1
    ordered_rows[0]["portfolio_score"] = float(ordered_rows[0].get("weighted_geometric_utility") or 0.0)

    while len(selected) < config.recommendation_k:
        selected_ids = {row["candidate_id"] for row in selected}
        candidates_by_front: dict[int, list[dict[str, Any]]] = {}
        for row in ordered_rows:
            if row["candidate_id"] in selected_ids:
                continue
            front = int(row.get("pareto_front") or 10**9)
            if any(
                similarity_map.get(tuple(sorted((row["candidate_id"], other["candidate_id"]))), 0.0)
                > config.portfolio_similarity_ceiling
                for other in selected
            ):
                continue
            distances = [
                1.0
                - similarity_map.get(tuple(sorted((row["candidate_id"], other["candidate_id"]))), 0.0)
                for other in selected
            ]
            minimum_distance = min(distances) if distances else 1.0
            row["portfolio_score"] = (
                config.portfolio_quality_weight
                * float(row.get("weighted_geometric_utility") or 0.0)
                + (1.0 - config.portfolio_quality_weight) * minimum_distance
            )
            candidates_by_front.setdefault(front, []).append(row)
        if not candidates_by_front:
            break
        front = min(candidates_by_front)
        winner = min(
            candidates_by_front[front],
            key=lambda row: (
                -round(float(row.get("portfolio_score") or 0.0) / config.utility_tie_tolerance),
                int(row.get("final_rank") or 10**9),
                str(row.get("candidate_id") or ""),
            ),
        )
        winner["portfolio_position"] = len(selected) + 1
        selected.append(winner)


def _candidate_diagnostics(candidate: dict[str, Any]) -> list[str]:
    diagnostics: list[str] = []
    for key in ("preselection_errors", "diagnostic_codes", "eligibility_failures"):
        values = candidate.get(key)
        if isinstance(values, str):
            values = [values]
        if isinstance(values, (list, tuple, set)):
            diagnostics.extend(str(value) for value in values if value)
    for key in ("preselection_status", "chemistry_status"):
        value = candidate.get(key)
        if value in {
            "no_eligible_candidates",
            "protected_scaffold_undefined",
            "chemistry_features_unavailable",
            "protected_replaceable_overlap",
        }:
            diagnostics.append(str(value))
    return list(dict.fromkeys(diagnostics))


def _build_weight_map(objective_names: list[str], config: HybridParetoConfig) -> dict[str, float]:
    toxicity_names = [name for name in objective_names if name.startswith("toxicity::")]
    weight_map: dict[str, float] = {}
    total_endpoint_priority = sum(config.endpoint_weights.get(name.split("::", 1)[1], 1.0) for name in toxicity_names) or 1.0
    for objective in toxicity_names:
        endpoint = objective.split("::", 1)[1]
        weight_map[objective] = (
            config.group_weights["toxicity_improvement"]
            * config.endpoint_weights.get(endpoint, 1.0)
            / total_endpoint_priority
        )
    if "efficacy_proxy" in objective_names:
        weight_map["efficacy_proxy"] = config.group_weights["efficacy_proxy"]
    if "developability" in objective_names:
        weight_map["developability"] = config.group_weights["developability"]
    if config.solubility_enabled:
        weight_map.update(
            solubility_effective_weights(
                config.group_weights["solubility"],
                absolute_fraction=config.solubility_absolute_fraction,
            )
        )
    total = sum(weight_map.values()) or 1.0
    return {name: weight / total for name, weight in weight_map.items()}


def _maybe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _finite_float(value: Any) -> float | None:
    parsed = _maybe_float(value)
    return parsed if parsed is not None and isfinite(parsed) else None
