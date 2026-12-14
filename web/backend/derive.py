"""Transform DrugToxState into UI-ready derived fields."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .render import (
    render_bioisostere_comparison,
    render_highlighted,
    render_molecule,
)


def _parse_iso(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp into a timezone-neutral UTC datetime."""
    if not ts:
        return None

    try:
        value = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def _build_timeline(agent_status: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build ordered timeline entries from agent status timestamps.

    Returns ``{"agent", "t0", "t1", "status"}`` entries where ``t0`` and
    ``t1`` are seconds relative to the earliest ``started_at`` timestamp.
    """
    if not isinstance(agent_status, dict):
        return []

    raw: list[tuple[str, datetime, datetime, str]] = []
    for agent, record in agent_status.items():
        if not isinstance(record, dict):
            continue
        started = _parse_iso(record.get("started_at"))
        completed = _parse_iso(record.get("completed_at"))
        if started is None or completed is None:
            continue
        raw.append((agent, started, completed, record.get("status", "unknown")))

    if not raw:
        return []

    t_min = min(started for _, started, _, _ in raw)
    entries = [
        {
            "agent": agent,
            "t0": round((started - t_min).total_seconds(), 3),
            "t1": round((completed - t_min).total_seconds(), 3),
            "status": status,
        }
        for agent, started, completed, status in raw
    ]
    return sorted(entries, key=lambda item: (item["t0"], item["agent"]))


def _scale_metric(value: Any) -> float | int:
    """Expose 0-1 consensus metrics on the web matrix's 0-10-ish scale."""
    if not isinstance(value, (int, float)):
        return 0
    if 0 <= value <= 1:
        scaled = round(float(value) * 10, 2)
        return int(scaled) if scaled.is_integer() else scaled
    return value


def _cell_score(scores: dict[str, Any]) -> float:
    """Return an advocate score, computing it from ASM components if needed."""
    score = scores.get("score")
    if isinstance(score, (int, float)):
        return float(score)

    ev = scores.get("evidence_quality")
    sp = scores.get("specificity")
    cv = scores.get("convergence")
    components = [v for v in (ev, sp, cv) if isinstance(v, (int, float))]
    if not components:
        return 0.0
    return round(float(ev or 0) * 0.4 + float(sp or 0) * 0.3 + float(cv or 0) * 0.3, 3)


def _build_debate_matrix(arbitration_result: dict[str, Any] | None) -> dict[str, Any]:
    """Extract the debate matrix from arbitration endpoint assessments.

    The real consensus output stores advocate metrics at
    ``endpoint_assessments[endpoint].argument_strength``. ``advocate_scores``
    is also accepted for compatibility with the original web plan draft.
    """
    empty = {"endpoints": [], "advocates": [], "cells": {}}
    if not isinstance(arbitration_result, dict):
        return empty

    endpoint_assessments = arbitration_result.get("endpoint_assessments") or {}
    if not isinstance(endpoint_assessments, dict):
        return empty

    cells: dict[str, dict[str, dict[str, Any]]] = {}
    advocates: set[str] = set()
    endpoints: list[str] = []

    for endpoint, assessment in endpoint_assessments.items():
        if not isinstance(assessment, dict):
            continue
        advocate_scores = (
            assessment.get("argument_strength")
            or assessment.get("advocate_scores")
            or {}
        )
        if not isinstance(advocate_scores, dict):
            advocate_scores = {}

        endpoints.append(endpoint)
        cells[endpoint] = {}
        for advocate, scores in advocate_scores.items():
            if not isinstance(scores, dict):
                continue
            cells[endpoint][advocate] = {
                "score": _cell_score(scores),
                "ev": _scale_metric(scores.get("evidence_quality")),
                "sp": _scale_metric(scores.get("specificity")),
                "cv": _scale_metric(scores.get("convergence")),
            }
            advocates.add(advocate)

    return {
        "endpoints": endpoints,
        "advocates": sorted(advocates),
        "cells": cells,
    }


def _ruling_to_verdict(ruling: str) -> str:
    if ruling == "high_risk":
        return "toxic"
    if ruling == "moderate_risk":
        return "requires_modification"
    if ruling == "low_risk":
        return "non-toxic"
    return ruling or "unknown"


def _build_conflict_narratives(arbitration_result: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Build human-readable conflict narrative records from arbitration data."""
    if not isinstance(arbitration_result, dict):
        return []

    conflicts = arbitration_result.get("conflicts") or []
    endpoint_assessments = arbitration_result.get("endpoint_assessments") or {}
    if not isinstance(conflicts, list):
        return []
    if not isinstance(endpoint_assessments, dict):
        endpoint_assessments = {}

    narratives: list[dict[str, Any]] = []
    for conflict in conflicts:
        if not isinstance(conflict, dict):
            continue
        sources = conflict.get("sources") or []
        if not isinstance(sources, list):
            sources = []

        endpoint = conflict.get("endpoint", "unknown")
        assessment = endpoint_assessments.get(endpoint) or {}
        if not isinstance(assessment, dict):
            assessment = {}

        ruling = conflict.get("resolution") or _ruling_to_verdict(assessment.get("ruling", ""))
        rationale = assessment.get("rationale") or conflict.get("resolved_by", "")

        narratives.append(
            {
                "endpoint": endpoint,
                "advocates": {
                    "for": sources[:1],
                    "against": sources[1:],
                },
                "summary": conflict.get("summary", ""),
                "ruling": ruling,
                "rationale": rationale,
            }
        )

    return narratives


def _fetch_debates_from_blackboard(run_id: str) -> list[dict[str, Any]]:
    """Fetch the latest TOPIC_DEBATES payload for a run from the blackboard."""
    if not run_id:
        return []

    from utils.blackboard import TOPIC_DEBATES, query

    entries = query(TOPIC_DEBATES, run_id=run_id)
    if not entries:
        return []

    for entry in reversed(entries):
        if not isinstance(entry, dict):
            continue
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else entry
        debates = payload.get("debates")
        if isinstance(debates, list):
            return debates
    return []


def _toxicophore_atom_indices(state: dict[str, Any]) -> list[int]:
    structure_features = state.get("structure_features") or {}
    toxicophores = structure_features.get("toxicophores") or []

    atom_indices: list[int] = []
    if not isinstance(toxicophores, list):
        return atom_indices
    for toxicophore in toxicophores:
        if not isinstance(toxicophore, dict):
            continue
        for index in toxicophore.get("atom_indices") or []:
            if isinstance(index, int):
                atom_indices.append(index)
    return sorted(set(atom_indices))


def derive_case(case_meta: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Generate all derived fields for a baked case JSON artifact."""
    del case_meta  # Reserved for future meta-dependent derived fields.

    smiles = state.get("smiles", "")
    molecule_svg_original = ""
    molecule_svg_highlighted = ""
    if smiles:
        molecule_svg_original = render_molecule(smiles)
        molecule_svg_highlighted = render_highlighted(smiles, _toxicophore_atom_indices(state))

    bioisostere_svgs: list[str] = []
    suggestions = state.get("bioisostere_suggestions") or []
    if isinstance(suggestions, list):
        for suggestion in suggestions:
            if not isinstance(suggestion, dict):
                continue
            try:
                bioisostere_svgs.append(
                    render_bioisostere_comparison(
                        suggestion.get("original_smiles") or smiles,
                        suggestion.get("replacement_smiles", ""),
                    )
                )
            except ValueError:
                continue

    arbitration = state.get("arbitration_result")
    ranking_rows = state.get("candidate_ranking_results") or []
    solubility_audit = state.get("solubility_audit")
    ranking_contract = state.get("detox_ranking_audit")
    detox_ranking = {
        "solubility": solubility_audit if isinstance(solubility_audit, dict) else None,
        "contract": ranking_contract if isinstance(ranking_contract, dict) else {},
        "ranked": [
            {
                "candidate_id": row.get("candidate_id"),
                "pareto_front": row.get("pareto_front"),
                "utility": row.get("weighted_geometric_utility"),
                "crowding_distance": row.get("crowding_distance"),
                "final_rank": row.get("final_rank"),
                "portfolio_position": row.get("portfolio_position"),
                "portfolio_score": row.get("portfolio_score"),
                "constraint_violations": list(row.get("constraint_violations", []) or []),
                "decision_status": row.get("decision_status"),
                "solubility": row.get("solubility"),
                "utility_weights": dict(row.get("utility_weights", {}) or {}),
                "log_utility_contributions": dict(
                    row.get("log_utility_contributions", {}) or {}
                ),
                "pareto_objective_names": list(row.get("pareto_objective_names", []) or []),
                "utility_objective_names": list(row.get("utility_objective_names", []) or []),
                "chemistry_audit": dict(row.get("chemistry_audit", {}) or {}),
                "raw_objectives": dict(row.get("raw_objectives", {}) or {}),
                "robust_objectives": dict(row.get("robust_objectives", {}) or {}),
                "objective_uncertainty": dict(row.get("objective_uncertainty", {}) or {}),
                "desirabilities": dict(row.get("desirabilities", {}) or {}),
                "endpoint_evidence": dict(row.get("endpoint_evidence", {}) or {}),
            }
            for row in ranking_rows
            if isinstance(row, dict)
        ],
        "preselection_roster": [
            dict(row)
            for row in (state.get("optimization_candidates") or [])
            if isinstance(row, dict)
        ],
        "evaluation_cohort_candidate_ids": [
            str(row.get("candidate_id"))
            for row in (state.get("candidate_evaluation_cohort") or [])
            if isinstance(row, dict) and row.get("candidate_id")
        ],
    }
    return {
        "molecule_svg_original": molecule_svg_original,
        "molecule_svg_highlighted": molecule_svg_highlighted,
        "bioisostere_svgs": bioisostere_svgs,
        "timeline": _build_timeline(state.get("agent_status") or {}),
        "debate_matrix": _build_debate_matrix(arbitration),
        "conflict_narratives": _build_conflict_narratives(arbitration),
        "multi_round_steps": _fetch_debates_from_blackboard(state.get("run_id", "")),
        "detox_ranking": detox_ranking,
    }
