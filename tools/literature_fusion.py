from __future__ import annotations
"""
Literature evidence fusion: turn extracted literature evidence into a
"virtual tool" vote that joins the per-endpoint score pool.

Design contract (configs/literature_fusion_policy.yaml):
  - LLM extracts evidence records; scoring is a deterministic lookup into
    configs/literature_fusion_policy.yaml — the model never assigns scores.
  - Literature votes are bounded: clamped into [pool_min - slack, pool_max + slack].
  - Votes never count toward tool_count.
  - Votes are exempt from outlier removal (policy flag, enforced downstream).

Aggregation entry point:
    fuse_endpoint_scores(tool_scores, evidence_records) -> dict
"""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = _PROJECT_ROOT / "configs" / "literature_fusion_policy.yaml"

QUANTITATIVE_TIERS = frozenset({"in_vivo_quantitative", "clinical_signal", "in_vitro_quantitative"})

_policy_cache: dict[str, Any] | None = None


def load_policy() -> dict[str, Any]:
    global _policy_cache
    if _policy_cache is None:
        with open(POLICY_PATH, encoding="utf-8") as fh:
            _policy_cache = yaml.safe_load(fh)
    return _policy_cache


def policy_identity() -> dict[str, Any]:
    """Return the policy id and content hash for audit trails."""
    raw = POLICY_PATH.read_bytes()
    return {
        "policy_id": load_policy().get("policy_id", ""),
        "policy_sha256": hashlib.sha256(raw).hexdigest(),
        "policy_path": str(POLICY_PATH),
    }


def _evidence_tier(record: dict[str, Any]) -> str:
    """Map a raw evidence record to a policy tier string."""
    evidence_type = str(record.get("evidence_type") or record.get("type") or "").strip().lower()
    has_value = isinstance(record.get("value"), (int, float)) and not isinstance(record.get("value"), bool)

    if evidence_type in {"in_vivo", "animal", "in_vivo_quantitative", "ld50", "noael"}:
        return "in_vivo_quantitative" if has_value else "mention_only"
    if evidence_type in {"clinical", "clinical_signal", "post_market", "withdrawal", "case_report"}:
        return "clinical_signal"
    if evidence_type in {"in_vitro", "ic50", "ec50", "ki", "in_vitro_quantitative"} and has_value:
        return "in_vitro_quantitative"
    if record.get("negated") or evidence_type in {"negative", "no_evidence"}:
        return "negative"
    return "mention_only"


def _vote_weight(tier: str, records_of_tier: int, policy: dict[str, Any]) -> float:
    weights = policy.get("vote_weights", {})
    if tier == "negative":
        return float(weights.get("negative_evidence", 0.5))
    if tier == "mention_only":
        return float(weights.get("mention_only", 0.5))
    # Quantitative tiers carry full weight: a measured value is at least as
    # informative as any single tool prediction. Cross-record direction
    # disagreement is the thing that would justify down-weighting, and that
    # is surfaced by the caller via tier_counts on conflicting records.
    return float(weights.get("quantitative_evidence", 1.0))


def _tier_score(tier: str, policy: dict[str, Any]) -> float:
    tiers = policy.get("evidence_tier_scores", {})
    if tier == "negative":
        return float(tiers.get("negative_evidence_score", 0.15))
    return float(tiers.get(tier, tiers.get("mention_only", 0.5)))


def _clamp_to_pool(score: float, tool_scores: list[float], policy: dict[str, Any], tier: str) -> tuple[float, bool]:
    """Clamp the literature vote into the pool bounds.

    mention/negative votes are bounded on both sides. Quantitative/clinical
    votes are bounded on the lower side only: they may exceed the pool maximum
    (rescue clause) because literature exists precisely to catch toxicity the
    tools miss; the consensus debate gates rescues downstream.
    """
    if not tool_scores:
        return score, False
    slack = float(policy.get("pool_bounds_slack", 0.15))
    low = min(tool_scores) - slack
    if tier in QUANTITATIVE_TIERS and not policy.get("quant_tier_upper_clamp", True):
        high = float("inf")
    else:
        high = max(tool_scores) + slack
    clamped = min(max(score, low), high)
    was_clamped = not math.isclose(clamped, score, rel_tol=0.0, abs_tol=1e-9)
    return clamped, was_clamped


def _tool_consensus(tool_scores: list[float]) -> float:
    """Return tool-panel agreement in [0, 1].

    1.0 = all tools report the identical score; 0.0 = maximal spread
    (range 2.0 across the normalized 0-1 scale).
    """
    if len(tool_scores) < 2:
        return 1.0
    return max(0.0, 1.0 - (max(tool_scores) - min(tool_scores)) / 2.0)


def _dilution_multiplier(tool_scores: list[float], policy: dict[str, Any]) -> float:
    """Scale the literature vote down when the tool panel strongly agrees.

    Prevents one side record from diluting a confident panel: consensus
    >= full_vote_below_consensus starts scaling, reaching min_vote_multiplier
    at consensus == 1.0 (linear between the anchors).
    """
    guard = policy.get("tool_consensus_dilution") or {}
    if not guard.get("enabled", False):
        return 1.0
    if not tool_scores:
        return 1.0
    consensus = _tool_consensus(tool_scores)
    anchor_full = float(guard.get("full_vote_below_consensus", 0.9))
    if consensus < anchor_full:
        return 1.0
    min_mult = float(guard.get("min_vote_multiplier", 0.25))
    span = 1.0 - anchor_full
    if span <= 0:
        return min_mult
    fraction = (consensus - anchor_full) / span
    return 1.0 - fraction * (1.0 - min_mult)


def literature_virtual_prediction(
    tool_scores: list[float],
    evidence_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Collapse evidence records into ONE pool vote (or None if no usable evidence).

    Quantitative evidence votes directly via its tier score; mention-only and
    negative records combine into a weighted direction signal. The final score
    is clamped to the tool-score pool bounds, and the vote weight is scaled
    down when the tool panel strongly agrees (dilution guard).
    """
    policy = load_policy()
    if not evidence_records:
        return None

    tiers: list[tuple[str, dict[str, Any]]] = []
    for record in evidence_records:
        if not isinstance(record, dict):
            continue
        tier = _evidence_tier(record)
        if tier:
            tiers.append((tier, record))

    if not tiers:
        return None

    tier_counts: dict[str, int] = {}
    for tier, _ in tiers:
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    weighted_sum = 0.0
    total_weight = 0.0
    strongest_quant: tuple[float, str] | None = None
    for tier, _record in tiers:
        weight = _vote_weight(tier, tier_counts.get(tier, 0), policy)
        score = _tier_score(tier, policy)
        weighted_sum += score * weight
        total_weight += weight
        if tier in QUANTITATIVE_TIERS and (strongest_quant is None or weight > strongest_quant[0]):
            strongest_quant = (weight, tier)

    if total_weight <= 0:
        return None
    # Dilution does NOT change the vote's representative score (raw_score is
    # the tier-weighted mean); it scales the vote's WEIGHT in the downstream
    # fusion pool (see fuse_endpoint_scores).
    vote_multiplier = _dilution_multiplier(tool_scores, policy)
    raw_score = weighted_sum / total_weight
    clamp_tier = strongest_quant[1] if strongest_quant is not None else (
        "mention_only" if any(t == "mention_only" for t, _ in tiers) else "negative"
    )
    final_score, was_clamped = _clamp_to_pool(raw_score, tool_scores, policy, clamp_tier)

    # Deduce a per-source direction label for reporting parity with real tools.
    if strongest_quant is not None:
        dominant_tier = strongest_quant[1]
    else:
        dominant_tier = "mention_only" if any(t == "mention_only" for t, _ in tiers) else "negative"

    thresholds = policy.get("label_thresholds", {})
    if final_score >= float(thresholds.get("high", 0.5)):
        risk = "high"
    elif final_score >= float(thresholds.get("moderate", 0.3)):
        risk = "moderate"
    else:
        risk = "low"

    return {
        "tool": "Literature",
        "score": round(final_score, 4),
        "risk": risk,
        "dominant_tier": dominant_tier,
        "tier_counts": tier_counts,
        "raw_score": round(raw_score, 4),
        "clamped": was_clamped,
        "n_records": len(tiers),
        "tool_consensus": round(_tool_consensus(tool_scores), 4),
        "vote_multiplier": round(vote_multiplier, 4),
    }


def fuse_endpoint_scores(
    tool_scores: list[float],
    evidence_records: list[dict[str, Any]],
    strategies: list[str] | None = None,
) -> dict[str, Any]:
    """Fuse tool scores with the literature virtual vote.

    Returns all candidate aggregations plus the default selection, so a
    downstream judge can *choose* a strategy without generating numbers.

    tools_only strategies ignore the literature vote (ablation path);
    with_literature strategies include it. Every value is auditable.
    """
    strategies = strategies or [
        "plain_mean",
        "trimmed_mean",
        "median",
        "reliability_weighted_mean",
        "upper_half_mean",
        "lower_half_mean",
    ]
    policy = load_policy()
    lit = literature_virtual_prediction(tool_scores, evidence_records)

    # Effective literature vote weight = base vote weight (quant 1.0 /
    # mention 0.5) scaled by the tool-consensus dilution multiplier.
    if lit is not None:
        base_weight = float(policy.get("vote_weights", {}).get(
            "mention_only" if lit["dominant_tier"] == "mention_only" else "quantitative_evidence", 1.0))
        lit_weight = base_weight * float(lit.get("vote_multiplier", 1.0))
    else:
        lit_weight = 0.0

    candidates: dict[str, Any] = {}

    def _register(name: str, values: list[float], include_lit: bool) -> None:
        if not values:
            return
        ordered = sorted(values)
        n = len(ordered)
        upper_slice = ordered[n // 2 :] if n >= 2 else ordered
        lower_slice = ordered[: (n + 1) // 2] if n >= 2 else ordered
        if include_lit and lit is not None and lit_weight > 0:
            # Literature vote enters as a weighted vote (not a full extra
            # observation) so the dilution guard scales its influence.
            if name == "median":
                # Weighted median across tools (weight 1.0) + the literature vote.
                pairs = [(v, 1.0) for v in ordered] + [(lit["score"], lit_weight)]
                pairs.sort(key=lambda x: x[0])
                total_w = sum(w for _, w in pairs)
                acc = 0.0
                fused = pairs[-1][0]
                for v, w in pairs:
                    acc += w
                    if acc >= total_w / 2:
                        fused = v
                        break
            elif name == "trimmed_mean":
                # Trim from the tools-only pool, then add the weighted vote.
                trimmed = ordered[1:-1] if n >= 3 else ordered
                fused = (sum(trimmed) + lit["score"] * lit_weight) / (len(trimmed) + lit_weight)
            elif name == "upper_half_mean":
                fused = (sum(upper_slice) + lit["score"] * lit_weight) / (len(upper_slice) + lit_weight)
            elif name == "lower_half_mean":
                fused = (sum(lower_slice) + lit["score"] * lit_weight) / (len(lower_slice) + lit_weight)
            else:  # plain_mean, reliability_weighted_mean
                fused = (sum(ordered) + lit["score"] * lit_weight) / (len(ordered) + lit_weight)
        else:
            if name == "plain_mean":
                fused = sum(ordered) / n
            elif name == "median":
                mid = n // 2
                fused = ordered[mid] if n % 2 else (ordered[mid - 1] + ordered[mid]) / 2
            elif name == "trimmed_mean":
                trimmed = ordered[1:-1] if n >= 3 else ordered
                fused = sum(trimmed) / len(trimmed)
            elif name == "reliability_weighted_mean":
                fused = sum(ordered) / len(ordered)
            elif name == "upper_half_mean":
                fused = sum(upper_slice) / len(upper_slice)
            elif name == "lower_half_mean":
                fused = sum(lower_slice) / len(lower_slice)
            else:
                raise ValueError(f"unknown strategy: {name}")
        candidates[f"{name}{'_with_literature' if include_lit else '_tools_only'}"] = round(fused, 4)

    for strategy in strategies:
        _register(strategy, list(tool_scores), include_lit=False)
        if lit is not None:
            # Pass tool scores only — the include_lit branch adds the vote
            # itself with its effective weight (never double-count it).
            _register(strategy, list(tool_scores), include_lit=True)

    default_key = None
    if lit is not None:
        default_key = f"{strategies[0]}_with_literature"
    elif f"{strategies[0]}_tools_only" in candidates:
        default_key = f"{strategies[0]}_tools_only"
    if default_key is None and candidates:
        default_key = sorted(candidates)[0]

    return {
        "policy": policy_identity(),
        "tool_scores": [round(v, 4) for v in tool_scores],
        "literature_vote": lit,
        "candidates": candidates,
        "default": default_key,
        "default_score": candidates.get(default_key),
        "outlier_removal_exempt": bool(policy.get("outlier_removal_exempt", True)),
    }
