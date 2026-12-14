"""Offline policy sweep over the cached validation data (no API calls).

Sweeps two policy knobs against the 12-compound DILIrank set:
  - vote multiplier (0.5 / 1.0 / 2.0)
  - pool-bound slack for quantitative/clinical tiers (0.15 / 0.30 / unbounded)

Reports AUROC, accuracy@0.5, and direction agreement per combination.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT = PROJECT_ROOT / "data" / "analysis" / "literature_fusion_validation.json"

TIER_SCORES = {
    "in_vivo_quantitative": 0.85,
    "clinical_signal": 0.80,
    "in_vitro_quantitative": 0.65,
    "mention_only": 0.50,
    "negative": 0.15,
}
BASE_VOTE = {"quant": 1.0, "mention_only": 0.5, "negative": 0.5}


def clamp(score: float, pool: list[float], slack: float) -> float:
    if not pool:
        return score
    return min(max(score, min(pool) - slack), max(pool) + slack)


def main() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    rows = [r for r in data["per_compound"] if r["tools"]]
    labels = [r["label"] for r in rows]
    tool_matrix = [list(r["tools"].values()) for r in rows]
    lit_tiers = [r["lit_tier"] for r in rows]

    def auroc(scores, labs):
        pairs = sorted(zip(scores, labs))
        pos = sum(labs)
        neg = len(labs) - pos
        if pos == 0 or neg == 0:
            return float("nan")
        rank_sum = sum(i + 1 for i, (_, l) in enumerate(pairs) if l == 1)
        return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)

    def acc(scores, labs, th=0.5):
        return sum(1 for s, l in zip(scores, labs) if (1 if s >= th else 0) == l) / len(labs)

    results = []
    for mult in (0.5, 1.0, 2.0):
        for slack in (0.15, 0.30, 0.50):
            fused, direction_ok = [], 0
            for tools, tier, label in zip(tool_matrix, lit_tiers, labels):
                base = sum(tools) / len(tools)
                if tier is None:
                    fused.append(base)
                    direction_ok += 1  # unchanged
                    continue
                vote = BASE_VOTE["mention_only"] if tier == "mention_only" else BASE_VOTE["negative"] if tier == "negative" else BASE_VOTE["quant"]
                vote *= mult
                lit_raw = TIER_SCORES[tier]
                # Proposed policy: quantitative/clinical tiers may exceed the
                # pool upper bound by up to `slack_rescue` (rescue clause);
                # mention/negative stay strictly bounded.
                if tier in ("in_vivo_quantitative", "clinical_signal", "in_vitro_quantitative"):
                    lit = clamp(lit_raw, tools, slack)
                else:
                    lit = clamp(lit_raw, tools, 0.15)
                score = (sum(tools) + lit * vote) / (len(tools) + vote)
                fused.append(score)
                moved = score - base
                if (moved > 1e-9 and label == 1) or (moved < -1e-9 and label == 0) or abs(moved) <= 1e-9:
                    direction_ok += 1
            results.append({
                "mult": mult, "slack": slack,
                "auroc": round(auroc(fused, labels), 4),
                "acc@0.5": round(acc(fused, labels), 4),
                "direction": f"{direction_ok}/{len(rows)}",
            })

    # Baseline for reference
    base_scores = [sum(t) / len(t) for t in tool_matrix]
    print(json.dumps({
        "baseline": {"auroc": round(auroc(base_scores, labels), 4), "acc@0.5": round(acc(base_scores, labels), 4)},
        "sweep": results,
    }, indent=2))


if __name__ == "__main__":
    main()
