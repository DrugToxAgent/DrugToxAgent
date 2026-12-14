"""Offline tests for tools/literature_fusion.py — no network, no LLM."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.literature_fusion import (  # noqa: E402
    fuse_endpoint_scores,
    literature_virtual_prediction,
    policy_identity,
)


def test_policy_loads():
    ident = policy_identity()
    assert ident["policy_id"] == "literature-fusion-v1.2"
    assert len(ident["policy_sha256"]) == 64


def test_no_evidence_means_no_vote():
    assert literature_virtual_prediction([0.4, 0.6], []) is None
    result = fuse_endpoint_scores([0.4, 0.6], [])
    # Without literature, fused score must equal plain mean (no noise introduced)
    assert result["literature_vote"] is None
    assert result["default_score"] == 0.5


def test_in_vivo_quantitative_full_vote():
    records = [{"evidence_type": "in_vivo", "value": 130.0, "unit": "mg/kg", "pmid": "123"}]
    vote = literature_virtual_prediction([0.2, 0.3], records)
    assert vote is not None
    # quantitative tier: lower bound only — raw 0.85 survives above pool max
    assert not vote["clamped"]
    assert abs(vote["score"] - 0.85) < 1e-6
    assert vote["raw_score"] == 0.85
    assert vote["dominant_tier"] == "in_vivo_quantitative"
    assert vote["risk"] == "high"
    # Lower bound still applies: raw 0.85, pool floor 0.05 → unchanged (above it)
    vote3 = literature_virtual_prediction([0.99, 1.0], records)
    assert vote3 is not None
    # pool floor 0.84 < 0.85 → survives
    assert not vote3["clamped"]


def test_mention_only_half_vote_pulls_moderately():
    records = [{"evidence_type": "mention", "pmid": "456"}]
    vote = literature_virtual_prediction([0.1, 0.2], records)
    assert vote is not None
    assert abs(vote["raw_score"] - 0.5) < 1e-6  # raw tier score before bounding
    # clamped into [min-0.15, max+0.15] = [0.0, 0.35]
    assert vote["clamped"]
    assert abs(vote["score"] - 0.35) < 1e-6
    assert vote["dominant_tier"] == "mention_only"
    assert vote["risk"] == "moderate"
    # Within bounds: mention vote survives unclamped
    vote2 = literature_virtual_prediction([0.6, 0.8], records)
    assert vote2 is not None
    assert not vote2["clamped"]
    assert abs(vote2["score"] - 0.5) < 1e-6


def test_negative_evidence_counters():
    records = [{"evidence_type": "negative", "negated": True, "pmid": "789"}]
    vote = literature_virtual_prediction([0.4, 0.6], records)
    assert vote is not None
    # raw 0.15 clamped up to pool_min - slack = 0.25
    assert abs(vote["score"] - 0.25) < 1e-6
    assert vote["clamped"]
    assert vote["dominant_tier"] == "negative"


def test_bounding_prevents_outlier_vote():
    # Mention-only vote stays double-bounded: raw 0.5, pool [0.05, 0.10]
    # → clamp to max + slack = 0.25 (protects against unit misreads).
    records = [{"evidence_type": "mention"}]
    vote = literature_virtual_prediction([0.05, 0.10], records)
    assert vote is not None
    assert vote["clamped"]
    assert abs(vote["score"] - 0.25) < 1e-6
    # Quantitative votes keep the rescue path (lower bound only).
    quant = literature_virtual_prediction([0.05, 0.10], [{"evidence_type": "in_vivo", "value": 130.0}])
    assert quant is not None
    assert abs(quant["score"] - 0.85) < 1e-6


def test_fusion_changes_mean_only_with_literature():
    records = [{"evidence_type": "clinical", "pmid": "1"}]
    tools = [0.2, 0.3, 0.4]
    fused = fuse_endpoint_scores(tools, records)
    assert fused["default"].endswith("_with_literature")
    lit = fused["literature_vote"]["score"]
    expected = (sum(tools) + lit) / (len(tools) + 1)
    assert abs(fused["default_score"] - expected) < 1e-3
    # tools_only path equals plain mean
    assert abs(fused["candidates"]["plain_mean_tools_only"] - 0.3) < 1e-6


def test_all_strategies_present():
    records = [{"evidence_type": "in_vivo", "value": 50.0}]
    fused = fuse_endpoint_scores([0.1, 0.9], records)
    for name in ("plain_mean", "trimmed_mean", "median", "reliability_weighted_mean"):
        assert f"{name}_tools_only" in fused["candidates"]
        assert f"{name}_with_literature" in fused["candidates"]


def test_policy_hash_changes_on_edit(tmp_path=None):
    ident = policy_identity()
    raw = Path("configs/literature_fusion_policy.yaml").read_bytes()
    assert ident["policy_sha256"] == __import__("hashlib").sha256(raw).hexdigest()


def test_dilution_guard_scales_vote_on_unanimous_pool():
    # Unanimous high pool (consensus 0.99) + clinical 0.80: vote weight
    # scales to ~0.325, so the fused score stays near the tool panel.
    records = [{"evidence_type": "clinical", "pmid": "1"}]
    fused = fuse_endpoint_scores([0.92, 0.94], records)
    lit = fused["literature_vote"]
    assert lit["tool_consensus"] >= 0.9
    assert lit["vote_multiplier"] < 0.5
    tools_mean = 0.93
    assert abs(fused["candidates"]["plain_mean_tools_only"] - tools_mean) < 1e-6
    # diluted pull: much smaller than a full-vote pull would be
    fused_full = fuse_endpoint_scores([0.2, 0.9], records)  # consensus 0.65 -> full vote
    pull_diluted = abs(fused["default_score"] - tools_mean)
    pull_full = abs(fused_full["default_score"] - 0.55)
    assert pull_diluted < pull_full


def test_dilution_guard_full_vote_below_threshold():
    # Divided pool (consensus 0.65 < 0.9): literature vote keeps full weight.
    records = [{"evidence_type": "clinical", "pmid": "1"}]
    fused = fuse_endpoint_scores([0.2, 0.9], records)
    assert fused["literature_vote"]["vote_multiplier"] == 1.0
    # (0.2+0.9+0.8)/(2+1)
    assert abs(fused["default_score"] - 0.6333) < 1e-3


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print("ALL PASS" if failures == 0 else f"{failures} FAILURES")
    sys.exit(1 if failures else 0)
