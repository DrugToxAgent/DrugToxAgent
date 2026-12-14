"""Tests for the target-only fast path (``--target-only`` / ``toxicity.target_only``).

The fast path exists for bulk binary screening: predict only the requested
endpoints, accept a single voting tool, and skip every stage that cannot change
that per-endpoint call.
"""

from __future__ import annotations

import pytest

from agents.toxicity_agent import _derive_requested_endpoints
from tools.toxicity_tools import format_prediction_results
from utils.toxicity_summary import (
    FIXED_TOXICITY_ENDPOINTS,
    build_toxicity_summary,
)


def _pred(label: str, value: float) -> dict:
    return {"label": label, "value": value, "unit": "probability"}


def _tool(name: str, predictions: dict, status: str = "live") -> dict:
    return {"tool": name, "status": status, "endpoint_predictions": predictions}


def _results() -> list[dict]:
    return [
        _tool(
            "ADMETlab 3.0",
            {
                "hepatotoxicity": _pred("toxic", 0.72),
                "herg": _pred("toxic", 0.81),
                "ames": _pred("safe", 0.12),
            },
        ),
        _tool(
            "DeepToxLab",
            {
                "DILI": _pred("toxic", 0.66),
                "HERG_I": _pred("toxic", 0.90),
                "NR-ER": _pred("safe", 0.05),
            },
        ),
    ]


def _state(**overrides) -> dict:
    state = {
        "run_id": "target-only-test",
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "drug_name": "Acetaminophen",
        "target_endpoints": ["DILI"],
    }
    state.update(overrides)
    return state


class TestRequestedEndpoints:
    def test_default_pads_the_fixed_panel(self):
        requested = _derive_requested_endpoints(_state())
        for endpoint in FIXED_TOXICITY_ENDPOINTS:
            assert endpoint in requested
        assert "DILI" in requested

    def test_target_only_keeps_exactly_the_requested_endpoints(self):
        requested = _derive_requested_endpoints(_state(target_only=True))
        assert requested == ["DILI"]


class TestPanelAggregation:
    def test_fast_mode_accepts_a_single_voting_tool(self):
        predictions = [
            {
                "endpoint": "hepatotoxicity",
                "tool": "ADMETlab 3.0",
                "risk": "high",
                "score": 0.82,
                "confidence": 0.82,
                "details": {
                    "tool_status": "live",
                    "label": "toxic",
                    "value": 0.82,
                    "unit": "probability",
                },
            }
        ]
        summary = build_toxicity_summary(
            predictions,
            endpoints=("dili",),
            min_valid_tools=1,
        )
        assert summary["status"] == "complete"
        assert summary["endpoints"]["dili"]["endpoint_score"] == pytest.approx(0.82)


class TestFormatPredictionResults:
    def test_fast_mode_drops_unrequested_endpoints(self):
        fast = format_prediction_results(
            _results(),
            requested_endpoints=["DILI"],
            target_only=True,
        )
        assert fast["requested_endpoints"] == ["dili"]
        assert set(fast["aggregated_predictions"]) <= {"dili", "hepatotoxicity"}
        assert fast["toxicity_summary"]["fixed_endpoints"] == ["dili"]
        assert fast["toxicity_summary"]["status"] == "complete"

        binary = fast["target_predictions"]
        assert len(binary) == 1
        assert binary[0]["endpoint"] == "dili"
        assert binary[0]["prediction"] == "toxic"
        assert binary[0]["score"] == pytest.approx(0.69)
        assert binary[0]["tool_count"] == 2

    def test_fast_mode_single_tool_is_still_a_usable_binary_call(self):
        fast = format_prediction_results(
            [_results()[0]],
            requested_endpoints=["hERG"],
            target_only=True,
            binary_threshold=0.8,
        )
        assert fast["target_predictions"][0]["prediction"] == "toxic"
        assert fast["target_predictions"][0]["threshold"] == pytest.approx(0.8)

    def test_fast_mode_marks_missing_prediction_unknown(self):
        fast = format_prediction_results(
            [_tool("ProTox-3.0", {}, status="unavailable")],
            requested_endpoints=["DILI"],
            target_only=True,
        )
        record = fast["target_predictions"][0]
        assert record["status"] == "incomplete"
        assert record["prediction"] == "unknown"
        assert record["score"] is None

    def test_default_mode_is_unchanged(self):
        default = format_prediction_results(_results(), requested_endpoints=["DILI"])
        assert sorted(default["toxicity_summary"]["endpoints"]) == sorted(
            FIXED_TOXICITY_ENDPOINTS
        )
        # Two tools only cover DILI and hERG, so the remaining panel endpoints
        # stay incomplete: this is the behaviour the fast path opts out of.
        assert default["toxicity_summary"]["status"] == "incomplete"
        assert set(default["toxicity_summary"]["incomplete_endpoints"]) == {
            "ames",
            "carcinogenicity",
            "respiratory_toxicity",
        }
        assert default["target_predictions"] == []
        assert default["target_only"] is False


class TestGraphShape:
    def test_fast_graph_keeps_the_three_agents(self):
        pytest.importorskip("langgraph")
        from agents.graph import create_drugtox_graph

        graph = create_drugtox_graph(target_only=True)
        # The agentic branches stay: structure (light), literature, toxicity,
        # consensus (with the conflict debate and the literature vote).
        for node in ("structure_agent", "literature_agent", "toxicity_agent", "consensus_agent"):
            assert node in graph.nodes
        # The non-contributing tail is gone.
        for node in (
            "consensus_review",
            "prepare_admetopt_request",
            "run_admetopt_job",
            "finalize_run_audit",
        ):
            assert node not in graph.nodes

    def test_literature_opt_out_drops_only_the_literature_branch(self):
        pytest.importorskip("langgraph")
        from agents.graph import create_drugtox_graph

        graph = create_drugtox_graph(target_only=True, literature_enabled=False)
        assert "literature_agent" not in graph.nodes
        assert "structure_agent" in graph.nodes
        assert "toxicity_agent" in graph.nodes
        assert "consensus_agent" in graph.nodes

    def test_full_graph_keeps_the_parallel_branches(self):
        pytest.importorskip("langgraph")
        from agents.graph import create_drugtox_graph

        graph = create_drugtox_graph()
        assert "literature_agent" in graph.nodes
        assert "structure_agent" in graph.nodes
        assert "consensus_review" in graph.nodes


class TestLiteratureContribution:
    """The literature vote must survive the fast path."""

    def test_fused_score_overrides_the_tools_only_median(self):
        pytest.importorskip("yaml")
        from agents.consensus_agent import _enrich_target_predictions

        state = {
            "target_only": True,
            "config": {"toxicity": {"binary_threshold": 0.5}},
            "target_predictions": [
                {
                    "endpoint": "DILI",
                    "canonical_endpoint": "hepatotoxicity",
                    "status": "complete",
                    "prediction": "non-toxic",
                    "score": 0.20,
                    "threshold": 0.5,
                    "tool_votes": {"ADMETlab 3.0": 0.20},
                    "tool_count": 1,
                }
            ],
        }
        fused = {
            "hepatotoxicity": {
                "fused_score": 0.62,
                "strategy": "trimmed_mean_with_literature",
                "literature_vote": {"score": 0.8, "weight": 1.0, "tier": "quantitative"},
            }
        }
        record = _enrich_target_predictions(state, fused)[0]
        assert record["tool_score"] == pytest.approx(0.20)
        assert record["fused_score"] == pytest.approx(0.62)
        assert record["score"] == pytest.approx(0.62)
        assert record["prediction"] == "toxic"
        assert record["basis"] == "fused_tools_plus_literature"

    def test_without_fusion_the_record_stays_tools_only(self):
        pytest.importorskip("yaml")
        from agents.consensus_agent import _enrich_target_predictions

        state = {
            "target_only": True,
            "target_predictions": [
                {
                    "endpoint": "DILI",
                    "canonical_endpoint": "hepatotoxicity",
                    "prediction": "toxic",
                    "score": 0.7,
                }
            ],
        }
        record = _enrich_target_predictions(state, {})[0]
        assert record["basis"] == "tools_only"
        assert record["prediction"] == "toxic"
