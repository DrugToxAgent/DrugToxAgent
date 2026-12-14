"""Integration tests: literature fusion wired into the pipeline.

Covers:
  - agents.literature_agent.extract_quantitative_toxicity_evidence (mocked LLM)
  - agents.consensus_agent._fuse_predictions (default + judge-selected strategy)
  - agents.consensus_agent.consensus_agent_node writes
    consensus_adjusted_predictions into the state update
  - ablation switches LITERATURE_FUSION_DISABLED / CONSENSUS_FUSION_DISABLED
"""

import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agents.consensus_agent as consensus_module
from agents.consensus_agent import (
    _fuse_predictions,
    _run_strategy_selection,
    consensus_agent_node,
)
from agents.literature_agent import (
    extract_quantitative_toxicity_evidence,
)


def _llm_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.content = content
    return resp


class TestExtractQuantitativeEvidence(unittest.TestCase):
    """extract_quantitative_toxicity_evidence: LLM extracts, code validates."""

    @patch("agents.literature_agent.get_llm_client")
    def test_parses_records_and_normalizes_types(self, mock_get_client):
        mock_get_client.return_value.chat.return_value = _llm_response(
            '[{"endpoint": "hERG", "evidence_type": "in_vitro", "value": 2.5, '
            '"unit": "uM", "negated": false, "pmid": 12345, "quote": "IC50 2.5 uM"}, '
            '{"endpoint": "", "evidence_type": "mention"}, '  # dropped: no endpoint
            '{"endpoint": "DILI", "evidence_type": "bogus_type", "value": null, '
            '"negated": true, "quote": "hepatotoxicity observed"}]'  # type coerced
        )
        records = extract_quantitative_toxicity_evidence(["text one", "text two"], "DrugX")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["endpoint"], "hERG")
        self.assertEqual(records[0]["evidence_type"], "in_vitro")
        self.assertEqual(records[0]["pmid"], "12345")
        # bogus type + negated -> negative
        self.assertEqual(records[1]["evidence_type"], "negative")
        self.assertIsNone(records[1]["value"])

    @patch("agents.literature_agent.get_llm_client")
    def test_dedupes_identical_records(self, mock_get_client):
        record_json = '[{"endpoint": "hERG", "evidence_type": "in_vitro", "value": 2.5}]'
        mock_get_client.return_value.chat.return_value = _llm_response(record_json)
        records = extract_quantitative_toxicity_evidence(["a", "b"], "DrugX")
        self.assertEqual(len(records), 1)

    @patch("agents.literature_agent.get_llm_client")
    def test_returns_empty_on_llm_failure(self, mock_get_client):
        mock_get_client.return_value.chat.side_effect = Exception("API down")
        self.assertEqual(extract_quantitative_toxicity_evidence(["text"], "DrugX"), [])

    def test_returns_empty_without_texts(self):
        self.assertEqual(extract_quantitative_toxicity_evidence([], "DrugX"), [])


class TestFusePredictions(unittest.TestCase):
    """_fuse_predictions: tools + literature vote -> consensus_adjusted_predictions."""

    def _make_state(self):
        return {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.35, "tool_count": 2, "predictions": [
                    {"tool": "ADMETlab 3.0", "score": 0.30, "details": {"tool_status": "ok"}},
                    {"tool": "ProTox-3.0", "score": 0.40, "details": {"tool_status": "ok"}},
                ]},
            },
            "literature_quantitative_evidence": [
                {"endpoint": "hERG", "evidence_type": "in_vitro", "value": 2.5, "pmid": "999"},
            ],
        }

    def test_default_fusion_includes_literature_vote(self):
        fused = _fuse_predictions(self._make_state(), [], None)
        entry = fused["hERG"]
        # Pool consensus 0.95 dilutes the 0.65 in_vitro vote to 0.625 weight:
        # (0.70 + 0.65*0.625) / (2 + 0.625)
        self.assertAlmostEqual(entry["fused_score"], 0.4214, places=3)
        self.assertEqual(entry["strategy"], "plain_mean_with_literature")
        self.assertEqual(entry["selected_by"], "default")
        self.assertIsNotNone(entry["literature_vote"])
        self.assertEqual(entry["raw_mean_score"], 0.35)

    def test_no_literature_records_falls_back_to_tools_only(self):
        state = self._make_state()
        state["literature_quantitative_evidence"] = []
        fused = _fuse_predictions(state, [], None)
        entry = fused["hERG"]
        self.assertEqual(entry["strategy"], "plain_mean_tools_only")
        self.assertAlmostEqual(entry["fused_score"], 0.35, places=6)
        self.assertIsNone(entry["literature_vote"])

    def test_literature_records_tagged_other_endpoint_do_not_vote(self):
        state = self._make_state()
        state["literature_quantitative_evidence"] = [
            {"endpoint": "Ames", "evidence_type": "in_vivo", "value": 100.0},
        ]
        fused = _fuse_predictions(state, [], None)
        self.assertAlmostEqual(fused["hERG"]["fused_score"], 0.35, places=6)

    def test_untagged_records_never_vote(self):
        state = self._make_state()
        state["literature_quantitative_evidence"] = [
            {"evidence_type": "in_vivo", "value": 100.0},  # no endpoint key
        ]
        fused = _fuse_predictions(state, [], None)
        self.assertAlmostEqual(fused["hERG"]["fused_score"], 0.35, places=6)

    def test_consensus_fusion_disabled_returns_empty(self):
        state = self._make_state()
        with patch.object(consensus_module, "CONSENSUS_FUSION_DISABLED", True):
            self.assertEqual(_fuse_predictions(state, [], None), {})

    def test_literature_fusion_disabled_ignores_records(self):
        state = self._make_state()
        with patch.object(consensus_module, "LITERATURE_FUSION_DISABLED", True):
            fused = _fuse_predictions(state, [], None)
        self.assertAlmostEqual(fused["hERG"]["fused_score"], 0.35, places=6)

    def test_judge_selected_strategy_wins_on_conflict_endpoint(self):
        state = self._make_state()
        conflicts = [{"endpoint": "hERG", "sources": ["toxicity", "structure"], "summary": "s"}]
        arbitration = {"endpoint_assessments": {"hERG": {"ruling": "moderate_risk"}}}
        with patch.object(
            consensus_module, "_run_strategy_selection",
            return_value={"hERG": "median_with_literature"},
        ):
            fused = _fuse_predictions(state, conflicts, arbitration)
        entry = fused["hERG"]
        self.assertEqual(entry["strategy"], "median_with_literature")
        self.assertEqual(entry["selected_by"], "judge")
        # median of [0.30, 0.40, 0.65] = 0.40
        self.assertAlmostEqual(entry["fused_score"], 0.40, places=6)
        # candidates surfaced for audit on conflict endpoints
        self.assertIsNotNone(entry["candidates"])

    def test_invalid_judge_choice_falls_back_to_default(self):
        state = self._make_state()
        conflicts = [{"endpoint": "hERG", "sources": ["toxicity", "structure"], "summary": "s"}]
        with patch.object(
            consensus_module, "_run_strategy_selection",
            return_value={"hERG": "make_it_1.0"},  # invalid key
        ):
            fused = _fuse_predictions(state, conflicts, {"endpoint_assessments": {}})
        # default plain_mean_with_literature; pool consensus 0.95 dilutes the
        # 0.65 in_vitro vote to ~0.625 weight: (0.7 + 0.65*0.625)/(2+0.625)
        entry = fused["hERG"]
        self.assertEqual(entry["strategy"], "plain_mean_with_literature")
        self.assertAlmostEqual(entry["fused_score"], 0.4214, places=3)
        self.assertEqual(entry["selected_by"], "default")


class TestRunStrategySelection(unittest.TestCase):
    """_run_strategy_selection validates judge output against candidate keys."""

    def test_valid_selection_passes_through(self):
        candidates = {"hERG": {"plain_mean_with_literature": 0.45, "median_with_literature": 0.40}}
        with patch("models.llm_client.get_llm_client") as mock_get:
            mock_get.return_value.chat.return_value = _llm_response('{"hERG": "median_with_literature"}')
            selected = _run_strategy_selection(candidates, {"hERG": {"ruling": "moderate_risk"}})
        self.assertEqual(selected, {"hERG": "median_with_literature"})

    def test_invalid_or_missing_selection_returns_empty(self):
        candidates = {"hERG": {"plain_mean_with_literature": 0.45}}
        with patch("models.llm_client.get_llm_client") as mock_get:
            mock_get.return_value.chat.return_value = _llm_response('{"hERG": "nope"}')
            self.assertEqual(_run_strategy_selection(candidates, {}), {})
        with patch("models.llm_client.get_llm_client") as mock_get:
            mock_get.return_value.chat.side_effect = Exception("API down")
            self.assertEqual(_run_strategy_selection(candidates, {}), {})


class TestConsensusNodeWritesFusion(unittest.TestCase):
    """consensus_agent_node exposes consensus_adjusted_predictions in its update."""

    def test_no_conflict_node_output_contains_fused_predictions(self):
        state = {
            "run_id": "test-fusion",
            "drug_name": "SafeDrug",
            "smiles": "CCO",
            "target_endpoints": ["Ames"],
            "aggregated_predictions": {
                "Ames": {"mean_score": 0.1, "tool_count": 2, "predictions": [
                    {"tool": "A", "score": 0.10, "details": {"tool_status": "ok"}},
                    {"tool": "B", "score": 0.10, "details": {"tool_status": "ok"}},
                ]},
            },
            "literature_quantitative_evidence": [
                {"endpoint": "Ames", "evidence_type": "mention"},
            ],
            "literature_evidence": [],
        }
        result = consensus_agent_node(state)
        fused = result["consensus_adjusted_predictions"]
        self.assertIn("Ames", fused)
        # mention raw 0.5 double-clamped into [-0.05, 0.25] -> 0.25; the
        # unanimous tool pool [0.10, 0.10] dilutes its weight to 0.25:
        # (0.10 + 0.10 + 0.25*0.25) / (2 + 0.25)
        self.assertAlmostEqual(fused["Ames"]["fused_score"], 0.1088, places=3)

    def test_heuristic_path_still_fuses(self):
        """Debate failure -> heuristic assessment, fusion still deterministic."""
        state = {
            "run_id": "test-heur",
            "drug_name": "ConflictDrug",
            "smiles": "CCO",
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.15, "tool_count": 2, "predictions": [
                    {"tool": "A", "score": 0.15, "details": {"tool_status": "ok"}},
                    {"tool": "B", "score": 0.15, "details": {"tool_status": "ok"}},
                ]},
            },
            "structure_features": {
                "toxicophores": [
                    {"name": "alert_h", "severity": "high", "toxicity_type": "hERG"},
                ]
            },
            "literature_quantitative_evidence": [],
        }
        with patch.object(consensus_module, "arbitrate_evidence", side_effect=Exception("LLM down")):
            result = consensus_agent_node(state)
        self.assertIsNotNone(result["final_toxicity_assessment"])
        fused = result["consensus_adjusted_predictions"]
        self.assertIn("hERG", fused)
        self.assertEqual(fused["hERG"]["strategy"], "plain_mean_tools_only")


class TestDilutionGuard(unittest.TestCase):
    """Tool-consensus dilution: strong tool agreement scales the lit vote down."""

    def _fused(self, tool_scores, records):
        from tools.literature_fusion import fuse_endpoint_scores
        return fuse_endpoint_scores(tool_scores, records)

    def test_unanimous_pool_dilutes_vote(self):
        fused = self._fused([0.92, 0.94], [{"evidence_type": "clinical", "pmid": "1"}])
        lit = fused["literature_vote"]
        self.assertGreaterEqual(lit["tool_consensus"], 0.9)
        self.assertLess(lit["vote_multiplier"], 0.5)
        # pull is small: fused stays close to the tools-only mean 0.93
        self.assertLess(fused["default_score"], 0.93)
        self.assertGreater(fused["default_score"], 0.90)

    def test_divided_pool_keeps_full_vote(self):
        fused = self._fused([0.2, 0.9], [{"evidence_type": "clinical", "pmid": "1"}])
        self.assertEqual(fused["literature_vote"]["vote_multiplier"], 1.0)
        self.assertAlmostEqual(fused["default_score"], 0.6333, places=3)

    def test_single_tool_pool_counts_as_unanimous(self):
        # A single tool trivially "agrees with itself" -> vote diluted.
        fused = self._fused([0.95], [{"evidence_type": "clinical", "pmid": "1"}])
        self.assertLess(fused["literature_vote"]["vote_multiplier"], 0.5)


class TestFusedRiskIndex(unittest.TestCase):
    """overall_risk_index and the node flow consume the fused layer."""

    def test_risk_index_uses_fused_scores_when_present(self):
        state = {
            "aggregated_predictions": {
                "hepatotoxicity": {"mean_score": 0.14, "tool_count": 2, "predictions": []},
            },
            "consensus_adjusted_predictions": {
                "hepatotoxicity": {"fused_score": 0.2133},
            },
        }
        # tools-only index would be 0.14; fused view wins
        self.assertAlmostEqual(consensus_module._compute_overall_risk_index(state), 0.2133, places=4)

    def test_risk_index_falls_back_without_fused(self):
        state = {
            "aggregated_predictions": {
                "hepatotoxicity": {"mean_score": 0.14, "tool_count": 2, "predictions": []},
            },
        }
        self.assertAlmostEqual(consensus_module._compute_overall_risk_index(state), 0.14, places=6)

    def test_node_risk_index_refuses_rescue_case(self):
        """Valproic-acid-like: clinical DILI evidence triggers conflict & lifts risk index."""
        state = {
            "run_id": "e2e-rescue",
            "drug_name": "ValproicLike",
            "aggregated_predictions": {
                "hepatotoxicity": {"mean_score": 0.14, "tool_count": 2, "predictions": [
                    {"tool": "A", "score": 0.14, "details": {"tool_status": "ok"}},
                    {"tool": "B", "score": 0.14, "details": {"tool_status": "ok"}},
                ]},
                "Ames": {"mean_score": 0.10, "tool_count": 1, "predictions": [
                    {"tool": "A", "score": 0.10, "details": {"tool_status": "ok"}},
                ]},
            },
            "literature_quantitative_evidence": [
                {"endpoint": "hepatotoxicity", "evidence_type": "clinical", "pmid": "1"},
            ],
            "literature_evidence": [],
        }
        with patch("models.llm_client.get_llm_client") as mock_get_client:
            mock_get_client.return_value.chat.side_effect = RuntimeError("offline test")
            result = consensus_agent_node(state)
        self.assertTrue(result["conflict_detected"])
        fused = result["consensus_adjusted_predictions"]["hepatotoxicity"]
        self.assertAlmostEqual(fused["fused_score"], 0.2133, places=3)
        risk_index = result["final_toxicity_assessment"].get("overall_risk_index")
        # tools-only index would be ~0.1229; the clinical rescue lifts it
        self.assertIsNotNone(risk_index)
        self.assertGreater(risk_index, 0.15)

    def test_node_runs_debate_before_judge_strategy_selection(self):
        """Judge ruling produced by arbitrate_evidence feeds _fuse_predictions strategy selection."""
        state = {
            "run_id": "e2e-judge-order",
            "drug_name": "SplitPanelDrug",
            "target_only": True,
            "target_endpoints": ["hERG"],
            "target_predictions": [
                {
                    "endpoint": "hERG",
                    "canonical_endpoint": "herg",
                    "status": "complete",
                    "prediction": "non-toxic",
                    "score": 0.475,
                    "threshold": 0.5,
                    "tool_votes": {"ADMETlab 3.0": 0.85, "DeepToxLab": 0.10},
                    "tool_count": 2,
                }
            ],
            "aggregated_predictions": {
                "herg": {
                    "mean_score": 0.475,
                    "tool_count": 2,
                    "tool_votes": {"ADMETlab 3.0": 0.85, "DeepToxLab": 0.10},
                    "predictions": [],
                }
            },
            "literature_quantitative_evidence": [],
            "literature_evidence": [],
        }
        fake_arbitration = {
            "endpoint_assessments": {
                "herg": {"ruling": "high_risk", "rationale": "Strong hERG liability"}
            },
            "overall_assessment": "debate_resolved",
            "conflicts": [{"endpoint": "herg", "sources": ["toxicity"], "summary": "split"}],
            "evidence_summary": "Debate resolved.",
        }
        with patch.object(consensus_module, "arbitrate_evidence", return_value=fake_arbitration), patch.object(
            consensus_module,
            "_run_strategy_selection",
            side_effect=lambda cands, rulings: (
                {"herg": "upper_half_mean_tools_only"}
                if rulings.get("herg", {}).get("ruling") == "high_risk"
                else {}
            ),
        ):
            result = consensus_agent_node(state)
        self.assertTrue(result["conflict_detected"])
        fused_entry = result["consensus_adjusted_predictions"]["herg"]
        self.assertEqual(fused_entry["selected_by"], "judge")
        self.assertEqual(fused_entry["strategy"], "upper_half_mean_tools_only")
        self.assertAlmostEqual(fused_entry["fused_score"], 0.85, places=4)
        self.assertEqual(result["target_predictions"][0]["prediction"], "toxic")
        self.assertAlmostEqual(result["target_predictions"][0]["score"], 0.85, places=4)


if __name__ == "__main__":
    unittest.main()
