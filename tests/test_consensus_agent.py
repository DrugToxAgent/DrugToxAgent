"""
Tests for agents/consensus_agent.py — Risk extraction, conflict detection,
advocate debate, judge ruling, confidence scoring, heuristic fallback,
and main consensus agent node.
"""

import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.consensus_agent import (
    _extract_structure_risks,
    _extract_toxicity_risks,
    _extract_literature_risks,
    _has_conflict,
    _weighted_vote_fallback,
    detect_conflicts,
    _parse_consensus_response,
    _get_source_evidence,
    _run_advocate_round,
    arbitrate_evidence,
    assign_confidence_score,
    _build_final_assessment,
    _build_consensus_from_agreement,
    _heuristic_consensus,
    _compute_overall_risk_index,
    _no_data_assessment,
    consensus_agent_node,
)


class TestSimgConsensusIsolation(unittest.TestCase):
    def test_structure_prompts_are_identical_for_all_simg_states(self):
        from utils.prompts import build_opening_prompt

        legacy_features = {
            "descriptors": {"molecular_weight": 180.16},
            "toxicophores": [
                {"name": "alert", "toxicity_type": "DILI", "severity": "moderate"}
            ],
            "conformers": [],
            "docking_scores": [],
        }
        baseline_state = {"structure_features": dict(legacy_features)}
        baseline_evidence = _get_source_evidence(baseline_state, "structure")
        baseline_prompt = build_opening_prompt("structure", ["DILI"], baseline_evidence)

        simg_variants = [
            {"status": "ready", "nodes": [{"node_id": "lp:1"}] * 1000},
            {"status": "timeout", "warnings": ["worker timeout"]},
            {"status": "error", "malformed": object()},
        ]
        for simg in simg_variants:
            state = {
                "structure_features": {
                    **legacy_features,
                    "simg_analysis": simg,
                }
            }

            evidence = _get_source_evidence(state, "structure")

            self.assertEqual(evidence, baseline_evidence)
            self.assertEqual(
                build_opening_prompt("structure", ["DILI"], evidence),
                baseline_prompt,
            )
            self.assertEqual(detect_conflicts(state), detect_conflicts(baseline_state))


class TestExtractStructureRisks(unittest.TestCase):
    def test_single_toxicophore(self):
        state = {
            "structure_features": {
                "toxicophores": [
                    {"name": "nitro_aromatic", "severity": "high", "toxicity_type": "mutagenicity"}
                ]
            }
        }
        result = _extract_structure_risks(state)
        self.assertIn("ames", result)
        self.assertEqual(result["ames"], "high")

    def test_multiple_toxicophores_same_endpoint_keeps_highest(self):
        state = {
            "structure_features": {
                "toxicophores": [
                    {"name": "alert_a", "severity": "low", "toxicity_type": "DILI"},
                    {"name": "alert_b", "severity": "high", "toxicity_type": "DILI"},
                ]
            }
        }
        result = _extract_structure_risks(state)
        # "DILI" is normalized onto the hepatotoxicity anchor so alerts join
        # the aggregated_predictions key namespace for conflict detection.
        self.assertEqual(result["hepatotoxicity"], "high")

    def test_no_structure_features(self):
        result = _extract_structure_risks({})
        self.assertEqual(result, {})


class TestNoDataAssessment(unittest.TestCase):
    def test_no_data_does_not_emit_zero_risk_as_a_safe_score(self):
        result = _no_data_assessment("unknown compound")

        self.assertEqual(result["verdict"], "inconclusive")
        self.assertNotIn("overall_risk_index", result)
        self.assertNotIn("observed_toxicity_score", result)
        self.assertEqual(result["risk_evidence_status"], "unavailable")

    def test_none_structure_features(self):
        result = _extract_structure_risks({"structure_features": None})
        self.assertEqual(result, {})

    def test_empty_toxicophores(self):
        result = _extract_structure_risks({"structure_features": {"toxicophores": []}})
        self.assertEqual(result, {})


class TestExtractToxicityRisks(unittest.TestCase):
    def test_high_risk_endpoint(self):
        state = {"aggregated_predictions": {"hERG": {"mean_score": 0.72}}}
        result = _extract_toxicity_risks(state)
        self.assertEqual(result["herg"], "high")

    def test_moderate_risk_endpoint(self):
        state = {"aggregated_predictions": {"DILI": {"mean_score": 0.35}}}
        result = _extract_toxicity_risks(state)
        self.assertEqual(result["hepatotoxicity"], "moderate")

    def test_low_risk_endpoint(self):
        state = {"aggregated_predictions": {"Ames": {"mean_score": 0.12}}}
        result = _extract_toxicity_risks(state)
        self.assertEqual(result["ames"], "low")

    def test_no_predictions(self):
        result = _extract_toxicity_risks({})
        self.assertEqual(result, {})

    def test_none_predictions(self):
        result = _extract_toxicity_risks({"aggregated_predictions": None})
        self.assertEqual(result, {})

    def test_multiple_endpoints(self):
        state = {
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.6},
                "DILI": {"mean_score": 0.2},
                "Ames": {"mean_score": 0.35},
            }
        }
        result = _extract_toxicity_risks(state)
        self.assertEqual(result["herg"], "high")
        self.assertEqual(result["hepatotoxicity"], "low")
        self.assertEqual(result["ames"], "moderate")


class TestExtractLiteratureRisks(unittest.TestCase):
    def test_toxicity_mention_gives_moderate(self):
        state = {
            "literature_evidence": [
                {
                    "toxicity_mentions": {"hERG": {"findings": ["inhibition reported"]}},
                    "evidence_level": "moderate",
                }
            ]
        }
        result = _extract_literature_risks(state)
        self.assertEqual(result.get("herg"), "moderate")

    def test_no_literature(self):
        result = _extract_literature_risks({})
        self.assertEqual(result, {})

    def test_empty_literature(self):
        result = _extract_literature_risks({"literature_evidence": []})
        self.assertEqual(result, {})

    def test_no_toxicity_mentions(self):
        state = {
            "literature_evidence": [
                {"title": "Safety study", "toxicity_mentions": {}}
            ]
        }
        result = _extract_literature_risks(state)
        self.assertEqual(result, {})


class TestDetectConflicts(unittest.TestCase):
    """detect_conflicts identifies per-endpoint disagreements across sources."""

    def _make_state(self, structure_risks=None, toxicity_risks=None, literature_risks=None):
        """Build a minimal state dict for conflict detection testing."""
        state = {}
        if structure_risks is not None:
            state["structure_features"] = {
                "toxicophores": [
                    {"name": f"alert_{k}", "severity": v, "toxicity_type": k}
                    for k, v in structure_risks.items()
                ]
            }
        if toxicity_risks is not None:
            score_map = {"high": 0.7, "moderate": 0.4, "low": 0.1}
            state["aggregated_predictions"] = {
                k: {"mean_score": score_map[v]} for k, v in toxicity_risks.items()
            }
        if literature_risks is not None:
            state["literature_evidence"] = [
                {
                    "source": "PubMed",
                    "title": f"Evidence for {ep}",
                    "toxicity_mentions": {ep: {"findings": ["reported"]}},
                }
                for ep in literature_risks
            ]
        return state

    def test_no_conflict_all_agree(self):
        state = self._make_state(
            structure_risks={"hERG": "high"},
            toxicity_risks={"hERG": "high"},
            literature_risks=["hERG"],
        )
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 0)

    def test_conflict_high_vs_low(self):
        state = self._make_state(
            structure_risks={"hERG": "high"},
            toxicity_risks={"hERG": "low"},
        )
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["endpoint"], "herg")
        self.assertIn("structure", conflicts[0]["sources"])
        self.assertIn("toxicity", conflicts[0]["sources"])

    def test_conflict_three_sources_all_different(self):
        state = self._make_state(
            structure_risks={"hERG": "high"},
            toxicity_risks={"hERG": "low"},
            literature_risks=["hERG"],
        )
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 1)

    def test_empty_state_no_conflicts(self):
        conflicts = detect_conflicts({})
        self.assertEqual(len(conflicts), 0)

    def test_multiple_endpoints_only_conflicting_reported(self):
        state = self._make_state(
            structure_risks={"hERG": "high", "DILI": "low"},
            toxicity_risks={"hERG": "high", "DILI": "high"},
        )
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 1)
        # "DILI" and "hERG" normalize onto the canonical namespace, so the
        # join still finds the DILI disagreement.
        self.assertEqual(conflicts[0]["endpoint"], "hepatotoxicity")

    def test_conflict_record_has_summary(self):
        state = self._make_state(
            structure_risks={"Ames": "high"},
            toxicity_risks={"Ames": "low"},
        )
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 1)
        # Conflict endpoints are reported on the normalized namespace.
        self.assertIn("ames", conflicts[0]["summary"])


class TestHasConflictBoundary(unittest.TestCase):
    """_has_conflict: only >=2-level gaps or 3-way disagreement count."""

    def test_single_level_gap_is_not_conflict(self):
        # high vs moderate = 1-level gap → disagreement, not conflict
        self.assertFalse(_has_conflict({"toxicity": "high", "structure": "moderate"}))
        self.assertFalse(_has_conflict({"toxicity": "moderate", "structure": "low"}))

    def test_two_level_gap_is_conflict(self):
        self.assertTrue(_has_conflict({"toxicity": "high", "structure": "low"}))

    def test_three_way_disagreement_is_conflict_even_within_one_level(self):
        # low/moderate/high spans 2 levels anyway; check all-distinct rule
        self.assertTrue(_has_conflict({"toxicity": "high", "structure": "moderate", "literature": "low"}))

    def test_all_agree_is_not_conflict(self):
        self.assertFalse(_has_conflict({"toxicity": "high", "structure": "high", "literature": "high"}))

    def test_none_entries_are_ignored(self):
        self.assertFalse(_has_conflict({"toxicity": "none", "structure": "none", "literature": "high"}))

    def test_empty_positions(self):
        self.assertFalse(_has_conflict({}))


class TestWeightedVoteFallback(unittest.TestCase):
    """_weighted_vote_fallback: deterministic resolution when the judge LLM fails.

    Weights toxicity=3, structure=2, literature=1; risk high=2/moderate=1/low=0.
    avg >=1.5 -> high_risk, >=0.5 -> moderate_risk, else low_risk.
    """

    def _make_state(self, toxicity=None, structure=None, literature=None):
        state = {}
        if toxicity is not None:
            score_map = {"high": 0.7, "moderate": 0.4, "low": 0.1}
            state["aggregated_predictions"] = {
                k: {"mean_score": score_map[v]} for k, v in toxicity.items()
            }
        if structure is not None:
            state["structure_features"] = {
                "toxicophores": [
                    {"name": f"alert_{k}", "severity": v, "toxicity_type": k}
                    for k, v in structure.items()
                ]
            }
        if literature is not None:
            state["literature_evidence"] = [
                {
                    "source": "PubMed",
                    "title": f"Evidence for {ep}",
                    "toxicity_mentions": {ep: {"findings": ["reported"]}},
                }
                for ep in literature
            ]
        return state

    def test_toxicity_dominates_high(self):
        state = self._make_state(toxicity={"hERG": "high"}, structure={"hERG": "low"})
        conflicts = [{"endpoint": "hERG", "sources": ["toxicity", "structure"], "summary": "s"}]
        result = _weighted_vote_fallback(conflicts, state)
        # (2*3 + 0*2) / 5 = 1.2 -> moderate_risk, not high: toxicity pull but capped
        # "hERG" is normalized to "herg" on both source risk maps.
        self.assertEqual(
            result["endpoint_assessments"]["herg"]["ruling"], "moderate_risk"
        )
        self.assertEqual(result["overall_assessment"], "heuristic_arbitration")

    def test_tools_high_and_structure_high_reach_high_risk(self):
        state = self._make_state(toxicity={"hERG": "high"}, structure={"hERG": "high"})
        conflicts = [{"endpoint": "hERG", "sources": ["toxicity", "structure"], "summary": "s"}]
        result = _weighted_vote_fallback(conflicts, state)
        # (2*3 + 2*2) / 5 = 2.0 -> high_risk
        self.assertEqual(
            result["endpoint_assessments"]["herg"]["ruling"], "high_risk"
        )

    def test_literature_only_moderate(self):
        state = self._make_state(literature=["DILI"])
        conflicts = [{"endpoint": "DILI", "sources": ["literature"], "summary": "s"}]
        result = _weighted_vote_fallback(conflicts, state)
        # literature moderate alone: (1*1)/1 = 1.0 -> moderate_risk
        self.assertEqual(
            result["endpoint_assessments"]["hepatotoxicity"]["ruling"], "moderate_risk"
        )

    def test_fallback_shape_carries_conflicts(self):
        state = self._make_state(toxicity={"hERG": "high"}, structure={"hERG": "low"})
        conflicts = [{"endpoint": "hERG", "sources": ["toxicity", "structure"], "summary": "s"}]
        result = _weighted_vote_fallback(conflicts, state)
        self.assertEqual(result["conflicts"], conflicts)
        self.assertIn("weighted voting", result["evidence_summary"].lower())
        assessment = result["endpoint_assessments"]["herg"]
        self.assertEqual(assessment["resolved_by"], "heuristic")
        self.assertIn("avg=", assessment["rationale"])


class TestParseConsensusResponse(unittest.TestCase):
    def test_plain_json(self):
        raw = '{"verdict": "toxic", "summary": "High risk"}'
        result = _parse_consensus_response(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["verdict"], "toxic")

    def test_json_in_code_fence(self):
        raw = '```json\n{"verdict": "non-toxic"}\n```'
        result = _parse_consensus_response(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["verdict"], "non-toxic")

    def test_json_in_plain_fence(self):
        raw = '```\n{"verdict": "inconclusive"}\n```'
        result = _parse_consensus_response(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["verdict"], "inconclusive")

    def test_json_embedded_in_text(self):
        raw = 'Here is my assessment: {"verdict": "requires_modification"} based on evidence.'
        result = _parse_consensus_response(raw)
        self.assertIsNotNone(result)
        self.assertEqual(result["verdict"], "requires_modification")

    def test_invalid_text_returns_none(self):
        raw = "This is not JSON at all."
        result = _parse_consensus_response(raw)
        self.assertIsNone(result)

    def test_empty_string_returns_none(self):
        result = _parse_consensus_response("")
        self.assertIsNone(result)


class TestAdvocateRound(unittest.TestCase):
    """_run_advocate_round calls LLM and returns structured advocate output."""

    @patch("models.llm_client.get_llm_client")
    def test_opening_round_returns_positions(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.return_value = MagicMock(
            content='{"endpoint_positions": {"hERG": {"risk_level": "high", '
                    '"evidence_cited": ["toxicophore X"], "argument": "Structural alert found", '
                    '"prior_confidence": 0.8}}}'
        )
        mock_get_client.return_value = mock_client

        result = _run_advocate_round(
            source="structure",
            endpoints=["hERG"],
            evidence={"hERG": {"severity": "high"}},
            prompt_builder_name="opening",
        )
        self.assertIn("hERG", result["endpoint_positions"])
        self.assertEqual(result["endpoint_positions"]["hERG"]["risk_level"], "high")

    @patch("models.llm_client.get_llm_client")
    def test_returns_none_on_llm_failure(self, mock_get_client):
        mock_client = MagicMock()
        mock_client.chat.side_effect = Exception("API error")
        mock_get_client.return_value = mock_client

        result = _run_advocate_round(
            source="toxicity",
            endpoints=["DILI"],
            evidence={"DILI": {"mean_score": 0.4}},
            prompt_builder_name="opening",
        )
        self.assertIsNone(result)


class TestArbitrateEvidence(unittest.TestCase):
    """arbitrate_evidence orchestrates the multi-round debate pipeline."""

    def _make_debate_state(self):
        """Build a state with conflicting hERG evidence."""
        return {
            "structure_features": {
                "toxicophores": [
                    {"name": "hERG_tox", "severity": "high", "toxicity_type": "hERG"},
                ]
            },
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.15, "predictions": []},
            },
            "literature_evidence": [],
        }

    @patch("agents.consensus_agent._run_judge_ruling")
    @patch("agents.consensus_agent._run_judge_sufficiency")
    @patch("agents.consensus_agent._run_advocate_round")
    def test_full_debate_returns_arbitration_result(
        self, mock_advocate, mock_sufficiency, mock_ruling
    ):
        # Round 1: advocates
        mock_advocate.side_effect = [
            # Opening round (structure, toxicity, literature)
            {"endpoint_positions": {"hERG": {"risk_level": "high"}}},
            {"endpoint_positions": {"hERG": {"risk_level": "low"}}},
            None,  # literature has no data -> returns None
            # Rebuttal round (structure, toxicity, literature)
            {"endpoint_positions": {"hERG": {"updated_risk": "high", "original_risk": "high"}}},
            {"endpoint_positions": {"hERG": {"updated_risk": "moderate", "original_risk": "low"}}},
            None,
        ]

        # Judge Phase 1: no clarification needed
        mock_sufficiency.return_value = {
            "sufficient_endpoints": ["hERG"],
            "needs_clarification": {},
        }

        # Judge Phase 2: final ruling
        mock_ruling.return_value = {
            "endpoint_assessments": {
                "hERG": {
                    "ruling": "moderate_risk",
                    "rationale": "Compromise between structural alert and low prediction",
                    "argument_strength": {
                        "structure": {"evidence_quality": 0.6, "specificity": 0.8, "convergence": 1.0},
                        "toxicity": {"evidence_quality": 0.7, "specificity": 0.9, "convergence": 0.33},
                    },
                    "final_confidence": 0.65,
                }
            }
        }

        conflicts = [{"endpoint": "hERG", "sources": ["structure", "toxicity"], "summary": "conflict"}]
        result = arbitrate_evidence(self._make_debate_state(), conflicts)

        self.assertIn("endpoint_assessments", result)
        self.assertIn("hERG", result["endpoint_assessments"])
        self.assertEqual(result["endpoint_assessments"]["hERG"]["ruling"], "moderate_risk")

    def test_no_conflicts_returns_empty_arbitration(self):
        result = arbitrate_evidence({}, [])
        self.assertEqual(result["endpoint_assessments"], {})
        self.assertEqual(result["conflicts"], [])


class TestAssignConfidenceScore(unittest.TestCase):
    """assign_confidence_score computes overall confidence from ASM data."""

    def test_high_confidence_when_consistent(self):
        arbitration = {
            "endpoint_assessments": {
                "hERG": {
                    "ruling": "high_risk",
                    "argument_strength": {
                        "structure": {"evidence_quality": 0.8, "specificity": 0.9, "convergence": 0.9},
                        "toxicity": {"evidence_quality": 0.85, "specificity": 0.8, "convergence": 0.85},
                    },
                    "final_confidence": 0.85,
                }
            },
            "conflicts": [],
        }
        score = assign_confidence_score(arbitration)
        self.assertGreater(score, 0.7)

    def test_low_confidence_when_conflicted(self):
        arbitration = {
            "endpoint_assessments": {
                "hERG": {
                    "ruling": "moderate_risk",
                    "argument_strength": {
                        "structure": {"evidence_quality": 0.4, "specificity": 0.3, "convergence": 0.2},
                        "toxicity": {"evidence_quality": 0.5, "specificity": 0.4, "convergence": 0.3},
                    },
                    "final_confidence": 0.3,
                }
            },
            "conflicts": [{"endpoint": "hERG"}],
        }
        score = assign_confidence_score(arbitration)
        self.assertLess(score, 0.5)

    def test_empty_assessments_returns_zero(self):
        score = assign_confidence_score({"endpoint_assessments": {}, "conflicts": []})
        self.assertEqual(score, 0.0)


class TestBuildFinalAssessment(unittest.TestCase):
    """_build_final_assessment assembles the FinalToxicityAssessment."""

    def test_toxic_verdict_from_high_risk(self):
        state = {"aggregated_predictions": {"hERG": {"mean_score": 0.72, "tool_count": 1}}}
        arbitration = {
            "endpoint_assessments": {
                "hERG": {"ruling": "high_risk", "rationale": "Strong evidence"},
                "DILI": {"ruling": "low_risk", "rationale": "No concern"},
            },
            "conflicts": [],
        }
        result = _build_final_assessment(state, arbitration, 0.8)
        self.assertEqual(result["verdict"], "toxic")
        self.assertIn("hERG", result["highlighted_endpoints"])
        self.assertIn("overall_risk_index", result)
        self.assertIn("confidence", result)
        self.assertEqual(result["observed_toxicity_score"], result["overall_risk_index"])

    def test_non_toxic_verdict_all_low(self):
        state = {
            "aggregated_predictions": {
                "Ames": {"mean_score": 0.1, "tool_count": 1},
                "DILI": {"mean_score": 0.05, "tool_count": 1},
            }
        }
        arbitration = {
            "endpoint_assessments": {
                "Ames": {"ruling": "low_risk", "rationale": "Safe"},
                "DILI": {"ruling": "low_risk", "rationale": "Safe"},
            },
            "conflicts": [],
        }
        result = _build_final_assessment(state, arbitration, 0.9)
        self.assertEqual(result["verdict"], "non-toxic")

    def test_requires_modification_from_moderate(self):
        state = {"aggregated_predictions": {"hERG": {"mean_score": 0.35, "tool_count": 1}}}
        arbitration = {
            "endpoint_assessments": {
                "hERG": {"ruling": "moderate_risk", "rationale": "Some concern"},
            },
            "conflicts": [],
        }
        result = _build_final_assessment(state, arbitration, 0.6)
        self.assertEqual(result["verdict"], "requires_modification")

    def test_inconclusive_when_empty(self):
        arbitration = {
            "endpoint_assessments": {},
            "conflicts": [],
        }
        result = _build_final_assessment({}, arbitration, 0.0)
        self.assertEqual(result["verdict"], "inconclusive")


class TestHeuristicConsensus(unittest.TestCase):
    """_heuristic_consensus provides full deterministic fallback."""

    def test_toxic_verdict_from_high_prediction(self):
        state = {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.72, "tool_count": 1, "predictions": []},
                "hepatotoxicity": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
            },
        }
        result = _heuristic_consensus(state)
        self.assertEqual(result["verdict"], "toxic")
        self.assertIn("hERG", result["highlighted_endpoints"])
        self.assertIn("overall_risk_index", result)
        self.assertIn("confidence", result)

    def test_non_toxic_verdict_from_low_prediction(self):
        state = {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "Ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
                "DILI": {"mean_score": 0.05, "tool_count": 1, "predictions": []},
                "hERG": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
            },
        }
        result = _heuristic_consensus(state)
        self.assertEqual(result["verdict"], "non-toxic")

    def test_requires_modification_from_moderate(self):
        state = {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.35, "tool_count": 1, "predictions": []},
                "hepatotoxicity": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
            },
        }
        result = _heuristic_consensus(state)
        self.assertEqual(result["verdict"], "requires_modification")

    def test_inconclusive_when_no_data(self):
        result = _heuristic_consensus({"drug_name": "Empty"})
        self.assertEqual(result["verdict"], "inconclusive")

    def test_structure_toxicophore_elevates_risk(self):
        state = {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "DILI": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "hERG": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "Ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
            },
            "structure_features": {
                "toxicophores": [
                    {"name": "hepato_alert", "severity": "high", "toxicity_type": "DILI"},
                ]
            },
        }
        result = _heuristic_consensus(state)
        # Toxicity alone would be "low" (0.2), but structure high should elevate
        self.assertNotEqual(result["verdict"], "non-toxic")


class TestConsensusAgentNode(unittest.TestCase):
    """consensus_agent_node is the top-level LangGraph entry point."""

    @patch("agents.consensus_agent._run_judge_ruling")
    @patch("agents.consensus_agent._run_judge_sufficiency")
    @patch("agents.consensus_agent._run_advocate_round")
    def test_debate_path_when_conflicts(
        self, mock_advocate, mock_sufficiency, mock_ruling
    ):
        mock_advocate.return_value = {"endpoint_positions": {"hERG": {"risk_level": "high"}}}
        mock_sufficiency.return_value = {
            "sufficient_endpoints": ["hERG"],
            "needs_clarification": {},
        }
        mock_ruling.return_value = {
            "endpoint_assessments": {
                "hERG": {
                    "ruling": "high_risk",
                    "rationale": "Debate resolved",
                    "argument_strength": {
                        "structure": {"evidence_quality": 0.7, "specificity": 0.8, "convergence": 0.9},
                    },
                    "final_confidence": 0.8,
                }
            }
        }

        state = {
            "run_id": "test-123",
            "drug_name": "TestDrug",
            "smiles": "CCO",
            "target_endpoints": ["hERG"],
            "structure_features": {
                "toxicophores": [
                    {"name": "hERG_tox", "severity": "high", "toxicity_type": "hERG"},
                ]
            },
            "aggregated_predictions": {
                "hERG": {"mean_score": 0.15, "tool_count": 1, "predictions": []},
                "hepatotoxicity": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
            },
            "literature_evidence": [],
        }
        result = consensus_agent_node(state)
        self.assertIn("final_toxicity_assessment", result)
        self.assertEqual(result["final_toxicity_assessment"]["verdict"], "toxic")
        self.assertIn("overall_risk_index", result["final_toxicity_assessment"])
        self.assertIn("confidence", result["final_toxicity_assessment"])

    def test_heuristic_path_when_no_structure_no_toxicity(self):
        """When no predictions and no features, heuristic fallback kicks in."""
        state = {
            "run_id": "test-456",
            "drug_name": "Mystery",
            "smiles": "C",
            "target_endpoints": ["DILI"],
            "literature_evidence": [],
        }
        result = consensus_agent_node(state)
        self.assertIn("final_toxicity_assessment", result)
        self.assertEqual(result["final_toxicity_assessment"]["verdict"], "inconclusive")

    def test_no_conflict_path(self):
        """All sources agree -> skip debate, go straight to assessment."""
        state = {
            "run_id": "test-789",
            "drug_name": "SafeDrug",
            "smiles": "CCO",
            "target_endpoints": ["Ames"],
            "aggregated_predictions": {
                "Ames": {"mean_score": 0.1, "tool_count": 1, "predictions": []},
                "hepatotoxicity": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
                "hERG": {"mean_score": 0.2, "tool_count": 1, "predictions": []},
            },
            "literature_evidence": [],
        }
        result = consensus_agent_node(state)
        self.assertIn("final_toxicity_assessment", result)
        self.assertEqual(result["final_toxicity_assessment"]["verdict"], "non-toxic")

    def test_dual_track_ecotox_separation_on_agreement(self):
        state = {
            "drug_name": "TestDrug",
            "aggregated_predictions": {
                "honey_bee": {"mean_score": 0.98, "tool_count": 1},
                "t_pyriformis": {"mean_score": 0.97, "tool_count": 1},
                "fathead_minnow": {"mean_score": 0.88, "tool_count": 1},
                "hepatotoxicity": {"mean_score": 0.22, "tool_count": 1},
                "hERG": {"mean_score": 0.18, "tool_count": 1},
                "ames": {"mean_score": 0.12, "tool_count": 1},
            },
        }
        result = _build_consensus_from_agreement(state)
        self.assertEqual(result["clinical_verdict"], "non-toxic")
        self.assertEqual(result["ecotox_verdict"], "high_risk")
        self.assertTrue(result["ecotox_concern"])
        self.assertEqual(result["verdict"], "non-toxic")

    def test_fostamatinib_like_fixture_uses_weighted_risk_index(self):
        state = {
            "drug_name": "Fostamatinib",
            "aggregated_predictions": {
                "hepatotoxicity": {"mean_score": 0.6488, "tool_count": 5},
                "hERG": {"mean_score": 0.398, "tool_count": 1},
                "Ames": {"mean_score": 0.238, "tool_count": 2},
                "micronucleus": {"mean_score": 0.53, "tool_count": 1},
                "respiratory_disease": {"mean_score": 0.74, "tool_count": 1},
                "honey_bee": {"mean_score": 0.98, "tool_count": 1},
                "acute_toxicity_class": {"mean_score": 0.5, "tool_count": 1},
            },
        }
        risk_index = _compute_overall_risk_index(state)
        self.assertGreaterEqual(risk_index, 0.45)
        result = _build_consensus_from_agreement(state)
        self.assertEqual(result["clinical_verdict"], "toxic")
        self.assertEqual(result["ecotox_verdict"], "high_risk")
        self.assertTrue(result["ecotox_concern"])


class TestLiteratureConsensusContract(unittest.TestCase):
    """Cross-module contract: _build_evidence_list output must be consumable
    by _extract_literature_risks without producing pseudo-endpoints."""

    def test_producer_consumer_contract(self):
        from agents.literature_agent import _build_evidence_list
        extracted = [
            {"endpoint": "hERG", "mechanism": "hERG channel block", "evidence_type": "in_vitro"},
            {"endpoint": "DILI", "mechanism": "mitochondrial toxicity"},
        ]
        records = _build_evidence_list("imatinib", [], {}, extracted)
        risks = _extract_literature_risks({"literature_evidence": records})
        self.assertEqual(risks, {"herg": "moderate", "hepatotoxicity": "moderate"})

    def test_no_pseudo_endpoints(self):
        from agents.literature_agent import _build_evidence_list
        extracted = [{"endpoint": "hERG", "mechanism": "block", "evidence_type": "in_vitro"}]
        records = _build_evidence_list("drug", [], {}, extracted)
        risks = _extract_literature_risks({"literature_evidence": records})
        for pseudo in ("endpoint", "mechanism", "evidence_type"):
            self.assertNotIn(pseudo, risks, f"Pseudo-endpoint {pseudo!r} leaked into risks")

    def test_endpoint_none_skipped(self):
        from agents.literature_agent import _build_evidence_list
        extracted = [{"endpoint": "none", "mechanism": "unknown"}]
        records = _build_evidence_list("drug", [], {}, extracted)
        for rec in records:
            self.assertNotIn("toxicity_mentions", rec)

    def test_empty_endpoint_skipped(self):
        from agents.literature_agent import _build_evidence_list
        extracted = [{"endpoint": "", "mechanism": "something"}]
        records = _build_evidence_list("drug", [], {}, extracted)
        for rec in records:
            self.assertNotIn("toxicity_mentions", rec)

    def test_legacy_flat_mentions_rejected(self):
        """Flat {"endpoint": "hERG", ...} structure should be rejected by the guard."""
        state = {
            "literature_evidence": [
                {"toxicity_mentions": {"endpoint": "hERG", "mechanism": "block"}}
            ]
        }
        risks = _extract_literature_risks(state)
        self.assertEqual(risks, {})


class TestConsensusLightweightImprovements(unittest.TestCase):
    """Tests for inter-tool disagreement trigger, quantitative literature direction, and non-conflict preservation."""

    def test_inter_tool_disagreement_triggers_conflict_without_alerts_or_literature(self):
        state = {
            "aggregated_predictions": {
                "hERG": {
                    "mean_score": 0.48,
                    "tool_count": 2,
                    "tool_votes": {"ADMETlab 3.0": 0.86, "DeepToxLab": 0.10},
                }
            }
        }
        conflicts = detect_conflicts(state)
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["endpoint"], "herg")
        self.assertTrue(conflicts[0].get("inter_tool_conflict"))
        self.assertIn("spread=0.76", conflicts[0]["summary"])

    def test_small_inter_tool_spread_does_not_trigger_false_conflict(self):
        state = {
            "aggregated_predictions": {
                "hERG": {
                    "mean_score": 0.395,
                    "tool_count": 2,
                    "tool_votes": {"ADMETlab 3.0": 0.51, "DeepToxLab": 0.28},
                }
            }
        }
        self.assertEqual(detect_conflicts(state), [])

    def test_quantitative_literature_elevates_to_high_and_negated_to_low(self):
        state = {
            "aggregated_predictions": {
                "dili": {"mean_score": 0.15, "tool_count": 2},
                "ames": {"mean_score": 0.80, "tool_count": 2},
            },
            "literature_quantitative_evidence": [
                {"endpoint": "DILI", "evidence_type": "clinical", "pmid": "111"},
                {"endpoint": "Ames", "evidence_type": "negative", "negated": True, "pmid": "222"},
            ],
        }
        lit_risks = _extract_literature_risks(state)
        self.assertEqual(lit_risks["hepatotoxicity"], "high")
        self.assertEqual(lit_risks["ames"], "low")
        conflicts = detect_conflicts(state)
        conflict_eps = {c["endpoint"] for c in conflicts}
        self.assertEqual(conflict_eps, {"hepatotoxicity", "ames"})

    def test_build_final_assessment_preserves_uncontested_high_risk_endpoint(self):
        state = {
            "aggregated_predictions": {
                "ames": {"mean_score": 0.15, "tool_count": 2},
                "herg": {"mean_score": 0.88, "tool_count": 2},
            }
        }
        arbitration = {
            "endpoint_assessments": {
                "ames": {"ruling": "low_risk", "rationale": "Resolved low"}
            },
            "conflicts": [{"endpoint": "ames"}],
        }
        result = _build_final_assessment(state, arbitration, 0.8)
        self.assertEqual(result["verdict"], "toxic")
        self.assertIn("herg", result["highlighted_endpoints"])


if __name__ == "__main__":
    unittest.main()
