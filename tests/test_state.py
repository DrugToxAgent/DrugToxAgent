"""
Tests for agents/state.py.

Covers:
  - Non-PubMed evidence deduplication by fallback key (M6)
  - FinalToxicityAssessment overridden_by field (M7)
  - CLEAR sentinel singleton (L21)
"""

import pathlib
import sys
import unittest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agents.state as state_module


# ═══════════════════════════════════════════════════════════════════════
# From test_state_and_prompts_bugfixes.py: M6, M7
# ═══════════════════════════════════════════════════════════════════════

class TestM6FallbackDedup(unittest.TestCase):
    """Verify _dedup_list_by_key uses fallback_keys when primary key is None."""

    def test_pmid_records_dedup_normally(self):
        """PubMed records with pmid should dedup by pmid as before."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [{"pmid": "12345", "title": "Paper A", "source": "PubMed"}]
        update = [{"pmid": "12345", "title": "Paper A Updated", "source": "PubMed"}]
        result = reducer(current, update)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["title"], "Paper A Updated")

    def test_non_pmid_records_dedup_by_fallback(self):
        """PubChem/DrugBank records without pmid should dedup by (title, source)."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [{"title": "Toxicity of X", "source": "PubChem", "pmid": None}]
        update = [{"title": "Toxicity of X", "source": "PubChem", "pmid": None, "year": 2023}]
        result = reducer(current, update)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].get("year"), 2023)

    def test_non_pmid_different_title_appends(self):
        """Records with different titles should be appended."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [{"title": "Toxicity of X", "source": "PubChem"}]
        update = [{"title": "Toxicity of Y", "source": "PubChem"}]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)

    def test_non_pmid_different_source_appends(self):
        """Records with same title but different source should be appended."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [{"title": "Toxicity of X", "source": "PubChem"}]
        update = [{"title": "Toxicity of X", "source": "DrugBank"}]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)

    def test_fallback_prevents_across_round_accumulation(self):
        """Same PubChem record across rescue rounds should deduplicate."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        round1 = [{"title": "Compound X hepatotoxicity", "source": "PubChem", "pmid": None}]
        round2 = [{"title": "Compound X hepatotoxicity", "source": "PubChem", "pmid": None}]
        result = reducer(round1, round2)
        self.assertEqual(len(result), 1)

    def test_mixed_pmid_and_non_pmid(self):
        """Mix of PubMed and non-PubMed records should dedup correctly."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [
            {"pmid": "111", "title": "PubMed Paper", "source": "PubMed"},
            {"title": "PubChem Data", "source": "PubChem"},
        ]
        update = [
            {"pmid": "111", "title": "PubMed Paper v2", "source": "PubMed"},
            {"title": "PubChem Data", "source": "PubChem", "extra": "updated"},
        ]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["title"], "PubMed Paper v2")
        self.assertEqual(result[1]["extra"], "updated")

    def test_no_fallback_keys_preserves_old_behavior(self):
        """Without fallback_keys, None-keyed items are always appended."""
        reducer = state_module._dedup_list_by_key("pmid")
        current = [{"title": "A", "source": "PubChem"}]
        update = [{"title": "A", "source": "PubChem"}]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)

    def test_both_primary_and_fallback_none_appends(self):
        """If both pmid and fallback keys are None, item is appended."""
        reducer = state_module._dedup_list_by_key(
            "pmid", fallback_keys=("title", "source"),
        )
        current = [{}]
        update = [{}]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)


class TestM7OverriddenByField(unittest.TestCase):
    """Verify FinalToxicityAssessment TypedDict includes overridden_by."""

    def test_overridden_by_in_typed_dict_annotations(self):
        """overridden_by should be a declared field in FinalToxicityAssessment."""
        annotations = state_module.FinalToxicityAssessment.__annotations__
        self.assertIn("overridden_by", annotations)

    def test_overridden_by_is_str(self):
        """overridden_by should be typed as NotRequired[str]."""
        annotations = state_module.FinalToxicityAssessment.__annotations__
        # NotRequired[str] wraps str -- check the annotation string representation
        ann_str = str(annotations["overridden_by"])
        self.assertIn("str", ann_str)

    def test_dict_with_overridden_by_is_valid(self):
        """A dict with overridden_by should be constructable."""
        assessment: state_module.FinalToxicityAssessment = {
            "verdict": "non-toxic",
            "confidence": 0.9,
            "summary": "Human override",
            "overridden_by": "human",
        }
        self.assertEqual(assessment["overridden_by"], "human")

    def test_dict_without_overridden_by_is_valid(self):
        """A dict without overridden_by should still be valid (NotRequired)."""
        assessment: state_module.FinalToxicityAssessment = {
            "verdict": "toxic",
            "confidence": 0.8,
            "summary": "Bad",
        }
        self.assertNotIn("overridden_by", assessment)


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: L21
# ═══════════════════════════════════════════════════════════════════════

class TestL21ClearSentinel(unittest.TestCase):
    """CLEAR sentinel must be a class singleton."""

    def test_clear_is_class_instance(self):
        from agents.state import CLEAR, _Clear
        self.assertIsInstance(CLEAR, _Clear)

    def test_is_clear_update_recognises_sentinel(self):
        from agents.state import CLEAR, _is_clear_update
        self.assertTrue(_is_clear_update(CLEAR))


class TestAdmetoptStage1Contracts(unittest.TestCase):
    """Stage 1 data contracts and isolation helpers."""

    def test_candidate_id_uses_parent_candidate_pair(self):
        candidate_id = state_module.build_candidate_id("CCO", "CCN")
        self.assertEqual(len(candidate_id), 64)
        self.assertEqual(candidate_id, state_module.build_candidate_id("CCO", "CCN"))
        self.assertNotEqual(candidate_id, state_module.build_candidate_id("CCO", "CCC"))

    def test_optimization_run_id_changes_with_source_identity(self):
        request = {"query_mol": "CCO", "opt": {"hia": "positive"}}
        run_a = state_module.build_optimization_run_id(
            "manual_import",
            "artifact-a",
            request,
        )
        run_b = state_module.build_optimization_run_id(
            "experimental_http",
            "job-123",
            request,
        )
        self.assertEqual(len(run_a), 64)
        self.assertNotEqual(run_a, run_b)

    def test_evaluation_run_id_uses_full_subject_contract_key(self):
        run_a = state_module.build_evaluation_run_id(
            "opt-run",
            "candidate-a",
            "contract-1",
            "candidate",
        )
        run_b = state_module.build_evaluation_run_id(
            "opt-run",
            "candidate-a",
            "contract-2",
            "candidate",
        )
        self.assertNotEqual(run_a, run_b)

    def test_policy_hash_is_order_independent(self):
        left = {"policy_id": "detox-ranking-v1", "weights": {"tox": 0.5, "eff": 0.3}}
        right = {"weights": {"eff": 0.3, "tox": 0.5}, "policy_id": "detox-ranking-v1"}
        self.assertEqual(
            state_module.stable_policy_hash(left),
            state_module.stable_policy_hash(right),
        )

    def test_admetopt_request_and_job_are_first_class_graph_contracts(self):
        annotations = state_module.DrugToxState.__annotations__
        self.assertIn("detox_request", annotations)
        self.assertIn("admetopt_job", annotations)
        self.assertIn("optimization_context", annotations)
        self.assertIn("solubility_audit", annotations)

    def test_solubility_fields_are_declared_on_candidate_and_ranking_contracts(self):
        self.assertIn("solubility", state_module.OptimizationCandidate.__annotations__)
        ranking = state_module.CandidateRankingResult.__annotations__
        self.assertIn("solubility", ranking)
        self.assertIn("utility_weights", ranking)
        self.assertIn("log_utility_contributions", ranking)

    def test_structure_result_reducer_isolates_by_evaluation_run_id(self):
        reducer = state_module._dedup_list_by_key(
            "evaluation_run_id",
        )
        current = [{
            "evaluation_run_id": "eval-a",
            "candidate_id": "cand-a",
            "subject_id": "cand-a",
            "status": "completed",
        }]
        update = [{
            "evaluation_run_id": "eval-b",
            "candidate_id": "cand-b",
            "subject_id": "cand-b",
            "status": "completed",
        }]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)

    def test_compiled_graph_accumulates_baseline_and_candidate_results(self):
        """LangGraph must retain both isolated evaluations across nodes."""
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(state_module.DrugToxState)
        builder.add_node(
            "baseline",
            lambda _state: {
                "detox_request": {"query_mol": "CCO"},
                "structure_toxicity_results": [{
                    "evaluation_run_id": "eval-baseline",
                    "subject_role": "baseline",
                    "subject_id": "parent",
                    "status": "completed",
                }],
            },
        )
        builder.add_node(
            "candidate",
            lambda _state: {
                "admetopt_job": {"job_id": "9643"},
                "structure_toxicity_results": [{
                    "evaluation_run_id": "eval-candidate",
                    "subject_role": "candidate",
                    "subject_id": "candidate-a",
                    "status": "completed",
                }],
            },
        )
        builder.add_edge(START, "baseline")
        builder.add_edge("baseline", "candidate")
        builder.add_edge("candidate", END)

        result = builder.compile().invoke({
            "run_id": "test-run",
            "smiles": "CCO",
            "drug_name": "",
            "target_endpoints": ["DILI"],
        })

        self.assertEqual(result["detox_request"]["query_mol"], "CCO")
        self.assertEqual(result["admetopt_job"]["job_id"], "9643")
        self.assertEqual(
            [item["evaluation_run_id"] for item in result["structure_toxicity_results"]],
            ["eval-baseline", "eval-candidate"],
        )

    def test_paired_comparison_reducer_requires_full_composite_key(self):
        reducer = state_module._dedup_list_by_key(
            "optimization_run_id",
            "candidate_id",
            "evaluation_contract_hash",
        )
        current = [{
            "optimization_run_id": "opt-a",
            "candidate_id": "cand-1",
            "evaluation_contract_hash": "contract-a",
            "status": "completed",
        }]
        update = [{
            "optimization_run_id": "opt-a",
            "candidate_id": "cand-1",
            "evaluation_contract_hash": "contract-b",
            "status": "completed",
        }]
        result = reducer(current, update)
        self.assertEqual(len(result), 2)

    def test_contract_typed_dicts_expose_required_fields(self):
        self.assertIn("optimization_run_id", state_module.OptimizationCandidate.__annotations__)
        self.assertIn("candidate_id", state_module.OptimizationCandidate.__annotations__)
        self.assertIn("evaluation_run_id", state_module.StructureToxicityPredictionResult.__annotations__)
        self.assertIn("evaluation_contract_hash", state_module.PairedCandidateComparison.__annotations__)
        self.assertIn("final_rank", state_module.CandidateRankingResult.__annotations__)


if __name__ == "__main__":
    unittest.main()
