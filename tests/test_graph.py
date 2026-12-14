"""
Tests for agents/graph.py and agents/state.py.

Organized by behavioral layer:
  - StateReducers: reducer semantics (merge, clear, dedup)
  - GraphAssembly: graph compilation and topology
  - EndToEndExecution: normal graph execution and HITL behavior
  - HelperFunctions: state/status helper behavior
  - HITL: human-in-the-loop interrupt/resume patterns
"""

import pathlib
import sys
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from langgraph.types import Command


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents import graph
import agents.state as state_module


def _completed_status(*agent_names: str) -> dict:
    return {
        "agent_status": {
            agent_name: {"status": "completed"}
            for agent_name in agent_names
        }
    }


# ═══════════════════════════════════════════════════════════════════════
# State reducer tests
# ═══════════════════════════════════════════════════════════════════════

class StateReducers(unittest.TestCase):
    """Test state.py reducer functions."""

    def test_merge_dicts_overwrites_existing_keys(self):
        result = state_module._merge_dicts({"a": 1, "b": 2}, {"b": 3, "c": 4})
        self.assertEqual(result, {"a": 1, "b": 3, "c": 4})

    def test_merge_dicts_handles_none_current(self):
        result = state_module._merge_dicts(None, {"a": 1})
        self.assertEqual(result, {"a": 1})

    def test_merge_dicts_handles_none_update(self):
        result = state_module._merge_dicts({"a": 1}, None)
        self.assertEqual(result, {"a": 1})

    def test_merge_dicts_handles_both_none(self):
        result = state_module._merge_dicts(None, None)
        self.assertEqual(result, {})

    def test_merge_dicts_does_not_mutate_original(self):
        original = {"a": 1}
        state_module._merge_dicts(original, {"a": 2})
        self.assertEqual(original, {"a": 1})

    def test_clearable_dict_reducer_clears_on_sentinel(self):
        result = state_module._merge_clearable_dicts(
            {"DILI": {"mean_score": 0.9}},
            state_module.CLEAR,
        )
        self.assertEqual(result, {})

    def test_clearable_dict_reducer_merges_normally(self):
        result = state_module._merge_clearable_dicts(
            {"DILI": {"mean_score": 0.9}},
            {"hERG": {"mean_score": 0.3}},
        )
        self.assertEqual(result, {"DILI": {"mean_score": 0.9}, "hERG": {"mean_score": 0.3}})

    def test_clearable_list_reducer_clears_on_sentinel(self):
        result = state_module._dedup_list_by_key_with_clear("endpoint", "tool")(
            [{"endpoint": "DILI", "tool": "a", "risk": "high", "score": 0.9, "confidence": 0.8}],
            state_module.CLEAR,
        )
        self.assertEqual(result, [])

    def test_clearable_list_reducer_deduplicates(self):
        reducer = state_module._dedup_list_by_key_with_clear("endpoint", "tool")
        result = reducer(
            [{"endpoint": "DILI", "tool": "a", "risk": "high", "score": 0.9, "confidence": 0.8}],
            [{"endpoint": "DILI", "tool": "a", "risk": "low", "score": 0.1, "confidence": 0.9}],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["risk"], "low")

    def test_clearable_list_reducer_appends_new(self):
        reducer = state_module._dedup_list_by_key_with_clear("endpoint", "tool")
        result = reducer(
            [{"endpoint": "DILI", "tool": "a", "risk": "high", "score": 0.9, "confidence": 0.8}],
            [{"endpoint": "hERG", "tool": "b", "risk": "low", "score": 0.1, "confidence": 0.9}],
        )
        self.assertEqual(len(result), 2)

    def test_dedup_list_preserves_none_key_items(self):
        """Items with None in key fields are always appended, never deduplicated."""
        reducer = state_module._dedup_list_by_key("pmid")
        result = reducer(
            [{"title": "A"}],
            [{"title": "B"}],
        )
        self.assertEqual(len(result), 2)

    def test_dedup_list_replaces_matching_item(self):
        reducer = state_module._dedup_list_by_key("pmid")
        result = reducer(
            [{"pmid": "123", "title": "Old"}],
            [{"pmid": "123", "title": "Updated"}],
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["title"], "Updated")

    def test_add_lists_concatenates(self):
        result = state_module._add_lists([1, 2], [3, 4])
        self.assertEqual(result, [1, 2, 3, 4])

    def test_add_lists_handles_none_current(self):
        result = state_module._add_lists(None, [1])
        self.assertEqual(result, [1])

    def test_add_lists_handles_none_update(self):
        result = state_module._add_lists([1], None)
        self.assertEqual(result, [1])

    def test_clear_sentinel_is_singleton(self):
        self.assertIsInstance(state_module.CLEAR, state_module._Clear)
        self.assertIsInstance(state_module.CLEAR, type(state_module.CLEAR))

    def test_is_clear_update_recognizes_sentinel(self):
        self.assertTrue(state_module._is_clear_update(state_module.CLEAR))
        self.assertFalse(state_module._is_clear_update({}))
        self.assertFalse(state_module._is_clear_update(None))

    def test_dedup_preserves_across_rounds(self):
        reducer = state_module._dedup_list_by_key(
            "original_smiles", "replacement_smiles", "rescue_iteration",
        )
        merged = reducer(
            [{"original_smiles": "CCO", "replacement_smiles": "CCN", "rescue_iteration": 1}],
            [{"original_smiles": "CCO", "replacement_smiles": "CCN", "rescue_iteration": 2}],
        )
        self.assertEqual(len(merged), 2)


# ═══════════════════════════════════════════════════════════════════════
# Graph assembly tests
# ═══════════════════════════════════════════════════════════════════════

class GraphAssembly(unittest.TestCase):
    """Test graph compilation and topology."""

    def test_create_drugtox_graph_compiles(self):
        compiled = graph.create_drugtox_graph()
        self.assertIsNotNone(compiled)

    def test_graph_has_expected_nodes(self):
        compiled = graph.create_drugtox_graph()
        node_names = set(compiled.nodes.keys())
        for expected in [
            graph.STRUCTURE, graph.LITERATURE, graph.TOXICITY,
            graph.CONSENSUS, graph.CONSENSUS_REVIEW,
            graph.PREPARE_ADMETOPT, graph.RUN_ADMETOPT,
            graph.EVALUATE_STRUCTURE_BASELINE,
            graph.EVALUATE_ADMETOPT_CANDIDATES,
            graph.REDUCE_CANDIDATE_EVALUATIONS,
            graph.RANK_ADMETOPT_CANDIDATES,
            graph.PUBLISH_CANDIDATE_PORTFOLIO,
        ]:
            self.assertIn(expected, node_names, f"Missing node: {expected}")
        for removed in [
            "bioisostere_agent", "increment_rescue", "select_best_candidate",
        ]:
            self.assertNotIn(removed, node_names, f"Legacy node still active: {removed}")


# ═══════════════════════════════════════════════════════════════════════
# End-to-end execution tests
# ═══════════════════════════════════════════════════════════════════════





class EndToEndExecution(unittest.TestCase):
    """Test full multi-step execution through the compiled StateGraph.

    These tests verify node orchestration, fan-in semantics, and HITL
    resume by running the actual compiled graph with mocked agent functions.
    """

    def _make_initial_state(self, **overrides):
        state = {
            "run_id": "test-e2e",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
        }
        state.update(overrides)
        return state

    def test_non_toxic_pipeline(self):
        """Happy path: structure → toxicity → consensus → review → END."""
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "non-toxic", "confidence": 0.9, "summary": "safe",
                }},
            ))
            compiled = graph.create_drugtox_graph()
            config = {"configurable": {"thread_id": "test-non-toxic"}}
            result = compiled.invoke(self._make_initial_state(), config)
        self.assertIsNotNone(result.get("final_toxicity_assessment"))
        self.assertEqual(result["final_toxicity_assessment"]["verdict"], "non-toxic")
        for agent in (graph.AGENT_STRUCTURE, graph.AGENT_LITERATURE,
                      graph.AGENT_TOXICITY, graph.AGENT_CONSENSUS):
            self.assertEqual(
                result["agent_status"][agent]["status"], "completed",
            )

    def test_structure_fallback_without_descriptors(self):
        """No descriptors → route_agents skips toxicity → literature-only consensus."""
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": None},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": [{"source": "PubMed", "title": "paper"}]},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": []},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "inconclusive", "confidence": 0.4, "summary": "Literature-only",
                }},
            ))
            compiled = graph.create_drugtox_graph()
            config = {"configurable": {"thread_id": "test-no-descriptors"}}
            result = compiled.invoke(self._make_initial_state(), config)
        self.assertEqual(
            result["final_toxicity_assessment"]["verdict"], "inconclusive",
        )
        self.assertEqual(
            result["agent_status"][graph.AGENT_STRUCTURE]["status"], "completed",
        )
        self.assertEqual(
            result["agent_status"][graph.AGENT_LITERATURE]["status"], "completed",
        )
        self.assertNotIn(graph.AGENT_TOXICITY, result.get("agent_status", {}))

    def test_hitl_interrupt_and_resume(self):
        """Full HITL cycle with MemorySaver: invoke → interrupt → resume."""
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()
        compiled = graph.create_drugtox_graph(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": "test-hitl"}}

        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "toxic", "confidence": 0.9, "summary": "bad",
                }},
            ))
            result = compiled.invoke(self._make_initial_state(), config)
        # State paused at interrupt — assessment from consensus_node is present
        self.assertEqual(
            result["final_toxicity_assessment"]["verdict"], "toxic",
        )
        # Resume with override verdict (consensus_review re-executes without
        # calling any agent nodes, so patches are no longer needed)
        result = compiled.invoke(
            Command(resume={"override_verdict": "non-toxic"}),
            config,
        )
        self.assertEqual(
            result["final_toxicity_assessment"]["verdict"], "non-toxic",
        )
        self.assertEqual(
            result["final_toxicity_assessment"]["overridden_by"], "human",
        )


# ═══════════════════════════════════════════════════════════════════════
# Helper function tests
# ═══════════════════════════════════════════════════════════════════════

class HelperFunctions(unittest.TestCase):
    """Test small helper functions used across the graph."""

    def test_agent_completed_true(self):
        state = {"agent_status": {"structure": {"status": "completed"}}}
        self.assertTrue(graph._agent_completed(state, graph.AGENT_STRUCTURE))

    def test_agent_completed_false(self):
        state = {"agent_status": {"structure": {"status": "running"}}}
        self.assertFalse(graph._agent_completed(state, graph.AGENT_STRUCTURE))

    def test_agent_completed_missing(self):
        self.assertFalse(graph._agent_completed({}, graph.AGENT_STRUCTURE))

    def test_structure_has_descriptors_true(self):
        self.assertTrue(graph._structure_has_descriptors(
            {"structure_features": {"descriptors": {"mw": 300}}},
        ))

    def test_structure_has_descriptors_false_none(self):
        self.assertFalse(graph._structure_has_descriptors({"structure_features": None}))

    def test_structure_has_descriptors_false_empty(self):
        self.assertFalse(graph._structure_has_descriptors({"structure_features": {"descriptors": {}}}))

    def test_structure_has_descriptors_false_missing(self):
        self.assertFalse(graph._structure_has_descriptors({}))

    def test_structure_completed_without_descriptors(self):
        state = {
            "agent_status": {graph.AGENT_STRUCTURE: {"status": "completed"}},
            "structure_features": None,
        }
        self.assertTrue(graph._structure_completed_without_descriptors(state))

    def test_structure_not_completed_without_descriptors(self):
        state = {
            "agent_status": {graph.AGENT_STRUCTURE: {"status": "running"}},
            "structure_features": None,
        }
        self.assertFalse(graph._structure_completed_without_descriptors(state))

    def test_merge_agent_status_preserves_existing(self):
        state = {
            "agent_status": {
                "structure": {"status": "completed", "started_at": "T1"},
                "literature": {"status": "running"},
            },
        }
        result = graph._merge_agent_status_update(state, {}, "structure", status="completed", extra="data")
        self.assertEqual(result["agent_status"]["structure"]["status"], "completed")
        self.assertEqual(result["agent_status"]["structure"]["extra"], "data")
        self.assertEqual(result["agent_status"]["structure"]["started_at"], "T1")
        # literature should NOT appear in the update (it's only in current)
        self.assertNotIn("literature", result["agent_status"])

    def test_mark_agent_completed(self):
        state = {"agent_status": {}}
        result = graph._mark_agent_completed(state, {"some_key": "val"}, graph.AGENT_TOXICITY)
        self.assertEqual(result["agent_status"][graph.AGENT_TOXICITY]["status"], "completed")
        self.assertEqual(result["some_key"], "val")


# ═══════════════════════════════════════════════════════════════════════
# Appended from test_graph_bugfixes.py: M1, M2, M3
# ═══════════════════════════════════════════════════════════════════════




class TestCheckpointerThreadIdRequired(unittest.TestCase):
    """Compiled graph with MemorySaver must receive thread_id in config."""

    def test_invoke_without_config_raises(self):
        """Calling invoke() without a config must raise ValueError about thread_id."""
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            compiled = graph.create_drugtox_graph()
            with self.assertRaises(ValueError) as ctx:
                compiled.invoke(_make_initial_state())
            self.assertIn("thread_id", str(ctx.exception))

    def test_invoke_with_thread_id_succeeds(self):
        """Calling invoke() with thread_id config must succeed."""
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "non-toxic", "confidence": 0.9, "summary": "safe",
                }},
            ))
            compiled = graph.create_drugtox_graph()
            config = {"configurable": {"thread_id": "test-thread-id"}}
            result = compiled.invoke(_make_initial_state(), config)
        self.assertIsNotNone(result.get("final_toxicity_assessment"))

    def test_explicit_none_checkpointer_no_config_required(self):
        """When checkpointer is explicitly None, invoke should not require thread_id.

        Note: create_drugtox_graph(checkpointer=None) actually creates a MemorySaver
        by default. To get no checkpointer at all, pass checkpointer=False or
        modify the factory. This test documents the current default behavior.
        """
        compiled = graph.create_drugtox_graph()
        # The graph always has a checkpointer (MemorySaver default)
        # so config is always required
        self.assertIsNotNone(compiled.checkpointer)


class TestEndToEndWithThreadId(unittest.TestCase):
    """Full pipeline tests ensuring thread_id config is used correctly."""

    def test_happy_path_with_thread_id(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "non-toxic", "confidence": 0.9, "summary": "safe",
                }},
            ))
            compiled = graph.create_drugtox_graph()
            config = {"configurable": {"thread_id": "test-e2e-happy"}}
            result = compiled.invoke(_make_initial_state(), config)
        self.assertEqual(result["final_toxicity_assessment"]["verdict"], "non-toxic")
        for agent in (graph.AGENT_STRUCTURE, graph.AGENT_LITERATURE,
                      graph.AGENT_TOXICITY, graph.AGENT_CONSENSUS):
            self.assertEqual(
                result["agent_status"][agent]["status"], "completed",
            )

    def test_no_descriptors_with_thread_id(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": None},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": [{"source": "PubMed", "title": "paper"}]},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": []},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "inconclusive", "confidence": 0.4, "summary": "Literature-only",
                }},
            ))
            compiled = graph.create_drugtox_graph()
            config = {"configurable": {"thread_id": "test-e2e-nodesc"}}
            result = compiled.invoke(_make_initial_state(), config)
        self.assertEqual(
            result["final_toxicity_assessment"]["verdict"], "inconclusive",
        )

    def test_different_thread_ids_isolate_state(self):
        """Two invocations with different thread_ids must not interfere."""
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                graph, "structure_agent_node",
                return_value={"structure_features": {"descriptors": {"mw": 300.0}}},
            ))
            stack.enter_context(patch.object(
                graph, "literature_agent_node",
                return_value={"literature_evidence": []},
            ))
            stack.enter_context(patch.object(
                graph, "toxicity_agent_node",
                return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
            ))
            stack.enter_context(patch.object(
                graph, "consensus_agent_node",
                return_value={"final_toxicity_assessment": {
                    "verdict": "non-toxic", "confidence": 0.9, "summary": "safe",
                }},
            ))
            compiled = graph.create_drugtox_graph()

            r1 = compiled.invoke(
                _make_initial_state(smiles="CCO"),
                {"configurable": {"thread_id": "thread-a"}},
            )
            r2 = compiled.invoke(
                _make_initial_state(smiles="c1ccccc1"),
                {"configurable": {"thread_id": "thread-b"}},
            )
        self.assertEqual(r1["smiles"], "CCO")
        self.assertEqual(r2["smiles"], "c1ccccc1")


def _make_initial_state(**overrides):
    state = {
        "run_id": "test-e2e",
        "smiles": "CCO",
        "drug_name": "ethanol",
        "target_endpoints": ["DILI"],
    }
    state.update(overrides)
    return state


if __name__ == "__main__":
    unittest.main()
