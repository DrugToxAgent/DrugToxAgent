"""
Cross-module end-to-end tests for DrugToxAgent.

Aggregates integration tests that span multiple modules, testing
the interaction between agents, tools, and graph orchestration.
"""

import io
import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch

import requests

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _mock_response(json_data=None, status_code=200, text="", headers=None):
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.headers = headers or {}
    if json_data is not None:
        resp.json.return_value = json_data
    else:
        resp.json.side_effect = ValueError("No JSON")
    resp.raise_for_status.return_value = None
    return resp


# ═══════════════════════════════════════════════════════════════════════
# From test_bugfixes_e2e.py: B2, B3, B11, AgentCompletedBackwardCompat
# ═══════════════════════════════════════════════════════════════════════

class TestB2FanInBarrierFailedAgent(unittest.TestCase):
    """Consensus must reach the failed-agents guard when toxicity fails."""

    def _make_state(self, *, tox_status="failed", structure_has_descriptors=True):
        state = {
            "agent_status": {
                "literature": {"status": "completed"},
                "structure": {"status": "completed"},
                "toxicity": {"status": tox_status},
            },
        }
        if structure_has_descriptors:
            state["structure_features"] = {"molecular_weight": 300, "descriptors": {"MW": 300}}
        else:
            state["structure_features"] = None
        return state

    def test_failed_toxicity_reaches_guard(self):
        """When toxicity fails, consensus must NOT abort to END."""
        from agents import graph

        state = self._make_state(tox_status="failed")
        with patch.object(graph, "consensus_agent_node") as mock_llm:
            result = graph._consensus_node(state)

        mock_llm.assert_not_called()
        self.assertIsInstance(result, dict)
        self.assertIsNone(result["final_toxicity_assessment"])
        errors = result.get("errors", [])
        self.assertTrue(any("failed" in e.get("message", "").lower() for e in errors))

    def test_completed_toxicity_reaches_llm(self):
        """When all agents complete, consensus must call the LLM."""
        from agents import graph

        state = self._make_state(tox_status="completed")
        with patch.object(graph, "_consensus_state_update_node") as mock_run:
            mock_run.return_value = {"final_toxicity_assessment": {"verdict": "toxic"}}
            result = graph._consensus_node(state)
        mock_run.assert_called_once()

    def test_pending_toxicity_blocks(self):
        """When toxicity is still running, barrier must wait (goto END)."""
        from agents import graph
        from langgraph.types import Command

        state = self._make_state(tox_status="pending")
        result = graph._consensus_node(state)
        self.assertIsInstance(result, Command)

    def test_consensus_status_is_skipped_on_failure(self):
        """When upstream fails, consensus should be marked 'skipped'."""
        from agents import graph

        state = self._make_state(tox_status="failed")
        with patch.object(graph, "consensus_agent_node"):
            result = graph._consensus_node(state)

        agent_status = result.get("agent_status", {})
        consensus_status = agent_status.get("consensus", {}).get("status")
        self.assertEqual(consensus_status, "skipped")

    def test_agent_finished_helper(self):
        """_agent_finished must accept both 'completed' and 'failed'."""
        from agents import graph

        state_ok = {"agent_status": {"toxicity": {"status": "completed"}}}
        state_fail = {"agent_status": {"toxicity": {"status": "failed"}}}
        state_pending = {"agent_status": {"toxicity": {"status": "pending"}}}
        state_empty = {"agent_status": {}}

        self.assertTrue(graph._agent_finished(state_ok, "toxicity"))
        self.assertTrue(graph._agent_finished(state_fail, "toxicity"))
        self.assertFalse(graph._agent_finished(state_pending, "toxicity"))
        self.assertFalse(graph._agent_finished(state_empty, "toxicity"))


class TestB3LLMClientRaisesOnError(unittest.TestCase):
    """_chat_completion must raise RuntimeError when all retries are exhausted."""

    def _make_client(self):
        from models.llm_client import LLMClient
        return LLMClient(api_key="test", base_url="https://fake.test", max_retries=2)

    def test_5xx_raises_runtime_error(self):
        client = self._make_client()
        resp = MagicMock()
        resp.status_code = 500
        resp.text = "internal server error"

        with patch("models.llm_client.requests.post", return_value=resp):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat("hi")
            self.assertIn("500", str(ctx.exception))

    def test_connection_error_raises_runtime_error(self):
        import requests as _requests
        client = self._make_client()

        with patch("models.llm_client.requests.post", side_effect=_requests.ConnectionError("refused")):
            with self.assertRaises(RuntimeError) as ctx:
                client.chat("hi")
            self.assertIn("refused", str(ctx.exception))

    def test_extract_structured_propagates_error(self):
        """extract_structured must propagate RuntimeError, not return None."""
        client = self._make_client()
        resp = MagicMock()
        resp.status_code = 500
        resp.text = "error"

        with patch("models.llm_client.requests.post", return_value=resp):
            with self.assertRaises(RuntimeError):
                client.extract_structured("give me JSON")

    def test_successful_call_still_works(self):
        client = self._make_client()
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [{"message": {"content": '{"key": "val"}'}}],
            "model": "test",
        }

        with patch("models.llm_client.requests.post", return_value=resp):
            result = client.extract_structured("hi")
        self.assertEqual(result, {"key": "val"})


class TestAgentCompletedBackwardCompat(unittest.TestCase):
    """Existing _agent_completed helper must still work for completed agents."""

    def test_completed_returns_true(self):
        from agents import graph
        state = {"agent_status": {"structure": {"status": "completed"}}}
        self.assertTrue(graph._agent_completed(state, "structure"))

    def test_failed_returns_false(self):
        from agents import graph
        state = {"agent_status": {"structure": {"status": "failed"}}}
        self.assertFalse(graph._agent_completed(state, "structure"))

    def test_absent_returns_false(self):
        from agents import graph
        self.assertFalse(graph._agent_completed({"agent_status": {}}, "structure"))


# ═══════════════════════════════════════════════════════════════════════
# From test_phase3_bugfixes_e2e.py: M15a, M15b, L1, L2
# ═══════════════════════════════════════════════════════════════════════

class TestM15aRetryNoSleepOnLastAttempt(unittest.TestCase):
    """On the final retry attempt, 429/5xx must break without sleeping."""

    def test_429_final_attempt_no_sleep(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake", max_retries=2)

        resp_429 = _mock_response(status_code=429, text="rate limited",
                                  headers={"Retry-After": "5"})

        with patch("models.llm_client.requests.post", return_value=resp_429):
            with patch("models.llm_client.time.sleep") as mock_sleep:
                with self.assertRaises(RuntimeError) as ctx:
                    client.chat("test")
                self.assertLessEqual(mock_sleep.call_count, 1)
                self.assertIn("429", str(ctx.exception))

    def test_500_final_attempt_no_sleep(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake", max_retries=2)

        resp_500 = _mock_response(status_code=500, text="internal error")

        with patch("models.llm_client.requests.post", return_value=resp_500):
            with patch("models.llm_client.time.sleep") as mock_sleep:
                with self.assertRaises(RuntimeError) as ctx:
                    client.chat("test")
                self.assertLessEqual(mock_sleep.call_count, 1)
                self.assertIn("500", str(ctx.exception))

    def test_429_then_200_succeeds(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake", max_retries=3)

        resp_429 = _mock_response(status_code=429, headers={"Retry-After": "1"})
        resp_200 = _mock_response(json_data={
            "choices": [{"message": {"content": "ok"}}],
            "model": "m",
        })

        with patch("models.llm_client.requests.post", side_effect=[resp_429, resp_200]):
            with patch("models.llm_client.time.sleep"):
                result = client.chat("test")
        self.assertEqual(result.content, "ok")

    def test_single_retry_no_sleep_at_all(self):
        """With max_retries=1, the only attempt is the last -- no sleep."""
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake", max_retries=1)

        resp_429 = _mock_response(status_code=429, headers={"Retry-After": "5"})

        with patch("models.llm_client.requests.post", return_value=resp_429):
            with patch("models.llm_client.time.sleep") as mock_sleep:
                with self.assertRaises(RuntimeError):
                    client.chat("test")
                mock_sleep.assert_not_called()


class TestM15bExtractStructuredPlainFences(unittest.TestCase):
    """extract_structured must parse JSON inside plain ``` fences."""

    def test_plain_backtick_fence(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake")
        body = '```\n{"key": "value"}\n```'
        resp = _mock_response(json_data={
            "choices": [{"message": {"content": body}}],
            "model": "m",
        })
        with patch("models.llm_client.requests.post", return_value=resp):
            result = client.extract_structured("test")
        self.assertEqual(result, {"key": "value"})

    def test_json_backtick_fence(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake")
        body = '```json\n{"a": 1}\n```'
        resp = _mock_response(json_data={
            "choices": [{"message": {"content": body}}],
            "model": "m",
        })
        with patch("models.llm_client.requests.post", return_value=resp):
            result = client.extract_structured("test")
        self.assertEqual(result, {"a": 1})

    def test_raw_json(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake")
        body = '{"direct": true}'
        resp = _mock_response(json_data={
            "choices": [{"message": {"content": body}}],
            "model": "m",
        })
        with patch("models.llm_client.requests.post", return_value=resp):
            result = client.extract_structured("test")
        self.assertEqual(result, {"direct": True})

    def test_non_json_returns_none(self):
        from models.llm_client import LLMClient
        client = LLMClient(api_key="k", base_url="https://fake")
        body = "This is just plain text."
        resp = _mock_response(json_data={
            "choices": [{"message": {"content": body}}],
            "model": "m",
        })
        with patch("models.llm_client.requests.post", return_value=resp):
            result = client.extract_structured("test")
        self.assertIsNone(result)


class TestL1NonePmidsFiltered(unittest.TestCase):
    """Empty <Id/> elements must not produce None in the PMID list."""

    @patch("tools.literature_tools._session")
    @patch("tools.literature_tools.time.sleep")
    def test_empty_id_element_skipped(self, mock_sleep, mock_session):
        from tools.literature_tools import query_pubmed_api
        esearch_xml = (
            '<eSearchResult><IdList>'
            '<Id>12345</Id>'
            '<Id/>'
            '<Id>67890</Id>'
            '</IdList></eSearchResult>'
        )
        esearch_resp = _mock_response(text=esearch_xml)

        efetch_xml = (
            '<PubmedArticleSet>'
            '<PubmedArticle><MedlineCitation><PMID>12345</PMID>'
            '<Article><ArticleTitle>T1</ArticleTitle></Article>'
            '</MedlineCitation></PubmedArticle>'
            '<PubmedArticle><MedlineCitation><PMID>67890</PMID>'
            '<Article><ArticleTitle>T2</ArticleTitle></Article>'
            '</MedlineCitation></PubmedArticle>'
            '</PubmedArticleSet>'
        )
        efetch_resp = _mock_response(text=efetch_xml)

        mock_session.get.side_effect = [esearch_resp, efetch_resp]
        result = query_pubmed_api("test", max_results=5)

        self.assertEqual(result["status"], "success")
        pmids = [a["pmid"] for a in result["data"]]
        self.assertIn("12345", pmids)
        self.assertIn("67890", pmids)
        self.assertNotIn(None, pmids)

    @patch("tools.literature_tools._session")
    @patch("tools.literature_tools.time.sleep")
    def test_all_empty_ids_returns_empty(self, mock_sleep, mock_session):
        from tools.literature_tools import query_pubmed_api
        esearch_xml = '<eSearchResult><IdList><Id/><Id/></IdList></eSearchResult>'
        esearch_resp = _mock_response(text=esearch_xml)
        mock_session.get.return_value = esearch_resp

        result = query_pubmed_api("test", max_results=5)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["data"], [])


class TestL2PubChemPharmacologyParsing(unittest.TestCase):
    """_fetch_pubchem_pharmacology must navigate StringWithMarkup correctly."""

    @patch("tools.literature_tools._session")
    def test_real_hierarchy_structure(self, mock_session):
        from tools.literature_tools import _fetch_pubchem_pharmacology
        api_response = {
            "Hierarchies": {
                "Hierarchy": [{
                    "SourceName": "PubChem",
                    "Node": [
                        {
                            "NodeID": "n1",
                            "Information": {
                                "Name": {
                                    "StringWithMarkup": {"String": "Wikipedia"}
                                }
                            },
                            "Match": True,
                        },
                        {
                            "NodeID": "n2",
                            "Information": {
                                "Name": {
                                    "StringWithMarkup": {"String": "Drug Approvals"}
                                }
                            },
                            "Match": True,
                        },
                        {
                            "NodeID": "n3",
                            "Information": {
                                "Name": {
                                    "StringWithMarkup": {"String": "No Match Here"}
                                }
                            },
                            # No "Match" key -- should be skipped
                        },
                    ],
                }]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_pharmacology(2244)
        self.assertIn("Wikipedia", result)
        self.assertIn("Drug Approvals", result)
        self.assertNotIn("No Match Here", result)

    @patch("tools.literature_tools._session")
    def test_stringwithmarkup_as_list(self, mock_session):
        from tools.literature_tools import _fetch_pubchem_pharmacology
        api_response = {
            "Hierarchies": {
                "Hierarchy": [{
                    "Node": [{
                        "NodeID": "n1",
                        "Information": {
                            "Name": {
                                "StringWithMarkup": [
                                    {"String": "DrugBank"}
                                ]
                            }
                        },
                        "Match": True,
                    }],
                }]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_pharmacology(2244)
        self.assertIn("DrugBank", result)

    @patch("tools.literature_tools._session")
    def test_empty_hierarchies(self, mock_session):
        from tools.literature_tools import _fetch_pubchem_pharmacology
        mock_session.get.return_value = _mock_response(json_data={})
        result = _fetch_pubchem_pharmacology(2244)
        self.assertEqual(result, "")

    @patch("tools.literature_tools._session")
    def test_no_matching_nodes(self, mock_session):
        from tools.literature_tools import _fetch_pubchem_pharmacology
        api_response = {
            "Hierarchies": {
                "Hierarchy": [{
                    "Node": [{
                        "NodeID": "n1",
                        "Information": {
                            "Name": {"StringWithMarkup": {"String": "Skip me"}}
                        },
                        # Match is absent
                    }],
                }]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)
        result = _fetch_pubchem_pharmacology(2244)
        self.assertEqual(result, "")

    @patch("tools.literature_tools._session")
    def test_limits_to_five_descriptors(self, mock_session):
        from tools.literature_tools import _fetch_pubchem_pharmacology
        nodes = []
        for i in range(10):
            nodes.append({
                "NodeID": f"n{i}",
                "Information": {
                    "Name": {"StringWithMarkup": {"String": f"Category {i}"}}
                },
                "Match": True,
            })
        api_response = {
            "Hierarchies": {
                "Hierarchy": [{"Node": nodes}]
            }
        }
        mock_session.get.return_value = _mock_response(json_data=api_response)

        result = _fetch_pubchem_pharmacology(2244)
        parts = [p.strip() for p in result.split(";")]
        self.assertEqual(len(parts), 5)


# ═══════════════════════════════════════════════════════════════════════
# From test_systematic_bugfixes_e2e.py: C2, C3, C4, C5, C6, E2E
# ═══════════════════════════════════════════════════════════════════════

class TestC2MockProbabilityLabelConsistency(unittest.TestCase):
    """Mock functions must not produce label="high" with probability=0.0."""

    def test_probability_never_zero(self):
        from tools.toxicity_tools import _mock_probability
        for seed in range(10000):
            prob = _mock_probability(seed)
            self.assertGreater(prob, 0.0, f"seed={seed} produced prob=0.0")

    def test_probability_never_one(self):
        from tools.toxicity_tools import _mock_probability
        for seed in range(10000):
            prob = _mock_probability(seed)
            self.assertLess(prob, 1.0, f"seed={seed} produced prob>=1.0")

    def test_high_label_always_has_nonzero_score(self):
        """When risk label is 'high', the probability must be > 0."""
        from tools.toxicity_tools import _mock_risk_label, _mock_probability
        for seed in range(10000):
            label = _mock_risk_label(seed)
            prob = _mock_probability(seed)
            if label == "high":
                self.assertGreater(prob, 0.0,
                                   f"seed={seed}: label='high' but prob={prob}")

    def test_low_label_has_reasonable_score(self):
        from tools.toxicity_tools import _mock_risk_label, _mock_probability
        for seed in range(10000):
            label = _mock_risk_label(seed)
            prob = _mock_probability(seed)
            if label == "low":
                self.assertLessEqual(prob, 1.0)


class TestC3UnknownUnitNeutralFallback(unittest.TestCase):
    """Unknown units must produce a neutral score, not max toxicity."""

    def test_unknown_unit_positive_returns_neutral(self):
        from agents.toxicity_agent import _normalize_score
        score, direction = _normalize_score(42.0, "unknown_unit")
        self.assertEqual(score, 0.5)

    def test_unknown_unit_zero_returns_zero(self):
        from agents.toxicity_agent import _normalize_score
        score, direction = _normalize_score(0.0, "mM")
        self.assertEqual(score, 0.0)

    def test_unknown_unit_negative_returns_zero(self):
        from agents.toxicity_agent import _normalize_score
        score, direction = _normalize_score(-5.0, "ug/mL")
        self.assertEqual(score, 0.0)

    def test_known_units_unchanged(self):
        from agents.toxicity_agent import _normalize_score
        score_p, _ = _normalize_score(0.8, "probability")
        self.assertEqual(score_p, 0.8)
        score_m, _ = _normalize_score(500, "mg/kg")
        self.assertAlmostEqual(score_m, 0.9)
        score_c, _ = _normalize_score(1, "class")
        self.assertAlmostEqual(score_c, 1.0)


class TestC4ModerateLabelVocabulary(unittest.TestCase):
    """format_prediction_results must handle both 'medium' and 'moderate'."""

    def _make_result(self, label):
        return [{
            "tool": "test_tool",
            "status": "mock",
            "endpoint_predictions": {
                "hepatotoxicity": {
                    "label": label,
                    "value": 0.7,
                    "unit": "probability",
                    "confidence": 0.5,
                },
            },
            "warnings": [],
        }]

    def test_medium_label_sets_overall_risk(self):
        from tools.toxicity_tools import format_prediction_results
        result = format_prediction_results(self._make_result("medium"))
        self.assertEqual(result["overall_risk"]["level"], "medium")

    def test_moderate_label_sets_overall_risk(self):
        from tools.toxicity_tools import format_prediction_results
        result = format_prediction_results(self._make_result("moderate"))
        self.assertEqual(result["overall_risk"]["level"], "moderate")

    def test_high_label_still_works(self):
        from tools.toxicity_tools import format_prediction_results
        result = format_prediction_results(self._make_result("high"))
        self.assertEqual(result["overall_risk"]["level"], "high")

    def test_low_label_still_works(self):
        from tools.toxicity_tools import format_prediction_results
        result = format_prediction_results(self._make_result("low"))
        self.assertEqual(result["overall_risk"]["level"], "low")

    def test_label_to_risk_maps_medium_to_moderate(self):
        from agents.toxicity_agent import _label_to_risk
        self.assertEqual(_label_to_risk("medium"), "moderate")
        self.assertEqual(_label_to_risk("moderate"), "moderate")
        self.assertEqual(_label_to_risk("high"), "high")
        self.assertEqual(_label_to_risk("low"), "low")


class TestC6TotalFailureDiagnostics(unittest.TestCase):
    """When all agents fail, consensus review must emit a warning."""

    def test_all_failed_agents_produces_warning(self):
        from agents.graph import FINALIZE_RUN_AUDIT, _consensus_review_node
        from langgraph.types import Command
        state = {
            "smiles": "CCO",
            "final_toxicity_assessment": None,
            "agent_status": {
                "structure": {"status": "failed"},
                "toxicity": {"status": "failed"},
                "literature": {"status": "failed"},
            },
            "errors": [
                {"node": "structure", "message": "RDKit crash"},
                {"node": "toxicity", "message": "API down"},
            ],
        }
        result = _consensus_review_node(state)
        self.assertIsInstance(result, Command)
        self.assertEqual(result.goto, FINALIZE_RUN_AUDIT)
        update = result.update
        self.assertIn("warnings", update)
        self.assertTrue(any("failed" in w for w in update["warnings"]))

    def test_no_assessment_no_failures_is_silent(self):
        from agents.graph import FINALIZE_RUN_AUDIT, _consensus_review_node
        from langgraph.types import Command
        state = {
            "smiles": "CCO",
            "final_toxicity_assessment": None,
            "agent_status": {
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
                "literature": {"status": "completed"},
            },
            "errors": [],
        }
        result = _consensus_review_node(state)
        self.assertIsInstance(result, Command)
        self.assertEqual(result.goto, FINALIZE_RUN_AUDIT)
        self.assertNotIn("warnings", result.update)

    def test_partial_failure_with_assessment_proceeds(self):
        from agents.graph import FINALIZE_RUN_AUDIT, _consensus_review_node
        from langgraph.types import Command
        state = {
            "smiles": "CCO",
            "final_toxicity_assessment": {
                "verdict": "non-toxic",
                "confidence": 0.7,
            },
            "agent_status": {
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
                "literature": {"status": "failed"},
                "consensus": {"status": "completed"},
            },
            "errors": [{"node": "literature", "message": "timeout"}],
            "rescue_round_evaluations": [],
        }
        result = _consensus_review_node(state)
        self.assertIsInstance(result, Command)
        self.assertEqual(result.goto, FINALIZE_RUN_AUDIT)


class TestEndToEndPipelineSanity(unittest.TestCase):
    """Smoke tests ensuring bug fixes don't break the integrated pipeline."""

    def test_toxicity_agent_handles_all_mock_tools(self):
        from agents.toxicity_agent import toxicity_agent_node
        state = {
            "smiles": "CCO",
            "drug_name": "ethanol",
            "run_id": "e2e-test",
            "target_endpoints": ["hepatotoxicity", "herg", "ames"],
            "structure_features": {"descriptors": {"MW": 46.0}},
            "config": {"deeptoxlab": {"enabled": False}},
        }
        result = toxicity_agent_node(state)
        self.assertIn("toxicity_predictions", result)
        self.assertIn("aggregated_predictions", result)
        predictions = result["toxicity_predictions"]
        self.assertIsInstance(predictions, list)
        self.assertGreater(len(predictions), 0)
        for p in predictions:
            self.assertIn("score", p)
            self.assertGreaterEqual(p["score"], 0.0)
            self.assertLessEqual(p["score"], 1.0)
            self.assertIn("risk", p)
            self.assertIn(p["risk"], ("high", "moderate", "low", "inconclusive"))

    def test_toxicity_agent_empty_smiles_returns_unknown(self):
        from agents.toxicity_agent import toxicity_agent_node
        state = {
            "smiles": "",
            "drug_name": "",
            "run_id": "e2e-test-empty",
            "config": {"deeptoxlab": {"enabled": False}},
        }
        result = toxicity_agent_node(state)
        self.assertEqual(result["toxicity_predictions"], [])
        self.assertEqual(result["aggregated_predictions"], {})

    def test_normalize_score_roundtrip_with_mock_data(self):
        """Scores from mock tools must survive normalization without extreme values."""
        from tools.toxicity_tools import (
            call_admetlab_api, call_protox_api, run_toxcsm_model,
            format_prediction_results, _stable_int_from_text,
        )
        from agents.toxicity_agent import _to_state_predictions
        smiles = "CC(=O)Oc1ccccc1C(=O)O"
        endpoints = ["hepatotoxicity", "herg", "ames"]
        seed = _stable_int_from_text(f"admetlab|{smiles}")

        tools = [
            call_admetlab_api(smiles, endpoints),
            call_protox_api(smiles),
            run_toxcsm_model(smiles),
        ]
        formatted = format_prediction_results(tools, endpoints)
        predictions, aggregated = _to_state_predictions(formatted, endpoints)

        for p in predictions:
            self.assertGreaterEqual(p["score"], 0.0)
            self.assertLessEqual(p["score"], 1.0)

        for ep, agg in aggregated.items():
            self.assertIn("mean_score", agg)
            if agg["mean_score"] is not None:
                self.assertGreaterEqual(agg["mean_score"], 0.0)
                self.assertLessEqual(agg["mean_score"], 1.0)

        for endpoint in formatted["toxicity_summary"]["endpoints"].values():
            if endpoint["valid_tool_count"] < 2:
                self.assertIsNone(endpoint["endpoint_score"])
            else:
                self.assertGreaterEqual(endpoint["endpoint_score"], 0.0)
                self.assertLessEqual(endpoint["endpoint_score"], 1.0)

    def test_consensus_node_barrier_with_failed_agents(self):
        """Consensus node must detect failed agents and skip LLM call."""
        from agents.graph import _consensus_node
        state = {
            "smiles": "CCO",
            "agent_status": {
                "literature": {"status": "failed"},
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
            },
            "structure_features": {"descriptors": {"MW": 46.0}},
            "literature_evidence": [],
            "toxicity_predictions": [],
            "aggregated_predictions": {},
        }
        result = _consensus_node(state)
        self.assertIsNone(result.get("final_toxicity_assessment"))
        self.assertIn("errors", result)


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: H1, M1, H8, L1, L2, L12
# ═══════════════════════════════════════════════════════════════════════

class TestH1ConsensusBarrierDeadlock(unittest.TestCase):
    """The consensus barrier must recognise 'failed' as a terminal state."""

    def _make_state(self, **overrides):
        base = {
            "agent_status": {
                "literature": {"status": "completed"},
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
                "consensus": {"status": "pending"},
                "rescue": {},
            },
            "rescue": {},
        }
        base["agent_status"].update(overrides.pop("agent_status", {}))
        base.update(overrides)
        return base

    def test_agent_finished_recognises_failed(self):
        from agents.graph import _agent_finished
        state = self._make_state(agent_status={"literature": {"status": "failed"}})
        self.assertTrue(_agent_finished(state, "literature"))

    def test_agent_finished_recognises_completed(self):
        from agents.graph import _agent_finished
        state = self._make_state()
        self.assertTrue(_agent_finished(state, "literature"))

    def test_agent_finished_rejects_pending(self):
        from agents.graph import _agent_finished
        state = self._make_state(agent_status={"literature": {"status": "pending"}})
        self.assertFalse(_agent_finished(state, "literature"))

    def test_barrier_passes_with_failed_literature(self):
        """When AGENT_LITERATURE is 'failed', the barrier should still pass."""
        from agents.graph import _consensus_node
        state = self._make_state(
            agent_status={
                "literature": {"status": "failed"},
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
            },
            structure_features={"descriptors": {"MW": 300}},
            toxicity_predictions=[],
            aggregated_predictions={},
            literature_evidence=[],
            errors=[],
            warnings=[],
        )
        result = _consensus_node(state)
        # Should NOT return Command(goto=END); should proceed to LLM call
        from langgraph.types import Command
        if isinstance(result, Command):
            self.assertNotEqual(result.goto, "__END__",
                                "Barrier should not block when literature failed")

    def test_barrier_passes_with_failed_structure(self):
        from agents.graph import _consensus_node
        state = self._make_state(
            agent_status={
                "literature": {"status": "completed"},
                "structure": {"status": "failed"},
                "toxicity": {"status": "completed"},
            },
            structure_features={"descriptors": {"MW": 300}},
            toxicity_predictions=[],
            aggregated_predictions={},
            literature_evidence=[],
            errors=[],
            warnings=[],
        )
        from agents.graph import _consensus_node
        result = _consensus_node(state)
        from langgraph.types import Command
        if isinstance(result, Command):
            self.assertNotEqual(result.goto, "__END__")


class TestM1FailedAgentGuardIncludesLiterature(unittest.TestCase):
    """The failed_agents list must include AGENT_LITERATURE."""

    def test_guard_catches_literature_failure(self):
        from agents.graph import (
            AGENT_LITERATURE, AGENT_STRUCTURE, AGENT_TOXICITY, _consensus_node,
        )
        from langgraph.types import Command

        state = {
            "agent_status": {
                "literature": {"status": "failed"},
                "structure": {"status": "completed"},
                "toxicity": {"status": "completed"},
                "consensus": {"status": "pending"},
                "rescue": {},
            },
            "rescue": {},
            "structure_features": {"descriptors": {"MW": 300}},
            "toxicity_predictions": [],
            "aggregated_predictions": {},
            "literature_evidence": [],
            "errors": [],
            "warnings": [],
        }
        result = _consensus_node(state)
        if isinstance(result, Command):
            errors = result.update.get("errors", [])
            self.assertTrue(
                any("literature" in str(e).lower() for e in errors) or result.goto == "__END__",
                "Failed LITERATURE should be caught by the guard",
            )


class TestH8LoggerStderr(unittest.TestCase):
    """_emit must write to stderr so stdout remains clean for JSON output."""

    def test_emit_goes_to_stderr(self):
        from utils.logger import _emit
        captured_err = io.StringIO()
        with patch("sys.stderr", captured_err):
            _emit({"type": "test", "msg": "hello"})
        self.assertIn("hello", captured_err.getvalue())

    def test_emit_does_not_go_to_stdout(self):
        from utils.logger import _emit
        captured_out = io.StringIO()
        with patch("sys.stdout", captured_out):
            _emit({"type": "test", "msg": "hello"})
        self.assertEqual(captured_out.getvalue(), "")


class TestL12TimeImportAtTop(unittest.TestCase):
    """import time must be at module top, not inside loops."""

    def test_time_at_top(self):
        import inspect
        from models.llm_client import LLMClient
        source = inspect.getsource(inspect.getmodule(LLMClient))
        lines = source.split('\n')
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped == "import time":
                indent = len(line) - len(line.lstrip())
                self.assertEqual(indent, 0,
                                 f"'import time' at line {i} should be at module top level")


if __name__ == "__main__":
    unittest.main()
