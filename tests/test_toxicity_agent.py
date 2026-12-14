"""
Tests for agents/toxicity_agent.py and tools/toxicity_tools.py.

Covers:
  - Toxicity agent node error handling (tool call failures)
  - ADMETlab Referer header
  - aggregate_predictions endpoint forwarding
  - format_prediction_results evidence population
  - LD50 range normalization (GHS Class 5)
  - Mock LD50/toxicity_class consistency
  - predict_* function error handling
"""

import pathlib
import sys
import unittest
from hashlib import sha256
from contextlib import ExitStack
from unittest.mock import patch, MagicMock

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.toxicity_agent import toxicity_agent_node


def _base_state(**overrides):
    state = {
        "smiles": "CCO",
        "drug_name": "ethanol",
        "run_id": "test-run",
        "target_endpoints": ["hepatotoxicity", "herg", "ames"],
        "config": {"deeptoxlab": {"enabled": False}, "reference_evidence": {"allow_network": False}},
    }
    state.update(overrides)
    return state


def _make_tool_result(tool_name, status="mock"):
    return {
        "tool": tool_name,
        "input_smiles": "CCO",
        "status": status,
        "endpoint_predictions": {
            "hepatotoxicity": {
                "label": "low",
                "value": 0.1,
                "unit": "probability",
                "confidence": 0.5,
                "note": "test data",
            },
        },
        "tool_specific_predictions": {},
        "structural_alerts": [],
        "visualization_payloads": {},
        "parsed": {},
        "warnings": [],
        "raw": {},
    }


# ═══════════════════════════════════════════════════════════════════════
# From test_toxicity_agent_error_handling.py
# ═══════════════════════════════════════════════════════════════════════

class ToxicityAgentErrorHandling(unittest.TestCase):
    """Test that toxicity_agent_node handles tool failures gracefully."""

    def test_single_tool_failure_continues_with_others(self):
        """When call_admetlab_api raises, other tools still run."""
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                side_effect=ConnectionError("network timeout"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                return_value=_make_tool_result("ProTox-3.0"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                return_value=_make_tool_result("toxCSM"),
            ))
            result = toxicity_agent_node(_base_state())
        self.assertIn("toxicity_predictions", result)
        self.assertIn("aggregated_predictions", result)
        tool_names = {p["tool"] for p in result["toxicity_predictions"]}
        self.assertIn("ProTox-3.0", tool_names)
        self.assertIn("toxCSM", tool_names)

    def test_all_tools_fail_node_still_returns(self):
        """When all three tool calls raise, the node returns without crashing."""
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                side_effect=TimeoutError("API timeout"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                side_effect=ValueError("malformed response"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                side_effect=RuntimeError("model unavailable"),
            ))
            result = toxicity_agent_node(_base_state())
        self.assertIn("toxicity_predictions", result)
        self.assertIn("aggregated_predictions", result)
        self.assertIsInstance(result["toxicity_predictions"], list)
        self.assertIsInstance(result["aggregated_predictions"], dict)

    def test_error_tool_appears_in_successful_predictions(self):
        """A failed tool with overlapping endpoints still has its tool name
        visible via other tools that succeeded for those same endpoints."""
        admet_result = _make_tool_result("ADMETlab 3.0")
        protox_result = _make_tool_result("ProTox-3.0")
        protox_result["endpoint_predictions"]["herg"] = {
            "label": "low", "value": 0.2, "unit": "probability",
            "confidence": 0.5, "note": "test",
        }
        toxcsm_result = _make_tool_result("toxCSM")
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                side_effect=ConnectionError("network down"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                return_value=protox_result,
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                return_value=toxcsm_result,
            ))
            result = toxicity_agent_node(_base_state())
        tool_names = {p["tool"] for p in result["toxicity_predictions"]}
        self.assertIn("ProTox-3.0", tool_names)
        self.assertIn("toxCSM", tool_names)

    def test_error_tool_propagates_warning_in_details(self):
        """Failed tool produces predictions with tool_status='error' in details."""
        admet_result = _make_tool_result("ADMETlab 3.0")
        admet_result["status"] = "error"
        admet_result["warnings"] = ["API failed"]
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                return_value=admet_result,
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                return_value=_make_tool_result("ProTox-3.0"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                return_value=_make_tool_result("toxCSM"),
            ))
            result = toxicity_agent_node(_base_state())
        admet_entries = [
            p for p in result["toxicity_predictions"]
            if p["tool"] == "ADMETlab 3.0"
        ]
        self.assertTrue(len(admet_entries) > 0)
        for entry in admet_entries:
            self.assertEqual(entry["details"]["tool_status"], "error")

    def test_no_smiles_returns_early(self):
        """Empty SMILES returns early without calling any tools."""
        with patch("agents.toxicity_agent.call_admetlab_api") as mock_admet:
            result = toxicity_agent_node(_base_state(smiles=""))
        mock_admet.assert_not_called()
        self.assertIn("toxicity_predictions", result)

    def test_mid_tool_failure_does_not_skip_later_tools(self):
        """When the middle tool (call_protox_api) fails, run_toxcsm_model still runs."""
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                return_value=_make_tool_result("ADMETlab 3.0"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                side_effect=RuntimeError("service unavailable"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                return_value=_make_tool_result("toxCSM"),
            ))
            result = toxicity_agent_node(_base_state())
        tool_names = {p["tool"] for p in result["toxicity_predictions"]}
        self.assertIn("ADMETlab 3.0", tool_names)
        self.assertIn("toxCSM", tool_names)
        self.assertNotIn("ProTox-3.0", tool_names)

    def test_generic_exception_is_caught(self):
        """A bare Exception subclass is also caught gracefully."""
        with ExitStack() as stack:
            stack.enter_context(patch(
                "agents.toxicity_agent.call_admetlab_api",
                side_effect=Exception("unexpected failure"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.call_protox_api",
                return_value=_make_tool_result("ProTox-3.0"),
            ))
            stack.enter_context(patch(
                "agents.toxicity_agent.run_toxcsm_model",
                return_value=_make_tool_result("toxCSM"),
            ))
            result = toxicity_agent_node(_base_state())
        self.assertIn("toxicity_predictions", result)


# ═══════════════════════════════════════════════════════════════════════
# From test_tools_error_handling.py: TestAdmetlabRefererHeader
# ═══════════════════════════════════════════════════════════════════════

class TestAdmetlabRefererHeader(unittest.TestCase):
    """H4: verify that the ADMETlab POST includes a Referer header."""

    def _make_session_mock(self):
        session = MagicMock()
        response_get = MagicMock()
        response_get.text = '<input name="csrfmiddlewaretoken" value="fakecsrf"/>'
        session.get.return_value = response_get
        response_post = MagicMock()
        response_post.text = "<html></html>"
        session.post.return_value = response_post
        return session

    @patch("requests.Session")
    def test_referer_in_session_headers(self, mock_session_cls):
        from tools.toxicity_tools import _fetch_admetlab_html

        session = self._make_session_mock()
        mock_session_cls.return_value = session

        _fetch_admetlab_html("CCO")

        session.headers.update.assert_called_once_with({
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://admetlab3.scbdd.com/server/evaluation",
        })

    @patch("requests.Session")
    def test_referer_in_post_call(self, mock_session_cls):
        from tools.toxicity_tools import _fetch_admetlab_html

        session = self._make_session_mock()
        mock_session_cls.return_value = session

        _fetch_admetlab_html("c1ccccc1")

        session.post.assert_called_once()
        call_kwargs = session.post.call_args
        headers = call_kwargs.kwargs.get("headers") or call_kwargs[1].get("headers", {})
        self.assertEqual(headers.get("Referer"), "https://admetlab3.scbdd.com/server/evaluation")

    @patch("requests.Session")
    def test_post_includes_csrf_token(self, mock_session_cls):
        from tools.toxicity_tools import _fetch_admetlab_html

        session = self._make_session_mock()
        mock_session_cls.return_value = session

        _fetch_admetlab_html("CC(=O)O")

        call_kwargs = session.post.call_args
        post_data = call_kwargs.kwargs.get("data") or call_kwargs[1].get("data", {})
        self.assertEqual(post_data.get("csrfmiddlewaretoken"), "fakecsrf")
        self.assertEqual(post_data.get("smiles"), "CC(=O)O")

    @patch("requests.Session")
    def test_explicit_ssl_disable_is_passed_to_html_requests(self, mock_session_cls):
        from tools.toxicity_tools import _fetch_admetlab_html

        session = self._make_session_mock()
        mock_session_cls.return_value = session

        _fetch_admetlab_html("CCO", {"verify_ssl": False})

        self.assertFalse(session.get.call_args.kwargs.get("verify"))
        self.assertFalse(session.post.call_args.kwargs.get("verify"))


class TestAdmetlabSslVerificationConfig(unittest.TestCase):
    @patch("tools.toxicity_tools._admetlab_predict_via_api")
    def test_explicit_ssl_disable_is_reported_in_live_result(self, mock_predict):
        from tools.toxicity_tools import call_admetlab_api

        mock_predict.return_value = {
            "washed_smiles": "CCO",
            "payload": {"DILI": {"label": "low", "value": 0.2, "unit": "probability"}},
            "aligned_fields": {"DILI": {"label": "low", "value": 0.2, "unit": "probability"}},
            "headers": [],
            "key_map": {},
        }

        result = call_admetlab_api(
            "CCO",
            ["hepatotoxicity"],
            {"config": {"admetlab": {"verify_ssl": False}}},
        )

        self.assertEqual(result.get("status"), "live")
        self.assertIn(
            "ADMETlab TLS certificate verification disabled by explicit configuration.",
            result.get("warnings", []),
        )
        self.assertFalse(result.get("raw", {}).get("ssl_verification"))


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: M2, M3, L6, L7, L20
# ═══════════════════════════════════════════════════════════════════════

class TestM2AggregatePredictionsEndpoints(unittest.TestCase):
    """aggregate_predictions must forward requested_endpoints."""

    def test_forwards_endpoints(self):
        from agents.toxicity_agent import aggregate_predictions
        tool_result = {
            "tool": "test_tool",
            "status": "success",
            "endpoint_predictions": {
                "DILI": {"label": "low", "value": 0.1, "unit": "probability"},
            },
        }
        result = aggregate_predictions([tool_result], requested_endpoints=["DILI"])
        ep = result.get("endpoint_predictions", {})
        self.assertIn("dili", ep)
        self.assertTrue(ep["dili"].get("requested", False))


class TestM3EvidencePopulated(unittest.TestCase):
    """format_prediction_results must populate the evidence list."""

    def test_evidence_not_empty(self):
        from tools.toxicity_tools import format_prediction_results
        tool_result = {
            "tool": "ADMETlab",
            "status": "success",
            "endpoint_predictions": {
                "DILI": {"label": "low", "value": 0.1, "unit": "probability"},
            },
        }
        result = format_prediction_results([tool_result])
        self.assertIsInstance(result.get("evidence"), list)
        self.assertGreater(len(result["evidence"]), 0)


class TestAggregationRules(unittest.TestCase):
    def test_duplicate_endpoint_scores_are_averaged(self):
        from agents.toxicity_agent import aggregate_predictions

        tool_a = {
            "tool": "tool_a",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "low", "value": 0.2, "unit": "probability"},
            },
        }
        tool_b = {
            "tool": "tool_b",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.8, "unit": "probability"},
            },
        }

        result = aggregate_predictions([tool_a, tool_b], requested_endpoints=["hepatotoxicity"])
        aggregated = result["aggregated_predictions"]["hepatotoxicity"]

        self.assertAlmostEqual(aggregated["mean_score"], 0.5)
        self.assertEqual(aggregated["tool_count"], 2)
        self.assertEqual(len(aggregated["predictions"]), 2)
        self.assertEqual(len(aggregated["components"]), 2)

    def test_label_only_prediction_is_na_without_score_semantics(self):
        from agents.toxicity_agent import aggregate_predictions

        tool_a = {
            "tool": "tool_a",
            "status": "live",
            "endpoint_predictions": {
                "ames": {"label": "high", "value": None, "unit": None},
            },
        }

        result = aggregate_predictions([tool_a], requested_endpoints=["ames"])
        aggregated = result["aggregated_predictions"]["ames"]

        self.assertIsNone(aggregated["mean_score"])
        self.assertEqual(aggregated["tool_count"], 0)
        self.assertEqual(aggregated["status"], "incomplete")

    def test_herg_alias_is_synthesized_from_granular_endpoints(self):
        from agents.toxicity_agent import aggregate_predictions

        tool_a = {
            "tool": "toxCSM",
            "status": "live",
            "endpoint_predictions": {
                "herg_i": {"label": "high", "value": 0.8, "unit": "probability"},
            },
        }

        result = aggregate_predictions([tool_a], requested_endpoints=["herg"])
        aggregated = result["aggregated_predictions"]["herg"]

        self.assertIsNone(aggregated["mean_score"])
        self.assertEqual(aggregated["tool_count"], 1)
        self.assertEqual(aggregated["status"], "incomplete")
        self.assertEqual(aggregated["predictions"][0]["endpoint"], "herg_i")
        self.assertEqual(aggregated["components"][0]["raw_endpoint"], "herg_i")

    def test_reference_sources_do_not_participate_in_mean_score(self):
        from agents.toxicity_agent import aggregate_predictions

        predictor_a = {
            "tool": "ADMETlab 3.0",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "low", "value": 0.2, "unit": "probability"},
            },
            "raw": {},
        }
        predictor_b = {
            "tool": "DeepToxLab",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.8, "unit": "probability"},
            },
            "raw": {},
        }
        ref_a = {
            "tool": "DILIrank",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.95, "unit": "probability"},
            },
            "raw": {"category": "most"},
        }
        ref_b = {
            "tool": "LiverTox",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.9, "unit": "probability"},
            },
            "raw": {"likelihood": "A"},
        }
        ref_c = {
            "tool": "LTKB",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.85, "unit": "probability"},
            },
            "raw": {"concern": "most"},
        }

        result = aggregate_predictions(
            [predictor_a, predictor_b, ref_a, ref_b, ref_c],
            requested_endpoints=["hepatotoxicity"],
        )

        aggregated = result["aggregated_predictions"]["hepatotoxicity"]
        self.assertAlmostEqual(aggregated["mean_score"], 0.5)
        self.assertEqual(aggregated["tool_count"], 2)
        self.assertEqual(len(aggregated["predictions"]), 2)
        self.assertEqual(
            result["summary"]["reference_sources"],
            ["DILIrank", "LiverTox", "LTKB"],
        )
        self.assertEqual(len(result["reference_evidence"]), 3)
        self.assertEqual(
            {item["tool"] for item in result["reference_evidence"]},
            {"DILIrank", "LiverTox", "LTKB"},
        )

    def test_tool_specific_predictions_are_preserved(self):
        from agents.toxicity_agent import aggregate_predictions

        predictor = {
            "tool": "DeepToxLab",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.9, "unit": "probability"},
            },
            "tool_specific_predictions": {
                "tox_targets": {"value": [{"target": "CYP3A4"}], "source": "api"},
            },
            "warnings": [],
            "raw": {},
        }

        result = aggregate_predictions([predictor], requested_endpoints=["hepatotoxicity"])

        self.assertIn("DeepToxLab", result["tool_specific_predictions"])
        self.assertIn("tox_targets", result["tool_specific_predictions"]["DeepToxLab"])
        self.assertNotIn("tox_targets", result["aggregated_predictions"])

    def test_structural_alerts_do_not_participate_in_mean_score(self):
        from agents.toxicity_agent import aggregate_predictions

        predictor_a = {
            "tool": "DeepToxLab",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.8, "unit": "probability"},
            },
            "structural_alerts": [{"alert": "nitroso"}],
            "warnings": [],
            "raw": {},
        }
        predictor_b = {
            "tool": "ADMETlab 3.0",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "low", "value": 0.2, "unit": "probability"},
            },
            "warnings": [],
            "raw": {},
        }

        result = aggregate_predictions([predictor_a, predictor_b], requested_endpoints=["hepatotoxicity"])

        self.assertAlmostEqual(result["aggregated_predictions"]["hepatotoxicity"]["mean_score"], 0.5)
        self.assertEqual(len(result["structural_alerts"]), 1)
        self.assertEqual(result["structural_alerts"][0]["tool"], "DeepToxLab")


class TestL6LD50Range(unittest.TestCase):
    """LD50 normalization must cover GHS Class 5 (up to 5000 mg/kg)."""

    def test_5000mg_not_clamped_to_same_as_2000(self):
        from agents.toxicity_agent import _normalize_score
        score_2000 = _normalize_score(2000.0, "mg/kg")
        score_5000 = _normalize_score(5000.0, "mg/kg")
        self.assertLess(score_5000[0], score_2000[0],
                        "5000 mg/kg should have lower toxicity score than 2000 mg/kg")


class TestL7MockConsistency(unittest.TestCase):
    """Mock LD50 and toxicity_class must be internally consistent."""

    def test_mock_consistency(self):
        import os
        from unittest.mock import patch
        from tools.toxicity_tools import call_protox_api
        with patch.dict(
            os.environ,
            {
                "PROTOX3_ENABLED": "1",
                "PROTOX3_ALLOW_NETWORK": "0",
                "PROTOX3_ALLOW_MOCK": "1",
            },
            clear=False,
        ):
            result = call_protox_api("CCO")
        ld50 = result.get("ld50", 0)
        tox_class = result.get("toxicity_class", 0)
        if ld50 > 0 and tox_class > 0:
            # Class 1-2: ld50 < 50, Class 3: 50-300, Class 4: 300-2000, Class 5: 2000-5000
            if ld50 < 50:
                self.assertLessEqual(tox_class, 2)
            elif ld50 >= 2000:
                self.assertGreaterEqual(tox_class, 4)


class TestProtoxMockToggle(unittest.TestCase):
    def test_network_disabled_without_mock_is_unavailable(self):
        import os
        from unittest.mock import patch
        from tools.toxicity_tools import call_protox_api

        with patch.dict(
            os.environ,
            {
                "PROTOX3_ENABLED": "1",
                "PROTOX3_ALLOW_NETWORK": "0",
                "PROTOX3_ALLOW_MOCK": "0",
            },
            clear=False,
        ):
            result = call_protox_api("CCO")

        self.assertEqual(result.get("status"), "unavailable")


class TestProtoxDetailedParsing(unittest.TestCase):
    def test_api_payload_preserves_accuracy_model_fields_and_target_metrics(self):
        from tools.toxicity_tools import _protox3_parse_api_payload

        fetched = {
            "tox_class": {
                "rows": [
                    {
                        "Predicted LD50": "1000",
                        "Toxicity Class": "4",
                        "Prediction Accuracy (%)": "87.5",
                    }
                ]
            },
            "result": {
                "rows": [
                    {
                        "Model": "dili",
                        "Prediction": "active",
                        "Probability": "0.81",
                        "Source": "tox21",
                    }
                ]
            },
            "tox_targets": {
                "rows": [
                    {
                        "Toxicity Target": "Androgen receptor",
                        "Predicted Level": "3",
                        "Avg Pharmacophore Match": "73.4",
                        "Avg Similarity Toward Ligands": "78.9",
                    }
                ]
            },
        }

        bundle = _protox3_parse_api_payload("task-1", fetched)
        parsed = bundle["parsed"]
        endpoint_predictions = bundle["endpoint_predictions"]

        self.assertEqual(parsed["acute"]["oral_ld50_mg_per_kg"]["value"], 1000.0)
        self.assertEqual(parsed["acute"]["toxicity_class"]["value"], 4)
        self.assertEqual(parsed["acute"]["prediction_accuracy_percent"]["value"], 87.5)
        self.assertEqual(parsed["models"]["hepatotoxicity"]["confidence_score"], 0.81)
        self.assertEqual(parsed["models"]["hepatotoxicity"]["raw_prediction"], "active")
        self.assertEqual(parsed["models"]["hepatotoxicity"]["source"], "tox21")
        self.assertEqual(parsed["targets"]["entries"][0]["avg_pharmacophore_match"], 73.4)
        self.assertEqual(parsed["targets"]["entries"][0]["avg_ligand_similarity"], 78.9)
        self.assertIn("tox_targets", endpoint_predictions)

    def test_ajax_model_payload_includes_confidence_score_and_raw_prediction(self):
        from tools.toxicity_tools import _parse_protox_models_json

        payload = {
            "dili": {
                "Prediction": "active",
                "Probability": "0.66",
            }
        }

        parsed = _parse_protox_models_json(payload)
        model = parsed["models"]["hepatotoxicity"]

        self.assertEqual(model["label"], "high")
        self.assertEqual(model["value"], 0.66)
        self.assertEqual(model["confidence_score"], 0.66)
        self.assertEqual(model["raw_prediction"], "active")
        self.assertEqual(model["source"], "html_ajax")

    def test_html_parser_extracts_similar_compounds_plots_and_targets(self):
        from tools.toxicity_tools import _parse_protox_html

        html = """
        <html><body>
        <div>Predicted LD50: 1000 mg/kg</div>
        <div>Predicted Toxicity Class: 4</div>
        <div>Prediction accuracy: 92%</div>
        <div>Average similarity: 88%</div>

        <div>Similar compound 1</div>
        <div>similarity 77%</div>
        <img src="/images/similar1.png" alt="similar compound 1 structure" />

        <div>Similar compound 2</div>
        <div>similarity 65%</div>
        <img src="/images/similar2.png" alt="similar compound 2 structure" />

        <div>Comparison of input compound with dataset compounds</div>
        <img src="/plots/mw_distribution.png" alt="Distribution of molecular weight" />
        <img src="/plots/dose_distribution.png" alt="Distribution of dose value" />

        <table>
          <tr>
            <th>Target</th>
            <th>Prediction</th>
            <th>Avg Pharmacophore Match</th>
            <th>Avg Similarity Toward Ligands</th>
          </tr>
          <tr>
            <td>Androgen receptor</td>
            <td>3</td>
            <td>71.2</td>
            <td>80.5</td>
          </tr>
        </table>

        <table>
          <tr>
            <th>Model</th>
            <th>Prediction</th>
            <th>Probability</th>
          </tr>
          <tr>
            <td>dili</td>
            <td>active</td>
            <td>0.72</td>
          </tr>
        </table>
        </body></html>
        """

        parsed = _parse_protox_html(html)
        payload = parsed["parsed"]

        self.assertEqual(payload["acute"]["prediction_accuracy_percent"]["value"], 92.0)
        self.assertEqual(payload["acute"]["average_similarity_percent"]["value"], 88.0)
        self.assertEqual(payload["models"]["hepatotoxicity"]["confidence_score"], 0.72)
        self.assertEqual(payload["targets"]["entries"][0]["avg_pharmacophore_match"], 71.2)
        self.assertEqual(payload["targets"]["entries"][0]["avg_ligand_similarity"], 80.5)
        self.assertEqual(len(payload["similar_compounds"]), 2)
        self.assertEqual(payload["similar_compounds"][0]["similarity_percent"], 77.0)
        self.assertTrue(payload["similar_compounds"][0]["structure_image"]["resolved_src"].endswith("/images/similar1.png"))
        self.assertGreaterEqual(len(payload["plots"]), 2)
        self.assertIn("tox_targets", parsed["endpoint_predictions"])

    def test_html_parser_reports_missing_artifacts_and_bounds_payload(self):
        from tools.toxicity_tools import _parse_protox_html

        images = "".join(
            f'<img src="/plots/distribution_{idx}.png" alt="distribution plot {idx}" />'
            for idx in range(12)
        )
        html = f"""
        <html><body>
        <div>Predicted LD50: 500 mg/kg</div>
        <div>Predicted Toxicity Class: 4</div>
        <div>Comparison of input compound with dataset compounds</div>
        {images}
        </body></html>
        """

        parsed = _parse_protox_html(html)
        payload = parsed["parsed"]

        self.assertEqual(payload["similar_compounds"], [])
        self.assertLessEqual(len(payload["plots"]), 8)
        self.assertTrue(any("similar compound sections" in warning for warning in parsed["warnings"]))
        self.assertTrue(any("prediction accuracy" in warning for warning in parsed["warnings"]))
        self.assertTrue(any("truncated" in warning.lower() for warning in parsed["warnings"]))


class TestToxcsmConfigToggle(unittest.TestCase):
    def test_disabled_returns_unavailable(self):
        import os
        from unittest.mock import patch
        from tools.toxicity_tools import run_toxcsm_model

        with patch.dict(os.environ, {"TOXCSM_ENABLED": "0"}, clear=False):
            result = run_toxcsm_model("CCO")

        self.assertEqual(result.get("status"), "unavailable")


class TestDeepToxLabNormalization(unittest.TestCase):
    def test_maps_core_aliases(self):
        from tools.toxicity_tools import normalize_deeptoxlab_response

        api_json = {
            "code": 200,
            "msg": "ok",
            "data": {
                "molHash": "demo",
                "stdSmiles": "CCO",
                "data": {
                    "organ": [
                        {"endpoint": "DILI", "value": 0.81, "uncertainty": "High-confidence"},
                        {"endpoint": "hERG_I", "value": 0.62, "uncertainty": "Low-confidence"},
                        {"endpoint": "hERG_II", "value": 0.14, "uncertainty": "High-confidence"},
                    ],
                    "drug": [
                        {"endpoint": "TA98", "value": 0.74, "uncertainty": "High-confidence"},
                        {"endpoint": "TA100", "value": 0.11, "uncertainty": "Low-confidence"},
                    ],
                },
            },
        }

        endpoint_predictions, normalized_items, group_counts = normalize_deeptoxlab_response(
            api_json,
            requested_endpoints=["hepatotoxicity", "herg", "ames"],
        )

        self.assertEqual(endpoint_predictions["hepatotoxicity"]["label"], "high")
        self.assertEqual(endpoint_predictions["herg"]["label"], "high")
        self.assertEqual(endpoint_predictions["ames"]["label"], "high")
        self.assertIn("dili", endpoint_predictions)
        self.assertIn("herg_i", endpoint_predictions)
        self.assertIn("ta98", endpoint_predictions)
        self.assertGreaterEqual(len(normalized_items), 4)
        self.assertEqual(group_counts["organ"], 3)


class TestDeepToxLabToolToggle(unittest.TestCase):
    def test_disabled_returns_unavailable_without_predictions(self):
        import os
        from unittest.mock import patch
        from tools.toxicity_tools import call_deeptoxlab_api

        with patch.dict(os.environ, {"DEEPTOXLAB_ENABLED": "0"}, clear=False):
            result = call_deeptoxlab_api("CCO", ["hepatotoxicity"])

        self.assertEqual(result.get("status"), "unavailable")
        self.assertEqual(result.get("endpoint_predictions"), {})


class TestIntegratedPayload(unittest.TestCase):
    def test_payload_contains_integrated_predictions(self):
        captured_payload = {}

        def _capture_publish(**kwargs):
            captured_payload.update(kwargs.get("payload", {}))
            return None

        with ExitStack() as stack:
            stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0")))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=_make_tool_result("DeepToxLab")))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM")))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.publish", side_effect=_capture_publish))
            result = toxicity_agent_node(_base_state())

        self.assertIn("toxicity_predictions", result)
        self.assertIn("aggregated_predictions", result)
        self.assertIn("toxicity_predictions", captured_payload)
        self.assertIn("aggregated_predictions", captured_payload)
        self.assertIn("tool_outputs", captured_payload)
        self.assertIn("tool_specific_predictions", captured_payload)


class TestCandidateIsolationMode(unittest.TestCase):
    def test_candidate_mode_skips_reference_sources_and_clears_drug_name(self):
        state = _base_state(
            drug_name="ethanol",
            optimization_run_id="opt-1",
            candidate_evaluation={
                "mode": "structure_only",
                "candidate_id": "cand-1",
                "subject_id": "cand-1",
                "subject_role": "candidate",
                "evaluation_contract_hash": "contract-1",
            },
        )

        with ExitStack() as stack:
            admet = stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=_make_tool_result("DeepToxLab", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM", status="live")))
            dilirank = stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank"))
            livertox = stack.enter_context(patch("agents.toxicity_agent.lookup_livertox"))
            ltkb = stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb"))

            result = toxicity_agent_node(state)

        assert admet.call_args.args[0] == "CCO"
        dilirank.assert_not_called()
        livertox.assert_not_called()
        ltkb.assert_not_called()
        self.assertIn("structure_toxicity_results", result)
        structure_result = result["structure_toxicity_results"][0]
        self.assertEqual(structure_result["candidate_id"], "cand-1")
        self.assertEqual(structure_result["subject_role"], "candidate")
        self.assertEqual(structure_result["evaluation_contract_hash"], "contract-1")

    def test_candidate_mode_evaluation_run_id_is_isolated_per_candidate(self):
        base_eval = {
            "mode": "structure_only",
            "subject_role": "candidate",
            "evaluation_contract_hash": "contract-1",
        }
        state_a = _base_state(
            optimization_run_id="opt-1",
            candidate_evaluation={**base_eval, "candidate_id": "cand-a", "subject_id": "cand-a"},
        )
        state_b = _base_state(
            optimization_run_id="opt-1",
            candidate_evaluation={**base_eval, "candidate_id": "cand-b", "subject_id": "cand-b"},
        )

        with ExitStack() as stack:
            stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=_make_tool_result("DeepToxLab", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            result_a = toxicity_agent_node(state_a)
            result_b = toxicity_agent_node(state_b)

        eval_a = result_a["structure_toxicity_results"][0]["evaluation_run_id"]
        eval_b = result_b["structure_toxicity_results"][0]["evaluation_run_id"]
        self.assertNotEqual(eval_a, eval_b)

    def test_baseline_mode_freezes_live_source_roster(self):
        state = _base_state(
            optimization_run_id="opt-1",
            candidate_evaluation={
                "mode": "structure_only",
                "candidate_id": None,
                "subject_id": "baseline-1",
                "subject_role": "baseline",
                "evaluation_contract_hash": "contract-1",
            },
        )

        with ExitStack() as stack:
            stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=_make_tool_result("DeepToxLab", status="live")))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0", status="mock")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM", status="unavailable")))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            result = toxicity_agent_node(state)

        structure_result = result["structure_toxicity_results"][0]
        live_roster = structure_result["source_status"]["__live_source_roster__"]["sources"]
        self.assertEqual(set(live_roster), {"ADMETlab 3.0", "DeepToxLab"})
        self.assertEqual(structure_result["subject_role"], "baseline")


class TestAdmetlabConfigPropagation(unittest.TestCase):
    def test_agent_passes_state_config_to_admetlab(self):
        from agents.toxicity_agent import toxicity_agent_node

        config = {"admetlab": {"enabled": False}, "deeptoxlab": {"enabled": False}}
        state = _base_state(config=config)

        with ExitStack() as stack:
            admet_mock = stack.enter_context(
                patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0"))
            )
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=_make_tool_result("DeepToxLab")))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM")))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            toxicity_agent_node(state)

        call_args = admet_mock.call_args
        self.assertEqual(call_args.args[0], "CCO")
        self.assertEqual(
            call_args.args[1],
            [
                "dili",
                "herg",
                "ames",
                "carcinogenicity",
                "respiratory_toxicity",
                "hepatotoxicity",
            ],
        )
        self.assertEqual(call_args.args[2]["config"], config)
        self.assertEqual(call_args.args[2]["run_id"], "test-run")

    def test_agent_returns_formal_five_endpoint_summary_in_state_and_payload(self):
        captured_payload = {}

        def _capture_publish(**kwargs):
            captured_payload.update(kwargs.get("payload", {}))

        with ExitStack() as stack:
            for name, tool in (
                ("call_admetlab_api", "ADMETlab 3.0"),
                ("call_deeptoxlab_api", "DeepToxLab"),
                ("call_protox_api", "ProTox-3.0"),
                ("run_toxcsm_model", "toxCSM"),
            ):
                stack.enter_context(
                    patch(f"agents.toxicity_agent.{name}", return_value=_make_tool_result(tool, status="live"))
                )
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "curated", "endpoint_predictions": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "curated", "endpoint_predictions": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "curated", "endpoint_predictions": {}}))
            stack.enter_context(patch("agents.toxicity_agent.publish", side_effect=_capture_publish))
            result = toxicity_agent_node(_base_state())

        assert result["toxicity_summary"]["fixed_endpoints"] == [
            "dili",
            "herg",
            "ames",
            "carcinogenicity",
            "respiratory_toxicity",
        ]
        assert captured_payload["toxicity_summary"] == result["toxicity_summary"]

    def test_reference_sources_are_separated_from_aggregated_predictions(self):
        captured_payload = {}

        def _capture_publish(**kwargs):
            captured_payload.update(kwargs.get("payload", {}))
            return None

        predictor_a = {
            "tool": "ADMETlab 3.0",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "low", "value": 0.2, "unit": "probability"},
            },
            "warnings": [],
            "raw": {},
        }
        predictor_b = {
            "tool": "DeepToxLab",
            "status": "live",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.8, "unit": "probability"},
            },
            "warnings": [],
            "raw": {},
        }
        dilirank = {
            "tool": "DILIrank",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.95, "unit": "probability"},
            },
            "warnings": [],
            "raw": {"category": "most"},
        }
        livertox = {
            "tool": "LiverTox",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.9, "unit": "probability"},
            },
            "warnings": [],
            "raw": {"likelihood": "A"},
        }
        ltkb = {
            "tool": "LTKB",
            "status": "curated",
            "endpoint_predictions": {
                "hepatotoxicity": {"label": "high", "value": 0.85, "unit": "probability"},
            },
            "warnings": [],
            "raw": {"concern": "most"},
        }

        with ExitStack() as stack:
            stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=predictor_a))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=predictor_b))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value={"tool": "ProTox-3.0", "status": "unavailable", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value={"tool": "toxCSM", "status": "unavailable", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value=dilirank))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value=livertox))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value=ltkb))
            stack.enter_context(patch("agents.toxicity_agent.publish", side_effect=_capture_publish))
            result = toxicity_agent_node(_base_state())

        aggregated = result["aggregated_predictions"]["hepatotoxicity"]
        self.assertAlmostEqual(aggregated["mean_score"], 0.5)
        self.assertEqual(aggregated["tool_count"], 2)
        self.assertEqual(len(aggregated["predictions"]), 2)
        self.assertEqual(len(captured_payload["reference_evidence"]), 3)
        self.assertEqual(
            captured_payload["summary"]["reference_sources"],
            ["DILIrank", "LiverTox", "LTKB"],
        )

    def test_payload_preserves_tool_specific_and_alert_layers(self):
        captured_payload = {}

        def _capture_publish(**kwargs):
            captured_payload.update(kwargs.get("payload", {}))
            return None

        deep_result = _make_tool_result("DeepToxLab", status="live")
        deep_result["tool_specific_predictions"] = {
            "tox_targets": {"value": [{"target": "PXR"}], "source": "api"},
        }
        deep_result["structural_alerts"] = [{"alert": "aniline"}]
        deep_result["visualization_payloads"] = {"sankey": {"nodes": ["a", "b"]}}

        with ExitStack() as stack:
            stack.enter_context(patch("agents.toxicity_agent.call_admetlab_api", return_value=_make_tool_result("ADMETlab 3.0")))
            stack.enter_context(patch("agents.toxicity_agent.call_deeptoxlab_api", return_value=deep_result))
            stack.enter_context(patch("agents.toxicity_agent.call_protox_api", return_value=_make_tool_result("ProTox-3.0")))
            stack.enter_context(patch("agents.toxicity_agent.run_toxcsm_model", return_value=_make_tool_result("toxCSM")))
            stack.enter_context(patch("agents.toxicity_agent.lookup_dilirank", return_value={"tool": "DILIrank", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_livertox", return_value={"tool": "LiverTox", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.lookup_ltkb", return_value={"tool": "LTKB", "status": "live", "endpoint_predictions": {}, "warnings": [], "raw": {}}))
            stack.enter_context(patch("agents.toxicity_agent.publish", side_effect=_capture_publish))
            toxicity_agent_node(_base_state())

        self.assertIn("DeepToxLab", captured_payload["tool_outputs"])
        self.assertIn("DeepToxLab", captured_payload["tool_specific_predictions"])
        self.assertIn("tox_targets", captured_payload["tool_specific_predictions"]["DeepToxLab"])
        self.assertEqual(captured_payload["structural_alerts"][0]["tool"], "DeepToxLab")
        self.assertIn("DeepToxLab", captured_payload["visualization_payloads"])


class TestL20PredictFunctionsErrorHandling(unittest.TestCase):
    """predict_dili/herg/ames must not crash on API failure."""

    @patch("agents.toxicity_agent.call_admetlab_api", side_effect=RuntimeError("Network error"))
    def test_predict_dili_returns_empty_on_error(self, mock_api):
        from agents.toxicity_agent import predict_dili
        result = predict_dili("CCO")
        self.assertIsInstance(result, dict)


class TestToxcsmRedirectHandling(unittest.TestCase):
    def test_request_follows_301_preserving_post(self):
        from tools.toxicity_tools import _toxcsm_request_json

        calls: list[dict[str, object]] = []

        class _Resp:
            def __init__(self, status_code, headers=None, json_data=None, text=""):
                self.status_code = status_code
                self.headers = headers or {}
                self._json_data = json_data
                self.text = text

            def raise_for_status(self):
                if int(self.status_code) >= 400:
                    raise RuntimeError(f"http_error:{self.status_code}")

            def json(self):
                if self._json_data is None:
                    raise ValueError("no json")
                return self._json_data

        responses = [
            _Resp(301, headers={"Location": "https://biosig.lab.uq.edu.au/toxcsm/api/predict"}, text="moved"),
            _Resp(200, json_data={"job_id": "ok"}),
        ]

        class _Session:
            def request(self, method, url, files=None, params=None, timeout=None, allow_redirects=None):
                calls.append({
                    "method": method,
                    "url": url,
                    "allow_redirects": allow_redirects,
                })
                return responses.pop(0)

        payload, meta = _toxcsm_request_json(
            _Session(),
            "POST",
            "http://biosig.lab.uq.edu.au/toxcsm/api/predict",
            files={"smiles_string": (None, "CCO"), "pred_type": (None, "all")},
            timeout=1.0,
        )
        self.assertEqual(payload.get("job_id"), "ok")
        self.assertEqual(calls[0]["method"], "POST")
        self.assertEqual(calls[1]["method"], "POST")
        self.assertFalse(calls[0]["allow_redirects"])
        self.assertTrue(meta.get("redirect_chain"))


class TestSmilesSanityCheck(unittest.TestCase):
    def test_unbalanced_ring_is_invalid(self):
        from tools.toxicity_tools import _basic_smiles_sanity_check

        ok, error = _basic_smiles_sanity_check("C1CC")
        self.assertFalse(ok)
        self.assertIsInstance(error, str)

    def test_balanced_ring_is_valid(self):
        from tools.toxicity_tools import _basic_smiles_sanity_check

        ok, error = _basic_smiles_sanity_check("C1CCC1")
        self.assertTrue(ok)
        self.assertIsNone(error)


class TestMolblockExtraction(unittest.TestCase):
    def test_extracts_molblock_from_sdf(self):
        from tools.toxicity_tools import _extract_molblock_from_sdf

        sdf = """test
  -OEChem-06042609062D

  2  1  0  0  0  0            999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
M  END
> <foo>
bar

$$$$
"""
        molblock = _extract_molblock_from_sdf(sdf)
        self.assertIn("M  END", molblock)
        self.assertNotIn("$$$$", molblock)


def _outlier_state(**overrides):
    state = _base_state(
        config={
            "detox_optimization": {
                "toxicity_evaluation": {
                    "outlier_removal": {
                        "enabled": True,
                        "min_valid_tools_per_endpoint": 3,
                        "min_kept_tools_per_endpoint": 2,
                    }
                }
            }
        }
    )
    state.update(overrides)
    return state


def _outlier_tool_result(tool, endpoint, label, value, status="live", confidence=0.7):
    return {
        "tool": tool,
        "input_smiles": "CCO",
        "status": status,
        "endpoint_predictions": {
            endpoint: {
                "label": label,
                "value": value,
                "unit": "probability",
                "confidence": confidence,
                "note": "test",
            }
        },
        "tool_specific_predictions": {},
        "structural_alerts": [],
        "visualization_payloads": {},
        "parsed": {},
        "warnings": [],
        "raw": {},
    }


class TestLlmOutlierRemoval(unittest.TestCase):
    """The 异常值剔除 logic is delegated to the toxicity agent's LLM prompt."""

    def _raw_results(self):
        return [
            _outlier_tool_result("ADMETlab 3.0", "hepatotoxicity", "low", 0.2),
            _outlier_tool_result("DeepToxLab", "hepatotoxicity", "low", 0.25),
            _outlier_tool_result("ProTox-3.0", "hepatotoxicity", "high", 0.85),
            _outlier_tool_result("toxCSM", "hepatotoxicity", "low", 0.18),
        ]

    def test_skips_when_fewer_than_three_valid_predictions(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()[:2]
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        with patch("agents.toxicity_agent.get_llm_client") as mock_client:
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, _outlier_state())
        mock_client.assert_not_called()
        self.assertEqual(meta["status"], "skipped")
        self.assertIs(cleaned, raw)

    def test_disabled_when_config_disables(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        state = _base_state(
            config={
                "detox_optimization": {
                    "toxicity_evaluation": {
                        "outlier_removal": {"enabled": False}
                    }
                }
            }
        )
        with patch("agents.toxicity_agent.get_llm_client") as mock_client:
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, state)
        mock_client.assert_not_called()
        self.assertEqual(meta["status"], "disabled")
        self.assertIs(cleaned, raw)

    def test_applies_llm_exclusion_to_raw_results(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        fake_client = MagicMock()
        fake_client.api_key = "test-key"
        fake_client.model = "test-model"
        fake_client.extract_structured.return_value = {
            "endpoint_exclusions": {
                "dili": [
                    {
                        "tool": "ProTox-3.0",
                        "excluded": True,
                        "reason": "statistical_outlier",
                        "rationale": "0.85 deviates from the 0.18-0.25 cluster",
                    }
                ]
            },
            "screening_summary": "Excluded one outlier",
        }
        with patch("agents.toxicity_agent.get_llm_client", return_value=fake_client):
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, _outlier_state())
        self.assertIsNot(cleaned, raw)
        self.assertEqual(meta["status"], "applied")
        self.assertEqual(len(meta["applied_exclusions"]), 1)
        self.assertEqual(
            meta["applied_exclusions"][0]["tool"],
            "ProTox-3.0",
        )
        cleaned_formatted = format_prediction_results(
            cleaned,
            requested_endpoints=["hepatotoxicity"],
        )
        tool_names = {p["tool"] for p in cleaned_formatted["toxicity_predictions"]}
        self.assertNotIn("ProTox-3.0", tool_names)
        self.assertEqual(
            cleaned_formatted["aggregated_predictions"]["hepatotoxicity"]["tool_count"],
            3,
        )

    def test_excluded_prediction_absent_from_all_frontend_layers(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        fake_client = MagicMock()
        fake_client.api_key = "test-key"
        fake_client.model = "test-model"
        fake_client.extract_structured.return_value = {
            "endpoint_exclusions": {
                "dili": [
                    {
                        "tool": "ProTox-3.0",
                        "excluded": True,
                        "reason": "statistical_outlier",
                        "rationale": "0.85 deviates",
                    }
                ]
            },
            "screening_summary": "removed one outlier",
        }
        with patch("agents.toxicity_agent.get_llm_client", return_value=fake_client):
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, _outlier_state())
        cleaned_formatted = format_prediction_results(
            cleaned,
            requested_endpoints=["hepatotoxicity"],
        )

        excluded = ("dili", "ProTox-3.0")
        flat_predictions = cleaned_formatted.get("toxicity_predictions", [])
        endpoint_predictions = cleaned_formatted.get("endpoint_predictions", {})
        evidence = cleaned_formatted.get("evidence", [])

        self.assertNotIn(
            "ProTox-3.0",
            {p.get("tool") for p in flat_predictions},
        )
        self.assertFalse(
            any(
                entry.get("tool") == "ProTox-3.0"
                for entry in endpoint_predictions.get("hepatotoxicity", {}).get(
                    "predictions", []
                )
            )
        )
        self.assertFalse(
            any(item.get("tool") == "ProTox-3.0" for item in evidence)
        )
        for endpoint_entry in cleaned_formatted.get("aggregated_predictions", {}).values():
            for key in ("predictions", "components"):
                self.assertFalse(
                    any(
                        item.get("tool") == excluded[1]
                        for item in endpoint_entry.get(key, [])
                        if isinstance(item, dict)
                    )
                )
        for tool_payload in cleaned_formatted.get("tool_outputs", {}).values():
            self.assertFalse(
                any(
                    item.get("tool") == "ProTox-3.0"
                    for item in tool_payload.get("endpoint_predictions", {}).values()
                    if isinstance(item, dict)
                )
            )
        self.assertEqual(
            cleaned_formatted["tool_outputs"]["ProTox-3.0"]["endpoint_predictions"],
            {},
        )
        self.assertEqual(len(meta["applied_exclusions"]), 1)

    def test_rejects_exclusion_that_would_leave_fewer_than_two(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()[:2]
        state = _outlier_state(
            config={
                "detox_optimization": {
                    "toxicity_evaluation": {
                        "outlier_removal": {
                            "enabled": True,
                            "min_valid_tools_per_endpoint": 2,
                            "min_kept_tools_per_endpoint": 2,
                        }
                    }
                }
            }
        )
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        fake_client = MagicMock()
        fake_client.api_key = "test-key"
        fake_client.extract_structured.return_value = {
            "endpoint_exclusions": {
                "dili": [
                    {
                        "tool": "ADMETlab 3.0",
                        "excluded": True,
                        "reason": "low_confidence",
                        "rationale": "low confidence",
                    },
                    {
                        "tool": "DeepToxLab",
                        "excluded": True,
                        "reason": "low_confidence",
                        "rationale": "low confidence",
                    },
                ]
            },
            "screening_summary": "Excluded both",
        }
        with patch("agents.toxicity_agent.get_llm_client", return_value=fake_client):
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, state)
        self.assertIs(cleaned, raw)
        self.assertEqual(len(meta["rejected_exclusions"]), 2)
        self.assertEqual(meta["status"], "rejected")

    def test_falls_back_when_llm_raises(self):
        from agents.toxicity_agent import _run_llm_outlier_removal
        from tools.toxicity_tools import format_prediction_results

        raw = self._raw_results()
        formatted = format_prediction_results(raw, requested_endpoints=["hepatotoxicity"])
        fake_client = MagicMock()
        fake_client.api_key = "test-key"
        fake_client.extract_structured.side_effect = RuntimeError("boom")
        with patch("agents.toxicity_agent.get_llm_client", return_value=fake_client):
            cleaned, meta = _run_llm_outlier_removal(raw, formatted, _outlier_state())
        self.assertIs(cleaned, raw)
        self.assertEqual(meta["status"], "failed")

    def test_multiple_subendpoints_count_as_one_vote_per_tool(self):
        from agents.toxicity_agent import _endpoint_screening_table
        from tools.toxicity_tools import format_prediction_results

        toxcsm = _outlier_tool_result("toxCSM", "herg_i", "low", 0.2)
        toxcsm["endpoint_predictions"]["herg_ii"] = {
            "label": "low",
            "value": 0.25,
            "unit": "probability",
            "confidence": 0.7,
        }
        deeptox = _outlier_tool_result("DeepToxLab", "herg_i", "low", 0.18)
        deeptox["endpoint_predictions"]["herg_ii"] = {
            "label": "low",
            "value": 0.22,
            "unit": "probability",
            "confidence": 0.7,
        }
        formatted = format_prediction_results(
            [toxcsm, deeptox],
            requested_endpoints=["herg"],
        )
        table = _endpoint_screening_table(formatted, min_valid=2)
        self.assertEqual(list(table.keys()), ["herg"])
        self.assertEqual(len(table["herg"]), 2)

    def test_agent_node_applies_outlier_removal_when_enabled(self):
        captured_payload = {}

        def _capture_publish(**kwargs):
            captured_payload.update(kwargs.get("payload", {}))
            return None

        raw = self._raw_results()
        fake_client = MagicMock()
        fake_client.api_key = "test-key"
        fake_client.model = "test-model"
        fake_client.extract_structured.return_value = {
            "endpoint_exclusions": {
                "dili": [
                    {
                        "tool": "ProTox-3.0",
                        "excluded": True,
                        "reason": "statistical_outlier",
                        "rationale": "0.85 deviates",
                    }
                ]
            },
            "screening_summary": "removed one outlier",
        }
        with ExitStack() as stack:
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.call_admetlab_api",
                    return_value=raw[0],
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.call_deeptoxlab_api",
                    return_value=raw[1],
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.call_protox_api",
                    return_value=raw[2],
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.run_toxcsm_model",
                    return_value=raw[3],
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.lookup_dilirank",
                    return_value={
                        "tool": "DILIrank",
                        "status": "curated",
                        "endpoint_predictions": {},
                        "warnings": [],
                        "raw": {},
                    },
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.lookup_livertox",
                    return_value={
                        "tool": "LiverTox",
                        "status": "curated",
                        "endpoint_predictions": {},
                        "warnings": [],
                        "raw": {},
                    },
                )
            )
            stack.enter_context(
                patch(
                    "agents.toxicity_agent.lookup_ltkb",
                    return_value={
                        "tool": "LTKB",
                        "status": "curated",
                        "endpoint_predictions": {},
                        "warnings": [],
                        "raw": {},
                    },
                )
            )
            stack.enter_context(
                patch("agents.toxicity_agent.get_llm_client", return_value=fake_client)
            )
            stack.enter_context(patch("agents.toxicity_agent.publish", side_effect=_capture_publish))
            result = toxicity_agent_node(_outlier_state())

        tool_names = {p["tool"] for p in result["toxicity_predictions"]}
        self.assertNotIn("ProTox-3.0", tool_names)
        self.assertEqual(captured_payload["outlier_removal"]["status"], "applied")
        self.assertEqual(
            captured_payload["outlier_removal"]["applied_exclusions"][0]["endpoint"],
            "dili",
        )


if __name__ == "__main__":
    unittest.main()
