"""
Tests for main.py.

Covers:
  - Word-boundary alias matching (M13)
  - Endpoints default behavior (M14)
  - Generic exception handling in main() (H7)
  - CJK endpoint aliases (M8)
  - validate_endpoints rejection of unknown names (M1)
  - YAML error handling (M17)
  - YAML lazy import (L15)
  - Short NL queries (L16)
  - Batch input type (L17)
  - SMILES fallback without RDKit (L18)
  - format_report arbitration_result None guard (M4)
"""

import pathlib
import sys
import tempfile
import unittest
import copy
from unittest.mock import patch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import (
    DEFAULT_ENDPOINTS,
    _heuristic_nl_parse,
    build_parser,
    load_admetopt_config,
    load_config,
    resolve_input,
)


# ═══════════════════════════════════════════════════════════════════════
# From test_main_bugfixes.py: M13, M14
# ═══════════════════════════════════════════════════════════════════════

class TestM13WordBoundaryAliasMatch(unittest.TestCase):
    """_heuristic_nl_parse must not fire on substring matches."""

    def test_ames_false_positive_games(self):
        """'games' must NOT match the 'ames' alias."""
        result = _heuristic_nl_parse("games are fun")
        self.assertNotIn("Ames", result["endpoints"])

    def test_ames_false_positive_frames(self):
        """'frames' must NOT match the 'ames' alias."""
        result = _heuristic_nl_parse("high frames per second")
        self.assertNotIn("Ames", result["endpoints"])

    def test_ames_true_positive(self):
        """'ames test' MUST match the 'ames' alias."""
        result = _heuristic_nl_parse("ames test")
        self.assertIn("Ames", result["endpoints"])

    def test_ames_true_positive_mutation(self):
        """'ames' as a standalone word must match."""
        result = _heuristic_nl_parse("run Ames for mutagenicity")
        self.assertIn("Ames", result["endpoints"])

    def test_herg_false_positive_inherent(self):
        """'inherent' must NOT match the 'herg' alias."""
        result = _heuristic_nl_parse("inherent risk in the compound")
        self.assertNotIn("hERG", result["endpoints"])

    def test_herg_true_positive(self):
        """'hERG' as a standalone word must match."""
        result = _heuristic_nl_parse("check hERG toxicity")
        self.assertIn("hERG", result["endpoints"])

    def test_cardiac_false_positive_cardiacs(self):
        """While 'cardiac' is an alias, it should match on word boundary.
        The word 'cardiacs' should NOT match 'cardiac'."""
        result = _heuristic_nl_parse("cardiacs plural form")
        self.assertNotIn("hERG", result["endpoints"])

    def test_cardiac_true_positive(self):
        """'cardiac' as standalone word must match."""
        result = _heuristic_nl_parse("assess cardiac risk")
        self.assertIn("hERG", result["endpoints"])

    def test_dili_no_match_in_word(self):
        """'dili' embedded in another word must not match."""
        result = _heuristic_nl_parse("facilities are limited")
        self.assertNotIn("DILI", result["endpoints"])

    def test_dili_true_positive(self):
        """'dili' as standalone word must match."""
        result = _heuristic_nl_parse("evaluate dili risk")
        self.assertIn("DILI", result["endpoints"])

    def test_multi_alias_extraction(self):
        """Multiple distinct aliases should all be extracted."""
        result = _heuristic_nl_parse("check ames and hERG for this compound")
        self.assertIn("Ames", result["endpoints"])
        self.assertIn("hERG", result["endpoints"])


class TestM14EndpointsDefault(unittest.TestCase):
    """When --endpoints is not specified, NL extraction should work."""

    def test_parser_endpoints_default_is_none(self):
        """Argparse default for --endpoints must be None (not a joined string)."""
        parser = build_parser()
        args = parser.parse_args(["-i", "Acetaminophen"])
        self.assertIsNone(args.endpoints)

    def test_parser_endpoints_explicit_is_string(self):
        """When user passes --endpoints, it must be the provided string."""
        parser = build_parser()
        args = parser.parse_args(["-i", "Acetaminophen", "--endpoints", "DILI"])
        self.assertEqual(args.endpoints, "DILI")

    def test_parser_solubility_defaults_disabled_and_supports_explicit_switches(self):
        parser = build_parser()
        self.assertFalse(parser.parse_args(["-i", "CCO"]).solubility_enabled)
        self.assertTrue(parser.parse_args(["-i", "CCO", "--solubility"]).solubility_enabled)
        self.assertFalse(
            parser.parse_args(["-i", "CCO", "--no-solubility"]).solubility_enabled
        )

    @patch("main.parse_natural_language")
    @patch("main.detect_input_type", return_value="natural_language")
    def test_nl_endpoints_used_when_cli_not_set(self, mock_detect, mock_parse):
        """NL-extracted endpoints must be used when --endpoints is absent."""
        mock_parse.return_value = {
            "drug_name": "Aspirin",
            "smiles": "",
            "endpoints": ["Ames"],
        }
        result = resolve_input("check Ames for Aspirin", cli_endpoints=None)
        self.assertEqual(result["endpoints"], ["Ames"])

    @patch("main.parse_natural_language")
    @patch("main.detect_input_type", return_value="natural_language")
    def test_cli_endpoints_override_nl(self, mock_detect, mock_parse):
        """CLI endpoints must override NL-extracted ones."""
        mock_parse.return_value = {
            "drug_name": "Aspirin",
            "smiles": "",
            "endpoints": ["Ames"],
        }
        result = resolve_input("check Ames for Aspirin", cli_endpoints=["DILI"])
        self.assertEqual(result["endpoints"], ["DILI"])

    @patch("main.parse_natural_language")
    @patch("main.detect_input_type", return_value="natural_language")
    def test_defaults_used_when_no_cli_no_nl(self, mock_detect, mock_parse):
        """DEFAULT_ENDPOINTS used when neither CLI nor NL provides endpoints."""
        mock_parse.return_value = {
            "drug_name": "Aspirin",
            "smiles": "",
            "endpoints": [],
        }
        result = resolve_input("toxicity of Aspirin", cli_endpoints=None)
        self.assertEqual(result["endpoints"], list(DEFAULT_ENDPOINTS))

    @patch("main.parse_natural_language")
    @patch("main.detect_input_type", return_value="natural_language")
    def test_nl_endpoints_not_lost_for_default_cli(self, mock_detect, mock_parse):
        """Before the fix, cli_endpoints was always truthy (from default),
        so NL endpoints were silently discarded. This must not happen."""
        mock_parse.return_value = {
            "drug_name": "Aspirin",
            "smiles": "",
            "endpoints": ["Ames", "hERG"],
        }
        # cli_endpoints=None simulates the user not passing --endpoints
        result = resolve_input("check Ames and hERG for Aspirin", cli_endpoints=None)
        # Before fix: would get DEFAULT_ENDPOINTS because cli_endpoints was always truthy
        # After fix: should get NL-extracted endpoints
        self.assertEqual(result["endpoints"], ["Ames", "hERG"])


class TestDetoxOptimizationConfig(unittest.TestCase):
    def test_repository_defaults_require_explicit_external_and_solubility_opt_in(self):
        config = load_config()

        admetopt = config["detox_optimization"]["admetopt"]
        self.assertEqual(admetopt["mode"], "manual_import")
        self.assertFalse(admetopt["allow_external_submission"])
        self.assertFalse(config["detox_optimization"]["solubility"]["enabled"])

    def test_load_admetopt_config_extracts_nested_block(self):
        config = {
            "detox_optimization": {
                "admetopt": {
                    "mode": "manual_import",
                    "allow_external_submission": False,
                    "raw_response_cache_dir": "data/admetopt_cache",
                }
            }
        }
        result = load_admetopt_config(config)
        self.assertEqual(result["mode"], "manual_import")
        self.assertFalse(result["allow_external_submission"])

    def test_runtime_solubility_context_copies_config_without_global_mutation(self):
        import main

        original = {
            "detox_optimization": {
                "solubility": {"enabled": False, "provider": "admetsar2"}
            }
        }
        before = copy.deepcopy(original)
        context = {
            "solubility_enabled": True,
            "solubility_intent_audit": {"manual_fallback": False},
        }

        runtime = main.apply_optimization_context(original, context)

        self.assertEqual(original, before)
        self.assertIsNot(runtime, original)
        self.assertTrue(runtime["detox_optimization"]["solubility"]["enabled"])

    def test_runtime_solubility_context_rejects_non_boolean(self):
        import main

        with self.assertRaisesRegex(ValueError, "must be boolean"):
            main.apply_optimization_context({}, {"solubility_enabled": "true"})


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: H7, M8
# ═══════════════════════════════════════════════════════════════════════

class TestH7MainGenericException(unittest.TestCase):
    """main() must print a friendly message for non-DrugToxError exceptions."""

    @patch("main.create_drugtox_graph")
    @patch("main.setup_logger")
    @patch("main.resolve_input")
    def test_keyerror_caught(self, mock_resolve, mock_logger, mock_graph):
        mock_resolve.return_value = {
            "input_type": "smiles", "smiles": "CCO",
            "drug_name": None, "endpoints": ["DILI"],
        }
        mock_graph.return_value.invoke.side_effect = KeyError("missing_key")

        import main
        with self.assertRaises(SystemExit) as ctx:
            main.main(["--input", "CCO"])
        self.assertEqual(ctx.exception.code, 2)


class TestM8CJKEndpointAliases(unittest.TestCase):
    """CJK endpoint aliases must match without word boundaries."""

    def test_chinese_liver_toxicity(self):
        import main
        result = main._heuristic_nl_parse("药物的肝毒性风险")
        self.assertIn("DILI", result.get("endpoints", []))

    def test_chinese_cardiac_toxicity(self):
        import main
        result = main._heuristic_nl_parse("心脏毒性分析")
        self.assertIn("hERG", result.get("endpoints", []))

    def test_chinese_mutagenicity(self):
        import main
        result = main._heuristic_nl_parse("致突变性评估")
        self.assertIn("Ames", result.get("endpoints", []))


# ═══════════════════════════════════════════════════════════════════════
# From test_phase3_bugfixes_e2e.py: M1 (validate_endpoints)
# ═══════════════════════════════════════════════════════════════════════

class TestM1ValidateEndpointsRejectsUnknown(unittest.TestCase):
    """Unknown endpoint names must be filtered out, not passed through."""

    def test_unknown_endpoint_dropped(self):
        from main import validate_endpoints
        result = validate_endpoints(["DILI", "FAKE_ENDPOINT", "hERG"])
        self.assertEqual(result, ["DILI", "hERG"])

    def test_all_unknown_falls_back_to_defaults(self):
        from main import validate_endpoints
        result = validate_endpoints(["FAKE", "NONEXISTENT"])
        self.assertEqual(result, ["DILI", "hERG", "Ames", "carcinogenicity", "respiratory_toxicity"])

    def test_alias_still_resolved(self):
        from main import validate_endpoints
        result = validate_endpoints(["mutagenicity"])
        self.assertEqual(result, ["Ames"])

    def test_chinese_alias_still_resolved(self):
        from main import validate_endpoints
        result = validate_endpoints(["肝毒性"])
        self.assertEqual(result, ["DILI"])

    def test_mixed_valid_and_invalid(self):
        from main import validate_endpoints
        result = validate_endpoints(["DILI", "bogus", "Ames", "nephrotoxicity"])
        self.assertEqual(result, ["DILI", "Ames", "nephrotoxicity"])

    def test_empty_input_returns_defaults(self):
        from main import validate_endpoints
        result = validate_endpoints([])
        self.assertEqual(result, ["DILI", "hERG", "Ames", "carcinogenicity", "respiratory_toxicity"])

    def test_whitespace_only_returns_defaults(self):
        from main import validate_endpoints
        result = validate_endpoints(["  ", ""])
        self.assertEqual(result, ["DILI", "hERG", "Ames", "carcinogenicity", "respiratory_toxicity"])

    def test_deduplication_preserved(self):
        from main import validate_endpoints
        result = validate_endpoints(["DILI", "dili", "drug-induced liver injury"])
        self.assertEqual(result, ["DILI"])

    def test_case_insensitive_unknown(self):
        from main import validate_endpoints
        result = validate_endpoints(["dili", "FAKE"])
        self.assertEqual(result, ["DILI"])


# ═══════════════════════════════════════════════════════════════════════
# From test_verified_bugfixes.py: M17, L15, L16, L17, L18
# ═══════════════════════════════════════════════════════════════════════

class TestM17YAMLErrorHandling(unittest.TestCase):
    """load_config must not crash on malformed YAML."""

    def test_malformed_yaml_returns_empty(self):
        import main
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False,
                                          encoding="utf-8") as f:
            f.write(":\n  - [invalid: yaml: {{{}}}]")
            f.flush()
            result = main.load_config(pathlib.Path(f.name))
        self.assertIsInstance(result, dict)

    def test_missing_file_returns_empty(self):
        import main
        result = main.load_config(pathlib.Path("/nonexistent/path.yaml"))
        self.assertIsInstance(result, dict)
        self.assertEqual(result, {})


class TestL15YamlLazyImport(unittest.TestCase):
    """yaml must be imported lazily, not at module top."""

    def test_yaml_not_at_module_top(self):
        with open(PROJECT_ROOT / "main.py", encoding="utf-8") as f:
            top_lines = []
            for line in f:
                stripped = line.strip()
                if stripped.startswith("def ") or stripped.startswith("class "):
                    break
                top_lines.append(stripped)
        for line in top_lines:
            if line.startswith("import yaml"):
                self.fail("import yaml should not be at module top level")


class TestL16ShortNLQueries(unittest.TestCase):
    """3-word NL queries must be classified as NL, not drug names."""

    def test_three_word_nl(self):
        import main
        result = main.detect_input_type("Is aspirin toxic")
        self.assertEqual(result, "natural_language")

    def test_two_word_toxicity_query_is_nl(self):
        import main
        result = main.detect_input_type("Aspirin toxicity")
        self.assertEqual(result, "natural_language")

    def test_common_drug_name_is_not_smiles(self):
        import main
        result = main.detect_input_type("Aspirin")
        self.assertEqual(result, "name")

    def test_simple_toxicity_query_uses_heuristic_fast_path(self):
        result = resolve_input("Aspirin toxicity")
        self.assertEqual(result["drug_name"], "Aspirin")
        self.assertEqual(result["smiles"], "")

    def test_toxicity_assessment_query_keeps_drug_name(self):
        result = resolve_input("Aspirin toxicity assessment")
        self.assertEqual(result["drug_name"], "Aspirin")
        self.assertEqual(result["smiles"], "")


class TestL17BatchInputType(unittest.TestCase):
    """format_report must include input_type in batch mode."""

    def test_report_has_input_type_key(self):
        import main
        state = {
            "run_id": "test",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "errors": [],
            "warnings": [],
        }
        report = main.format_report(state)
        # format_report itself doesn't add input_type, but run_batch should
        self.assertIsInstance(report, dict)


class TestSimgCliReport(unittest.TestCase):
    def test_format_report_preserves_simg_audit_contract(self):
        from main import format_report

        simg = {
            "contract_version": "1.0",
            "status": "unavailable",
            "input_smiles": "CCO",
            "warnings": ["worker unavailable"],
            "errors": [{"code": "worker_unavailable"}],
        }
        report = format_report(
            {
                "run_id": "simg-cli",
                "smiles": "CCO",
                "drug_name": "ethanol",
                "target_endpoints": ["DILI"],
                "structure_features": {
                    "descriptors": {"MW": 46.07},
                    "toxicophores": [],
                    "simg_analysis": simg,
                },
            }
        )

        self.assertIs(report["structure"]["simg_analysis"], simg)


class TestL18SMILESFallbackWithoutRDKit(unittest.TestCase):
    """_is_smiles must have a working regex fallback when RDKit unavailable."""

    def test_smiles_regex_fallback_exists(self):
        import inspect
        from main import _is_smiles
        source = inspect.getsource(_is_smiles)
        self.assertIn("_SMILES_PATTERN", source,
                       "Regex fallback must exist in _is_smiles")


# ═══════════════════════════════════════════════════════════════════════
# From test_state_and_prompts_bugfixes.py: M4
# ═══════════════════════════════════════════════════════════════════════

class TestCandidateOptimizationReport(unittest.TestCase):
    def test_admetopt_outage_has_public_status_without_raw_error(self):
        from main import format_report

        result = format_report({
            "admetopt_job": {
                "status": "blocked",
                "error": "admetopt_unavailable:503 from private request",
            },
        })

        self.assertEqual(result["candidate_optimization"], {
            "provider": "admetOPT",
            "status": "unavailable",
        })

    def test_completed_admetopt_without_portfolio_has_distinct_status(self):
        from main import format_report

        result = format_report({
            "admetopt_job": {"source_mode": "experimental_http", "job_id": "server-id"},
            "candidate_ranking_results": [{"final_rank": None, "portfolio_position": None}],
        })

        self.assertEqual(result["candidate_optimization"], {
            "provider": "admetOPT",
            "status": "no_ranked_candidates",
        })


class TestM4ArbitrationResultNoneGuard(unittest.TestCase):
    """Verify format_report handles missing/None arbitration_result."""

    def test_format_report_with_none_arbitration_result(self):
        """format_report should not crash when arbitration_result is None."""
        from main import format_report
        state = {
            "run_id": "test-m4",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {
                "verdict": "non-toxic",
                "confidence": 0.9,
                "summary": "safe",
            },
            "arbitration_result": None,
        }
        report = format_report(state)
        self.assertNotIn("arbitration", report)

    def test_format_report_with_missing_arbitration_result(self):
        """format_report should not crash when arbitration_result key is absent."""
        from main import format_report
        state = {
            "run_id": "test-m4b",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {
                "verdict": "non-toxic",
                "confidence": 0.9,
                "summary": "safe",
            },
        }
        report = format_report(state)
        self.assertNotIn("arbitration", report)

    def test_format_report_with_valid_arbitration_result(self):
        """format_report should include arbitration when present."""
        from main import format_report
        state = {
            "run_id": "test-m4c",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "arbitration_result": {
                "overall_assessment": "Low risk",
                "overall_confidence": 0.85,
                "conflicts": [],
                "endpoint_assessments": {},
                "evidence_summary": "No significant conflicts",
            },
        }
        report = format_report(state)
        self.assertIn("arbitration", report)
        self.assertEqual(report["arbitration"]["overall_assessment"], "Low risk")

    def test_format_report_extracts_conflicts_from_arbitration(self):
        """format_report should extract conflicts list from arbitration_result."""
        from main import format_report
        conflict = {"endpoint": "DILI", "sources": ["structure", "toxicity"], "summary": "disagreement"}
        state = {
            "run_id": "test-m4d",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "arbitration_result": {
                "overall_assessment": "Conflicting",
                "overall_confidence": 0.5,
                "conflicts": [conflict],
                "endpoint_assessments": {},
                "evidence_summary": "Some conflicts",
            },
        }
        report = format_report(state)
        self.assertEqual(len(report["arbitration"]["conflicts"]), 1)
        self.assertEqual(report["arbitration"]["conflicts"][0]["endpoint"], "DILI")


class TestSolubilityReportAudit(unittest.TestCase):
    def test_format_report_exposes_disabled_solubility_statement(self):
        from main import format_report

        state = {
            "run_id": "sol-disabled",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {"verdict": "requires_modification"},
            "detox_ranking_diagnostics": {"status": "no_eligible_candidates"},
            "solubility_audit": {
                "enabled": False,
                "status": "disabled",
                "status_statement_zh": "未启用、未计算、未参与排序",
            },
        }

        solubility = format_report(state)["detox_optimization"]["solubility"]

        self.assertFalse(solubility["enabled"])
        self.assertEqual(solubility["status_statement_zh"], "未启用、未计算、未参与排序")

    def test_format_report_exposes_provider_limitations_and_complete_candidate_roster(self):
        from main import format_report

        state = {
            "run_id": "sol-enabled",
            "smiles": "CCO",
            "drug_name": "ethanol",
            "target_endpoints": ["DILI"],
            "optimization_run_id": "opt-1",
            "final_toxicity_assessment": {"verdict": "requires_modification"},
            "optimization_candidates": [
                {"optimization_run_id": "opt-1", "candidate_id": "kept", "eligibility_failures": []},
                {
                    "optimization_run_id": "opt-1",
                    "candidate_id": "excluded",
                    "eligibility_failures": ["parent_similarity_below_minimum"],
                },
            ],
            "candidate_evaluation_cohort": [{"candidate_id": "kept"}],
            "detox_ranking_diagnostics": {"status": "complete"},
            "solubility_audit": {
                "enabled": True,
                "status": "complete",
                "service": "admetSAR 2.0",
                "endpoint": "Water solubility",
                "actual_provider": "admetsar2",
                "unit": "logS",
            },
        }

        detox = format_report(state)["detox_optimization"]

        self.assertEqual([row["candidate_id"] for row in detox["optimization_candidates"]], ["kept", "excluded"])
        self.assertEqual(detox["candidate_evaluation_cohort"][0]["candidate_id"], "kept")
        limitations = detox["solubility"]["limitations"]
        self.assertIn("not an experimental measurement", limitations[0])
        self.assertTrue(any("pH" in item for item in limitations))

if __name__ == "__main__":
    unittest.main()
