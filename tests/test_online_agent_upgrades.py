"""Tests for online Agent progress, concurrency speedups, NL switches, and unified report bundles."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import time
import unittest
from unittest.mock import MagicMock, patch

from agents.structure_agent import structure_agent_node
from agents.toxicity_agent import toxicity_agent_node
from main import _heuristic_nl_parse, parse_natural_language, resolve_input
from tools.admetopt_client import ADMEToptConfig, ADMEToptError, discover_scaffolds
from utils.run_progress import init_run_progress, record_parsed_intent, update_run_step
from utils.tool_cache import read_tool_cache, write_tool_cache
from utils.web_report_bundle import build_web_report_bundle, match_archived_docking_case


_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\xc9\xfe\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _live_tool_payload(tool_name: str, score: float = 0.25, status: str = "live") -> dict:
    return {
        "tool": tool_name,
        "input_smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "status": status,
        "endpoint_predictions": {
            "ames": {
                "label": "low",
                "value": score,
                "unit": "probability",
                "confidence": 0.8,
            }
        },
        "tool_specific_predictions": {},
        "structural_alerts": [],
        "visualization_payloads": {},
        "parsed": {},
        "warnings": [],
        "raw": {},
    }


class TestToolCacheAndProgress(unittest.TestCase):
    def test_tool_cache_roundtrip_and_ttl(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(read_tool_cache("ns", ["CCO"], cache_dir=tmp))
            write_tool_cache("ns", ["CCO"], {"status": "live", "val": 42}, cache_dir=tmp)
            hit = read_tool_cache("ns", ["CCO"], cache_dir=tmp, ttl_seconds=60)
            self.assertEqual(hit, {"status": "live", "val": 42})
            expired = read_tool_cache("ns", ["CCO"], cache_dir=tmp, ttl_seconds=-1)
            self.assertIsNone(expired)

    def test_run_progress_tracks_six_steps_and_parallel_branches(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            progress_path = Path(tmp) / "progress.json"
            init_run_progress(progress_path, raw_input="Aspirin Ames")
            record_parsed_intent({"drug_name": "Aspirin", "solubility_enabled": True})
            update_run_step("input_resolution", "done", "Resolved Aspirin")
            update_run_step("simg_attribution", "running", "Running SIMG")
            update_run_step("toxicity_models", "running", "1/4 models returned")

            saved = json.loads(progress_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_steps"], 6)
            self.assertEqual(saved["completed_steps"], 1)
            self.assertIn("2 agent branches in parallel", saved["active_headline"])
            self.assertTrue(saved["parsed_intent"]["solubility_enabled"])
            init_run_progress(None)


class TestConcurrencyAndFastStructure(unittest.TestCase):
    def test_fast_online_skips_heavy_3d_conformer_prep_without_target(self):
        with patch("agents.structure_agent.prepare_ligand_for_docking") as mock_prep, patch(
            "agents.structure_agent.run_simg_analysis"
        ) as mock_simg:
            result = structure_agent_node(
                {
                    "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                    "drug_name": "Aspirin",
                    "config": {"online_fast_structure": True, "defer_simg_analysis": True},
                }
            )
            mock_prep.assert_not_called()
            mock_simg.assert_not_called()
            self.assertGreaterEqual(len(result["structure_features"]["descriptors"]), 10)

    def test_toxicity_tools_execute_concurrently_and_cache_only_live(self):
        import tempfile
        from agents.toxicity_agent import _run_toxicity_tools_parallel

        def slow_call(name: str, status: str = "live"):
            def _fn(*_args, **_kwargs):
                time.sleep(0.25)
                return _live_tool_payload(name, status=status)

            return _fn

        with tempfile.TemporaryDirectory() as tmp:
            state = {
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "drug_name": "Aspirin",
                "run_id": "perf-test",
                "target_endpoints": ["Ames"],
                "config": {
                    "tool_cache_dir": tmp,
                    "reference_evidence": {"allow_network": False},
                    "detox_optimization": {"toxicity_evaluation": {"outlier_removal": {"enabled": False}}},
                },
            }
            with patch("agents.toxicity_agent.call_admetlab_api", side_effect=slow_call("ADMETlab 3.0")) as m1, patch(
                "agents.toxicity_agent.call_deeptoxlab_api", side_effect=slow_call("DeepToxLab")
            ) as m2, patch(
                "agents.toxicity_agent.call_protox_api", side_effect=slow_call("ProTox-3.0")
            ) as m3, patch(
                "agents.toxicity_agent.run_toxcsm_model", side_effect=slow_call("toxCSM", status="mock")
            ) as m4:
                with patch("utils.logger._emit", return_value=None), patch(
                    "agents.toxicity_agent.get_llm_client", side_effect=RuntimeError("offline-test")
                ):
                    t0 = time.perf_counter()
                    parallel_out = _run_toxicity_tools_parallel(
                        "CC(=O)Oc1ccccc1C(=O)O", "Aspirin", ["ames"], "perf-test", state["config"], True
                    )
                    elapsed = time.perf_counter() - t0
                    # 4 x 0.25s sequential would take >= 1.00s; concurrent finishes in ~0.26-0.55s
                    self.assertLess(elapsed, 0.70)
                    self.assertEqual([r["tool"] for r in parallel_out], ["ADMETlab 3.0", "DeepToxLab", "ProTox-3.0", "toxCSM"])

                    # Second invocation with uppercase endpoint mix: 3 "live" tools still hit disk cache; 1 "mock" tool re-runs
                    second = _run_toxicity_tools_parallel(
                        "CC(=O)Oc1ccccc1C(=O)O", "Aspirin", ["AMES"], "perf-test", state["config"], True
                    )
                    self.assertEqual([r["tool"] for r in second], ["ADMETlab 3.0", "DeepToxLab", "ProTox-3.0", "toxCSM"])
                self.assertEqual(m1.call_count, 1)
                self.assertEqual(m2.call_count, 1)
                self.assertEqual(m3.call_count, 1)
                self.assertEqual(m4.call_count, 2)


class TestAdmetopt503CircuitBreaker(unittest.TestCase):
    def test_503_opens_circuit_without_backoff_sleep(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            session = MagicMock()
            resp = MagicMock()
            resp.status_code = 503
            err = RuntimeError("503 Server Error: Service Unavailable")
            resp.raise_for_status.side_effect = err
            session.get.return_value = resp

            cfg = ADMEToptConfig(
                mode="experimental_http",
                allow_external_submission=True,
                max_retries=3,
                retry_backoff_seconds=(15.0, 30.0),
                raw_response_cache_dir=tmp,
                circuit_breaker_seconds=120.0,
            )
            t0 = time.perf_counter()
            with self.assertRaises(ADMEToptError):
                discover_scaffolds("CCO", config=cfg, session=session)
            self.assertLess(time.perf_counter() - t0, 0.5)
            self.assertEqual(session.get.call_count, 1)

            # Subsequent call while circuit is open fails immediately without calling session.get
            with self.assertRaises(ADMEToptError):
                discover_scaffolds("CCO", config=cfg, session=session)
            self.assertEqual(session.get.call_count, 1)


class TestNaturalLanguageSwitches(unittest.TestCase):
    def test_heuristic_extracts_chinese_drug_and_switches(self):
        parsed = _heuristic_nl_parse("请评估阿司匹林的肝毒性和致突变风险，并开启水溶性优化")
        self.assertEqual(parsed["drug_name"], "Aspirin")
        self.assertIn("DILI", parsed["endpoints"])
        self.assertIn("Ames", parsed["endpoints"])
        self.assertTrue(parsed["solubility_enabled"])

        no_opt = _heuristic_nl_parse("仅评估瑞戈非尼的心脏毒性，不做结构改造，不考虑水溶性")
        self.assertEqual(no_opt["drug_name"], "Regorafenib")
        self.assertIn("hERG", no_opt["endpoints"])
        self.assertFalse(no_opt["solubility_enabled"])
        self.assertEqual(no_opt["detox_enabled"], False)

        multi_kw = _heuristic_nl_parse("仅评估阿司匹林的心脏毒性，不做候选结构改造")
        self.assertEqual(multi_kw["drug_name"], "Aspirin")
        self.assertIn("hERG", multi_kw["endpoints"])
        self.assertEqual(multi_kw["detox_enabled"], False)

        en_hep = _heuristic_nl_parse("Evaluate Aspirin hepatotoxicity and Ames mutagenicity")
        self.assertEqual(en_hep["drug_name"], "Aspirin")
        self.assertEqual(en_hep["endpoints"], ["DILI", "Ames"])

    @patch("main.get_llm_client")
    def test_llm_switch_extraction_maps_to_resolve_input(self, mock_get_llm):
        mock_client = MagicMock()
        mock_client.extract_structured.return_value = {
            "drug_name": "Aspirin",
            "smiles": "",
            "endpoints": ["DILI", "Ames"],
            "solubility_enabled": True,
            "detox_enabled": False,
        }
        mock_get_llm.return_value = mock_client

        resolved = resolve_input("评估阿司匹林的肝毒性与致突变，考虑溶解度但跳过候选生成")
        self.assertEqual(resolved["drug_name"], "Aspirin")
        self.assertEqual(resolved["endpoints"], ["DILI", "Ames"])
        self.assertTrue(resolved["solubility_enabled"])
        self.assertEqual(resolved["detox_enabled"], False)
        self.assertEqual(resolved["parse_source"], "llm")


class TestUnifiedWebReportBundle(unittest.TestCase):
    def test_bundle_matches_case_contract_and_filters_error_tool_scores(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            report = {
                "run_id": "run-1",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "drug_name": "Aspirin",
                "target_endpoints": ["DILI", "Ames"],
                "verdict": "requires_modification",
                "toxicity": {
                    "ames": {
                        "mean_score": 0.08,
                        "tool_count": 1,
                        "status": "complete",
                        "predictions": [
                            {"endpoint": "ames", "tool": "ProTox-3.0", "score": 0.08, "risk": "low"},
                            {
                                "endpoint": "ames",
                                "tool": "ADMETlab 3.0",
                                "score": 0.0,
                                "risk": "inconclusive",
                                "details": {"tool_status": "error"},
                            },
                        ],
                    }
                },
                "structure": {
                    "descriptors": {"molecular_weight": 180.159},
                    "simg_analysis": {
                        "status": "ready",
                        "atoms": [{"atom_index": 0, "symbol": "C"}],
                        "figures": [
                            {
                                "figure_id": "interaction_matrix",
                                "title": "Interaction matrix",
                                "data_base64": base64.b64encode(_TINY_PNG).decode("ascii"),
                                "width": 100,
                                "height": 100,
                            }
                        ],
                    },
                },
                "candidate_optimization": {"provider": "admetOPT", "status": "unavailable"},
            }
            bundle = build_web_report_bundle(
                report,
                state={"literature_evidence": [{"source": "PubMed", "pmid": "12345", "title": "Test"}]},
                asset_dir=out_dir,
            )
            self.assertTrue((out_dir / "molecule.svg").is_file())
            self.assertTrue((out_dir / "simg-interaction_matrix.png").is_file())
            self.assertEqual(len(bundle["endpoints"]), 201)
            ames_row = next(row for row in bundle["endpoints"] if row["id"] == "ames")
            self.assertEqual(len(ames_row["predictions"]), 1)
            self.assertEqual(ames_row["predictions"][0]["tool"], "ProTox-3.0")
            self.assertNotIn("archived_docking_case", bundle)

    def test_bundle_reports_disabled_when_only_solubility_audit_present(self):
        from main import format_report

        state = {
            "run_id": "run-no-opt",
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "drug_name": "Aspirin",
            "target_endpoints": ["DILI"],
            "final_toxicity_assessment": {"verdict": "non-toxic", "confidence": 0.9, "summary": "ok"},
            "solubility_audit": {"enabled": False, "status": "disabled"},
        }
        report = format_report(state)
        self.assertIn("detox_optimization", report)
        bundle = build_web_report_bundle(report, state=state)
        self.assertEqual(bundle["optimization"]["status"], "disabled")
        self.assertEqual(len(bundle["endpoints"]), 201)

    def test_archived_docking_parent_matching(self):
        reg = match_archived_docking_case(
            "CNC(=O)C1=NC=CC(=C1)OC2=CC(=C(C=C2)NC(=O)NC3=CC(=C(C=C3)Cl)C(F)(F)F)F"
        )
        self.assertIsNotNone(reg)
        self.assertEqual(reg["key"], "regorafenib")
        self.assertIsNone(match_archived_docking_case("CC(=O)Oc1ccccc1C(=O)O"))

        # Raw SMILES without drug_name resolves clean compound name for case parents
        bundle = build_web_report_bundle(
            {
                "run_id": "reg-smiles-only",
                "smiles": "CNC(=O)C1=NC=CC(=C1)OC2=CC(=C(C=C2)NC(=O)NC3=CC(=C(C=C3)Cl)C(F)(F)F)F",
                "drug_name": "",
                "verdict": "toxic",
                "overall_normalized_toxicity_score": 0.7034,
                "toxicity": {},
            }
        )
        self.assertEqual(bundle["name"], "Regorafenib")
        self.assertEqual(bundle["run"]["drug_name"], "Regorafenib")


class TestPdfReportAnd503Export(unittest.TestCase):
    def test_pdf_export_succeeds_under_admetopt_503_and_cjk_query(self):
        import tempfile
        from main import format_report
        from utils.pdf_report import build_pdf_report_bytes, pdf_filename_for_bundle

        with tempfile.TemporaryDirectory() as tmp:
            asset_dir = Path(tmp)
            state = {
                "run_id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "drug_name": "Aspirin",
                "target_endpoints": ["DILI", "Ames"],
                "structure_features": {
                    "descriptors": {"molecular_formula": "C9H8O4", "molecular_weight": 180.159, "tpsa": 63.6},
                    "toxicophores": [{"name": "ester_moiety", "severity": "low", "toxicity_type": "unknown"}],
                    "simg_analysis": {
                        "status": "ready",
                        "atoms": [{"atom_index": 0, "symbol": "C"}],
                        "figures": [
                            {
                                "figure_id": "interaction_matrix",
                                "title": "Interaction matrix",
                                "data_base64": base64.b64encode(_TINY_PNG).decode("ascii"),
                                "width": 100,
                                "height": 100,
                            }
                        ],
                    },
                },
                "aggregated_predictions": {
                    "DILI": {
                        "mean_score": 0.78,
                        "tool_count": 2,
                        "status": "complete",
                        "predictions": [
                            {"endpoint": "DILI", "tool": "ADMETlab 3.0", "score": 0.81, "risk": "high"},
                            {"endpoint": "DILI", "tool": "ProTox-3.0", "score": 0.75, "risk": "high"},
                        ],
                    }
                },
                "toxicity_summary": {
                    "status": "complete",
                    "overall_normalized_toxicity_score": 0.6231,
                },
                "literature_evidence": [
                    {
                        "source": "PubMed",
                        "pmid": "34128901",
                        "title": "Aspirin hepatic safety profile",
                        "journal": "Toxicology Letters",
                        "year": 2023,
                        "key_findings": ["Dose-dependent hepatic uncoupling", "WARNING: [hepatotoxicity] :"],
                    }
                ],
                "final_toxicity_assessment": {
                    "verdict": "toxic",
                    "confidence": 0.86,
                    "summary": "Elevated DILI score observed across predictors.",
                    "recommendation": "Monitor hepatic endpoints.",
                },
                "admetopt_job": {
                    "status": "blocked",
                    "error": "admetopt_unavailable: HTTP 503 Service Unavailable",
                },
            }
            report = format_report(state)
            self.assertEqual(report["candidate_optimization"]["status"], "unavailable")

            switches = {
                "raw_query": "评估阿司匹林的肝毒性与致突变性",
                "input_type": "natural_language",
            }
            bundle = build_web_report_bundle(
                report,
                state=state,
                raw_query=switches["raw_query"],
                parsed_switches=switches,
                asset_dir=asset_dir,
            )
            self.assertEqual(bundle["optimization"]["status"], "unavailable")
            self.assertAlmostEqual(bundle["run"]["overall_normalized_toxicity_score"], 0.6231, places=4)

            pdf_bytes = build_pdf_report_bytes(
                bundle,
                asset_dir=asset_dir,
                run_id="a1b2c3d4e5f60718293a4b5c6d7e8f90",
            )
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_bytes), 4000)
            self.assertEqual(
                pdf_filename_for_bundle(bundle, "a1b2c3d4e5f60718293a4b5c6d7e8f90"),
                "DrugToxAgent-aspirin-a1b2c3d4.pdf",
            )


class TestGraphDetoxSwitchAndPolicyEndpoints(unittest.TestCase):
    def test_disabled_detox_bypasses_hitl_interrupt_and_skips_admetopt(self):
        import tempfile
        from agents import graph

        with tempfile.TemporaryDirectory() as tmp:
            progress_path = Path(tmp) / "progress.json"
            init_run_progress(progress_path, raw_input="Assess Aspirin without candidate optimization")
            try:
                with patch.object(
                    graph,
                    "structure_agent_node",
                    return_value={"structure_features": {"descriptors": {"molecular_weight": 180.16}}},
                ), patch.object(
                    graph,
                    "literature_agent_node",
                    return_value={"literature_evidence": []},
                ), patch.object(
                    graph,
                    "toxicity_agent_node",
                    return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
                ), patch.object(
                    graph,
                    "consensus_agent_node",
                    return_value={
                        "final_toxicity_assessment": {
                            "verdict": "requires_modification",
                            "confidence": 0.85,
                            "summary": "Needs caution",
                        }
                    },
                ), patch.object(
                    graph,
                    "interrupt",
                    side_effect=AssertionError("HITL interrupt must not fire when detox is explicitly disabled"),
                ), patch.object(
                    graph,
                    "_prepare_admetopt_request_node",
                    side_effect=AssertionError("ADMETopt preparation must be skipped when detox is disabled"),
                ):
                    compiled = graph.create_drugtox_graph()
                    result = compiled.invoke(
                        {
                            "run_id": "disabled-detox-test",
                            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                            "drug_name": "Aspirin",
                            "target_endpoints": ["DILI"],
                            "optimization_context": {
                                "solubility_enabled": False,
                                "solubility_intent_audit": None,
                            },
                            "config": {"detox_optimization": {"enabled": False}},
                        },
                        {"configurable": {"thread_id": "disabled-detox-test"}},
                    )
                self.assertEqual(result["final_toxicity_assessment"]["verdict"], "requires_modification")
                saved = json.loads(progress_path.read_text(encoding="utf-8"))
                detox_step = next(s for s in saved["steps"] if s["id"] == "detox_optimization")
                self.assertEqual(detox_step["status"], "skipped")
            finally:
                init_run_progress(None)

    def test_non_policy_endpoints_partition_and_skip_admetopt_cleanly(self):
        import tempfile
        from agents import graph
        from main import _partition_detox_policy_endpoints, format_report, load_config, run_single
        import utils.logger as dta_logger

        cfg = load_config()
        cfg.setdefault("detox_optimization", {})["auto_accept_consensus_review"] = True

        sup_none, unsup_only = _partition_detox_policy_endpoints(["reproductive_toxicity"], cfg)
        self.assertEqual(sup_none, [])
        self.assertEqual(unsup_only, ["reproductive_toxicity"])

        sup_mix, unsup_mix = _partition_detox_policy_endpoints(["DILI", "nephrotoxicity"], cfg)
        self.assertEqual(sup_mix, ["hepatotoxicity"])
        self.assertEqual(unsup_mix, ["nephrotoxicity"])

        from utils.detox_ranking_policy import DEFAULT_POLICY_PATH

        cfg.setdefault("detox_optimization", {}).setdefault("policy", {})["path"] = str(DEFAULT_POLICY_PATH)
        prev_log = getattr(dta_logger, "_log_file_path", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg["log_dir"] = tmp
                with patch.object(
                    graph,
                    "structure_agent_node",
                    return_value={"structure_features": {"descriptors": {"molecular_weight": 286.45}}},
                ), patch.object(
                    graph,
                    "literature_agent_node",
                    return_value={"literature_evidence": []},
                ), patch.object(
                    graph,
                    "toxicity_agent_node",
                    return_value={"toxicity_predictions": [], "aggregated_predictions": {}},
                ), patch.object(
                    graph,
                    "consensus_agent_node",
                    return_value={
                        "final_toxicity_assessment": {
                            "verdict": "toxic",
                            "confidence": 0.88,
                            "summary": "Reproductive toxicity risk",
                        }
                    },
                ), patch.object(
                    graph,
                    "_run_admetopt_job_node",
                    side_effect=AssertionError("ADMETopt must not run when no policy target exists"),
                ):
                    state = run_single(
                        "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CCO)C)C",
                        "Retinol",
                        ["reproductive_toxicity"],
                        config=cfg,
                        run_id="reprotox-test",
                    )
                self.assertEqual(state["detox_ranking_diagnostics"]["status"], "no_optimization_target")
                bundle = build_web_report_bundle(format_report(state), state=state)
                self.assertEqual(bundle["optimization"]["status"], "disabled")
        finally:
            dta_logger._log_file_path = prev_log


if __name__ == "__main__":
    unittest.main()
