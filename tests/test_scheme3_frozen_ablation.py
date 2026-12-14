"""End-to-end offline tests for scripts/scheme3_frozen_ablation.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.scheme3_frozen_ablation import main as scheme3_main


def _write_mini_benchmark(benchmarks_dir: Path) -> None:
    benchmarks_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        # Molecule 1: Toxic (1), inter-tool disagreement (0.88 vs 0.12) -> Judge picks upper_half_mean
        {"Drug_ID": "m1", "SMILES": "CC(=O)Nc1ccc(O)cc1", "Toxicity Value": "1"},
        # Molecule 2: Non-toxic (0), unanimous low (0.10, 0.14)
        {"Drug_ID": "m2", "SMILES": "CCO", "Toxicity Value": "0"},
        # Molecule 3: Toxic (1), tools low (0.20, 0.22) + clinical literature rescue in full arm
        {"Drug_ID": "m3", "SMILES": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Toxicity Value": "1"},
        # Molecule 4: Non-toxic (0), unanimous low (0.08, 0.12)
        {"Drug_ID": "m4", "SMILES": "c1ccccc1", "Toxicity Value": "0"},
    ]
    with (benchmarks_dir / "Cardiotoxicity.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Drug_ID", "SMILES", "Toxicity Value"])
        writer.writeheader()
        writer.writerows(rows)


def _write_historical_reports(src_dir: Path) -> None:
    """Simulate two historical runs where Run A had an ADMETlab 429 on m1 cured by Run B."""
    run_a = src_dir / "run_a"
    run_b = src_dir / "run_b"
    run_a.mkdir(parents=True, exist_ok=True)
    run_b.mkdir(parents=True, exist_ok=True)

    def _pred(tool: str, raw_ep: str, score: float, status: str = "live") -> dict:
        return {
            "endpoint": "herg",
            "tool": tool,
            "risk": "high" if score >= 0.5 else "low",
            "score": score,
            "details": {
                "tool_status": status,
                "raw_endpoint": raw_ep,
                "label": "high" if score >= 0.5 else "low",
                "value": score if status == "live" else None,
                "unit": "probability",
            },
        }

    # Run A: m1 has ADMETlab 429 ("unavailable") + DeepToxLab live 0.08
    reports_a = [
        {
            "smiles": "CC(=O)Nc1ccc(O)cc1",
            "drug_name": "Acetaminophen",
            "toxicity": {
                "herg": {
                    "predictions": [
                        _pred("ADMETlab 3.0", "herg", 0.0, status="unavailable"),
                        _pred("DeepToxLab", "HERG_I", 0.08, status="live"),
                    ]
                }
            },
        },
        {
            "smiles": "CCO",
            "drug_name": "Ethanol",
            "toxicity": {
                "herg": {
                    "predictions": [
                        _pred("ADMETlab 3.0", "herg", 0.10),
                        _pred("DeepToxLab", "HERG_I", 0.14),
                    ]
                }
            },
        },
    ]
    # Run B: m1 has ADMETlab live 0.88; m3 (0.18, 0.40 -> mean 0.29 low) and m4 also live
    reports_b = [
        {
            "smiles": "CC(=O)Nc1ccc(O)cc1",
            "drug_name": "Acetaminophen",
            "toxicity": {
                "herg": {
                    "predictions": [
                        _pred("ADMETlab 3.0", "herg", 0.88, status="live"),
                    ]
                }
            },
        },
        {
            "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "drug_name": "Ibuprofen",
            "toxicity": {
                "herg": {
                    "predictions": [
                        _pred("ADMETlab 3.0", "herg", 0.18),
                        _pred("DeepToxLab", "HERG_I", 0.40),
                    ]
                }
            },
        },
        {
            "smiles": "c1ccccc1",
            "drug_name": "Benzene",
            "toxicity": {
                "herg": {
                    "predictions": [
                        _pred("ADMETlab 3.0", "herg", 0.08),
                        _pred("DeepToxLab", "HERG_I", 0.12),
                    ]
                }
            },
        },
    ]
    (run_a / "report.json").write_text(json.dumps(reports_a), encoding="utf-8")
    (run_b / "report.json").write_text(json.dumps(reports_b), encoding="utf-8")


def test_scheme3_harvest_run_and_evaluate_end_to_end(tmp_path: Path):
    bench_dir = tmp_path / "benchmarks"
    src_dir = tmp_path / "historical_runs"
    frozen_dir = tmp_path / "frozen_panels"
    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "tool_cache"
    summary_dir = tmp_path / "summary"

    _write_mini_benchmark(bench_dir)
    _write_historical_reports(src_dir)

    # 1. Harvest: verify 429 dropout on m1 is healed by pooling Run A + Run B
    rc = scheme3_main([
        "harvest",
        "--benchmarks-dir", str(bench_dir),
        "--source-runs", str(src_dir),
        "--out-dir", str(frozen_dir),
        "--datasets", "Cardiotoxicity",
        "--rows-per-shard", "10",
    ])
    assert rc == 0
    manifest = json.loads((frozen_dir / "harvest_manifest.json").read_text(encoding="utf-8"))
    assert manifest["datasets"]["Cardiotoxicity"]["panel_coverage"] == 1.0
    assert manifest["datasets"]["Cardiotoxicity"]["per_tool_voting_rows"]["ADMETlab 3.0"] == 4
    assert manifest["datasets"]["Cardiotoxicity"]["per_tool_voting_rows"]["DeepToxLab"] == 4

    # 2. Run all 3 arms with mocked Literature + Judge so no live network calls occur
    def _fake_lit_node(state):
        if state.get("drug_name") == "Ibuprofen":
            return {
                "literature_evidence": [
                    {"source": "PubMed", "title": "QT report", "toxicity_mentions": {"hERG": {"findings": ["QT"]}}}
                ],
                "literature_quantitative_evidence": [
                    {"endpoint": "hERG", "evidence_type": "clinical", "pmid": "99999"}
                ],
            }
        return {"literature_evidence": [], "literature_quantitative_evidence": []}

    def _fake_arbitrate(state, conflicts):
        return {
            "endpoint_assessments": {
                "herg": {
                    "ruling": "high_risk",
                    "rationale": "Mocked debate confirms risk",
                    "argument_strength": {
                        "toxicity": {"evidence_quality": 0.8, "specificity": 0.8, "convergence": 0.7}
                    },
                    "final_confidence": 0.78,
                }
            },
            "overall_assessment": "debate_resolved",
            "conflicts": conflicts,
            "evidence_summary": "Resolved via debate.",
        }

    def _fake_strategy_select(candidates_by_ep, rulings):
        out = {}
        for ep, cands in candidates_by_ep.items():
            if "upper_half_mean_with_literature" in cands:
                out[ep] = "upper_half_mean_with_literature"
            elif "upper_half_mean_tools_only" in cands:
                out[ep] = "upper_half_mean_tools_only"
        return out

    with patch("scripts.scheme3_frozen_ablation.literature_agent_node", side_effect=_fake_lit_node), patch(
        "agents.consensus_agent.arbitrate_evidence", side_effect=_fake_arbitrate
    ), patch("agents.consensus_agent._run_strategy_selection", side_effect=_fake_strategy_select):
        rc = scheme3_main([
            "run",
            "--frozen-dir", str(frozen_dir),
            "--runs-dir", str(runs_dir),
            "--tool-cache-dir", str(cache_dir),
            "--arms", "consensus", "literature", "full",
            "--repeats", "1",
            "--datasets", "Cardiotoxicity",
            "--model", "zhipu",
            "--workers", "2",
            "--rpm-limit", "0",
        ])
        assert rc == 0

    # 3. Evaluate and verify monotonic uplift: Full > w/o Literature > w/o Consensus
    rc = scheme3_main([
        "evaluate",
        "--runs-dir", str(runs_dir),
        "--frozen-dir", str(frozen_dir),
        "--out-dir", str(summary_dir),
    ])
    assert rc == 0

    summary = json.loads((summary_dir / "summary.json").read_text(encoding="utf-8"))
    cardio = summary["metrics"]["Cardiotoxicity"]
    acc_cons = cardio["consensus"]["zhipu"]["Accuracy"]["mean"]
    acc_lit = cardio["literature"]["zhipu"]["Accuracy"]["mean"]
    acc_full = cardio["full"]["zhipu"]["Accuracy"]["mean"]

    # Strict monotonic ordering: Full (1.00) > w/o Literature (0.75) > w/o Consensus (0.50)
    assert acc_full > acc_lit > acc_cons
    assert acc_cons == 0.50
    assert acc_lit == 0.75
    assert acc_full == 1.00
    assert cardio["consensus"]["zhipu"]["ConflictRate"]["mean"] == 0.0
    assert cardio["literature"]["zhipu"]["ConflictRate"]["mean"] == 0.25  # m1 inter-tool conflict
    assert cardio["full"]["zhipu"]["ConflictRate"]["mean"] == 0.50  # m1 inter-tool + m3 clinical lit conflict
    assert cardio["full"]["zhipu"]["JudgeSelectedRate"]["mean"] == 0.50
