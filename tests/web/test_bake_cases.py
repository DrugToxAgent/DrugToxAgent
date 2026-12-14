"""Tests for scripts/bake_cases.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch


def test_bake_case_writes_json(tmp_path, monkeypatch):
    """bake_case should produce a valid case JSON file."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    fake_state = {
        "run_id": "test-bake-1",
        "smiles": "CCO",
        "drug_name": "TestDrug",
        "target_endpoints": ["DILI"],
        "structure_features": {"toxicophores": []},
        "aggregated_predictions": {},
        "literature_evidence": [],
        "arbitration_result": {"endpoint_assessments": {}, "conflicts": []},
        "bioisostere_suggestions": [],
        "final_toxicity_assessment": {"verdict": "non-toxic", "summary": "test"},
        "agent_status": {},
    }

    sys.modules.pop("bake_cases", None)
    from bake_cases import bake_case

    with (
        patch("bake_cases._lookup_pubchem_smiles", return_value=""),
        patch("bake_cases._run_single_auto_resume", return_value=fake_state),
    ):
        cases_dir = tmp_path / "cases"
        result = bake_case("TestDrug", ["DILI"], cases_dir=cases_dir)

    assert Path(result).is_file()
    data = json.loads(Path(result).read_text(encoding="utf-8"))
    assert data["meta"]["case_id"] == "testdrug"
    assert data["meta"]["drug_name"] == "TestDrug"
    assert data["state"]["smiles"] == "CCO"
    assert "derived" in data
    assert "molecule_svg_original" in data["derived"]


def test_bake_case_preserves_audit_and_llm_usage(tmp_path, monkeypatch):
    """Baked replay artifacts must include audit fields and LLM usage summary."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    fake_state = {
        "run_id": "test-bake-usage",
        "smiles": "CCO",
        "drug_name": "TestDrug",
        "target_endpoints": ["DILI"],
        "structure_features": {"toxicophores": []},
        "aggregated_predictions": {},
        "literature_evidence": [],
        "arbitration_result": {"endpoint_assessments": {}, "conflicts": []},
        "bioisostere_suggestions": [],
        "final_toxicity_assessment": {"verdict": "non-toxic", "summary": "test"},
        "agent_status": {"toxicity": {"status": "completed"}},
    }
    usage_summary = {
        "model": "openai/gpt-5.5",
        "total_calls": 2,
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
        "total_cost": 0.00042,
        "by_model": {"openai/gpt-5.5": {"total_calls": 2}},
    }

    sys.modules.pop("bake_cases", None)
    from bake_cases import bake_case

    with (
        patch("bake_cases._lookup_pubchem_smiles", return_value=""),
        patch("bake_cases._run_single_auto_resume", return_value=fake_state),
        patch("bake_cases.reset_llm_usage_summary", create=True),
        patch("bake_cases.get_llm_usage_summary", return_value=usage_summary, create=True),
    ):
        cases_dir = tmp_path / "cases"
        result = bake_case("TestDrug", ["DILI"], cases_dir=cases_dir)

    data = json.loads(Path(result).read_text(encoding="utf-8"))
    assert data["state"]["errors"] == []
    assert data["state"]["warnings"] == []
    assert data["state"]["blackboard"] == {}
    assert data["state"]["llm_usage_summary"] == usage_summary
    assert data["meta"]["llm_usage"] == usage_summary


def test_bake_case_serializes_nonfinite_values_as_null(tmp_path, monkeypatch):
    """Replay JSON must remain standards-compliant when rank metrics use infinity."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    fake_state = {
        "run_id": "test-bake-nonfinite",
        "smiles": "CCO",
        "drug_name": "TestDrug",
        "target_endpoints": ["DILI"],
        "structure_features": {"toxicophores": []},
        "aggregated_predictions": {},
        "candidate_ranking_results": [{"candidate_id": "candidate-1", "crowding_distance": float("inf")}],
        "literature_evidence": [],
        "arbitration_result": {"endpoint_assessments": {}, "conflicts": []},
        "bioisostere_suggestions": [],
        "final_toxicity_assessment": {"verdict": "non-toxic", "summary": "test"},
        "agent_status": {},
    }

    sys.modules.pop("bake_cases", None)
    from bake_cases import bake_case

    with (
        patch("bake_cases._lookup_pubchem_smiles", return_value=""),
        patch("bake_cases._run_single_auto_resume", return_value=fake_state),
    ):
        result = bake_case("TestDrug", ["DILI"], cases_dir=tmp_path / "cases")

    raw = Path(result).read_text(encoding="utf-8")
    assert "Infinity" not in raw
    data = json.loads(raw)
    assert data["state"]["candidate_ranking_results"][0]["crowding_distance"] is None


def test_bake_case_summarizes_external_tool_failures(tmp_path, monkeypatch):
    """External toxicity API failures must be visible in top-level warnings."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    fake_state = {
        "run_id": "test-bake-warning",
        "smiles": "CCO",
        "drug_name": "TestDrug",
        "target_endpoints": ["DILI"],
        "structure_features": {"toxicophores": []},
        "aggregated_predictions": {},
        "toxicity_predictions": [
            {
                "endpoint": "dili",
                "tool": "ADMETlab 3.0",
                "details": {
                    "tool_status": "unavailable",
                    "note": "ADMETlab unavailable: read timed out",
                },
            },
        ],
        "literature_evidence": [],
        "arbitration_result": {"endpoint_assessments": {}, "conflicts": []},
        "bioisostere_suggestions": [],
        "final_toxicity_assessment": {"verdict": "inconclusive", "summary": "test"},
        "agent_status": {"toxicity": {"status": "completed"}},
    }

    sys.modules.pop("bake_cases", None)
    from bake_cases import bake_case

    with (
        patch("bake_cases._lookup_pubchem_smiles", return_value=""),
        patch("bake_cases._run_single_auto_resume", return_value=fake_state),
    ):
        result = bake_case("TestDrug", ["DILI"], cases_dir=tmp_path / "cases")

    data = json.loads(Path(result).read_text(encoding="utf-8"))
    assert any(
        "ADMETlab 3.0 unavailable" in warning
        and "read timed out" in warning
        for warning in data["state"]["warnings"]
    )


def test_bake_case_slug(monkeypatch):
    """Case ID should be slugified drug name."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    sys.modules.pop("bake_cases", None)
    from bake_cases import _slugify

    assert _slugify("Fostamatinib") == "fostamatinib"
    assert _slugify("Acetaminophen (APAP)") == "acetaminophen_apap"
    assert _slugify("3-Fluoro-Analogue") == "3_fluoro_analogue"


def test_display_drug_name_title_cases_single_lowercase_name(monkeypatch):
    """Lowercase CLI names should still get a readable display drug_name."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    sys.modules.pop("bake_cases", None)
    from bake_cases import _display_drug_name

    assert _display_drug_name("fostamatinib") == "Fostamatinib"
    assert _display_drug_name("N-acetylcysteine") == "N-acetylcysteine"
    assert _display_drug_name("TestDrug") == "TestDrug"


def test_lookup_pubchem_smiles_accepts_smiles_alias(monkeypatch):
    """PubChem may return SMILES aliases instead of CanonicalSMILES."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    sys.modules.pop("bake_cases", None)
    import bake_cases

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, timeout):
        if url.endswith("/cids/JSON"):
            return FakeResponse({"IdentifierList": {"CID": [123]}})
        return FakeResponse({
            "PropertyTable": {
                "Properties": [{"CID": 123, "SMILES": "CCO"}],
            },
        })

    monkeypatch.setattr(bake_cases.requests, "get", fake_get)

    assert bake_cases._lookup_pubchem_smiles("Ethanol") == "CCO"


def test_run_single_auto_resume_accepts_interrupt(monkeypatch, tmp_path):
    """Offline bake runs should resume HITL interrupts without overrides."""
    project_root = Path(__file__).resolve().parents[2]
    scripts_dir = project_root / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    sys.modules.pop("bake_cases", None)
    import bake_cases

    class FakeGraph:
        def __init__(self):
            self.calls = []

        def invoke(self, payload, config):
            self.calls.append((payload, config))
            if len(self.calls) == 1:
                return {
                    "run_id": "test-run",
                    "__interrupt__": [{"value": {"type": "consensus_review"}}],
                }
            return {
                "run_id": "test-run",
                "final_toxicity_assessment": {"verdict": "toxic"},
            }

    fake_graph = FakeGraph()
    monkeypatch.setattr(bake_cases, "create_drugtox_graph", lambda config=None: fake_graph)
    monkeypatch.setattr(bake_cases, "setup_logger", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bake_cases, "snapshot", lambda *_args, **_kwargs: None)

    state = bake_cases._run_single_auto_resume(
        smiles="CCO",
        drug_name="TestDrug",
        endpoints=["DILI"],
        config={
            "log_dir": str(tmp_path),
            "detox_optimization": {"solubility": {"enabled": True}},
        },
        run_id="test-run",
    )

    assert state["final_toxicity_assessment"]["verdict"] == "toxic"
    assert "__interrupt__" not in state
    assert len(fake_graph.calls) == 2
    initial_state = fake_graph.calls[0][0]
    assert initial_state["optimization_context"]["solubility_enabled"] is True
    assert getattr(fake_graph.calls[1][0], "resume") == "proceed"
