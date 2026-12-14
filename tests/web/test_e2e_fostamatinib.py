"""End-to-end test: real Fostamatinib case through all API endpoints."""
from pathlib import Path

from fastapi.testclient import TestClient

from web.backend.app import app


client = TestClient(app)
CASE_FILE = Path(__file__).resolve().parents[2] / "data" / "cases" / "fostamatinib.json"


def test_fostamatinib_case_exists():
    """Pre-condition: Task G1 must have baked the case."""
    assert CASE_FILE.is_file(), "Run: python web/dev.py bake --drug Fostamatinib"


def test_get_cases_includes_fostamatinib():
    response = client.get("/api/cases")

    assert response.status_code == 200
    case_ids = [case["case_id"] for case in response.json()]
    assert "fostamatinib" in case_ids


def test_get_fostamatinib_full_case():
    response = client.get("/api/cases/fostamatinib")

    assert response.status_code == 200
    case = response.json()
    assert case["meta"]["drug_name"] == "Fostamatinib"
    assert "state" in case
    assert "derived" in case

    expected_keys = {
        "molecule_svg_original",
        "molecule_svg_highlighted",
        "bioisostere_svgs",
        "timeline",
        "debate_matrix",
        "conflict_narratives",
        "multi_round_steps",
    }
    assert expected_keys <= set(case["derived"].keys())


def test_get_fostamatinib_report():
    response = client.get("/api/cases/fostamatinib/report")

    assert response.status_code == 200
    report = response.json()
    assert report["case_id"] == "fostamatinib"

    sections = report["sections"]
    for key in (
        "conclusion",
        "literature",
        "structure_interpretation",
        "bioisostere_result",
        "multi_round_steps",
    ):
        assert key in sections, f"Missing section: {key}"

    conclusion = sections["conclusion"]
    assert conclusion["verdict"] == "toxic"
    assert conclusion["clinical_verdict"] == "toxic"
    assert conclusion["ecotox_verdict"] == "high_risk"
    assert conclusion["ecotox_concern"] is True
    assert 0.0 <= conclusion["overall_risk_index"] <= 1.0
    assert 0.0 <= conclusion["confidence"] <= 1.0
    assert conclusion["overall_probability"] == conclusion["overall_risk_index"]


def test_get_agents_still_works():
    response = client.get("/api/agents")

    assert response.status_code == 200
    assert len(response.json()) == 5
