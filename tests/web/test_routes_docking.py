"""Tests for GET /api/cases/{case_id}/docking."""
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from web.backend.app import app


client = TestClient(app)


def test_get_docking_svg(tmp_path: Path):
    """Docking SVG file exists -> 200 with image/svg+xml."""
    svg_content = (
        "<svg xmlns='http://www.w3.org/2000/svg'>"
        "<rect width='10' height='10'/>"
        "</svg>"
    )
    svg_file = tmp_path / "fostamatinib_docking.svg"
    svg_file.write_text(svg_content, encoding="utf-8")

    with patch("web.backend.routes.cases.CASES_DIR", tmp_path):
        response = client.get("/api/cases/fostamatinib/docking")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/svg+xml"
    assert "<svg" in response.text
    assert "rect" in response.text


def test_get_docking_missing_returns_404(tmp_path: Path):
    """No docking file for this case -> 404."""
    with patch("web.backend.routes.cases.CASES_DIR", tmp_path):
        response = client.get("/api/cases/unknown_case/docking")

    assert response.status_code == 404
    assert "docking" in response.json()["detail"].lower()


def test_get_docking_handles_invalid_case_id(tmp_path: Path):
    """Path traversal attempts should 404, not leak filesystem."""
    with patch("web.backend.routes.cases.CASES_DIR", tmp_path):
        response = client.get("/api/cases/..%2Fetc%2Fpasswd/docking")

    assert response.status_code == 404
