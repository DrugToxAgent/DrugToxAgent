"""Smoke test: FastAPI app boots and responds."""
from fastapi.testclient import TestClient

from web.backend.app import app


def test_app_has_ping_route():
    client = TestClient(app)
    response = client.get("/api/ping")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
