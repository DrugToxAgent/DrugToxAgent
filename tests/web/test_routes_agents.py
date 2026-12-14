"""Tests for /api/agents route."""
from fastapi.testclient import TestClient

from web.backend.app import app


client = TestClient(app)


def test_get_agents():
    response = client.get("/api/agents")

    assert response.status_code == 200
    agents = response.json()
    assert isinstance(agents, list)
    assert len(agents) == 5

    names = {agent["name"] for agent in agents}
    assert names == {"structure", "toxicity", "literature", "consensus", "admetopt"}


def test_get_agents_has_metadata():
    response = client.get("/api/agents")

    assert response.status_code == 200
    for agent in response.json():
        assert "name" in agent
        assert "role" in agent
        assert "capabilities" in agent
        assert "color" in agent
