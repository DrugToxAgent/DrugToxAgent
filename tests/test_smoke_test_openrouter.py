"""Tests for scripts/smoke_test_openrouter.py."""
from __future__ import annotations

import sys
from pathlib import Path


def _import_smoke(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(project_root / "scripts"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    sys.modules.pop("smoke_test_openrouter", None)
    import smoke_test_openrouter

    return smoke_test_openrouter


def test_smoke_payload_uses_expected_model(monkeypatch):
    smoke = _import_smoke(monkeypatch)

    payload = smoke.build_smoke_payload("openai/gpt-5.5")

    assert payload["model"] == "openai/gpt-5.5"
    assert payload["max_tokens"] <= 32


def test_parse_success_marks_model_mismatch_failed(monkeypatch):
    smoke = _import_smoke(monkeypatch)
    response_data = {
        "model": "google/gemma-4-26b-a4b-it:free",
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 1,
            "total_tokens": 6,
            "total_cost": 0.00001,
        },
    }

    result = smoke.parse_success_response(response_data, "openai/gpt-5.5")

    assert result["ok"] is False
    assert result["requested_model"] == "openai/gpt-5.5"
    assert result["model"] == "google/gemma-4-26b-a4b-it:free"
    assert "mismatch" in result["error"].lower()


def test_parse_success_accepts_dated_snapshot_for_requested_alias(monkeypatch):
    smoke = _import_smoke(monkeypatch)
    response_data = {
        "model": "openai/gpt-5.5-20260423",
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }

    result = smoke.parse_success_response(response_data, "openai/gpt-5.5")

    assert result["ok"] is True
    assert result["requested_model"] == "openai/gpt-5.5"
    assert result["model"] == "openai/gpt-5.5-20260423"
    assert result["model_validation"] == "alias_snapshot"
