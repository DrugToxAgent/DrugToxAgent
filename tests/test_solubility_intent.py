from __future__ import annotations

from types import SimpleNamespace

import pytest

from utils.solubility_intent import classify_solubility_intent


class FakeClient:
    def __init__(self, content: str | None = None, error: Exception | None = None):
        self.content = content
        self.error = error
        self.model = "configured/model"
        self.calls: list[dict] = []

    def chat(self, prompt: str, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        if self.error:
            raise self.error
        return SimpleNamespace(
            content=self.content,
            model="response/model",
            finish_reason="stop",
        )


@pytest.mark.parametrize("decision", ["enabled", "disabled", "unclear"])
def test_intent_accepts_only_the_three_frozen_decisions(decision: str):
    client = FakeClient(f'{{"decision":"{decision}"}}')

    result = classify_solubility_intent("please decide", client=client)

    assert result["decision"] == decision
    assert result["audit"]["model"] == "response/model"
    assert result["audit"]["structured_response"] == {"decision": decision}
    assert result["audit"]["raw_response"] == f'{{"decision":"{decision}"}}'
    assert result["audit"]["manual_fallback"] is False
    assert client.calls[0]["json_mode"] is True
    assert client.calls[0]["temperature"] == 0


@pytest.mark.parametrize(
    "content",
    [
        "yes",
        '{"decision":"yes"}',
        '{"decision":"enabled","confidence":0.99}',
        "[]",
    ],
)
def test_unparseable_or_contract_invalid_output_requests_manual_choice(content: str):
    result = classify_solubility_intent("yes", client=FakeClient(content))

    assert result["decision"] == "manual"
    assert result["audit"]["manual_fallback"] is True
    assert result["audit"]["fallback_reason"] == "intent_response_contract_invalid"
    assert result["audit"]["raw_response"] == content


def test_llm_failure_requests_manual_choice_without_creating_certainty():
    result = classify_solubility_intent(
        "consider it",
        client=FakeClient(error=RuntimeError("service unavailable")),
    )

    assert result["decision"] == "manual"
    assert result["audit"]["manual_fallback"] is True
    assert result["audit"]["structured_response"] is None
    assert result["audit"]["fallback_reason"].startswith("intent_service_unavailable::RuntimeError")
    assert "service unavailable" in result["audit"]["fallback_reason"]
