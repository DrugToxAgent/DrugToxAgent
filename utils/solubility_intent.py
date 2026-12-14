"""Strict LLM intent classification for the pre-analysis solubility question."""

from __future__ import annotations

import json
from typing import Any

from models.llm_client import LLMClient
from utils.prompts import get_solubility_intent_prompt


VALID_DECISIONS = frozenset({"enabled", "disabled", "unclear"})


def _manual_result(audit: dict[str, Any], reason: str) -> dict[str, Any]:
    audit.update(
        {
            "manual_fallback": True,
            "fallback_reason": reason,
        }
    )
    return {"decision": "manual", "audit": audit}


def classify_solubility_intent(
    reply: str,
    *,
    client: LLMClient | Any | None = None,
) -> dict[str, Any]:
    """Classify one reply, returning manual fallback on any service/contract failure."""
    prompt = get_solubility_intent_prompt(reply)
    llm = client or LLMClient()
    audit: dict[str, Any] = {
        "prompt_id": prompt["prompt_id"],
        "prompt": prompt,
        "model": str(getattr(llm, "model", "unavailable")),
        "raw_response": None,
        "structured_response": None,
        "manual_fallback": False,
        "fallback_reason": None,
    }
    try:
        response = llm.chat(
            prompt["user"],
            system_prompt=prompt["system"],
            temperature=0,
            max_tokens=64,
            json_mode=True,
        )
    except Exception as exc:
        return _manual_result(
            audit,
            f"intent_service_unavailable::{type(exc).__name__}::{exc}",
        )
    audit["model"] = str(getattr(response, "model", audit["model"]))
    audit["raw_response"] = str(getattr(response, "content", ""))
    try:
        parsed = json.loads(audit["raw_response"])
    except (TypeError, ValueError):
        return _manual_result(audit, "intent_response_contract_invalid")
    audit["structured_response"] = parsed
    if (
        not isinstance(parsed, dict)
        or set(parsed) != {"decision"}
        or parsed.get("decision") not in VALID_DECISIONS
    ):
        return _manual_result(audit, "intent_response_contract_invalid")
    return {"decision": str(parsed["decision"]), "audit": audit}
