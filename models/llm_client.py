from __future__ import annotations
"""
OpenRouter LLM client for DrugToxAgent.

Provides a thin OpenAI-compatible client targeting OpenRouter's API.
Default model is glm-4.7.

Usage:
    from models.llm_client import LLMClient
    client = LLMClient()
    reply = client.chat("Summarise this paper...")
"""

import json
import os
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

import requests

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════

# Default LLM backbone (configurable via OPENROUTER_MODEL or configs/system_config.yaml)
# Alt:     DeepSeek V4 Flash (free, 1M context — needs OpenRouter credits > $0)
DEFAULT_MODEL    = "glm-4.7"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.3  # low temp for evidence extraction

# Read from environment
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL)
_ZHIPU_CALL_LOCK = threading.Lock()
_ZHIPU_LAST_CALL_TS = 0.0


def _configured_model(explicit_model: str | None = None) -> str:
    """Return the model selected for new OpenRouter calls."""
    return explicit_model or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL


def _as_int(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _as_float(value: object) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class ChatMessage:
    role: str          # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    finish_reason: str
    usage: dict = field(default_factory=dict)


class LLMClient:
    """
    OpenAI-compatible chat completion client targeting OpenRouter.

    Handles:
      - API key management (env var or direct injection)
      - Retry logic for transient errors (rate limits, 5xx)
      - Structured response parsing
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        timeout: int = 60,
    ):
        env_retries = os.getenv("DRUGTOX_LLM_MAX_RETRIES")
        env_timeout = os.getenv("DRUGTOX_LLM_TIMEOUT_S")
        self.api_key  = api_key or OPENROUTER_API_KEY
        self.base_url = (base_url or OPENROUTER_BASE_URL).rstrip("/")
        self.model    = _configured_model(model)
        self.max_retries = int(env_retries) if (env_retries and env_retries.isdigit()) else max_retries
        self.timeout  = int(env_timeout) if (env_timeout and env_timeout.isdigit()) else timeout
        self._usage_events: list[dict[str, object]] = []

        if not self.api_key:
            logger.warning(
                "OPENROUTER_API_KEY is not set. "
                "LLM calls will fail until configured. "
                "Set it in .env or pass api_key= to LLMClient()."
            )

    # ── Public API ─────────────────────────────────

    def chat(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        json_mode: bool = False,
    ) -> LLMResponse:
        """
        Send a single-turn chat completion request.

        Args:
            prompt:        The user message.
            system_prompt: Optional system-level instruction.
            temperature:   Sampling temperature (0-2).
            max_tokens:    Maximum tokens in the response.
            json_mode:     If True, request structured JSON output (model must support it).

        Returns:
            LLMResponse with content, model, finish_reason, and usage stats.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self._chat_completion(messages, temperature, max_tokens, json_mode)

    def chat_with_history(
        self,
        messages: list[ChatMessage],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse:
        """
        Send a multi-turn chat completion request.

        Args:
            messages:    List of ChatMessage objects (system, user, assistant).
            temperature: Sampling temperature.
            max_tokens:  Maximum tokens to generate.

        Returns:
            LLMResponse.
        """
        msgs = [{"role": m.role, "content": m.content} for m in messages]
        return self._chat_completion(msgs, temperature, max_tokens, json_mode=False)

    # ── Internal ───────────────────────────────────

    @staticmethod
    def _parse_retry_after(header_value: str | None, default: int) -> int:
        """Parse Retry-After header which may be seconds or an HTTP-date.

        Returns *default* if the header is missing, empty, or unparseable.
        """
        if not header_value:
            return default
        try:
            return int(header_value)
        except ValueError:
            pass
        # Try HTTP-date format, e.g. "Fri, 27 May 2026 10:00:00 GMT"
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(header_value)
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return max(int(delta), 1)
        except Exception:
            return default

    def _chat_completion(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
        }

        body = {
            "model":       self.model,
            "messages":    messages,
            "temperature": temperature,
            "max_tokens":  max_tokens,
        }

        if json_mode:
            body["response_format"] = {"type": "json_object"}

        if self.base_url == "https://open.bigmodel.cn/api/paas/v4" and self.model.casefold() in {"glm-4.7", "glm-4.7-flash"}:
            # Reserve the completion budget for the evidence response.
            body["thinking"] = {"type": "disabled"}

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if "open.bigmodel.cn" in self.base_url:
                    global _ZHIPU_LAST_CALL_TS
                    with _ZHIPU_CALL_LOCK:
                        gap = 1.05 - (time.monotonic() - _ZHIPU_LAST_CALL_TS)
                        if gap > 0:
                            time.sleep(gap)
                        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
                        _ZHIPU_LAST_CALL_TS = time.monotonic()
                else:
                    resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    response = LLMResponse(
                        content=choice["message"]["content"],
                        model=data.get("model", self.model),
                        finish_reason=choice.get("finish_reason", "unknown"),
                        usage=data.get("usage", {}),
                    )
                    self._record_usage(response)
                    return response

                # Rate limit → wait and retry
                if resp.status_code == 429:
                    last_error = f"HTTP 429: rate limited"
                    if attempt < self.max_retries:
                        retry_after = self._parse_retry_after(
                            resp.headers.get("Retry-After"), 2 ** attempt,
                        )
                        logger.warning(
                            "Rate limited (429) on attempt %d/%d — waiting %ds",
                            attempt, self.max_retries, retry_after,
                        )
                        time.sleep(retry_after)
                        continue
                    break

                # Server error → retry
                if resp.status_code >= 500:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    if attempt < self.max_retries:
                        logger.warning(
                            "Server error %d on attempt %d/%d",
                            resp.status_code, attempt, self.max_retries,
                        )
                        time.sleep(2 ** attempt)
                        continue
                    break

                # Client error → don't retry
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                break

            except requests.RequestException as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)

        # All retries exhausted
        raise RuntimeError(
            f"LLM call failed after {self.max_retries} attempts: {last_error}"
        )

    def _record_usage(self, response: LLMResponse) -> None:
        """Record non-sensitive usage metadata returned by OpenRouter."""
        usage = response.usage if isinstance(response.usage, dict) else {}
        event = {
            "model": response.model or self.model,
            "requested_model": self.model,
            "prompt_tokens": _as_int(usage.get("prompt_tokens")),
            "completion_tokens": _as_int(usage.get("completion_tokens")),
            "total_tokens": _as_int(usage.get("total_tokens")),
            "total_cost": _as_float(usage.get("total_cost")),
            "finish_reason": response.finish_reason,
        }
        self._usage_events.append(event)

    def reset_usage(self) -> None:
        """Clear accumulated usage for a new run."""
        self._usage_events.clear()

    def usage_summary(self) -> dict[str, object]:
        """Return aggregate non-sensitive usage/cost metadata."""
        by_model: dict[str, dict[str, object]] = {}
        for event in self._usage_events:
            model = str(event.get("model") or self.model)
            item = by_model.setdefault(
                model,
                {
                    "total_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "total_cost": 0.0,
                },
            )
            item["total_calls"] = _as_int(item.get("total_calls")) + 1
            item["prompt_tokens"] = _as_int(item.get("prompt_tokens")) + _as_int(event.get("prompt_tokens"))
            item["completion_tokens"] = _as_int(item.get("completion_tokens")) + _as_int(event.get("completion_tokens"))
            item["total_tokens"] = _as_int(item.get("total_tokens")) + _as_int(event.get("total_tokens"))
            item["total_cost"] = _as_float(item.get("total_cost")) + _as_float(event.get("total_cost"))

        model = str(self._usage_events[-1].get("model")) if self._usage_events else self.model
        return {
            "model": model,
            "requested_model": self.model,
            "returned_models": sorted(by_model),
            "total_calls": len(self._usage_events),
            "prompt_tokens": sum(_as_int(event.get("prompt_tokens")) for event in self._usage_events),
            "completion_tokens": sum(_as_int(event.get("completion_tokens")) for event in self._usage_events),
            "total_tokens": sum(_as_int(event.get("total_tokens")) for event in self._usage_events),
            "total_cost": sum(_as_float(event.get("total_cost")) for event in self._usage_events),
            "by_model": by_model,
            "events": list(self._usage_events),
        }

    # ── Convenience ────────────────────────────────

    def extract_structured(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> dict | None:
        """
        Ask the LLM for a structured JSON response and parse it.

        Returns the parsed dict, or None if parsing fails.
        """
        resp = self.chat(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
        )
        try:
            return json.loads(resp.content)
        except json.JSONDecodeError:
            content = resp.content
            if "```json" in content:
                block = content.split("```json", 1)[1].split("```", 1)[0]
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    pass
            elif "```" in content:
                block = content.split("```", 1)[1].split("```", 1)[0]
                try:
                    return json.loads(block)
                except json.JSONDecodeError:
                    pass
            logger.warning("Failed to parse JSON from LLM response")
            return None


# ═══════════════════════════════════════════════════
# Singleton helper for module-level access
# ═══════════════════════════════════════════════════

_default_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Return a module-level singleton LLMClient (lazy init)."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


def reset_llm_usage_summary() -> None:
    """Clear accumulated usage on the singleton client, if initialised."""
    if _default_client is not None:
        _default_client.reset_usage()


def get_llm_usage_summary() -> dict[str, object]:
    """Return accumulated usage on the singleton client without exposing secrets."""
    if _default_client is None:
        model = _configured_model()
        return {
            "model": model,
            "requested_model": model,
            "returned_models": [],
            "total_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "by_model": {},
            "events": [],
        }
    return _default_client.usage_summary()
