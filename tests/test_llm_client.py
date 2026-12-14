"""
Tests for models/llm_client.py.

Covers:
  - Retry-After header parsing (numeric, date, missing, garbage)
  - Full retry loop with date/numeric headers
"""

import pathlib
import sys
import unittest
from unittest.mock import MagicMock, patch
import os

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.llm_client import LLMClient


# ═══════════════════════════════════════════════════════════════════════
# From test_llm_client_bugfixes.py
# ═══════════════════════════════════════════════════════════════════════

class TestM15RetryAfterParsing(unittest.TestCase):
    """_parse_retry_after must handle numeric, date, and missing headers."""

    def test_numeric_header(self):
        """Plain integer Retry-After must parse correctly."""
        self.assertEqual(LLMClient._parse_retry_after("5", 99), 5)

    def test_numeric_header_large(self):
        """Large integer Retry-After must parse correctly."""
        self.assertEqual(LLMClient._parse_retry_after("120", 99), 120)

    def test_http_date_header_no_crash(self):
        """HTTP-date Retry-After must not crash and must return a positive int."""
        result = LLMClient._parse_retry_after(
            "Fri, 27 May 2026 10:00:00 GMT", 99
        )
        self.assertIsInstance(result, int)
        self.assertGreater(result, 0)

    def test_missing_header_returns_default(self):
        """None header value must return the default."""
        self.assertEqual(LLMClient._parse_retry_after(None, 8), 8)

    def test_empty_string_returns_default(self):
        """Empty string header must return the default."""
        self.assertEqual(LLMClient._parse_retry_after("", 8), 8)

    def test_garbage_header_returns_default(self):
        """Totally unparseable header must return the default."""
        self.assertEqual(LLMClient._parse_retry_after("not-a-date", 8), 8)

    def test_retry_loop_with_date_header_no_crash(self):
        """Full retry loop must not crash when server returns date-format Retry-After."""
        client = LLMClient(
            api_key="test-key",
            base_url="https://fake-api.test",
            max_retries=3,
        )

        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "Fri, 27 May 2026 10:00:00 GMT"}

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            "choices": [{"message": {"content": "hello"}}],
            "model": "test-model",
        }

        with patch("models.llm_client.requests.post", side_effect=[resp_429, resp_200]):
            with patch("time.sleep"):
                result = client.chat("test prompt")

        self.assertEqual(result.content, "hello")
        self.assertNotEqual(result.finish_reason, "error")

    def test_retry_loop_with_numeric_header(self):
        """Full retry loop with numeric Retry-After must work."""
        client = LLMClient(
            api_key="test-key",
            base_url="https://fake-api.test",
            max_retries=3,
        )

        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "2"}

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            "choices": [{"message": {"content": "ok"}}],
            "model": "test-model",
        }

        with patch("models.llm_client.requests.post", side_effect=[resp_429, resp_200]):
            with patch("time.sleep"):
                result = client.chat("test prompt")

        self.assertEqual(result.content, "ok")


class TestOpenRouterModelAndUsage(unittest.TestCase):
    """OpenRouter runtime settings and usage accounting."""

    def test_env_model_override_controls_default_model(self):
        """OPENROUTER_MODEL should select the model when no explicit model is passed."""
        with patch.dict(os.environ, {"OPENROUTER_MODEL": "openai/gpt-5.5"}):
            client = LLMClient(api_key="test-key", base_url="https://fake-api.test")

        self.assertEqual(client.model, "openai/gpt-5.5")

    def test_usage_summary_records_returned_model_tokens_and_cost(self):
        """Successful calls should accumulate returned usage and total_cost."""
        client = LLMClient(
            api_key="test-key",
            base_url="https://fake-api.test",
            model="openai/gpt-5.5",
            max_retries=1,
        )

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "model": "openai/gpt-5.5",
            "usage": {
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "total_tokens": 10,
                "total_cost": 0.000123,
            },
        }

        with patch("models.llm_client.requests.post", return_value=resp_200):
            result = client.chat("test prompt")

        summary = client.usage_summary()
        self.assertEqual(result.model, "openai/gpt-5.5")
        self.assertEqual(summary["total_calls"], 1)
        self.assertEqual(summary["prompt_tokens"], 7)
        self.assertEqual(summary["completion_tokens"], 3)
        self.assertEqual(summary["total_tokens"], 10)
        self.assertAlmostEqual(summary["total_cost"], 0.000123)
        self.assertEqual(summary["by_model"]["openai/gpt-5.5"]["total_calls"], 1)


class TestBigModelCompatibility(unittest.TestCase):
    def test_glm_flash_uses_the_supported_non_thinking_request(self):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": '{"ready":true}'}, "finish_reason": "stop"}],
            "model": "glm-4.7-flash",
        }
        glm = LLMClient(
            api_key="test-key",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            model="glm-4.7-flash",
        )
        openrouter = LLMClient(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="openai/gpt-5.5",
        )

        with patch("models.llm_client.requests.post", return_value=response) as post:
            result = glm.chat("Return JSON", json_mode=True)
            openrouter.chat("Return JSON", json_mode=True)

        glm_request, openrouter_request = (call.kwargs["json"] for call in post.call_args_list)
        self.assertEqual(result.model, "glm-4.7-flash")
        self.assertEqual(glm_request["thinking"], {"type": "disabled"})
        self.assertEqual(glm_request["response_format"], {"type": "json_object"})
        self.assertNotIn("thinking", openrouter_request)


    def test_default_model_is_glm_4_7(self):
        with patch.dict(os.environ, {}, clear=False):
            env = dict(os.environ)
            env.pop("OPENROUTER_MODEL", None)
            with patch.dict(os.environ, env, clear=True):
                client = LLMClient(api_key="test-key", base_url="https://fake-api.test")
        self.assertEqual(client.model, "glm-4.7")

    def test_glm_4_7_also_disables_thinking_on_bigmodel(self):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "choices": [{"message": {"content": '{"ready":true}'}, "finish_reason": "stop"}],
            "model": "glm-4.7",
        }
        glm = LLMClient(
            api_key="test-key",
            base_url="https://open.bigmodel.cn/api/paas/v4",
            model="glm-4.7",
        )
        with patch("models.llm_client.requests.post", return_value=response) as post:
            with patch("time.sleep"):
                result = glm.chat("Return JSON", json_mode=True)

        glm_request = post.call_args.kwargs["json"]
        self.assertEqual(result.model, "glm-4.7")
        self.assertEqual(glm_request["thinking"], {"type": "disabled"})


if __name__ == "__main__":
    unittest.main()
