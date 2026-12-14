"""Minimal OpenRouter smoke test for the configured DrugToxAgent model.

The script reads credentials from ``.env`` / environment variables only and
records no prompt content or secret material in its output file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")


def build_smoke_payload(model_id: str) -> dict[str, Any]:
    """Build the smallest useful chat-completions payload."""
    return {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": "You are a terse smoke-test responder.",
            },
            {
                "role": "user",
                "content": "Reply with exactly: ok",
            },
        ],
        "temperature": 0,
        "max_tokens": 16,
    }


def parse_success_response(data: dict[str, Any], expected_model: str) -> dict[str, Any]:
    """Return sanitized OpenRouter success metadata and validate the model."""
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    actual_model = str(data.get("model") or "")
    exact_match = actual_model == expected_model
    alias_snapshot = actual_model.startswith(f"{expected_model}-")
    result = {
        "ok": exact_match or alias_snapshot,
        "requested_model": expected_model,
        "model": actual_model,
        "model_validation": "exact" if exact_match else "alias_snapshot" if alias_snapshot else "mismatch",
        "finish_reason": first_choice.get("finish_reason", "unknown"),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "total_cost": usage.get("total_cost", 0.0),
        },
        "total_cost": usage.get("total_cost", 0.0),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    if not result["ok"]:
        result["error"] = (
            "Returned model mismatch: "
            f"expected {expected_model}, got {actual_model or '<missing>'}"
        )
    return result


def run_smoke(api_key: str, base_url: str, model_id: str, timeout: int = 30) -> dict[str, Any]:
    """Execute a single OpenRouter request and return sanitized metadata."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(
            url,
            headers=headers,
            json=build_smoke_payload(model_id),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {
            "ok": False,
            "requested_model": model_id,
            "model": "",
            "status_code": None,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    if response.status_code != 200:
        return {
            "ok": False,
            "requested_model": model_id,
            "model": "",
            "status_code": response.status_code,
            "error": response.text[:500],
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    try:
        return parse_success_response(response.json(), model_id)
    except ValueError as exc:
        return {
            "ok": False,
            "requested_model": model_id,
            "model": "",
            "status_code": response.status_code,
            "error": f"Invalid JSON response: {exc}",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }


def _write_output(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a minimal OpenRouter smoke test.")
    parser.add_argument(
        "--model",
        default=os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL,
        help="OpenRouter model id to request.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL,
        help="OpenRouter OpenAI-compatible base URL.",
    )
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--output", help="Optional JSON file for sanitized smoke metadata.")
    args = parser.parse_args(argv)

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        result = {
            "ok": False,
            "requested_model": args.model,
            "model": "",
            "error": "OPENROUTER_API_KEY is not set in .env or environment.",
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
        if args.output:
            _write_output(Path(args.output), result)
        print(result["error"], file=sys.stderr)
        return 1

    result = run_smoke(api_key, args.base_url, args.model, timeout=args.timeout)
    if args.output:
        _write_output(Path(args.output), result)

    if result.get("ok"):
        usage = result.get("usage", {})
        print("OpenRouter smoke test OK")
        print(f"requested_model: {result.get('requested_model')}")
        print(f"model: {result.get('model')}")
        print(f"usage: {json.dumps(usage, sort_keys=True)}")
        print(f"total_cost: {result.get('total_cost', 0.0)}")
        return 0

    print("OpenRouter smoke test FAILED", file=sys.stderr)
    print(f"requested_model: {result.get('requested_model')}", file=sys.stderr)
    print(f"model: {result.get('model')}", file=sys.stderr)
    print(f"error: {result.get('error')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
