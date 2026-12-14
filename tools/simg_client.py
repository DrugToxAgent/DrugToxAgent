"""Fault-tolerant Windows host adapter for the persistent WSL SIMG* worker."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from simg_worker.contract import ContractError, empty_result, validate_result
from utils.tool_cache import read_tool_cache, write_tool_cache


DEFAULT_WORKER_URL = "http://127.0.0.1:8765"


@dataclass(frozen=True)
class TransportResponse:
    payload: Any
    status_code: int


class Transport(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 0,
    ) -> TransportResponse: ...


class UrllibTransport:
    """Small JSON transport that keeps the host adapter dependency-free."""

    def request(
        self,
        method: str,
        url: str,
        *,
        json_body: dict[str, Any] | None = None,
        timeout: float = 0,
    ) -> TransportResponse:
        body = None if json_body is None else json.dumps(json_body).encode("utf-8")
        request = Request(
            url,
            data=body,
            method=method,
            headers={"Accept": "application/json", "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return TransportResponse(
                    payload=json.loads(response.read().decode("utf-8")),
                    status_code=int(response.status),
                )
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                payload: Any = json.loads(raw)
            except ValueError:
                payload = {"message": raw or str(exc)}
            return TransportResponse(payload=payload, status_code=int(exc.code))


class SimgClient:
    """Health-check, call, validate, cache, and safely degrade SIMG* results."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
        health_timeout: float | None = None,
        health_ttl: float | None = None,
        health_failure_ttl: float | None = None,
        cache_ttl: float | None = None,
        cache_size: int | None = None,
        transport: Transport | None = None,
        now: Callable[[], float] | None = None,
    ) -> None:
        self.base_url = _localhost_url(base_url or os.getenv("SIMG_WORKER_URL", DEFAULT_WORKER_URL))
        self.timeout = _positive_float(timeout, "SIMG_REQUEST_TIMEOUT", 30.0)
        self.health_timeout = _positive_float(health_timeout, "SIMG_HEALTH_TIMEOUT", 1.0)
        self.health_ttl = _positive_float(health_ttl, "SIMG_HEALTH_TTL", 15.0)
        self.health_failure_ttl = _positive_float(
            health_failure_ttl, "SIMG_HEALTH_FAILURE_TTL", 1.0
        )
        self.cache_ttl = _positive_float(cache_ttl, "SIMG_CACHE_TTL", 3600.0)
        self.cache_size = max(1, int(cache_size or os.getenv("SIMG_CACHE_SIZE", "128")))
        self.transport = transport or UrllibTransport()
        self.now = now or time.monotonic
        self._health_checked_at: float | None = None
        self._health_failure: tuple[float, dict[str, Any]] | None = None
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = threading.RLock()
        self._health_lock = threading.Lock()

    def analyze(self, smiles: str) -> dict[str, Any]:
        input_smiles = str(smiles or "").strip()
        with self._lock:
            cached = self._get_cached(input_smiles)
        if cached is not None:
            return cached
        disk_cached = read_tool_cache("simg", [input_smiles])
        if isinstance(disk_cached, dict) and disk_cached.get("status") == "ready":
            try:
                validate_result(disk_cached)
                with self._lock:
                    self._put_cached(input_smiles, disk_cached)
                return deepcopy(disk_cached)
            except (ContractError, TypeError, ValueError):
                pass

        health_failure = self._check_health(input_smiles)
        if health_failure is not None:
            return health_failure

        try:
            response = self.transport.request(
                "POST",
                f"{self.base_url}/v1/analyze",
                json_body={"smiles": input_smiles},
                timeout=self.timeout,
            )
        except (TimeoutError, socket.timeout) as exc:
            return self._failure(input_smiles, "timeout", "worker_timeout", exc, "inference_request")
        except (ConnectionError, OSError, URLError) as exc:
            return self._failure(
                input_smiles, "unavailable", "worker_unavailable", exc, "inference_request"
            )
        except Exception as exc:
            return self._failure(input_smiles, "error", "worker_request_failed", exc, "inference_request")

        if response.status_code >= 500:
            return self._failure(
                input_smiles,
                "unavailable",
                "worker_http_error",
                f"SIMG* worker returned HTTP {response.status_code}.",
                "inference_request",
            )
        if response.status_code >= 400:
            return self._failure(
                input_smiles,
                "error",
                "worker_http_error",
                f"SIMG* worker returned HTTP {response.status_code}.",
                "inference_request",
            )

        if not isinstance(response.payload, dict):
            return self._invalid_contract(input_smiles, "Worker response is not a JSON object.")
        result = deepcopy(response.payload)
        try:
            validate_result(result)
        except (ContractError, TypeError, ValueError) as exc:
            return self._invalid_contract(input_smiles, str(exc))

        if result["status"] == "ready":
            with self._lock:
                self._put_cached(input_smiles, result)
            write_tool_cache("simg", [input_smiles], result)
        return result

    def _check_health(self, input_smiles: str) -> dict[str, Any] | None:
        with self._lock:
            checked_at = self.now()
            if (
                self._health_checked_at is not None
                and checked_at - self._health_checked_at <= self.health_ttl
            ):
                return None
            cached_failure = self._get_cached_health_failure(input_smiles, checked_at)
            if cached_failure is not None:
                return cached_failure

        with self._health_lock:
            with self._lock:
                checked_at = self.now()
                if (
                    self._health_checked_at is not None
                    and checked_at - self._health_checked_at <= self.health_ttl
                ):
                    return None
                cached_failure = self._get_cached_health_failure(input_smiles, checked_at)
                if cached_failure is not None:
                    return cached_failure
            try:
                response = self.transport.request(
                    "GET", f"{self.base_url}/health", timeout=self.health_timeout
                )
            except (TimeoutError, socket.timeout) as exc:
                return self._remember_health_failure(
                    self._failure(
                        input_smiles, "timeout", "health_check_timeout", exc, "health_check"
                    )
                )
            except (ConnectionError, OSError, URLError) as exc:
                return self._remember_health_failure(
                    self._failure(
                        input_smiles, "unavailable", "worker_unavailable", exc, "health_check"
                    )
                )
            except Exception as exc:
                return self._remember_health_failure(
                    self._failure(
                        input_smiles, "error", "health_check_failed", exc, "health_check"
                    )
                )

            payload = response.payload if isinstance(response.payload, dict) else {}
            if (
                response.status_code >= 400
                or payload.get("status") != "ready"
                or payload.get("model_loaded") is not True
            ):
                warnings = [str(item) for item in payload.get("warnings", []) if str(item)]
                return self._remember_health_failure(
                    self._failure(
                        input_smiles,
                        "unavailable",
                        "model_unavailable",
                        f"SIMG* worker health check failed (HTTP {response.status_code}).",
                        "health_check",
                        warnings=warnings,
                    )
                )
            with self._lock:
                self._health_checked_at = checked_at
                self._health_failure = None
            return None

    def _get_cached_health_failure(
        self, input_smiles: str, checked_at: float
    ) -> dict[str, Any] | None:
        if self._health_failure is None:
            return None
        failed_at, payload = self._health_failure
        if checked_at - failed_at > self.health_failure_ttl:
            self._health_failure = None
            return None
        result = deepcopy(payload)
        result["input_smiles"] = input_smiles
        return result

    def _remember_health_failure(self, result: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._health_failure = (self.now(), deepcopy(result))
        return result

    def _get_cached(self, smiles: str) -> dict[str, Any] | None:
        cached = self._cache.get(smiles)
        if cached is None:
            return None
        cached_at, payload = cached
        age = max(0.0, self.now() - cached_at)
        if age > self.cache_ttl:
            self._cache.pop(smiles, None)
            return None
        self._cache.move_to_end(smiles)
        result = deepcopy(payload)
        runtime = result.setdefault("runtime", {})
        runtime["cache"] = {"hit": True, "age_seconds": round(age, 3)}
        return result

    def _put_cached(self, smiles: str, result: dict[str, Any]) -> None:
        self._cache[smiles] = (self.now(), deepcopy(result))
        self._cache.move_to_end(smiles)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    def _invalid_contract(self, smiles: str, detail: str) -> dict[str, Any]:
        return self._failure(
            smiles,
            "error",
            "invalid_worker_contract",
            detail,
            "contract_validation",
        )

    def _failure(
        self,
        smiles: str,
        status: str,
        code: str,
        error: object,
        stage: str,
        *,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        message = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        result = empty_result(
            smiles,
            status,
            warnings=(warnings or [])
            + [
                "SIMG* evidence is unavailable; the toxicity report will continue without it."
            ],
            errors=[{"code": code, "message": message, "stage": stage}],
            runtime={"adapter": "urllib", "worker_url": self.base_url},
        )
        validate_result(result)
        return result


_CLIENT: SimgClient | None = None
_CLIENT_LOCK = threading.Lock()


def get_simg_client() -> SimgClient:
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                _CLIENT = SimgClient()
    return _CLIENT


def _localhost_url(value: str) -> str:
    url = str(value).strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("SIMG_WORKER_URL must be an http:// localhost URL")
    if not parsed.port:
        raise ValueError("SIMG_WORKER_URL must include a port")
    return url


def _positive_float(value: float | None, env_name: str, default: float) -> float:
    candidate = value if value is not None else os.getenv(env_name, str(default))
    parsed = float(candidate)
    if parsed <= 0:
        raise ValueError(f"{env_name} must be greater than zero")
    return parsed
