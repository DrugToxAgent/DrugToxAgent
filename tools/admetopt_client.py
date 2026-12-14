"""Concrete ADMETopt client for Detox Top-K optimization."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
from io import StringIO
import os
from pathlib import Path
import time
from typing import Any, Mapping

import requests

from agents.state import build_candidate_id, build_optimization_run_id
from utils.chemistry_utils import canonicalize_smiles

ADMETOPT_DEFAULT_BASE_URL = "https://lmmd.ecust.edu.cn/admetsar2/admetopt/"
ADMETOPT_ALLOWED_MODES = {"manual_import", "experimental_http"}
ADMETOPT_SCHEMA_VERSION = "admetopt-observed-v1"


class ADMEToptError(RuntimeError):
    """Raised when ADMETopt execution or schema validation fails."""


@dataclass(frozen=True)
class ADMEToptConfig:
    enabled: bool = True
    mode: str = "manual_import"
    base_url: str = ADMETOPT_DEFAULT_BASE_URL
    poll_interval_seconds: float = 5.0
    timeout_seconds: float = 180.0
    allow_external_submission: bool = False
    raw_response_cache_dir: str | Path = "data/admetopt_cache"
    max_retries: int = 3
    retry_backoff_seconds: tuple[float, ...] = (15.0, 30.0, 60.0)
    request_timeout_seconds: float | None = None
    circuit_breaker_seconds: float = 0.0


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def stable_sha256(payload: Any) -> str:
    if isinstance(payload, bytes):
        data = payload
    elif isinstance(payload, str):
        data = payload.encode("utf-8")
    else:
        data = _stable_json(payload).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def build_admetopt_request_hash(request_payload: Mapping[str, Any] | dict[str, Any]) -> str:
    return stable_sha256(dict(request_payload))


def _ensure_config(config: ADMEToptConfig | None) -> ADMEToptConfig:
    active = config or ADMEToptConfig()
    if active.mode not in ADMETOPT_ALLOWED_MODES:
        raise ADMEToptError(f"unsupported_source_mode:{active.mode}")
    return active


def _make_session(session: requests.Session | None) -> requests.Session:
    active = session or requests.Session()
    active.headers.setdefault("Accept", "application/json, text/javascript, */*; q=0.01")
    active.headers.setdefault("X-Requested-With", "XMLHttpRequest")
    return active


def _cache_dir(config: ADMEToptConfig) -> Path:
    cache_dir = Path(config.raw_response_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _write_raw_payload(
    payload: Any,
    *,
    config: ADMEToptConfig,
    prefix: str,
) -> str:
    cache_dir = _cache_dir(config)
    digest = stable_sha256(payload)
    if isinstance(payload, str):
        suffix = ".csv" if "," in payload and "\n" in payload else ".txt"
        path = cache_dir / f"{prefix}-{digest}{suffix}"
        path.write_text(payload, encoding="utf-8")
        return str(path)
    path = cache_dir / f"{prefix}-{digest}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _effective_circuit_seconds(config: ADMEToptConfig) -> float:
    if config.circuit_breaker_seconds > 0:
        return float(config.circuit_breaker_seconds)
    env_raw = os.getenv("DRUGTOX_ADMETOPT_CIRCUIT_BREAKER_S", "").strip()
    try:
        return max(0.0, float(env_raw)) if env_raw else 0.0
    except ValueError:
        return 0.0


def _circuit_state_path(config: ADMEToptConfig) -> Path:
    return Path(config.raw_response_cache_dir) / ".admetopt_circuit.json"


def _check_circuit_open(config: ADMEToptConfig) -> None:
    if _effective_circuit_seconds(config) <= 0:
        return
    try:
        data = json.loads(_circuit_state_path(config).read_text(encoding="utf-8"))
        open_until = float(data.get("open_until", 0.0))
        reason = str(data.get("reason", "503 Server Error"))
    except (OSError, ValueError, TypeError):
        return
    if time.time() < open_until:
        raise ADMEToptError(f"admetopt_unavailable:{reason}")


def _record_circuit_result(config: ADMEToptConfig, error: Exception | None) -> None:
    cooldown = _effective_circuit_seconds(config)
    if cooldown <= 0:
        return
    marker = _circuit_state_path(config)
    try:
        if error is None:
            if marker.exists():
                marker.unlink()
            return
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps({"open_until": time.time() + cooldown, "reason": str(error)}),
            encoding="utf-8",
        )
    except OSError:
        pass


def _request_with_retry(
    method: str,
    url: str,
    *,
    config: ADMEToptConfig,
    session: requests.Session | None = None,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> Any:
    _check_circuit_open(config)
    active = _make_session(session)
    last_error: Exception | None = None
    attempts = max(config.max_retries, 1)
    request_timeout = config.request_timeout_seconds
    if request_timeout is None:
        request_timeout = config.timeout_seconds
    fast_circuit = _effective_circuit_seconds(config) > 0
    for attempt_index in range(attempts):
        try:
            response = (
                active.get(url, params=params, timeout=request_timeout)
                if method == "GET"
                else active.post(url, data=data, json=json_body, timeout=request_timeout)
            )
            response.raise_for_status()
            _record_circuit_result(config, None)
            try:
                return response.json()
            except ValueError:
                return {"raw_text": response.text}
        except Exception as exc:  # pragma: no cover - network failures are integration behavior
            last_error = exc
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if fast_circuit and (status_code in {502, 503, 504} or "503" in str(exc)):
                _record_circuit_result(config, exc)
                break
            if attempt_index >= attempts - 1:
                if fast_circuit:
                    _record_circuit_result(config, exc)
                break
            backoff_schedule = config.retry_backoff_seconds or (15.0, 30.0, 60.0)
            wait_seconds = backoff_schedule[min(attempt_index, len(backoff_schedule) - 1)]
            time.sleep(wait_seconds)
    raise ADMEToptError(f"admetopt_unavailable:{last_error}")


def discover_scaffolds(
    parent_smiles: str,
    *,
    config: ADMEToptConfig | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    active = _ensure_config(config)
    payload = _request_with_retry(
        "GET",
        active.base_url,
        config=active,
        session=session,
        params={"s": parent_smiles},
    )
    result = payload.get("result", {}) if isinstance(payload.get("result"), dict) else {}
    compounds = result.get("cmps")
    if not isinstance(compounds, list):
        raise ADMEToptError("schema_mismatch:scaffold_discovery")
    raw_path = _write_raw_payload(payload, config=active, prefix="discover")
    entries = [
        {
            "id": list(item.get("id", []) or []),
            "smi": str(item.get("smi") or ""),
        }
        for item in compounds
        if isinstance(item, dict) and item.get("smi")
    ]
    return {
        "parent_smiles": parent_smiles,
        "scaffolds": [str(item.get("smi") or "") for item in entries],
        "entries": entries,
        "properties": dict(result or {}),
        "raw_payload_ref": raw_path,
        "schema_hash": stable_sha256({"schema_version": ADMETOPT_SCHEMA_VERSION, "keys": sorted(payload.keys())}),
    }


def build_admetopt_submission_request(
    parent_smiles: str,
    selected_scaffold: str,
    constraints: Mapping[str, Any] | dict[str, Any],
    options: Mapping[str, Any] | dict[str, Any],
    *,
    discovery_result: Mapping[str, Any] | dict[str, Any],
) -> dict[str, Any]:
    discovery = dict(discovery_result or {})
    discovery_entries = (
        discovery.get("entries", [])
        if isinstance(discovery.get("entries"), list)
        else []
    )
    matched_entry = next(
        (
            item
            for item in discovery_entries
            if isinstance(item, dict)
            and str(item.get("smi") or "") == selected_scaffold
        ),
        None,
    )
    if not isinstance(matched_entry, dict):
        raise ADMEToptError("schema_mismatch:submission_scaffold_not_found")
    request_payload = {
        "query_mol": {
            "smi": parent_smiles,
            "sca": selected_scaffold,
            "id": list(matched_entry.get("id", []) or []),
        },
        "query_prop": dict(constraints or {}),
    }
    normalized_options = dict(options or {})
    if normalized_options:
        request_payload["opt"] = normalized_options
    return request_payload


def submit_admetopt_job(
    parent_smiles: str,
    selected_scaffold: str,
    constraints: Mapping[str, Any] | dict[str, Any],
    options: Mapping[str, Any] | dict[str, Any],
    *,
    config: ADMEToptConfig | None = None,
    session: requests.Session | None = None,
    discovery_result: Mapping[str, Any] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    active = _ensure_config(config)
    if active.mode != "experimental_http" or not active.allow_external_submission:
        raise ADMEToptError("submission_not_authorized")

    discovery = dict(discovery_result or {})
    if not discovery:
        discovery = discover_scaffolds(parent_smiles, config=active, session=session)
    request_payload = build_admetopt_submission_request(
        parent_smiles,
        selected_scaffold,
        constraints,
        options,
        discovery_result=discovery,
    )
    response_payload = _request_with_retry(
        "POST",
        active.base_url,
        config=active,
        session=session,
        json_body=request_payload,
    )
    job_id = response_payload.get("result") or response_payload.get("job_id")
    if not job_id:
        raise ADMEToptError("schema_mismatch:submission_missing_job_id")
    raw_path = _write_raw_payload(response_payload, config=active, prefix=f"submit-{job_id}")
    return {
        "job_id": str(job_id),
        "request_payload": request_payload,
        "request_hash": build_admetopt_request_hash(request_payload),
        "raw_payload_ref": raw_path,
        "response_payload": response_payload,
    }


def poll_admetopt_job(
    job_id: str,
    *,
    config: ADMEToptConfig | None = None,
    session: requests.Session | None = None,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    active = _ensure_config(config)
    started_at = time.time()
    while True:
        payload = _request_with_retry(
            "GET",
            active.base_url,
            config=active,
            session=session,
            params={"r": job_id},
        )
        raw_text = str(payload.get("raw_text") or "") if isinstance(payload, dict) else ""
        status = str(payload.get("status", "")).lower() if isinstance(payload, dict) else ""
        if isinstance(payload, dict) and isinstance(payload.get("rec_sca"), list):
            payload.setdefault("job_id", job_id)
            payload.setdefault("status", "completed")
            payload["raw_payload_ref"] = _write_raw_payload(payload, config=active, prefix=f"poll-{job_id}")
            return payload
        if status == "completed":
            payload.setdefault("job_id", job_id)
            payload.setdefault("status", "completed")
            payload["raw_payload_ref"] = _write_raw_payload(payload, config=active, prefix=f"poll-{job_id}")
            return payload
        if raw_text == "":
            payload = {"job_id": job_id, "status": "pending", "raw_payload_ref": _write_raw_payload(raw_text, config=active, prefix=f"poll-{job_id}")}
            status = "pending"
        if status in {"error", "failed"}:
            raise ADMEToptError(f"admetopt_job_failed:{job_id}")
        if time.time() - started_at > active.timeout_seconds:
            raise ADMEToptError("admetopt_unavailable")
        sleep_fn(active.poll_interval_seconds)


def download_admetopt_job(
    job_id: str,
    *,
    config: ADMEToptConfig | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    active = _ensure_config(config)
    payload = _request_with_retry(
        "GET",
        active.base_url,
        config=active,
        session=session,
        params={"r": job_id, "download": "true"},
    )
    payload_text = str(payload.get("raw_text") or "") if isinstance(payload, dict) else str(payload)
    raw_path = _write_raw_payload(payload_text or payload, config=active, prefix=f"download-{job_id}")
    return {
        "job_id": job_id,
        "payload_text": payload_text,
        "raw_payload_ref": raw_path,
    }


def load_manual_import_artifact(path: str | Path) -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise ADMEToptError("manual_import_invalid")
    raw_bytes = artifact_path.read_bytes()
    decoded = raw_bytes.decode("utf-8")
    try:
        payload: Any = json.loads(decoded)
    except json.JSONDecodeError:
        if artifact_path.suffix.lower() == ".csv" or decoded.lstrip().startswith(",smi,"):
            payload = decoded
        else:
            raise ADMEToptError("manual_import_invalid")
    return {
        "source_mode": "manual_import",
        "job_id": None,
        "artifact_path": str(artifact_path),
        "artifact_sha256": stable_sha256(raw_bytes),
        "payload": payload,
    }


def normalize_admetopt_result(
    *,
    raw_result: Mapping[str, Any] | dict[str, Any],
    parent_smiles: str,
    selected_scaffold: str,
    source_mode: str,
    source_artifact_id: str,
    request_payload: Mapping[str, Any] | dict[str, Any],
    protected_substructures: list[str] | None = None,
    protected_scaffold_source: str = "unknown",
) -> dict[str, Any]:
    results = _extract_result_rows(raw_result)
    if not results:
        raise ADMEToptError("no_candidates")

    parent_canonical = canonicalize_smiles(parent_smiles)
    normalized_request = dict(request_payload)
    request_hash = build_admetopt_request_hash(normalized_request)
    raw_result_mapping = dict(raw_result) if isinstance(raw_result, Mapping) else {"raw_text": str(raw_result)}
    job_id = raw_result_mapping.get("job_id")
    optimization_run_id = build_optimization_run_id(source_mode, source_artifact_id, normalized_request)
    schema_hash = stable_sha256({"schema_version": ADMETOPT_SCHEMA_VERSION, "keys": sorted(raw_result_mapping.keys())})

    candidates = []
    for index, item in enumerate(results):
        if not isinstance(item, dict):
            raise ADMEToptError("schema_mismatch:result_item")
        candidate_smiles = str(item.get("smiles") or item.get("candidate_smiles") or item.get("smi") or "").strip()
        canonical_smiles = canonicalize_smiles(candidate_smiles)
        if not canonical_smiles:
            continue
        candidate_id = build_candidate_id(parent_canonical, canonical_smiles)
        candidates.append(
            {
                "optimization_run_id": optimization_run_id,
                "candidate_id": candidate_id,
                "source_mode": source_mode,
                "source_artifact_id": source_artifact_id,
                "admetopt_job_id": str(job_id) if job_id is not None else None,
                "admetopt_result_index": index,
                "parent_smiles": parent_smiles,
                "parent_canonical_smiles": parent_canonical,
                "candidate_smiles": candidate_smiles,
                "canonical_smiles": canonical_smiles,
                "replaceable_scaffold": selected_scaffold,
                "protected_substructures": list(protected_substructures or []),
                "protected_scaffold_source": protected_scaffold_source,
                "scaffold_retention": None,
                "parent_similarity": None,
                "qed": _maybe_float(item.get("qed")),
                "sa_score": _maybe_float(item.get("sa_score") if item.get("sa_score") is not None else item.get("sa")),
                "admetopt_metadata": dict(item),
                "provenance": {
                    "request_hash": request_hash,
                    "schema_hash": schema_hash,
                    "raw_result_job_id": job_id,
                },
                "eligibility_status": "pending",
                "eligibility_failures": [],
            }
        )
    if not candidates:
        raise ADMEToptError("no_candidates")
    return {
        "optimization_run_id": optimization_run_id,
        "request_hash": request_hash,
        "schema_hash": schema_hash,
        "candidates": candidates,
        "raw_result": raw_result_mapping,
    }


def _maybe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_result_rows(raw_result: Mapping[str, Any] | dict[str, Any] | str) -> list[dict[str, Any]]:
    if isinstance(raw_result, str):
        return _parse_download_csv(raw_result)
    results = raw_result.get("results")
    if isinstance(results, list):
        return [dict(item) for item in results if isinstance(item, dict)]
    rec_sca = raw_result.get("rec_sca")
    if isinstance(rec_sca, list):
        return [dict(item) for item in rec_sca if isinstance(item, dict)]
    raw_text = raw_result.get("raw_text")
    if isinstance(raw_text, str):
        return _parse_download_csv(raw_text)
    raise ADMEToptError("schema_mismatch:missing_results")


def _parse_download_csv(payload_text: str) -> list[dict[str, Any]]:
    reader = csv.DictReader(StringIO(payload_text))
    rows: list[dict[str, Any]] = []
    for row in reader:
        if not isinstance(row, dict):
            continue
        candidate_smiles = str(row.get("smi") or row.get("smiles") or "").strip()
        if not candidate_smiles:
            continue
        rows.append(
            {
                "smi": candidate_smiles,
                "qed": row.get("qed"),
                "sa": row.get("sa"),
                "sca": row.get("sca"),
            }
        )
    return rows
