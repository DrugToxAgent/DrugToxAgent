"""Aqueous-solubility prediction with audited admetSAR and RDKit/ESOL fallback."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import requests

try:
    from rdkit import Chem, rdBase
    from rdkit.Chem import Crippen, Descriptors, Lipinski
except ImportError:  # pragma: no cover - reported as an explicit provider failure
    Chem = None  # type: ignore[assignment]
    rdBase = None  # type: ignore[assignment]
    Crippen = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    Lipinski = None  # type: ignore[assignment]


ADMET_SAR_SERVICE = "admetSAR 2.0"
ADMET_SAR_ENDPOINT = "Water solubility"
ADMET_SAR_ENDPOINT_ID = "ws"
ADMET_SAR_UNIT = "logS"
ESOL_FORMULA_VERSION = "esol_rdkit_refit_v1"
MAX_BATCH_SIZE = 20
SOLUBILITY_LIMITATIONS = [
    "The solubility value is a model prediction proxy, not an experimental measurement.",
    "The prediction is not pH-specific.",
    "The prediction is not specific to salt form, crystal form, or formulation conditions.",
]


@dataclass(frozen=True)
class SolubilityConfig:
    base_url: str = "https://lmmd.ecust.edu.cn/admetsar2/result/"
    batch_size: int = MAX_BATCH_SIZE
    timeout_seconds: float = 30.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    poll_interval_seconds: float = 2.0
    poll_max_attempts: int = 60
    raw_response_cache_dir: str = "data/solubility_cache"
    cache_enabled: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.poll_max_attempts < 1:
            raise ValueError("poll_max_attempts must be at least 1")
        if self.retry_backoff_seconds < 0 or self.poll_interval_seconds < 0:
            raise ValueError("retry and poll intervals cannot be negative")


class SolubilityProviderError(RuntimeError):
    """Raised internally when one provider cannot honor the frozen contract."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _cache_root(config: SolubilityConfig) -> Path:
    path = Path(config.raw_response_cache_dir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_audit_payload(
    config: SolubilityConfig,
    *,
    task_id: str,
    stage: str,
    payload: Any,
) -> str:
    root = _cache_root(config) / "raw"
    root.mkdir(parents=True, exist_ok=True)
    digest = _sha256({"task_id": task_id, "stage": stage, "payload": payload})
    path = root / f"{task_id}-{stage}-{digest[:16]}.json"
    if not path.exists():
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
    return str(path)


def _request_cache_path(smiles: Sequence[str], config: SolubilityConfig) -> Path:
    digest = _sha256(
        {
            "contract": "admetsar2-water-solubility-v1",
            "base_url": config.base_url,
            "endpoint": ADMET_SAR_ENDPOINT_ID,
            "smiles": list(smiles),
        }
    )
    root = _cache_root(config) / "requests"
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{digest}.json"


def _read_request_cache(
    cache_path: Path,
    submitted_smiles: Sequence[str],
) -> dict[str, Any]:
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        records = cached.get("records") if isinstance(cached, Mapping) else None
        if (
            not isinstance(cached, Mapping)
            or cached.get("status") != "complete"
            or not isinstance(records, list)
            or len(records) != len(submitted_smiles)
            or not isinstance(cached.get("batches"), list)
            or not isinstance(cached.get("request_attempts"), list)
        ):
            raise ValueError("result_shape")
        for index, (record, submitted) in enumerate(zip(records, submitted_smiles)):
            if (
                not isinstance(record, Mapping)
                or int(record.get("input_index", -1)) != index
                or str(record.get("smiles") or "") != submitted
                or str(record.get("provider") or "") != "admetsar2"
                or str(record.get("raw_property") or "") != ADMET_SAR_ENDPOINT
                or str(record.get("raw_unit") or "") != ADMET_SAR_UNIT
                or not math.isfinite(float(record.get("logS")))
            ):
                raise ValueError(f"record_contract::{index}")
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return {
            "status": "failed",
            "cache_hit": True,
            "records": [],
            "partial_records": [],
            "batches": [],
            "request_attempts": [],
            "failure_reason": f"admetsar_cache_invalid::{type(exc).__name__}::{exc}",
        }
    result = dict(cached)
    result["cache_hit"] = True
    return result


def _request_json(
    session: Any,
    method: str,
    url: str,
    *,
    config: SolubilityConfig,
    sleep_fn: Callable[[float], None],
    request_audit: list[dict[str, Any]],
    **kwargs: Any,
) -> Any:
    last_error = "unknown request failure"
    for attempt in range(1, config.max_retries + 1):
        accessed_at = _now()
        response_recorded = False
        try:
            response = getattr(session, method)(
                url,
                timeout=config.timeout_seconds,
                **kwargs,
            )
            status_code = int(getattr(response, "status_code", 200))
            response_headers = dict(getattr(response, "headers", {}) or {})
            parse_error: str | None = None
            try:
                response_body = response.json()
            except (ValueError, TypeError) as exc:
                response_body = str(getattr(response, "text", ""))
                parse_error = f"{type(exc).__name__}: {exc}"

            is_transient = status_code == 429 or status_code >= 500
            if is_transient:
                outcome = "retry" if attempt < config.max_retries else "failed"
            elif status_code >= 400 or parse_error is not None:
                outcome = "failed"
            else:
                outcome = "success"
            raw_response_ref = _write_audit_payload(
                config,
                task_id=f"http-{_sha256({'method': method, 'url': url})[:12]}",
                stage=f"{method.lower()}-{attempt}",
                payload={
                    "request": {
                        "method": method.upper(),
                        "url": url,
                        "params": kwargs.get("params"),
                        "json": kwargs.get("json"),
                    },
                    "accessed_at": accessed_at,
                    "status_code": status_code,
                    "response_headers": response_headers,
                    "response_body": response_body,
                    "response_parse_error": parse_error,
                },
            )
            request_audit.append(
                {
                    "method": method.upper(),
                    "url": url,
                    "attempt": attempt,
                    "accessed_at": accessed_at,
                    "status_code": status_code,
                    "response_headers": response_headers,
                    "outcome": outcome,
                    "response_parse_error": parse_error,
                    "raw_response_ref": raw_response_ref,
                }
            )
            response_recorded = True
            if status_code == 429 or status_code >= 500:
                last_error = f"HTTP {status_code}"
                if attempt < config.max_retries:
                    sleep_fn(config.retry_backoff_seconds * attempt)
                    continue
                raise SolubilityProviderError(last_error)
            if status_code >= 400:
                raise SolubilityProviderError(f"HTTP {status_code}")
            if parse_error is not None:
                raise ValueError(parse_error)
            return response_body
        except SolubilityProviderError:
            raise
        except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if not response_recorded:
                raw_response_ref = _write_audit_payload(
                    config,
                    task_id=f"http-{_sha256({'method': method, 'url': url})[:12]}",
                    stage=f"{method.lower()}-{attempt}-exception",
                    payload={
                        "request": {
                            "method": method.upper(),
                            "url": url,
                            "params": kwargs.get("params"),
                            "json": kwargs.get("json"),
                        },
                        "accessed_at": accessed_at,
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                    },
                )
                request_audit.append(
                    {
                        "method": method.upper(),
                        "url": url,
                        "attempt": attempt,
                        "accessed_at": accessed_at,
                        "status_code": None,
                        "response_headers": {},
                        "outcome": "retry" if attempt < config.max_retries else "failed",
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                        "raw_response_ref": raw_response_ref,
                    }
                )
            if attempt < config.max_retries:
                sleep_fn(config.retry_backoff_seconds * attempt)
                continue
    raise SolubilityProviderError(last_error)


def _extract_applicability_domain(profiles: Any) -> Any:
    if not isinstance(profiles, list):
        return "not_provided"
    matches = [
        item.get("value")
        for item in profiles
        if isinstance(item, Mapping)
        and str(item.get("property") or "") == "Applicability Domain"
    ]
    return matches[0] if len(matches) == 1 else "not_provided"


def _parse_compound_payload(
    payload: Any,
    submitted_smiles: Sequence[str],
    *,
    task_id: str,
    accessed_at: str,
    raw_response_ref: str,
) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise SolubilityProviderError("admetsar_contract_invalid::payload_not_object")
    compounds = payload.get("compounds")
    regressions = payload.get("regressions")
    returned_smiles = payload.get("smis")
    profiles = payload.get("profiles", {})
    if not isinstance(compounds, list) or len(compounds) != len(submitted_smiles):
        raise SolubilityProviderError("admetsar_contract_invalid::compound_count")
    if not isinstance(regressions, Mapping) or not isinstance(returned_smiles, Mapping):
        raise SolubilityProviderError("admetsar_contract_invalid::missing_result_maps")

    records: list[dict[str, Any]] = []
    for index, (compound_key, submitted) in enumerate(zip(compounds, submitted_smiles)):
        key = str(compound_key)
        if str(returned_smiles.get(key) or "") != submitted:
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::smiles_mismatch::{index}"
            )
        rows = regressions.get(key)
        matches = [
            row
            for row in rows or []
            if isinstance(row, Mapping)
            and str(row.get("property") or "") == ADMET_SAR_ENDPOINT
        ]
        if len(matches) != 1:
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::water_solubility_count::{index}"
            )
        match = matches[0]
        if str(match.get("unit") or "") != ADMET_SAR_UNIT:
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::unit::{index}"
            )
        raw_value = match.get("value")
        if isinstance(raw_value, bool):
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::nonfinite_value::{index}"
            )
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::nonfinite_value::{index}"
            ) from exc
        if not math.isfinite(value):
            raise SolubilityProviderError(
                f"admetsar_contract_invalid::nonfinite_value::{index}"
            )
        profile_rows = profiles.get(key, []) if isinstance(profiles, Mapping) else []
        domain = _extract_applicability_domain(profile_rows)
        explicit_warning = match.get("warning")
        warning = (
            explicit_warning
            if explicit_warning is not None
            else (
                domain.get("content", "not_provided")
                if isinstance(domain, Mapping)
                else "not_provided"
            )
        )
        records.append(
            {
                "input_index": index,
                "smiles": submitted,
                "compound_key": key,
                "provider": "admetsar2",
                "service": ADMET_SAR_SERVICE,
                "endpoint_id": ADMET_SAR_ENDPOINT_ID,
                "endpoint": ADMET_SAR_ENDPOINT,
                "task_id": task_id,
                "accessed_at": accessed_at,
                "source_status": match.get("status") or "predicted",
                "raw_property": match.get("property"),
                "raw_value": raw_value,
                "raw_unit": match.get("unit"),
                "logS": value,
                "applicability_domain": domain,
                "warning": warning,
                "confidence": match.get("confidence", "not_provided"),
                "raw_regression_record": dict(match),
                "raw_profile_records": [
                    dict(item) for item in profile_rows if isinstance(item, Mapping)
                ],
                "raw_response_ref": raw_response_ref,
            }
        )
    return records


def _predict_admetsar_batch(
    smiles: Sequence[str],
    *,
    config: SolubilityConfig,
    session: Any,
    sleep_fn: Callable[[float], None],
    request_audit: list[dict[str, Any]],
) -> dict[str, Any]:
    submitted_at = _now()
    request_attempt_start = len(request_audit)
    submit_payload = {"smis": list(smiles), "endpoints": [ADMET_SAR_ENDPOINT_ID]}
    submitted = _request_json(
        session,
        "post",
        config.base_url,
        config=config,
        sleep_fn=sleep_fn,
        request_audit=request_audit,
        json=submit_payload,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    if not isinstance(submitted, Mapping) or not str(submitted.get("result") or ""):
        raise SolubilityProviderError("admetsar_contract_invalid::missing_task_id")
    task_id = str(submitted["result"])
    submit_ref = _write_audit_payload(
        config,
        task_id=task_id,
        stage="submit",
        payload=submitted,
    )
    check_refs: list[str] = []
    for attempt in range(1, config.poll_max_attempts + 1):
        checked = _request_json(
            session,
            "get",
            config.base_url,
            config=config,
            sleep_fn=sleep_fn,
            request_audit=request_audit,
            params={"tid": task_id, "type": "check"},
            headers={"Accept": "application/json"},
        )
        check_refs.append(
            _write_audit_payload(
                config,
                task_id=task_id,
                stage=f"check-{attempt}",
                payload=checked,
            )
        )
        if checked is True:
            break
        if checked is not False:
            raise SolubilityProviderError("admetsar_contract_invalid::check_status")
        if attempt < config.poll_max_attempts:
            sleep_fn(config.poll_interval_seconds)
    else:
        raise SolubilityProviderError("admetsar_poll_limit_exceeded")

    compound_payload = _request_json(
        session,
        "get",
        config.base_url,
        config=config,
        sleep_fn=sleep_fn,
        request_audit=request_audit,
        params={"tid": task_id, "type": "compound"},
        headers={"Accept": "application/json"},
    )
    accessed_at = _now()
    compound_ref = _write_audit_payload(
        config,
        task_id=task_id,
        stage="compound",
        payload=compound_payload,
    )
    failure_reason: str | None = None
    try:
        records = _parse_compound_payload(
            compound_payload,
            smiles,
            task_id=task_id,
            accessed_at=accessed_at,
            raw_response_ref=compound_ref,
        )
    except SolubilityProviderError as exc:
        records = []
        failure_reason = str(exc)
    return {
        "task_id": task_id,
        "submitted_at": submitted_at,
        "accessed_at": accessed_at,
        "submit_raw_response_ref": submit_ref,
        "check_raw_response_refs": check_refs,
        "compound_raw_response_ref": compound_ref,
        "records": records,
        "request_attempts": request_audit[request_attempt_start:],
        "failure_reason": failure_reason,
    }


def predict_admetsar(
    smiles: Sequence[str],
    *,
    config: SolubilityConfig | None = None,
    session: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Predict all structures using the frozen admetSAR HTTP job contract."""
    active = config or SolubilityConfig()
    submitted_smiles = [str(value) for value in smiles]
    if not submitted_smiles:
        return {
            "status": "complete",
            "cache_hit": False,
            "records": [],
            "batches": [],
            "request_attempts": [],
            "failure_reason": None,
        }
    cache_path = _request_cache_path(submitted_smiles, active)
    if active.cache_enabled and cache_path.exists():
        return _read_request_cache(cache_path, submitted_smiles)

    http = session or requests.Session()
    records: list[dict[str, Any]] = []
    batches: list[dict[str, Any]] = []
    request_attempts: list[dict[str, Any]] = []
    failure_reason: str | None = None
    try:
        for offset in range(0, len(submitted_smiles), active.batch_size):
            batch_smiles = submitted_smiles[offset : offset + active.batch_size]
            batch = _predict_admetsar_batch(
                batch_smiles,
                config=active,
                session=http,
                sleep_fn=sleep_fn,
                request_audit=request_attempts,
            )
            for record in batch["records"]:
                record["input_index"] = offset + int(record["input_index"])
            records.extend(batch["records"])
            batches.append({key: value for key, value in batch.items() if key != "records"})
            if batch.get("failure_reason"):
                failure_reason = str(batch["failure_reason"])
                break
    except SolubilityProviderError as exc:
        failure_reason = str(exc)

    if failure_reason is not None or len(records) != len(submitted_smiles):
        result = {
            "status": "failed",
            "cache_hit": False,
            "records": [],
            "partial_records": records,
            "batches": batches,
            "request_attempts": request_attempts,
            "failure_reason": failure_reason or "admetsar_contract_invalid::record_count",
        }
        return result

    result = {
        "status": "complete",
        "cache_hit": False,
        "records": records,
        "batches": batches,
        "request_attempts": request_attempts,
        "failure_reason": None,
    }
    if active.cache_enabled:
        cache_path.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
    return result


def predict_esol(smiles: str) -> dict[str, Any]:
    """Evaluate the frozen ESOL refit using the workflow-canonical SMILES."""
    if Chem is None or Crippen is None or Descriptors is None or Lipinski is None:
        raise SolubilityProviderError("rdkit_esol_unavailable")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise SolubilityProviderError("rdkit_esol_invalid_smiles")
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    if heavy_atoms <= 0:
        raise SolubilityProviderError("rdkit_esol_no_heavy_atoms")
    aromatic_heavy_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    descriptors = {
        "MolLogP": float(Crippen.MolLogP(mol)),
        "MolWt": float(Descriptors.MolWt(mol)),
        "NumRotatableBonds": float(Lipinski.NumRotatableBonds(mol)),
        "aromatic_proportion": float(aromatic_heavy_atoms / heavy_atoms),
    }
    log_s = (
        0.26121066137801696
        - 0.7416739523408995 * descriptors["MolLogP"]
        - 0.0066138847738667125 * descriptors["MolWt"]
        + 0.003451545565957996 * descriptors["NumRotatableBonds"]
        - 0.42624840441316975 * descriptors["aromatic_proportion"]
    )
    return {
        "smiles": str(smiles),
        "provider": "rdkit_esol",
        "service": "RDKit/ESOL",
        "endpoint_id": ADMET_SAR_ENDPOINT_ID,
        "endpoint": ADMET_SAR_ENDPOINT,
        "source_status": "computed_fallback",
        "raw_property": ADMET_SAR_ENDPOINT,
        "raw_value": log_s,
        "raw_unit": ADMET_SAR_UNIT,
        "logS": log_s,
        "applicability_domain": "not_provided",
        "warning": "not_provided",
        "confidence": "not_provided",
        "descriptors": descriptors,
        "rdkit_version": getattr(rdBase, "rdkitVersion", "unknown"),
        "formula_version": ESOL_FORMULA_VERSION,
        "accessed_at": _now(),
        "raw_response_ref": None,
    }


def _pair_records(
    parent_record: Mapping[str, Any],
    candidates: Sequence[tuple[str, Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    parent_log_s = float(parent_record["logS"])
    parent = dict(parent_record)
    parent["parent_logS"] = parent_log_s
    paired: dict[str, dict[str, Any]] = {}
    for candidate_id, record in candidates:
        candidate_log_s = float(record["logS"])
        paired[candidate_id] = {
            "candidate_id": candidate_id,
            "provider": record.get("provider"),
            "parent_logS": parent_log_s,
            "candidate_logS": candidate_log_s,
            "delta_logS": candidate_log_s - parent_log_s,
            "parent_provider_record": dict(parent_record),
            "candidate_provider_record": dict(record),
        }
    return parent, paired


def solubility_disabled_audit() -> dict[str, Any]:
    return {
        "enabled": False,
        "status": "disabled",
        "status_statement": "not enabled, not calculated, not used in ranking",
        "status_statement_zh": "未启用、未计算、未参与排序",
        "requested_provider": "admetsar2",
        "actual_provider": None,
        "fallback_occurred": False,
        "fallback_reason": None,
        "parent": None,
        "candidates": {},
        "provider_attempts": {},
        "missing_subject_ids": [],
    }


def predict_solubility_run(
    *,
    parent_smiles: str,
    candidate_smiles: Mapping[str, str],
    enabled: bool,
    config: SolubilityConfig | None = None,
    session: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Predict one frozen cohort, falling back as a whole when needed."""
    if not enabled:
        return solubility_disabled_audit()
    active = config or SolubilityConfig()
    candidate_items = [(str(key), str(value)) for key, value in candidate_smiles.items()]
    subjects = [str(parent_smiles), *[smiles for _, smiles in candidate_items]]
    admet = predict_admetsar(
        subjects,
        config=active,
        session=session,
        sleep_fn=sleep_fn,
    )
    task_ids = [str(batch.get("task_id")) for batch in admet.get("batches", [])]
    admet_attempt = {
        "status": admet.get("status"),
        "cache_hit": bool(admet.get("cache_hit", False)),
        "task_ids": task_ids,
        "failure_reason": admet.get("failure_reason"),
        "batches": admet.get("batches", []),
        "partial_records": admet.get("partial_records", []),
        "request_attempts": admet.get("request_attempts", []),
    }
    if admet.get("status") == "complete":
        records = list(admet.get("records", []))
        parent, candidates = _pair_records(
            records[0],
            [
                (candidate_id, records[index + 1])
                for index, (candidate_id, _) in enumerate(candidate_items)
            ],
        )
        return {
            "enabled": True,
            "status": "complete",
            "status_statement": "calculated and used in ranking",
            "status_statement_zh": "已计算并参与排序",
            "requested_provider": "admetsar2",
            "actual_provider": "admetsar2",
            "fallback_occurred": False,
            "fallback_reason": None,
            "parent": parent,
            "candidates": candidates,
            "provider_attempts": {"admetsar2": admet_attempt},
            "missing_subject_ids": [],
        }

    esol_records: list[dict[str, Any]] = []
    missing_subject_ids: list[str] = []
    subject_errors: dict[str, dict[str, str]] = {}
    subject_ids = ["parent", *[candidate_id for candidate_id, _ in candidate_items]]
    for subject_id, smiles in zip(subject_ids, subjects):
        try:
            esol_records.append(predict_esol(smiles))
        except Exception as exc:
            missing_subject_ids.append(subject_id)
            subject_errors[subject_id] = {
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
    esol_attempt = {
        "status": "complete" if not missing_subject_ids else "failed",
        "formula_version": ESOL_FORMULA_VERSION,
        "rdkit_version": (
            esol_records[0].get("rdkit_version") if esol_records else "unavailable"
        ),
        "records": esol_records,
        "missing_subject_ids": missing_subject_ids,
        "subject_errors": subject_errors,
    }
    provider_attempts = {"admetsar2": admet_attempt, "rdkit_esol": esol_attempt}
    if missing_subject_ids:
        return {
            "enabled": True,
            "status": "incomplete",
            "status_statement": "ranking incomplete; required solubility values unavailable",
            "status_statement_zh": "排序不完整；必需水溶性结果不可用",
            "requested_provider": "admetsar2",
            "actual_provider": "rdkit_esol",
            "fallback_occurred": True,
            "fallback_reason": admet.get("failure_reason"),
            "parent": None,
            "candidates": {},
            "provider_attempts": provider_attempts,
            "missing_subject_ids": missing_subject_ids,
        }
    parent, candidates = _pair_records(
        esol_records[0],
        [
            (candidate_id, esol_records[index + 1])
            for index, (candidate_id, _) in enumerate(candidate_items)
        ],
    )
    return {
        "enabled": True,
        "status": "complete",
        "status_statement": "calculated by whole-run fallback and used in ranking",
        "status_statement_zh": "已通过整次运行降级计算并参与排序",
        "requested_provider": "admetsar2",
        "actual_provider": "rdkit_esol",
        "fallback_occurred": True,
        "fallback_reason": admet.get("failure_reason"),
        "parent": parent,
        "candidates": candidates,
        "provider_attempts": provider_attempts,
        "missing_subject_ids": [],
    }


def solubility_config_snapshot(config: SolubilityConfig) -> dict[str, Any]:
    """Return the non-secret provider configuration used for run hashing."""
    return asdict(config)
