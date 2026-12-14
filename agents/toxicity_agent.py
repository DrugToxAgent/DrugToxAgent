"""
Toxicity Prediction Agent node for endpoint-specific toxicity prediction.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from hashlib import sha256
import json
import os
import re
from typing import Any

from models.llm_client import get_llm_client
from tools.toxicity_endpoint_registry import resolve_endpoint
from tools.toxicity_tools import (
    call_admetlab_api,
    call_deeptoxlab_api,
    call_protox_api,
    run_toxcsm_model,
    lookup_dilirank,
    lookup_livertox,
    lookup_ltkb,
    format_prediction_results,
)
from utils.logger import log_agent_execution, record_provenance
from utils.error_handling import safe_call, safe_tool_call
from utils.prompts import get_toxicity_outlier_screening_prompt
from utils.blackboard import publish, TOPIC_TOXICITY
from utils.run_progress import update_run_step
from utils.tool_cache import read_tool_cache, write_tool_cache
from utils.toxicity_summary import (
    FIXED_TOXICITY_ENDPOINTS,
    endpoint_component_tier,
    normalize_toxicity_risk,
)
from .state import DrugToxState, build_evaluation_run_id


_OUTLIER_REMOVAL_DEFAULT_MIN_VALID = 3
_OUTLIER_REMOVAL_DEFAULT_MIN_KEPT = 2
_NON_VOTING_OUTLIER_STATUSES = {
    "error",
    "skipped",
    "unavailable",
    "failed",
    "failure",
    "disabled",
}


def _target_only(state) -> bool:
    """Return whether this run asked for the target-only fast path."""
    return bool(state.get("target_only"))


def _binary_threshold(state) -> float:
    """Toxic/non-toxic cut-off for target-only reports (default 0.5)."""
    config = state.get("config") if isinstance(state.get("config"), dict) else {}
    toxicity_cfg = config.get("toxicity") if isinstance(config.get("toxicity"), dict) else {}
    try:
        return float(toxicity_cfg.get("binary_threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5


def _derive_requested_endpoints(state) -> list[str]:
    candidate_context = _candidate_evaluation_context(state)
    endpoints = (
        candidate_context.get("requested_endpoints")
        if candidate_context
        else state.get("target_endpoints", [])
    ) or []
    if _target_only(state):
        # Fast path: predict exactly what the caller asked for. The fixed
        # five-endpoint panel is what makes the default run slow, so it is
        # only padded in when the caller did not opt in.
        normalized: list[str] = []
    else:
        normalized = list(FIXED_TOXICITY_ENDPOINTS)
    for endpoint in endpoints:
        name = str(endpoint).strip()
        if name and name not in normalized:
            normalized.append(name)
    return normalized


def _build_structure_context(state: DrugToxState) -> dict:
    structure_features = state.get("structure_features") or {}
    if not isinstance(structure_features, dict):
        structure_features = {}
    return {
        "used": bool(structure_features),
        "available": bool(structure_features),
        "descriptor_count": len((structure_features.get("descriptors") or {})),
        "toxicophore_count": len((structure_features.get("toxicophores") or [])),
    }


def _label_to_risk(label: str) -> str:
    value = str(label or "").lower().strip()
    if value == "high":
        return "high"
    if value in {"medium", "moderate"}:
        return "moderate"
    if value == "low":
        return "low"
    return "inconclusive"


def _safe_tool_call(
    tool_name: str,
    tool_fn,
    smiles: str,
    *args,
) -> dict:
    """Call a toxicity tool with error capture. Returns tool result or error dict."""
    return safe_tool_call(
        "toxicity_agent", tool_name, tool_fn,
        lambda exc: {
            "tool": tool_name,
            "input_smiles": smiles,
            "status": "error",
            "endpoint_predictions": {},
            "tool_specific_predictions": {},
            "structural_alerts": [],
            "visualization_payloads": {},
            "parsed": {},
            "warnings": [f"{tool_name} failed: {exc}"],
            "raw": {},
        },
        smiles, *args,
    )

def _safe_reference_call(
    tool_name: str,
    tool_fn,
    drug_name: str,
    *args,
) -> dict:
    return safe_tool_call(
        "toxicity_agent", tool_name, tool_fn,
        lambda exc: {
            "tool": tool_name,
            "input_smiles": "",
            "status": "error",
            "endpoint_predictions": {},
            "tool_specific_predictions": {},
            "structural_alerts": [],
            "visualization_payloads": {},
            "parsed": {},
            "warnings": [f"{tool_name} failed: {exc}"],
            "raw": {},
        },
        drug_name, *args,
    )


import threading


_TOX_INFLIGHT_GUARD = threading.Lock()
_TOX_INFLIGHT_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}


def _get_tox_inflight_lock(tool_name: str, smiles: str, ep_sig: str) -> threading.Lock:
    key = (tool_name, smiles, ep_sig)
    with _TOX_INFLIGHT_GUARD:
        lock = _TOX_INFLIGHT_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _TOX_INFLIGHT_LOCKS[key] = lock
        return lock


def _cached_toxicity_tool_call(
    tool_name: str,
    tool_fn,
    smiles: str,
    requested_endpoints: list[str],
    cache_dir: str | None,
    *extra_args,
) -> dict:
    """Invoke one remote toxicity tool with in-flight dedup and disk cache for live responses."""
    norm_eps = sorted({str(ep).strip().lower() for ep in requested_endpoints if str(ep).strip()})
    ep_sig = ",".join(norm_eps)
    cache_key = [smiles, ep_sig]
    cached = read_tool_cache(f"tox_{tool_name}", cache_key, cache_dir=cache_dir)
    if isinstance(cached, dict) and cached.get("status") == "live":
        return deepcopy(cached)
    with _get_tox_inflight_lock(tool_name, smiles, ep_sig):
        cached = read_tool_cache(f"tox_{tool_name}", cache_key, cache_dir=cache_dir)
        if isinstance(cached, dict) and cached.get("status") == "live":
            return deepcopy(cached)
        result = _safe_tool_call(tool_name, tool_fn, smiles, requested_endpoints, *extra_args)
        if isinstance(result, dict) and result.get("status") == "live":
            write_tool_cache(f"tox_{tool_name}", cache_key, result, cache_dir=cache_dir)
        return result


def prefetch_remote_toxicity_tools(
    smiles: str,
    target_endpoints: list[str],
    run_id: str,
    config: Any = None,
) -> None:
    """Warm the 4 remote toxicity API caches concurrently ahead of the LangGraph toxicity node."""
    if not smiles:
        return
    requested_endpoints = _derive_requested_endpoints({"target_endpoints": target_endpoints})
    _run_toxicity_tools_parallel(
        smiles=smiles,
        drug_name="",
        requested_endpoints=requested_endpoints,
        run_id=run_id,
        config=config,
        structure_only_mode=True,
    )


def _run_toxicity_tools_parallel(
    smiles: str,
    drug_name: str,
    requested_endpoints: list[str],
    run_id: str,
    config: Any,
    structure_only_mode: bool,
    target_only: bool = False,
) -> list[dict]:
    """Run all remote toxicity tools and reference lookups concurrently in fixed order."""
    cache_dir = config.get("tool_cache_dir") if isinstance(config, dict) else None
    ctx = {"run_id": run_id, "config": config}
    remote_specs = [
        ("ADMETlab 3.0", lambda: _cached_toxicity_tool_call("ADMETlab 3.0", call_admetlab_api, smiles, requested_endpoints, cache_dir, ctx)),
        ("DeepToxLab", lambda: _cached_toxicity_tool_call("DeepToxLab", call_deeptoxlab_api, smiles, requested_endpoints, cache_dir, ctx)),
        ("ProTox-3.0", lambda: _cached_toxicity_tool_call("ProTox-3.0", call_protox_api, smiles, requested_endpoints, cache_dir, ctx)),
        ("toxCSM", lambda: _cached_toxicity_tool_call("toxCSM", run_toxcsm_model, smiles, requested_endpoints, cache_dir, run_id, None, ctx)),
    ]
    specs: list[tuple[str, bool, Any]] = [(name, True, fn) for name, fn in remote_specs]
    if not structure_only_mode and not target_only:
        specs.extend([
            ("DILIrank", False, lambda: _safe_reference_call("DILIrank", lookup_dilirank, drug_name, config)),
            ("LiverTox", False, lambda: _safe_reference_call("LiverTox", lookup_livertox, drug_name, config)),
            ("LTKB", False, lambda: _safe_reference_call("LTKB", lookup_ltkb, drug_name, config)),
        ])
    if not structure_only_mode and not target_only:
        update_run_step(
            "toxicity_models",
            "running",
            "Dispatching concurrent requests to ADMETlab 3.0, DeepToxLab, ProTox-3.0, and toxCSM...",
        )
    ordered_results: list[dict | None] = [None] * len(specs)
    completed_remote: list[str] = []
    with ThreadPoolExecutor(max_workers=min(len(specs), 5)) as pool:
        future_map = {
            pool.submit(fn): (idx, name, is_remote)
            for idx, (name, is_remote, fn) in enumerate(specs)
        }
        for future in as_completed(future_map):
            idx, name, is_remote = future_map[future]
            ordered_results[idx] = future.result()
            if is_remote and not structure_only_mode and not target_only:
                completed_remote.append(name)
                if len(completed_remote) < len(remote_specs):
                    update_run_step(
                        "toxicity_models",
                        "running",
                        f"{len(completed_remote)}/{len(remote_specs)} models returned ({', '.join(completed_remote)})...",
                    )
    return [item for item in ordered_results if item is not None]


def _toxicity_evaluation_config(state: DrugToxState) -> dict:
    config = state.get("config")
    if not isinstance(config, dict):
        return {}
    detox = config.get("detox_optimization")
    if not isinstance(detox, dict):
        return {}
    tox_eval = detox.get("toxicity_evaluation")
    return tox_eval if isinstance(tox_eval, dict) else {}


def _valid_outlier_prediction(prediction: dict) -> bool:
    details = (
        prediction.get("details")
        if isinstance(prediction.get("details"), dict)
        else {}
    )
    status = str(
        details.get("tool_status") or prediction.get("status") or ""
    ).strip().lower()
    return status not in _NON_VOTING_OUTLIER_STATUSES


def _fixed_endpoint_for_component(component: Any) -> str | None:
    """Map a canonical component name to the fixed toxicity panel endpoint."""
    for fixed_endpoint in FIXED_TOXICITY_ENDPOINTS:
        if endpoint_component_tier(fixed_endpoint, component) is not None:
            return fixed_endpoint
    return None


def _valid_predictions_by_endpoint(formatted: dict) -> dict[str, list[dict]]:
    groups: dict[str, dict[str, dict]] = {}
    for prediction in formatted.get("toxicity_predictions", []) or []:
        if not isinstance(prediction, dict) or not _valid_outlier_prediction(prediction):
            continue
        component = prediction.get("endpoint")
        endpoint = _fixed_endpoint_for_component(component) or str(component or "").strip()
        if not endpoint:
            continue
        tool = str(prediction.get("tool") or "unknown")
        existing = groups.setdefault(endpoint, {}).get(tool)
        if existing is None:
            groups[endpoint][tool] = prediction
            continue
        try:
            candidate_score = float(prediction.get("score") or 0.0)
        except (TypeError, ValueError):
            candidate_score = 0.0
        try:
            existing_score = float(existing.get("score") or 0.0)
        except (TypeError, ValueError):
            existing_score = 0.0
        if candidate_score > existing_score:
            groups[endpoint][tool] = prediction
    return {
        endpoint: list(by_tool.values())
        for endpoint, by_tool in groups.items()
    }


def _endpoint_screening_table(
    formatted: dict,
    min_valid: int = _OUTLIER_REMOVAL_DEFAULT_MIN_VALID,
) -> dict[str, list[dict]]:
    """Compact per-endpoint table of usable predictions for the LLM prompt."""
    groups = _valid_predictions_by_endpoint(formatted)
    table: dict[str, list[dict]] = {}
    for endpoint, predictions in groups.items():
        if len(predictions) < min_valid:
            continue
        rows: list[dict] = []
        for prediction in predictions:
            details = (
                prediction.get("details")
                if isinstance(prediction.get("details"), dict)
                else {}
            )
            rows.append(
                {
                    "tool": str(prediction.get("tool") or ""),
                    "risk": prediction.get("risk"),
                    "score": prediction.get("score"),
                    "label": details.get("label"),
                    "value": details.get("value"),
                    "unit": details.get("unit"),
                    "confidence": prediction.get("confidence"),
                    "status": details.get("tool_status"),
                    "raw_endpoint": details.get("raw_endpoint"),
                }
            )
        table[endpoint] = rows
    return table


def _apply_outlier_exclusions(
    raw_results: list[dict],
    formatted: dict,
    exclusions: dict,
    min_kept: int = _OUTLIER_REMOVAL_DEFAULT_MIN_KEPT,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Apply the LLM's exclusion verdicts while enforcing the safety floor.

    Returns (cleaned_raw_results, applied_exclusions, rejected_exclusions).
    """
    groups = _valid_predictions_by_endpoint(formatted)
    requested: list[dict] = []
    for endpoint, rows in (exclusions or {}).items():
        if not isinstance(rows, list):
            continue
        endpoint_name = str(endpoint or "").strip()
        tool_names = {str(p.get("tool") or "") for p in groups.get(endpoint_name, [])}
        for row in rows:
            if not isinstance(row, dict) or row.get("excluded") is False:
                continue
            tool = str(row.get("tool") or "").strip()
            if not endpoint_name or not tool or tool not in tool_names:
                continue
            requested.append(
                {
                    "endpoint": endpoint_name,
                    "tool": tool,
                    "reason": str(row.get("reason") or "outlier"),
                    "rationale": str(row.get("rationale") or ""),
                }
            )

    applied: list[dict] = []
    rejected: list[dict] = []
    removed_by_endpoint: dict[str, int] = {}
    for item in requested:
        endpoint = item["endpoint"]
        removed_count = removed_by_endpoint.get(endpoint, 0)
        valid_count = len(groups.get(endpoint, []))
        if valid_count - removed_count - 1 < min_kept:
            rejected.append(item)
            continue
        removed_by_endpoint[endpoint] = removed_count + 1
        applied.append(item)

    if not applied:
        return raw_results, applied, rejected

    targets = {(item["endpoint"], item["tool"]) for item in applied}
    new_results: list[dict] = []
    changed = False
    for result in raw_results:
        tool = str(result.get("tool") or "")
        endpoint_predictions = result.get("endpoint_predictions")
        if not isinstance(endpoint_predictions, dict) or not endpoint_predictions:
            new_results.append(result)
            continue
        drop_keys: list[str] = []
        for raw_key in endpoint_predictions:
            resolved = resolve_endpoint(tool, str(raw_key))
            canonical = str(resolved.get("canonical_name") or raw_key)
            panel_endpoint = _fixed_endpoint_for_component(canonical) or canonical
            if (panel_endpoint, tool) in targets:
                drop_keys.append(str(raw_key))
        if not drop_keys:
            new_results.append(result)
            continue
        changed = True
        cloned = deepcopy(result)
        drop_set = set(drop_keys)
        cloned["endpoint_predictions"] = {
            key: value
            for key, value in cloned["endpoint_predictions"].items()
            if key not in drop_set
        }
        warnings = list(cloned.get("warnings") or [])
        for item in applied:
            if item["tool"] == tool:
                suffix = f" - {item['rationale']}" if item["rationale"] else ""
                warnings.append(
                    f"Outlier excluded by LLM screening for {item['endpoint']}: "
                    f"{item['reason']}{suffix}"
                )
        cloned["warnings"] = warnings
        new_results.append(cloned)
    return (new_results if changed else raw_results), applied, rejected


def _run_llm_outlier_removal(
    raw_results: list[dict],
    formatted: dict,
    state: DrugToxState,
) -> tuple[list[dict], dict]:
    """Ask the toxicity agent's LLM to perform 异常值剔除 on raw tool results.

    The screening rules live in the prompt
    (utils.prompts.get_toxicity_outlier_screening_prompt); this function only
    enforces the safety floors and applies the LLM's verdicts. Any failure
    falls back to the original results.
    """
    tox_eval = _toxicity_evaluation_config(state)
    block = tox_eval.get("outlier_removal")
    block = block if isinstance(block, dict) else {}
    enabled = bool(block.get("enabled", False))
    if not enabled:
        return raw_results, {
            "enabled": False,
            "status": "disabled",
            "reason": "config_disabled",
        }

    min_valid = int(
        block.get(
            "min_valid_tools_per_endpoint",
            _OUTLIER_REMOVAL_DEFAULT_MIN_VALID,
        )
        or _OUTLIER_REMOVAL_DEFAULT_MIN_VALID
    )
    min_kept = int(
        block.get(
            "min_kept_tools_per_endpoint",
            _OUTLIER_REMOVAL_DEFAULT_MIN_KEPT,
        )
        or _OUTLIER_REMOVAL_DEFAULT_MIN_KEPT
    )
    table = _endpoint_screening_table(formatted, min_valid=min_valid)
    if not table:
        return raw_results, {
            "enabled": True,
            "status": "skipped",
            "reason": "insufficient_valid_predictions",
            "min_valid_tools_per_endpoint": min_valid,
        }

    compound = str(state.get("drug_name") or state.get("smiles") or "")
    try:
        client = get_llm_client()
        if not getattr(client, "api_key", ""):
            return raw_results, {
                "enabled": True,
                "status": "skipped",
                "reason": "llm_api_key_missing",
            }
        prompt = get_toxicity_outlier_screening_prompt(compound, table)
        response = client.extract_structured(
            prompt["user"],
            system_prompt=prompt["system"],
        )
        if not isinstance(response, dict):
            return raw_results, {
                "enabled": True,
                "status": "failed",
                "reason": "llm_response_unparseable",
            }
        exclusions = response.get("endpoint_exclusions")
        if not isinstance(exclusions, dict):
            exclusions = {}
        cleaned_results, applied, rejected = _apply_outlier_exclusions(
            raw_results,
            formatted,
            exclusions,
            min_kept=min_kept,
        )
        meta = {
            "enabled": True,
            "status": (
                "applied"
                if applied
                else "rejected" if rejected else "no_outliers_found"
            ),
            "prompt_id": prompt["prompt_id"],
            "model": getattr(client, "model", ""),
            "applied_exclusions": applied,
            "rejected_exclusions": rejected,
            "screening_summary": str(response.get("screening_summary") or ""),
        }
        return cleaned_results, meta
    except Exception as exc:  # pragma: no cover - defensive fallback
        return raw_results, {
            "enabled": True,
            "status": "failed",
            "reason": str(exc),
        }


def _normalize_score(value, unit: str | None) -> tuple[float, str]:
    unit_value = str(unit or "").lower().strip()
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0, "higher_is_toxic"

    if unit_value == "probability":
        if 0.0 <= numeric <= 1.0:
            return float(numeric), "higher_is_toxic"
        if numeric > 1.0:
            return 1.0, "higher_is_toxic"
        return 0.0, "higher_is_toxic"

    if unit_value == "mg/kg":
        # GHS Class 5 upper bound = 5000 mg/kg; values above are uncategorised
        clamped = max(0.0, min(numeric, 5000.0))
        return float(1.0 - (clamped / 5000.0)), "higher_is_toxic"

    if unit_value == "class":
        clamped = max(1.0, min(numeric, 6.0))
        return float(1.0 - ((clamped - 1.0) / 5.0)), "higher_is_toxic"

    if numeric > 0.0:
        return 0.5, "higher_is_toxic"
    return 0.0, "higher_is_toxic"


def _label_to_score(label: str | None) -> float:
    value = str(label or "").lower().strip()
    if value == "high":
        return 0.85
    if value in {"medium", "moderate"}:
        return 0.5
    if value == "low":
        return 0.15
    return 0.0


def _prediction_to_score(tool_entry: dict) -> tuple[float, str]:
    score, score_direction = _normalize_score(tool_entry.get("value"), tool_entry.get("unit"))
    if score == 0.0 and tool_entry.get("value") in {None, ""}:
        return _label_to_score(tool_entry.get("label")), score_direction
    return score, score_direction


def _to_state_predictions(formatted: dict, requested_endpoints: list[str]) -> tuple[list[dict], dict]:
    requested_set = {str(item) for item in (requested_endpoints or [])}
    if not isinstance(formatted, dict):
        return [], {}

    formatted_predictions = formatted.get("toxicity_predictions")
    predictions = formatted_predictions if isinstance(formatted_predictions, list) else []
    if not predictions:
        endpoint_predictions = formatted.get("endpoint_predictions", {})
        if not isinstance(endpoint_predictions, dict):
            endpoint_predictions = {}

        for endpoint, entry in endpoint_predictions.items():
            endpoint_name = str(endpoint)
            entry_predictions = entry.get("predictions", []) if isinstance(entry, dict) else []
            if not isinstance(entry_predictions, list):
                entry_predictions = []

            for tool_entry in entry_predictions:
                if not isinstance(tool_entry, dict):
                    continue
                tool = str(tool_entry.get("tool", "unknown"))
                risk = _label_to_risk(tool_entry.get("label"))
                score, score_direction = _prediction_to_score(tool_entry)
                confidence = tool_entry.get("confidence")
                try:
                    confidence_value = float(confidence)
                except (TypeError, ValueError):
                    confidence_value = None
                predictions.append(
                    {
                        "endpoint": endpoint_name,
                        "tool": tool,
                        "risk": risk,
                        "score": score,
                        "score_direction": score_direction,
                        "confidence": confidence_value,
                        "details": {
                            "requested": endpoint_name in requested_set,
                            "tool_status": tool_entry.get("status"),
                            "label": tool_entry.get("label"),
                            "value": tool_entry.get("value"),
                            "unit": tool_entry.get("unit"),
                            "note": tool_entry.get("note"),
                        },
                    }
                )

    formatted_aggregated = formatted.get("aggregated_predictions")
    aggregated = formatted_aggregated if isinstance(formatted_aggregated, dict) else {}
    if not aggregated:
        for prediction in predictions:
            endpoint_name = str(prediction.get("endpoint", ""))
            if not endpoint_name:
                continue
            endpoint_entry = aggregated.setdefault(
                endpoint_name,
                {
                    "mean_score": 0.0,
                    "predictions": [],
                    "tool_count": 0,
                },
            )
            endpoint_entry["predictions"].append(prediction)

        for endpoint_name, endpoint_entry in aggregated.items():
            valid_predictions = [
                item for item in endpoint_entry.get("predictions", [])
                if str(item.get("details", {}).get("tool_status", "")).lower() not in {"error", "skipped", "unavailable"}
            ]
            if valid_predictions:
                endpoint_entry["mean_score"] = float(
                    sum(item.get("score", 0.0) for item in valid_predictions) / float(len(valid_predictions))
                )
                endpoint_entry["tool_count"] = len(valid_predictions)
            else:
                endpoint_entry["mean_score"] = 0.0
                endpoint_entry["tool_count"] = 0

    return predictions, aggregated


def _candidate_evaluation_context(state: DrugToxState) -> dict[str, Any]:
    context = state.get("candidate_evaluation")
    return dict(context) if isinstance(context, dict) else {}


def _is_structure_only_candidate_mode(state: DrugToxState) -> bool:
    context = _candidate_evaluation_context(state)
    return context.get("mode") == "structure_only"


def _live_source_roster(formatted: dict[str, Any]) -> list[str]:
    summary = formatted.get("summary", {}) if isinstance(formatted, dict) else {}
    source_details = summary.get("source_details", []) if isinstance(summary, dict) else []
    roster = [
        str(item.get("tool"))
        for item in source_details
        if isinstance(item, dict)
        and item.get("role") == "predictor"
        and item.get("status") == "live"
    ]
    return list(dict.fromkeys(roster))


def _source_status_snapshot(formatted: dict[str, Any]) -> dict[str, dict[str, Any]]:
    summary = formatted.get("summary", {}) if isinstance(formatted, dict) else {}
    source_details = summary.get("source_details", []) if isinstance(summary, dict) else []
    snapshot: dict[str, dict[str, Any]] = {}
    for item in source_details:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool") or "")
        if not tool_name:
            continue
        snapshot[tool_name] = {
            "status": item.get("status"),
            "role": item.get("role"),
            "warnings": list(item.get("warnings", []) or []),
        }
    snapshot["__live_source_roster__"] = {
        "status": "frozen" if _live_source_roster(formatted) else "empty",
        "sources": _live_source_roster(formatted),
    }
    return snapshot


def _source_contracts_snapshot(formatted: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tool_outputs = formatted.get("tool_outputs", {}) if isinstance(formatted, dict) else {}
    contracts: dict[str, dict[str, Any]] = {}
    for tool_name, payload in tool_outputs.items():
        if not isinstance(payload, dict):
            continue
        raw_payload = payload.get("raw", {}) if isinstance(payload.get("raw"), dict) else {}
        route = raw_payload.get("route") or payload.get("status") or "unknown"
        payload_ref = "raw://{}/{}".format(
            tool_name,
            sha256(json.dumps(raw_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
        )
        contracts[str(tool_name)] = {
            "source_id": str(tool_name),
            "provider_model_version": str(raw_payload.get("model_version") or "provider-unreported"),
            "adapter_contract_version": "toxicity-agent-v1",
            "route": str(route),
            "response_schema_hash": sha256(str(sorted(raw_payload.keys())).encode("utf-8")).hexdigest(),
            "raw_payload_ref": payload_ref,
        }
    return contracts


def _structure_predictions_from_formatted(formatted: dict[str, Any]) -> list[dict[str, Any]]:
    toxicity_predictions = formatted.get("toxicity_predictions", []) if isinstance(formatted, dict) else []
    components: list[dict[str, Any]] = []
    for item in toxicity_predictions:
        if not isinstance(item, dict):
            continue
        details = item.get("details", {}) if isinstance(item.get("details"), dict) else {}
        raw_value = details.get("value")
        raw_unit = details.get("unit")
        raw_label = (
            details.get("raw_prediction")
            if details.get("raw_prediction") not in {None, ""}
            else details.get("label")
        )
        raw_score_semantics = str(details.get("raw_score_semantics") or "").strip().lower()
        domain_status = str(
            details.get("applicability_domain_status") or "unknown"
        ).strip().lower()
        if domain_status not in {"in_domain", "out_of_domain", "unknown"}:
            domain_status = "unknown"
        confidence = item.get("confidence")
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            confidence_value = None
        unit_name = str(raw_unit or "").strip().lower()
        reported_probability = None
        normalized_risk = None
        transform_id = "unrecognized_raw_output"
        exclusion_reason = "unsupported_raw_output"
        normalized = normalize_toxicity_risk(
            raw_label=raw_label,
            raw_score=(
                confidence_value
                if raw_score_semantics == "class_confidence"
                else raw_value
            ),
            raw_score_semantics=raw_score_semantics,
        ) if raw_score_semantics else None
        if normalized and normalized.get("normalized_risk") is not None:
            normalized_risk = float(normalized["normalized_risk"])
            if raw_score_semantics == "toxic_probability":
                reported_probability = normalized_risk
                transform_id = "probability_identity"
            else:
                transform_id = "binary_label_confidence_to_risk"
            exclusion_reason = None
        elif normalized:
            exclusion_reason = str(normalized.get("conversion_rule") or "unsupported_raw_output")
        elif unit_name == "probability":
            try:
                probability = float(raw_value)
            except (TypeError, ValueError):
                probability = None
            if probability is not None and 0.0 <= probability <= 1.0:
                reported_probability = probability
                normalized_risk = probability
                transform_id = "probability_identity"
                exclusion_reason = None
            else:
                exclusion_reason = "probability_out_of_range"
        else:
            label = str(raw_label or "").strip().lower()
            positive_labels = {"toxic", "active", "positive", "1", "yes", "true"}
            negative_labels = {"safe", "inactive", "negative", "0", "no", "false"}
            if label in positive_labels and confidence_value is not None and 0.0 <= confidence_value <= 1.0:
                normalized_risk = confidence_value
                transform_id = "binary_label_confidence_to_risk"
                exclusion_reason = None
            elif label in negative_labels and confidence_value is not None and 0.0 <= confidence_value <= 1.0:
                normalized_risk = 1.0 - confidence_value
                transform_id = "binary_label_confidence_to_risk"
                exclusion_reason = None
            elif label in positive_labels or label in negative_labels:
                exclusion_reason = "binary_confidence_missing"
            else:
                exclusion_reason = "unknown_raw_class_label"
        raw_component = details.get("raw_endpoint") or item.get("endpoint") or ""
        normalized_component = re.sub(
            r"[^a-z0-9]+", "_", str(raw_component).strip().lower()
        ).strip("_")
        source_id = str(item.get("tool") or "unknown")
        if source_id == "DeepToxLab" and normalized_component.startswith("ta"):
            if normalized_component.endswith("_s9"):
                normalized_component = normalized_component[:-3] + "_plus_s9"
            normalized_component = f"ames_{normalized_component}"
        elif source_id == "toxCSM" and normalized_component.startswith("ames"):
            normalized_component = "ames"
        components.append(
            {
                "source_id": source_id,
                "canonical_endpoint": str(item.get("endpoint") or ""),
                "component_id": normalized_component,
                "composite_raw_endpoints": details.get("composite_raw_endpoints"),
                "alias_reduction": details.get("alias_reduction"),
                "status": str(details.get("tool_status") or "unknown"),
                "applicability_domain_status": domain_status,
                "applicability_domain_evidence": details.get(
                    "applicability_domain_evidence"
                ),
                "raw_class_label": raw_label,
                "class_confidence": confidence_value,
                "raw_score_semantics": raw_score_semantics or (
                    "toxic_probability" if reported_probability is not None else "class_confidence"
                    if transform_id == "binary_label_confidence_to_risk" else "ambiguous_score"
                ),
                "raw_interpretation": details.get("raw_interpretation"),
                "reported_toxic_probability": reported_probability,
                "raw_value": raw_value,
                "raw_unit": raw_unit,
                "raw_payload_ref": "raw://{}/{}".format(
                    item.get("tool") or "unknown",
                    sha256(json.dumps(details, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
                ),
                "normalized_risk": normalized_risk,
                "risk_transform_id": transform_id,
                "exclusion_reason": exclusion_reason,
            }
        )
    return components


def _build_structure_toxicity_result(
    state: DrugToxState,
    formatted: dict[str, Any],
    requested_endpoints: list[str],
) -> dict[str, Any]:
    context = _candidate_evaluation_context(state)
    optimization_run_id = str(state.get("optimization_run_id") or context.get("optimization_run_id") or "")
    subject_id = str(context.get("subject_id") or context.get("candidate_id") or state.get("smiles") or "")
    evaluation_contract_hash = str(context.get("evaluation_contract_hash") or "")
    subject_role = str(context.get("subject_role") or "candidate")
    evaluation_run_id = build_evaluation_run_id(
        optimization_run_id,
        subject_id,
        evaluation_contract_hash,
        "baseline" if subject_role == "baseline" else "candidate",
    )
    return {
        "optimization_run_id": optimization_run_id,
        "subject_id": subject_id,
        "candidate_id": context.get("candidate_id"),
        "evaluation_contract_hash": evaluation_contract_hash,
        "evaluation_run_id": evaluation_run_id,
        "subject_role": "baseline" if subject_role == "baseline" else "candidate",
        "status": "completed",
        "requested_endpoints": list(requested_endpoints),
        "predictions": _structure_predictions_from_formatted(formatted),
        "source_status": _source_status_snapshot(formatted),
        "source_contracts": _source_contracts_snapshot(formatted),
        "out_of_domain_endpoints": [],
        "errors": [],
        "outlier_removal": formatted.get("outlier_removal", {}),
    }


def toxicity_agent_node(state):
    """
    LangGraph node execution function for the Toxicity Prediction Agent.
    Updates state with quantitative toxicity predictions.
    """
    smiles = state.get("smiles", "").strip()
    structure_only_mode = _is_structure_only_candidate_mode(state)
    drug_name = "" if structure_only_mode else state.get("drug_name", "")
    run_id = state.get("run_id", "unknown_run")

    if not smiles:
        toxicity_payload = {
            "input_smiles": "",
            "requested_endpoints": [],
            "endpoint_predictions": {},
            "toxicity_predictions": [],
            "aggregated_predictions": {},
            "toxicity_summary": {
                "fixed_endpoints": list(FIXED_TOXICITY_ENDPOINTS),
                "status": "incomplete",
                "endpoints": {},
                "overall_normalized_toxicity_score": None,
                "incomplete_endpoints": list(FIXED_TOXICITY_ENDPOINTS),
                "overall_aggregation_method": "mean(five endpoint scores); equal endpoint weights",
            },
            "tool_outputs": {},
            "tool_specific_predictions": {},
            "structural_alerts": [],
            "visualization_payloads": {},
            "overall_risk": {"level": "unknown", "rationale": "No SMILES provided."},
            "evidence": [],
            "reference_evidence": [],
            "reference_outputs": {},
            "based_on_structure": _build_structure_context(state),
            "model_sources": [],
            "outlier_removal": {
                "enabled": False,
                "status": "skipped",
                "reason": "no_smiles",
            },
            "summary": {
                "tools_used": [],
                "reference_sources": [],
                "endpoint_count": 0,
                "overall_risk_level": "unknown",
            },
        }
        toxicity_predictions: list[dict] = []
        aggregated_predictions: dict[str, dict] = {}
        safe_call(
            log_agent_execution,
            "toxicity_agent",
            {"smiles": smiles, "drug_name": drug_name},
            toxicity_payload,
        )
        if not _target_only(state):
            safe_call(
                publish,
                run_id=run_id,
                topic=TOPIC_TOXICITY,
                payload=toxicity_payload,
                agent="toxicity_agent",
            )
        return {
            "toxicity_predictions": toxicity_predictions,
            "aggregated_predictions": aggregated_predictions,
            "toxicity_summary": toxicity_payload["toxicity_summary"],
            "target_predictions": [],
            "reference_evidence": [],
            "reference_outputs": {},
        }

    requested_endpoints = _derive_requested_endpoints(state)
    target_only = _target_only(state)
    binary_threshold = _binary_threshold(state)

    tool_results = _run_toxicity_tools_parallel(
        smiles=smiles,
        drug_name=drug_name,
        requested_endpoints=requested_endpoints,
        run_id=run_id,
        config=state.get("config"),
        structure_only_mode=structure_only_mode,
        target_only=target_only,
    )

    formatted = format_prediction_results(
        tool_results,
        requested_endpoints=requested_endpoints,
        target_only=target_only,
        binary_threshold=binary_threshold,
    )
    cleaned_tool_results, outlier_removal = _run_llm_outlier_removal(
        tool_results,
        formatted,
        state,
    )
    if cleaned_tool_results is not tool_results:
        formatted = format_prediction_results(
            cleaned_tool_results,
            requested_endpoints=requested_endpoints,
            target_only=target_only,
            binary_threshold=binary_threshold,
        )
    formatted["outlier_removal"] = outlier_removal
    target_predictions = formatted.get("target_predictions", [])
    toxicity_predictions, aggregated_predictions = _to_state_predictions(
        formatted,
        requested_endpoints,
    )
    if not structure_only_mode and not target_only:
        scored_count = sum(
            1
            for item in (aggregated_predictions or {}).values()
            if isinstance(item, dict) and isinstance(item.get("mean_score"), (int, float))
        )
        active_tools = sorted({
            str(item.get("tool"))
            for item in (toxicity_predictions or [])
            if isinstance(item, dict) and item.get("tool")
        })
        update_run_step(
            "toxicity_models",
            "done" if scored_count > 0 else "warning",
            f"Aggregated {scored_count} scored toxicity endpoints across {len(active_tools)} models",
        )
    toxicity_payload = {
        "input_smiles": smiles,
        "requested_endpoints": requested_endpoints,
        "target_only": target_only,
        "target_predictions": target_predictions,
        "endpoint_predictions": formatted.get("endpoint_predictions", {}),
        "toxicity_predictions": toxicity_predictions,
        "aggregated_predictions": aggregated_predictions,
        "toxicity_summary": formatted.get("toxicity_summary", {}),
        "tool_outputs": formatted.get("tool_outputs", {}),
        "tool_specific_predictions": formatted.get("tool_specific_predictions", {}),
        "structural_alerts": formatted.get("structural_alerts", []),
        "visualization_payloads": formatted.get("visualization_payloads", {}),
        "overall_risk": formatted.get("overall_risk", {"level": "unknown"}),
        "evidence": formatted.get("evidence", []),
        "reference_evidence": formatted.get("reference_evidence", []),
        "reference_outputs": formatted.get("reference_outputs", {}),
        "based_on_structure": _build_structure_context(state),
        "model_sources": formatted.get("model_sources", []),
        "outlier_removal": formatted.get("outlier_removal", {}),
        "summary": formatted.get("summary", {}),
    }

    safe_call(
        log_agent_execution,
        "toxicity_agent",
        {"smiles": smiles, "drug_name": drug_name, "requested_endpoints": requested_endpoints},
        toxicity_payload,
    )
    safe_call(
        record_provenance,
        claim=f"Toxicity prediction completed for {drug_name or smiles}",
        source="Toxicity Prediction Agent",
    )
    if not target_only:
        # The blackboard rewrites one JSON file per topic on every publish, so
        # a large batch turns into O(n^2) disk work. The fast path keeps the
        # per-run JSONL log and the report instead.
        safe_call(
            publish,
            run_id=run_id,
            topic=TOPIC_TOXICITY,
            payload=toxicity_payload,
            agent="toxicity_agent",
        )

    result = {
        "toxicity_predictions": toxicity_predictions,
        "aggregated_predictions": aggregated_predictions,
        "toxicity_summary": formatted.get("toxicity_summary", {}),
        "target_predictions": target_predictions,
        "reference_evidence": formatted.get("reference_evidence", []),
        "reference_outputs": formatted.get("reference_outputs", {}),
        "summary": formatted.get("summary", {}),
    }
    if structure_only_mode:
        result["structure_toxicity_results"] = [
            _build_structure_toxicity_result(state, formatted, requested_endpoints)
        ]
    return result

def predict_dili(smiles):
    """
    Predicts Drug-Induced Liver Injury (DILI) risk.
    """
    result = safe_call(call_admetlab_api, smiles, ["hepatotoxicity"])
    if result is None:
        return {}
    formatted = format_prediction_results([result], requested_endpoints=["hepatotoxicity"])
    return formatted.get("endpoint_predictions", {}).get("hepatotoxicity", {})

def predict_herg(smiles):
    """
    Predicts hERG liability (cardiotoxicity).
    """
    result = safe_call(call_admetlab_api, smiles, ["herg"])
    if result is None:
        return {}
    formatted = format_prediction_results([result], requested_endpoints=["herg"])
    return formatted.get("endpoint_predictions", {}).get("herg", {})

def predict_ames(smiles):
    """
    Predicts Ames mutagenicity.
    """
    result = safe_call(call_admetlab_api, smiles, ["ames"])
    if result is None:
        return {}
    formatted = format_prediction_results([result], requested_endpoints=["ames"])
    return formatted.get("endpoint_predictions", {}).get("ames", {})

def aggregate_predictions(predictions_list, requested_endpoints=None):
    """
    Aggregates results from multiple toxicity prediction tools.
    """
    return format_prediction_results(predictions_list, requested_endpoints=requested_endpoints)
