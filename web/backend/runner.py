"""In-memory live run registry and thread-based DrugToxAgent execution."""
from __future__ import annotations

import threading
import uuid
import copy
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

import requests

from utils.chemistry_utils import canonicalize_smiles, is_valid_smiles

_RUNS: dict[str, dict[str, Any]] = {}
_RUNS_LOCK = threading.RLock()
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _generate_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]
    return f"{ts}-{short_uuid}"


def _lookup_pubchem_smiles(drug_name: str) -> str:
    """Resolve a compound name to canonical SMILES via PubChem."""
    cleaned = drug_name.strip()
    if not cleaned:
        return ""

    try:
        cid_url = f"{PUBCHEM_BASE}/compound/name/{quote(cleaned, safe='')}/cids/JSON"
        cid_response = requests.get(cid_url, timeout=15)
        cid_response.raise_for_status()
        cid_payload = cid_response.json()
        cids = (cid_payload.get("IdentifierList", {}) or {}).get("CID", [])
    except (requests.RequestException, ValueError):
        return ""

    for cid in cids[:3]:
        try:
            props_url = (
                f"{PUBCHEM_BASE}/compound/cid/{cid}/property/"
                "CanonicalSMILES,IsomericSMILES,SMILES,ConnectivitySMILES/JSON"
            )
            props_response = requests.get(props_url, timeout=15)
            props_response.raise_for_status()
            props_payload = props_response.json()
            props = (
                (props_payload.get("PropertyTable", {}) or {})
                .get("Properties", [{}])[0]
            )
            candidate = (
                props.get("CanonicalSMILES")
                or props.get("SMILES")
                or props.get("IsomericSMILES")
                or props.get("ConnectivitySMILES")
                or ""
            )
        except (IndexError, KeyError, requests.RequestException, ValueError):
            continue

        if candidate and is_valid_smiles(candidate):
            return canonicalize_smiles(candidate)

    return ""


def _resolve_live_input(
    input_text: str,
    endpoints: list[str],
    drug_name: str | None = None,
) -> tuple[str, str, list[str]]:
    """Normalize free-text web input before graph execution."""
    cleaned = input_text.strip()
    explicit_name = (drug_name or "").strip()
    if explicit_name:
        smiles = canonicalize_smiles(cleaned) if is_valid_smiles(cleaned) else ""
        return smiles or _lookup_pubchem_smiles(explicit_name), explicit_name, list(endpoints)

    try:
        from main import InputResolutionError, resolve_input

        resolved = resolve_input(cleaned, cli_endpoints=endpoints)
    except InputResolutionError:
        resolved = {"smiles": "", "drug_name": cleaned, "endpoints": list(endpoints)}

    smiles = str(resolved.get("smiles") or "").strip()
    name = str(resolved.get("drug_name") or cleaned[:30]).strip()
    resolved_endpoints = list(resolved.get("endpoints") or endpoints)

    if smiles and is_valid_smiles(smiles):
        smiles = canonicalize_smiles(smiles)
    elif smiles:
        smiles = ""

    if not smiles and name:
        smiles = _lookup_pubchem_smiles(name)

    return smiles, name, resolved_endpoints


def _execute_run_sync(
    smiles: str,
    drug_name: str,
    endpoints: list[str],
    run_id: str,
    optimization_context: dict[str, Any],
) -> dict[str, Any]:
    """Execute the synchronous DrugToxAgent entry point.

    Tests patch this function so automated runs never trigger the live graph.
    """
    from main import load_config, run_single

    return run_single(
        smiles=smiles,
        drug_name=drug_name,
        endpoints=endpoints,
        run_id=run_id,
        config=load_config(),
        optimization_context=optimization_context,
    )


def _run_in_thread(
    run_id: str,
    smiles: str,
    drug_name: str,
    endpoints: list[str],
    optimization_context: dict[str, Any],
) -> None:
    with _RUNS_LOCK:
        run = _RUNS[run_id]
        run["phase"] = "running"
        run["started_at"] = _now()

    try:
        state = _execute_run_sync(
            smiles,
            drug_name,
            endpoints,
            run_id,
            optimization_context,
        )
    except Exception as exc:  # pragma: no cover - specific failure paths vary by provider
        with _RUNS_LOCK:
            run = _RUNS[run_id]
            run["phase"] = "failed"
            run["error"] = str(exc)
            run["completed_at"] = _now()
        return

    with _RUNS_LOCK:
        run = _RUNS[run_id]
        run["state"] = state
        run["phase"] = "completed"
        run["completed_at"] = _now()


def start_run(
    input_text: str,
    endpoints: list[str],
    drug_name: str | None = None,
    run_id: str | None = None,
    optimization_context: dict[str, Any] | None = None,
) -> str:
    """Register a run and execute it in a daemon thread."""
    if run_id is None:
        run_id = _generate_run_id()

    smiles, name, resolved_endpoints = _resolve_live_input(input_text, endpoints, drug_name)
    frozen_context = copy.deepcopy(
        optimization_context
        or {"solubility_enabled": False, "solubility_intent_audit": None}
    )
    if not isinstance(frozen_context.get("solubility_enabled"), bool):
        raise ValueError("optimization_context.solubility_enabled must be boolean")
    frozen_context.setdefault("solubility_intent_audit", None)
    with _RUNS_LOCK:
        _RUNS[run_id] = {
            "run_id": run_id,
            "phase": "pending",
            "input": input_text,
            "drug_name": name,
            "smiles": smiles,
            "endpoints": list(resolved_endpoints),
            "optimization_context": frozen_context,
            "events": [],
            "state": None,
            "error": None,
            "started_at": None,
            "completed_at": None,
        }

    thread = threading.Thread(
        target=_run_in_thread,
        args=(run_id, smiles, name, list(resolved_endpoints), copy.deepcopy(frozen_context)),
        daemon=True,
    )
    thread.start()
    return run_id


def get_run_status(run_id: str) -> dict[str, Any]:
    """Return run status metadata. Raises KeyError for unknown runs."""
    with _RUNS_LOCK:
        if run_id not in _RUNS:
            raise KeyError(f"Unknown run_id: {run_id}")
        run = _RUNS[run_id]
        return {
            "run_id": run_id,
            "phase": run["phase"],
            "started_at": run.get("started_at"),
            "completed_at": run.get("completed_at"),
            "error": run.get("error"),
            "events": list(run.get("events", [])),
            "optimization_context": copy.deepcopy(run.get("optimization_context", {})),
        }


def get_run_state(run_id: str) -> dict[str, Any] | None:
    """Return final state for a run, or None before completion."""
    with _RUNS_LOCK:
        if run_id not in _RUNS:
            raise KeyError(f"Unknown run_id: {run_id}")
        state = _RUNS[run_id].get("state")
        return dict(state) if isinstance(state, dict) else state


def append_event(run_id: str, event: dict[str, Any]) -> None:
    """Append an event to a run's stream log when the run exists."""
    with _RUNS_LOCK:
        if run_id in _RUNS:
            _RUNS[run_id]["events"].append(dict(event))


def list_active_runs() -> list[str]:
    """Return run IDs that are not in a terminal phase."""
    with _RUNS_LOCK:
        return [
            run_id
            for run_id, run in _RUNS.items()
            if run["phase"] in {"pending", "running"}
        ]
