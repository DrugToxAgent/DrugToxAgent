"""Bake DrugToxAgent runs into replayable web case JSON artifacts.

Usage:
    python scripts/bake_cases.py --drug fostamatinib
    python scripts/bake_cases.py --drugs fostamatinib,clozapine
    python scripts/bake_cases.py --drug "CCO" --endpoints DILI,hERG --force

Drug names are resolved through PubChem when they are not already valid SMILES.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from langgraph.types import Command  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

from agents.graph import create_drugtox_graph  # noqa: E402
from main import InputResolutionError, build_initial_state, load_config, resolve_input  # noqa: E402
from models.llm_client import get_llm_usage_summary, reset_llm_usage_summary  # noqa: E402
from utils.blackboard import snapshot  # noqa: E402
from utils.chemistry_utils import canonicalize_smiles, is_valid_smiles  # noqa: E402
from utils.logger import setup_logger  # noqa: E402
from web.backend.config import CASES_DIR  # noqa: E402
from web.backend.derive import derive_case  # noqa: E402

DEFAULT_ENDPOINTS = ["DILI", "hERG", "Ames"]
MAX_HITL_RESUMES = 3
HITL_ACCEPT_RESUME = "proceed"
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats so replay files remain standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _slugify(name: str) -> str:
    """Convert a drug name into a stable filesystem-safe case id."""
    value = name.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def _display_drug_name(name: str) -> str:
    """Return a readable display name without altering intentional casing."""
    cleaned = name.strip()
    if re.fullmatch(r"[a-z]+", cleaned):
        return cleaned[:1].upper() + cleaned[1:]
    return cleaned


def _resolve_drug_input(drug_input: str, endpoints: list[str]) -> tuple[str, str]:
    """Return ``(smiles, drug_name)`` using local parsing and SMILES validation."""
    cleaned = drug_input.strip()
    if not cleaned:
        raise ValueError("Drug input cannot be empty")

    if is_valid_smiles(cleaned):
        return canonicalize_smiles(cleaned), cleaned

    try:
        resolved = resolve_input(cleaned, cli_endpoints=endpoints)
    except InputResolutionError:
        resolved = {"smiles": "", "drug_name": cleaned}

    smiles = resolved.get("smiles") or ""
    drug_name = resolved.get("drug_name") or cleaned

    if smiles and is_valid_smiles(smiles):
        smiles = canonicalize_smiles(smiles)
    elif smiles:
        raise ValueError(f"Resolved SMILES failed validation: {smiles!r}")

    if not smiles:
        smiles = _lookup_pubchem_smiles(drug_name)
        if smiles:
            print(
                f"[bake] Resolved {drug_name!r} to SMILES via PubChem.",
                file=sys.stderr,
            )
        else:
            print(
                "[bake] Drug-name-to-SMILES lookup failed; "
                f"running with drug_name={drug_name!r} and empty SMILES.",
                file=sys.stderr,
            )

    return smiles, drug_name


def _lookup_pubchem_smiles(drug_name: str) -> str:
    """Resolve a drug name to canonical SMILES via PubChem PUG REST."""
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


def _top_score(state: dict[str, Any], endpoints: list[str]) -> float:
    """Extract a representative score from aggregated predictions."""
    aggregated = state.get("aggregated_predictions") or {}
    if not isinstance(aggregated, dict):
        return 0.0

    keys = endpoints or list(aggregated)
    for endpoint in keys:
        value = aggregated.get(endpoint)
        if isinstance(value, dict):
            for score_key in ("mean_score", "probability", "score", "risk_score"):
                score = value.get(score_key)
                if isinstance(score, (int, float)):
                    return float(score)
        elif isinstance(value, (int, float)):
            return float(value)
    return 0.0


def _case_warnings(state: dict[str, Any]) -> list[str]:
    """Return deduplicated top-level warnings, including failed tool calls."""
    warnings: list[str] = []
    seen: set[str] = set()

    def add_warning(message: Any) -> None:
        text = " ".join(str(message or "").split())
        if not text or text in seen:
            return
        seen.add(text)
        warnings.append(text)

    for warning in state.get("warnings") or []:
        add_warning(warning)

    for prediction in state.get("toxicity_predictions") or []:
        if not isinstance(prediction, dict):
            continue
        details = prediction.get("details")
        if not isinstance(details, dict):
            details = {}
        status = str(details.get("tool_status") or prediction.get("status") or "").strip().lower()
        if status not in {"unavailable", "error", "failed"}:
            continue
        tool = prediction.get("tool") or "unknown tool"
        endpoint = prediction.get("endpoint") or details.get("raw_endpoint") or "unknown endpoint"
        note = details.get("note") or prediction.get("note") or "no failure detail provided"
        add_warning(f"{tool} {status} for {endpoint}: {note}")

    return warnings


def _interrupts(result: dict[str, Any]) -> list[Any]:
    """Return active LangGraph interrupts from an invoke result."""
    interrupts = result.get("__interrupt__") or []
    if isinstance(interrupts, (list, tuple)):
        return [item for item in interrupts if item]
    return [interrupts]


def _bake_optimization_context(config: dict[str, Any]) -> dict[str, Any]:
    """Mirror the configured optimization switch in the initial graph state."""
    detox = config.get("detox_optimization")
    detox = detox if isinstance(detox, dict) else {}
    solubility = detox.get("solubility")
    solubility = solubility if isinstance(solubility, dict) else {}
    return {
        "solubility_enabled": bool(solubility.get("enabled", False)),
        "solubility_intent_audit": None,
    }


def _run_single_auto_resume(
    smiles: str,
    drug_name: str,
    endpoints: list[str],
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
    max_resumes: int = MAX_HITL_RESUMES,
) -> dict[str, Any]:
    """Run the graph and accept HITL consensus interrupts for offline baking."""
    cfg = config if config else load_config()
    log_dir = (
        Path(cfg.get("log_dir", "data/blackboard"))
        if isinstance(cfg, dict)
        else Path("data/blackboard")
    )

    initial = build_initial_state(
        smiles,
        drug_name,
        endpoints,
        run_id,
        optimization_context=_bake_optimization_context(cfg),
    )
    initial["config"] = cfg
    run_id = initial["run_id"]

    log_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(log_dir / f"{run_id}.jsonl")

    graph = create_drugtox_graph(config=cfg)
    invoke_config = {"configurable": {"thread_id": run_id}}
    result = graph.invoke(initial, config=invoke_config)

    resume_count = 0
    while isinstance(result, dict) and _interrupts(result):
        if resume_count >= max_resumes:
            raise RuntimeError(
                f"Exceeded {max_resumes} HITL auto-resumes for run_id={run_id}"
            )
        resume_count += 1
        print(
            f"[bake] Auto-resuming HITL interrupt "
            f"({resume_count}/{max_resumes})..."
        )
        result = graph.invoke(Command(resume=HITL_ACCEPT_RESUME), config=invoke_config)

    try:
        snapshot(run_id)
    except Exception:
        pass

    state = dict(result)
    if not _interrupts(state):
        state.pop("__interrupt__", None)
    return state


def bake_case(
    drug_input: str,
    endpoints: list[str] | None = None,
    cases_dir: str | Path | None = None,
    force: bool = False,
    drug_name_override: str | None = None,
) -> str:
    """Run one analysis and write ``data/cases/{case_id}.json``.

    HITL consensus interrupts are auto-resumed so baked cases contain the
    completed ADMETopt path, while historical optimization fields remain readable.
    """
    selected_endpoints = [ep for ep in (endpoints or DEFAULT_ENDPOINTS) if ep]
    out_dir = Path(cases_dir) if cases_dir is not None else CASES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    smiles, resolved_name = _resolve_drug_input(drug_input, selected_endpoints)
    drug_name = drug_name_override or _display_drug_name(resolved_name)
    case_id = _slugify(drug_name_override or resolved_name)
    out_path = out_dir / f"{case_id}.json"

    if out_path.exists() and not force:
        print(f"[skip] {case_id} already baked. Use --force to overwrite.")
        return str(out_path)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + case_id[:8]
    print(f"[bake] Running DrugToxAgent for {drug_name}...")
    reset_llm_usage_summary()
    state = _run_single_auto_resume(
        smiles=smiles,
        drug_name=drug_name,
        endpoints=selected_endpoints,
        run_id=run_id,
    )

    if not isinstance(state, dict):
        raise TypeError("run_single must return a state dict")

    state.setdefault("run_id", run_id)
    state.setdefault("smiles", smiles)
    state.setdefault("drug_name", drug_name)
    state.setdefault("target_endpoints", selected_endpoints)
    state.setdefault("agent_status", {})
    state.setdefault("errors", [])
    state.setdefault("blackboard", {})
    state["warnings"] = _case_warnings(state)
    state["llm_usage_summary"] = get_llm_usage_summary()

    assessment = state.get("final_toxicity_assessment") or {}
    if not isinstance(assessment, dict):
        assessment = {}

    meta = {
        "case_id": case_id,
        "drug_name": drug_name,
        "smiles": state.get("smiles") or smiles,
        "target_endpoints": state.get("target_endpoints") or selected_endpoints,
        "verdict": assessment.get("verdict", "inconclusive"),
        "top_score": _top_score(state, selected_endpoints),
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "run_id": state.get("run_id") or run_id,
        "phase": "replay",
        "llm_usage": state["llm_usage_summary"],
    }

    print("[bake] Generating derived fields...")
    derived = derive_case(meta, state)

    case = {"meta": meta, "state": state, "derived": derived}
    out_path.write_text(
        json.dumps(_json_safe(case), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[bake] Wrote {out_path}")
    return str(out_path)


def _parse_endpoints(raw: str | None) -> list[str]:
    if not raw:
        return list(DEFAULT_ENDPOINTS)
    endpoints = [item.strip() for item in raw.split(",") if item.strip()]
    return endpoints or list(DEFAULT_ENDPOINTS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bake DrugToxAgent case JSON.")
    parser.add_argument("--drug", help="Drug name or SMILES string")
    parser.add_argument("--drugs", help="Comma-separated drug names or SMILES strings")
    parser.add_argument(
        "--endpoints",
        default=",".join(DEFAULT_ENDPOINTS),
        help="Comma-separated endpoints (default: DILI,hERG,Ames)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing case JSON")
    parser.add_argument("--name", default=None, help="Override drug name for literature search and case filename")
    args = parser.parse_args(argv)

    if not args.drug and not args.drugs:
        parser.error("Provide --drug or --drugs")

    drugs = [args.drug] if args.drug else [item.strip() for item in args.drugs.split(",")]
    endpoints = _parse_endpoints(args.endpoints)

    failures = 0
    for drug in [item for item in drugs if item]:
        try:
            bake_case(drug, endpoints=endpoints, force=args.force, drug_name_override=args.name)
        except Exception as exc:
            failures += 1
            print(f"[error] Failed to bake {drug}: {exc}", file=sys.stderr)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
