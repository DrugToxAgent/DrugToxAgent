"""
Structure Agent node for extracting 3D features and toxicophores.
"""

import os
from typing import Any

from simg_worker.contract import empty_result
from tools.structure_alert_policy import endpoints_for_pattern, labels_for_pattern, policy_identity
from tools.structure_tools import (
    get_rdkit_features,
    match_smarts_patterns,
    run_simg_analysis,
    prepare_ligand_for_docking,
    run_docking_workflow,
)
from agents.state import StructureFeatures
from utils.prompts import get_structure_agent_prompt
from utils.logger import log_agent_execution, record_provenance, safe_call, safe_tool_call
from utils.blackboard import publish, TOPIC_STRUCTURE
from utils.run_progress import update_run_step

def _build_risk_flags(smarts_matches, rdkit_features, three_d_features, docking, simg_result):
    """
    Builds a compact list of structural risks and execution warnings for
    downstream agents to inspect.
    """
    risk_flags = []

    for match in smarts_matches:
        if match.get("matched"):
            risk_flags.append(
                {
                    "type": "structural_alert",
                    "name": match.get("name"),
                    "detail": f"Matched SMARTS pattern: {match.get('smarts')}",
                    "match_count": match.get("match_count", 0),
                }
            )

    for source_name, payload in (
        ("rdkit", rdkit_features),
        ("three_d", three_d_features),
        ("docking", docking),
        ("simg", simg_result),
    ):
        for warning in payload.get("warnings", []):
            risk_flags.append(
                {
                    "type": "execution_warning",
                    "name": source_name,
                    "detail": warning,
                }
            )

    return risk_flags


def _build_summary(smiles, rdkit_features, toxicophores, three_d_features, docking, simg_result):
    """
    Produces a short structured summary for later consensus and reporting.
    """
    return {
        "input_smiles": smiles,
        "valid_smiles": rdkit_features.get("valid", False),
        "canonical_smiles": rdkit_features.get("canonical_smiles"),
        "rdkit_available": rdkit_features.get("rdkit_available", False),
        "descriptor_source": rdkit_features.get("toolkit"),
        "matched_toxicophore_count": len(toxicophores),
        "three_d_status": three_d_features.get("status"),
        "docking_ready": docking.get("docking_ready", False),
        "simg_status": simg_result.get("status"),
    }


def _to_toxicophore_matches(smarts_matches):
    toxicophores = []
    for match in smarts_matches:
        if not match.get("matched"):
            continue
        atom_indices = []
        for group in match.get("match_atom_indices", []) or []:
            atom_indices.extend(group)
        atom_indices = sorted(set(atom_indices))
        # Each mapped endpoint becomes its own toxicophore entry so
        # consensus risk extraction sees one toxicity_type per entry.
        # Unmapped patterns fall back to the legacy unknown/low label,
        # which is inert in consensus conflict detection.
        pattern_endpoints = endpoints_for_pattern(match.get("name", ""))
        if not pattern_endpoints:
            toxicity_type, severity = labels_for_pattern(match.get("name", ""))
            pattern_endpoints = [{"endpoint": toxicity_type, "severity": severity}]
        for mapped in pattern_endpoints:
            toxicophore = {
                "smarts": str(match.get("smarts", "")),
                "name": str(match.get("name", "")),
                "toxicity_type": mapped["endpoint"],
                "severity": mapped["severity"],
            }
            if atom_indices:
                toxicophore["atom_indices"] = atom_indices
            toxicophores.append(toxicophore)
    return toxicophores


def structure_agent_node(state):
    """
    LangGraph node execution function for the Structure Agent.
    Updates state with structural alerts and features.
    """
    smiles = state.get("smiles", "").strip()
    drug_name = state.get("drug_name", "")
    run_id = state.get("run_id", "unknown_run")
    existing_context = {
        "drug_name": drug_name,
        "target_endpoints": state.get("target_endpoints", []),
    }

    safe_call(get_structure_agent_prompt, smiles, existing_context)

    if not smiles:
        simg_result = empty_result(
            "",
            "unsupported",
            warnings=["SIMG* analysis was skipped because no SMILES was provided."],
            errors=[
                {
                    "code": "missing_smiles",
                    "message": "No SMILES was provided to the Structure Agent.",
                    "stage": "input_validation",
                }
            ],
        )
        structure_payload = {
            "input_smiles": "",
            "canonical_smiles": None,
            "descriptors": {},
            "smarts_matches": [],
            "toxicophores": [],
            "three_d_features": {
                "status": "missing_smiles",
                "simg_analysis": simg_result,
                "warnings": ["No SMILES was provided to the Structure Agent."],
            },
            "simg_analysis": simg_result,
            "docking": {
                "status": "skipped",
                "docking_ready": False,
                "warnings": ["Docking was skipped because no SMILES was provided."],
            },
            "risk_flags": [
                {
                    "type": "input_error",
                    "name": "missing_smiles",
                    "detail": "State does not contain a valid SMILES string.",
                }
            ],
            "summary": {
                "input_smiles": "",
                "valid_smiles": False,
                "canonical_smiles": None,
                "rdkit_available": False,
                "descriptor_source": "none",
                "matched_toxicophore_count": 0,
                "three_d_status": "missing_smiles",
                "docking_ready": False,
                "simg_status": "unsupported",
            },
        }
        # structure_features: state contract (StructureFeatures in state.py).
        # structure_payload: observability dict for logging/blackboard only.
        structure_features: StructureFeatures = {
            "descriptors": {},
            "toxicophores": [],
            "conformers": [],
            "docking_scores": [],          # placeholder; docking not yet implemented
            "simg_analysis": simg_result,
        }
        safe_call(
            log_agent_execution,
            "structure_agent",
            {"smiles": smiles, "drug_name": drug_name},
            structure_payload,
        )
        safe_call(
            publish,
            run_id=run_id,
            topic=TOPIC_STRUCTURE,
            payload=structure_payload,
            agent="structure_agent",
        )
        return {"structure_features": structure_features}

    update_run_step(
        "structure_analysis",
        "running",
        "Computing RDKit physicochemical descriptors and scanning 63 structural alert rules...",
    )
    rdkit_features = safe_tool_call(
        "structure_agent", "get_rdkit_features", get_rdkit_features,
        lambda exc: {"valid": False, "canonical_smiles": None, "descriptors": {}, "warnings": [f"get_rdkit_features failed: {exc}"]},
        smiles,
    )

    smarts_matches = safe_tool_call(
        "structure_agent", "extract_toxicophores", extract_toxicophores,
        lambda exc: [],
        smiles,
    )

    toxicophores = _to_toxicophore_matches(smarts_matches)
    descriptor_count = len(rdkit_features.get("descriptors") or {})
    alert_names = sorted({item["name"] for item in toxicophores if item.get("name")})
    alert_detail = (
        f"Matched {len(alert_names)} alert(s): {', '.join(alert_names[:3])}"
        if alert_names
        else "No structural alerts triggered"
    )
    update_run_step(
        "structure_analysis",
        "done" if descriptor_count else "warning",
        f"Computed {descriptor_count} RDKit descriptors · {alert_detail}",
    )

    cfg = state.get("config") if isinstance(state.get("config"), dict) else {}
    fast_online = bool(cfg.get("online_fast_structure")) or os.getenv("DRUGTOX_FAST_ONLINE", "").strip() == "1"
    if fast_online and not state.get("target_protein"):
        docking_preparation = {
            "input_smiles": smiles,
            "canonical_smiles": rdkit_features.get("canonical_smiles") or smiles,
            "status": "skipped_no_docking_target",
            "docking_ready": False,
            "three_d_generated": False,
            "conformers": [],
            "energy_window_kcal": None,
            "atom_positions": [],
            "ligand_formats": {},
            "warnings": [],
        }
    else:
        docking_preparation = safe_tool_call(
            "structure_agent", "prepare_ligand_for_docking", prepare_ligand_for_docking,
            lambda exc: {"status": "error", "docking_ready": False, "three_d_generated": False, "warnings": [f"prepare_ligand_for_docking failed: {exc}"]},
            smiles,
        )

    three_d_features = _compute_3d_from_preparation(docking_preparation)

    defer_simg = bool(cfg.get("defer_simg_analysis")) or os.getenv("DRUGTOX_DEFER_SIMG", "").strip() == "1"
    if defer_simg:
        simg_result = empty_result(
            smiles,
            "unavailable",
            canonical_smiles=rdkit_features.get("canonical_smiles"),
            warnings=["SIMG* attribution running asynchronously in parallel."],
        )
    else:
        update_run_step("simg_attribution", "running", "Querying SIMG* stereoelectronic GNN worker...")
        simg_result = safe_tool_call(
            "structure_agent", "run_simg_analysis", run_simg_analysis,
            lambda exc: empty_result(
                smiles,
                "error",
                warnings=[
                    f"run_simg_analysis failed: {exc}; the toxicity report will continue without it."
                ],
                errors=[
                    {
                        "code": "adapter_failed",
                        "message": f"{type(exc).__name__}: {exc}",
                        "stage": "structure_agent",
                    }
                ],
            ),
            smiles,
        )
        simg_atoms = len(simg_result.get("atoms") or []) if isinstance(simg_result, dict) else 0
        simg_figs = len(simg_result.get("figures") or []) if isinstance(simg_result, dict) else 0
        if isinstance(simg_result, dict) and simg_result.get("status") == "ready":
            update_run_step(
                "simg_attribution",
                "done",
                f"Generated {simg_atoms} atomic attribution records and {simg_figs} figures",
            )
        else:
            update_run_step(
                "simg_attribution",
                "warning",
                f"SIMG* worker status: {(simg_result or {}).get('status', 'unavailable')}",
            )

    docking = _evaluate_docking_from_preparation(
        docking_preparation,
        state.get("target_protein"),
        state.get("config"),
    )
    risk_flags = _build_risk_flags(
        smarts_matches,
        rdkit_features,
        three_d_features,
        docking,
        simg_result,
    )
    summary = _build_summary(
        smiles,
        rdkit_features,
        toxicophores,
        three_d_features,
        docking,
        simg_result,
    )

    structure_payload = {
        "input_smiles": smiles,
        "canonical_smiles": rdkit_features.get("canonical_smiles"),
        "descriptors": rdkit_features.get("descriptors", {}),
        "smarts_matches": smarts_matches,
        "toxicophores": toxicophores,
        "three_d_features": {
            **three_d_features,
            "simg_analysis": simg_result,
        },
        "simg_analysis": simg_result,
        "docking": docking,
        "structure_alert_policy": policy_identity(),
        "risk_flags": risk_flags,
        "summary": summary,
    }
    # structure_features: state contract (StructureFeatures in state.py).
    # structure_payload: observability dict for logging/blackboard only.
    structure_features: StructureFeatures = {
        "descriptors": rdkit_features.get("descriptors", {}),
        "toxicophores": toxicophores,
        "conformers": three_d_features.get("conformers", []),
        "docking_scores": docking.get("docking_scores", []),
        "simg_analysis": simg_result,
    }

    safe_call(
        log_agent_execution,
        "structure_agent",
        {"smiles": smiles, "drug_name": drug_name},
        structure_payload,
    )
    safe_call(
        record_provenance,
        claim=f"Structure analysis completed for {drug_name or smiles}",
        source="Structure Agent",
    )
    safe_call(
        publish,
        run_id=run_id,
        topic=TOPIC_STRUCTURE,
        payload=structure_payload,
        agent="structure_agent",
    )

    return {"structure_features": structure_features}

def extract_toxicophores(smiles):
    """
    Identifies toxicophores and structural alerts using RDKit/SMARTS.
    """
    return match_smarts_patterns(smiles)


def light_structure_agent_node(state):
    """Descriptor + toxicophore subset for the target-only fast path.

    Structure evidence that can move a toxicity verdict is kept (RDKit
    descriptors and SMARTS toxicophore alerts feed the consensus risk table);
    the optics that cannot change a single-endpoint call are skipped: 3D
    conformer generation, docking preparation/workflow and the SIMG* worker.
    """
    smiles = state.get("smiles", "").strip()

    if not smiles:
        empty: StructureFeatures = {
            "descriptors": {},
            "toxicophores": [],
            "conformers": [],
            "docking_scores": [],
        }
        return {"structure_features": empty}

    rdkit_features = safe_tool_call(
        "structure_agent",
        "get_rdkit_features",
        get_rdkit_features,
        lambda exc: {
            "valid": False,
            "canonical_smiles": None,
            "descriptors": {},
            "warnings": [f"get_rdkit_features failed: {exc}"],
        },
        smiles,
    )

    smarts_matches = safe_tool_call(
        "structure_agent",
        "extract_toxicophores",
        extract_toxicophores,
        lambda exc: [],
        smiles,
    )

    structure_features: StructureFeatures = {
        "descriptors": rdkit_features.get("descriptors", {}),
        "toxicophores": _to_toxicophore_matches(smarts_matches),
        "conformers": [],
        "docking_scores": [],
    }

    safe_call(
        log_agent_execution,
        "structure_agent",
        {"smiles": smiles, "mode": "target_only"},
        {
            "input_smiles": smiles,
            "mode": "target_only",
            "descriptor_count": len(structure_features["descriptors"]),
            "toxicophore_count": len(structure_features["toxicophores"]),
            "skipped": ["conformers", "docking", "simg"],
        },
    )

    return {"structure_features": structure_features}


def compute_3d_features(smiles):
    """Generates 3D conformations and extracts stereoelectronic features."""
    return _compute_3d_from_preparation(prepare_ligand_for_docking(smiles))


def _compute_3d_from_preparation(docking_preparation: dict) -> dict:
    return {
        "status": docking_preparation.get("status"),
        "three_d_generated": docking_preparation.get("three_d_generated", False),
        "conformers": docking_preparation.get("conformers", []),
        "energy_window_kcal": docking_preparation.get("energy_window_kcal"),
        "atom_positions": docking_preparation.get("atom_positions", []),
        "warnings": docking_preparation.get("warnings", []),
    }


def evaluate_docking(smiles, target_protein):
    """(Optional) Orchestrates molecular docking if target structure is known."""
    return _evaluate_docking_from_preparation(
        prepare_ligand_for_docking(smiles), target_protein,
    )


def _evaluate_docking_from_preparation(
    docking_preparation: dict,
    target_protein,
    config: dict[str, Any] | None = None,
) -> dict:
    return run_docking_workflow(
        docking_preparation.get("input_smiles", ""),
        docking_preparation,
        target_protein,
        config=config,
    )
