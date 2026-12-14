"""Build unified web report bundles matching the Case Study frontend contract."""

from __future__ import annotations

import base64
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

from tools.toxicity_endpoint_registry import endpoint_registry_snapshot
from utils.chemistry_utils import canonicalize_smiles

ENDPOINT_DISPLAY_LABELS: dict[str, str] = {
    "ames": "Ames mutagenicity",
    "hepatotoxicity": "Hepatotoxicity",
    "herg": "hERG liability",
    "acute_toxicity_class": "Acute toxicity class",
}

ARCHIVED_DOCKING_PARENTS: tuple[dict[str, str], ...] = (
    {
        "key": "regorafenib",
        "name": "Regorafenib",
        "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)c(F)c2)ccn1",
        "page": "example.php",
    },
    {
        "key": "resveratrol",
        "name": "Resveratrol",
        "smiles": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
        "page": "example-pesticide.php",
    },
    {
        "key": "hydrazone",
        "name": "Salicylaldehyde hydrazone",
        "smiles": "N/N=C/c1ccccc1O",
        "page": "example-pesticide.php",
    },
    {
        "key": "retinol",
        "name": "Retinol",
        "smiles": "CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CCO)C)C",
        "page": "example-retinol.php",
    },
)


def _select(source: dict[str, Any], keys: str) -> dict[str, Any]:
    return {key: source[key] for key in keys.split() if key in source}


def _connectivity_smiles(smiles: str) -> str:
    text = str(smiles or "").strip()
    if not text:
        return ""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            return Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        pass
    return canonicalize_smiles(text) or text


def match_archived_docking_case(smiles: str) -> dict[str, str] | None:
    """Return archived manuscript docking metadata if SMILES matches a paper case parent."""
    target_flat = _connectivity_smiles(smiles)
    if not target_flat:
        return None
    for entry in ARCHIVED_DOCKING_PARENTS:
        if _connectivity_smiles(entry["smiles"]) == target_flat:
            return dict(entry)
    return None


def render_molecule_svg(smiles: str, width: int = 760, height: int = 375) -> str | None:
    """Render a 2D RDKit molecule SVG matching case report dimensions."""
    text = str(smiles or "").strip()
    if not text:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return None
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception:
        return None


def _clean_number(value: Any) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


_NON_VOTING_TOOL_STATUSES = frozenset(
    {"error", "unavailable", "failed", "failure", "skipped", "disabled"}
)


def _is_usable_prediction(item: dict[str, Any]) -> bool:
    details = item.get("details") if isinstance(item.get("details"), dict) else {}
    status = str(details.get("tool_status") or item.get("status") or "").strip().lower()
    return status not in _NON_VOTING_TOOL_STATUSES


def _build_endpoint_rows(toxicity: dict[str, Any]) -> list[dict[str, Any]]:
    registry = endpoint_registry_snapshot(official_only=True)
    original = toxicity if isinstance(toxicity, dict) else {}
    seen: set[str] = set()
    ordered_ids: list[str] = []
    for eid in (*original, *ENDPOINT_DISPLAY_LABELS, *registry):
        if eid not in seen:
            seen.add(eid)
            ordered_ids.append(eid)
    rows: list[dict[str, Any]] = []
    for eid in ordered_ids:
        spec = registry.get(eid, {}) if isinstance(registry.get(eid), dict) else {}
        value = original.get(eid) if isinstance(original.get(eid), dict) else {}
        row = _select(
            value,
            "aggregation_method endpoint_score model_confidence_by_tool status tool_count tool_votes final_tool_roster",
        )
        mean_val = _clean_number(value.get("mean_score"))
        if mean_val is not None and (value.get("tool_count") or 0) > 0:
            row["mean_score"] = mean_val
        else:
            row["mean_score"] = None
        row["id"] = eid
        row["label"] = spec.get("display_name") or ENDPOINT_DISPLAY_LABELS.get(eid) or eid.replace("_", " ")
        row["category"] = spec.get("category") or "aggregate"
        row["status"] = value.get("status", "returned" if eid in original else "not_returned")
        raw_preds = value.get("predictions") if isinstance(value.get("predictions"), list) else []
        preds = []
        for item in raw_preds:
            if not isinstance(item, dict) or not _is_usable_prediction(item):
                continue
            pred = _select(item, "endpoint risk score_direction tool")
            pred["score"] = _clean_number(item.get("score"))
            conf = _clean_number(item.get("confidence"))
            if conf is not None:
                pred["confidence"] = conf
            preds.append(pred)
        row["predictions"] = preds
        rows.append(row)
    return rows


def _extract_simg_assets(
    simg_raw: Any,
    asset_dir: Path | None,
) -> dict[str, Any]:
    if not isinstance(simg_raw, dict):
        return {"status": "unavailable", "atoms": [], "figures": []}
    figures_out: list[dict[str, Any]] = []
    for figure in simg_raw.get("figures") or []:
        if not isinstance(figure, dict):
            continue
        fig_id = str(figure.get("figure_id") or "").strip()
        b64 = figure.get("data_base64")
        if not fig_id or not isinstance(b64, str):
            continue
        try:
            raw_bytes = base64.b64decode(b64, validate=True)
        except ValueError:
            continue
        if not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            continue
        filename = f"simg-{fig_id}.png"
        if asset_dir is not None:
            asset_dir.mkdir(parents=True, exist_ok=True)
            (asset_dir / filename).write_bytes(raw_bytes)
        figures_out.append(
            {
                "figure_id": fig_id,
                "title": str(figure.get("title") or fig_id.replace("_", " ")),
                "width": int(figure.get("width") or 1200),
                "height": int(figure.get("height") or 800),
                "sha256": sha256(raw_bytes).hexdigest(),
                "image": filename,
            }
        )
    atoms = simg_raw.get("atoms") if isinstance(simg_raw.get("atoms"), list) else []
    return {
        "status": str(simg_raw.get("status") or "unavailable"),
        "atoms": atoms,
        "figures": figures_out,
        "canonical_smiles": simg_raw.get("canonical_smiles"),
    }


def _build_literature_rows(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        return []
    keep_keys = (
        "title authors year journal pmid doi source evidence_source "
        "evidence_section extraction_status target_match_scope key_findings"
    )
    return [_select(item, keep_keys) for item in records if isinstance(item, dict)]


def _build_candidate_summary(report: dict[str, Any]) -> dict[str, Any]:
    opt_meta = report.get("candidate_optimization")
    status = opt_meta.get("status") if isinstance(opt_meta, dict) else None
    detox = report.get("detox_optimization") if isinstance(report.get("detox_optimization"), dict) else {}
    ranking_rows = [
        row for row in (detox.get("candidate_ranking_results") or [])
        if isinstance(row, dict) and isinstance(row.get("portfolio_position"), int)
    ]
    ranking_rows.sort(key=lambda row: int(row["portfolio_position"]))
    portfolio = [
        {
            "candidate_id": row.get("candidate_id"),
            "canonical_smiles": row.get("canonical_smiles"),
            "final_rank": row.get("final_rank"),
            "portfolio_position": row.get("portfolio_position"),
            "utility_score": _clean_number(row.get("utility_score")),
            "parent_similarity": _clean_number(row.get("parent_similarity")),
            "sa_score": _clean_number(row.get("sa_score") or row.get("synthetic_accessibility")),
        }
        for row in ranking_rows
    ]
    solubility = detox.get("solubility") if isinstance(detox.get("solubility"), dict) else None
    solubility_summary = (
        _select(solubility, "enabled status status_statement actual_provider unit")
        if solubility
        else None
    )
    return {
        "provider": "admetOPT",
        "status": status or (
            ("ranked" if portfolio else "no_ranked_candidates")
            if detox.get("optimization_run_id")
            else "disabled"
        ),
        "portfolio": portfolio,
        "solubility": solubility_summary,
    }


def build_web_report_bundle(
    report: dict[str, Any],
    *,
    state: dict[str, Any] | None = None,
    raw_query: str = "",
    parsed_switches: dict[str, Any] | None = None,
    language_model: dict[str, Any] | None = None,
    asset_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a Case-Study-identical report bundle and write image assets to asset_dir."""
    smiles = str(report.get("smiles") or "").strip()
    drug_name = str(report.get("drug_name") or "").strip()
    archived_case = match_archived_docking_case(smiles)
    if not drug_name and archived_case is not None:
        drug_name = archived_case["name"]
    display_name = drug_name or smiles or "Prediction"
    state_dict = state if isinstance(state, dict) else {}

    run_block = _select(
        report,
        "run_id smiles timestamp drug_name target_endpoints verdict confidence summary "
        "recommendation toxicity_summary_status overall_normalized_toxicity_score input_type",
    )
    if drug_name and not run_block.get("drug_name"):
        run_block["drug_name"] = drug_name
    if raw_query:
        run_block["raw_query"] = raw_query
    if parsed_switches:
        run_block["parsed_switches"] = dict(parsed_switches)
    if language_model:
        run_block["language_model"] = dict(language_model)

    rep_structure = report.get("structure") if isinstance(report.get("structure"), dict) else {}
    state_structure = (
        state_dict.get("structure_features")
        if isinstance(state_dict.get("structure_features"), dict)
        else {}
    )
    descriptors_raw = state_structure.get("descriptors") or rep_structure.get("descriptors") or {}
    descriptors = {
        k: (_clean_number(v) if isinstance(v, (int, float)) else str(v))
        for k, v in descriptors_raw.items()
        if isinstance(v, str) or _clean_number(v) is not None
    }
    toxicophores = state_structure.get("toxicophores") or rep_structure.get("toxicophores") or []

    svg_filename: str | None = None
    svg_text = render_molecule_svg(smiles)
    if svg_text and asset_dir is not None:
        asset_dir.mkdir(parents=True, exist_ok=True)
        svg_filename = "molecule.svg"
        (asset_dir / svg_filename).write_text(svg_text, encoding="utf-8")

    simg_raw = rep_structure.get("simg_analysis") or state_structure.get("simg_analysis")
    simg_block = _extract_simg_assets(simg_raw, asset_dir)

    structure_block: dict[str, Any] = {
        "canonical_smiles": canonicalize_smiles(smiles) or smiles,
        "descriptors": descriptors,
        "toxicophores": [item for item in toxicophores if isinstance(item, dict)],
        "simg": simg_block,
    }
    if svg_filename:
        structure_block["image"] = svg_filename

    lit_records = state_dict.get("literature_evidence")
    if not isinstance(lit_records, list):
        lit_records = report.get("literature_evidence") if isinstance(report.get("literature_evidence"), list) else []

    bundle: dict[str, Any] = {
        "name": display_name,
        "mode": "live",
        "run": run_block,
        "structure": structure_block,
        "endpoints": _build_endpoint_rows(report.get("toxicity") or {}),
        "literature": _build_literature_rows(lit_records),
        "literature_count": int(report.get("literature_count") or len(lit_records)),
        "literature_sources": list(report.get("literature_sources") or []),
        "optimization": _build_candidate_summary(report),
        "docking": [],
    }
    if archived_case is not None:
        bundle["archived_docking_case"] = archived_case
    return bundle
