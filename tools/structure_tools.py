"""
Wrapper functions for structural analysis tools.
"""

from __future__ import annotations

import importlib
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Any
from pathlib import Path


DEFAULT_SMARTS_PATTERNS = {
    "brenk_nitro_aromatic": "[O-][N+](=O)c",
    "brenk_nitroso": "N=O",
    "brenk_hydroxylamine": "NO",
    "brenk_hydrazine": "NN",
    "brenk_azo": "N=N",
    "brenk_azide": "N=[N+]=[N-]",
    "brenk_isocyanate": "N=C=O",
    "brenk_isothiocyanate": "N=C=S",
    "brenk_epoxide": "C1OC1",
    "brenk_aziridine": "C1NC1",
    "brenk_alkyl_halide": "[CX4][Cl,Br,I]",
    "brenk_acyl_halide": "C(=O)[Cl,Br,I,F]",
    "brenk_sulfonyl_halide": "S(=O)(=O)[Cl,Br,I,F]",
    "brenk_alkyl_sulfonate": "S(=O)(=O)O[C,c]",
    "brenk_michael_acceptor": "[C,c]=[C,c][C](=O)[O,N,S]",
    "brenk_alpha_halo_carbonyl": "[Cl,Br,I][CH2][C](=O)",
    "brenk_quinone": "O=C1C=CC(=O)C=C1",
    "brenk_aniline": "c[NH2]",
    "brenk_phenylhydrazine": "cNN",
    "brenk_aryl_amine": "c[NH][C,c]",
    "brenk_allylic_amine": "C=CCN",
    "brenk_aldehyde": "[CH](=O)",
    "brenk_imine": "C=N",
    "brenk_thioaldehyde": "C=S",
    "brenk_thioamide": "C(=S)N",
    "brenk_thiourea": "NC(=S)N",
    "brenk_nitrile": "C#N",
    "brenk_alkyne": "C#C",
    "brenk_peroxide": "OO",
    "brenk_hydroperoxide": "OO[H]",
    "brenk_phenyl_sulfoxide": "cS(=O)c",
    "brenk_phenyl_sulfone": "cS(=O)(=O)c",
    "brenk_phenyl_thioether": "cSc",
    "brenk_organophosphate": "P(=O)(O)(O)",
    "brenk_organophosphorothioate": "P(=S)(O)(O)",
    "brenk_catechol": "c1ccc(O)c(O)c1",
    "brenk_resorcinol": "c1cc(O)ccc1O",
    "brenk_hydroquinone": "c1ccc(O)cc1O",
    "brenk_polynitro": "[O-][N+](=O).*[O-][N+](=O)",
    "surechembl_anthraquinone_like": "O=C1c2ccccc2C(=O)c2ccccc12",
    "surechembl_nitro_heteroaromatic": "[O-][N+](=O)[n,c]",
    "surechembl_alkylating_mustard": "ClCCNCCCl",
    "surechembl_vinyl_sulfone": "S(=O)(=O)C=C",
    "surechembl_acrylamide": "C=CC(=O)N",
    "surechembl_epoxide_substituted": "[C,c]1OC1",
    "surechembl_aziridine_substituted": "[C,c]1NC1",
    "surechembl_haloketone": "[Cl,Br,I]CC(=O)",
    "surechembl_alpha_beta_unsat_ketone": "C=CC(=O)[C,c]",
    "surechembl_acylhydrazone": "C(=O)NN=C",
    "surechembl_nitrosamine": "N([C,c])N=O",
    "surechembl_urea": "NC(=O)N",
    "surechembl_carbamate": "OC(=O)N",
    "surechembl_sulfonamide": "S(=O)(=O)N",
    "surechembl_thiocarbonyl": "C=S",
    "surechembl_diazonium": "[N+]#[N]",
    "surechembl_halogenoalkane": "[CX4][Cl,Br,I]",
    "surechembl_alkyl_azide": "CN=[N+]=[N-]",
    "surechembl_isocyanate": "N=C=O",
    "surechembl_isothiocyanate": "N=C=S",
    "surechembl_quinone_like": "O=C1C=CC(=O)C=C1",
    "surechembl_aryl_epoxide": "c1ccc2oc2c1",
    "surechembl_polyhalogenated": "[Cl,Br,I].*[Cl,Br,I].*[Cl,Br,I]",
}


def _load_rdkit() -> dict[str, Any] | None:
    """
    Loads RDKit lazily so the project can still run in environments where
    RDKit is not installed yet.
    """
    try:
        chem = importlib.import_module("rdkit.Chem")
        descriptors = importlib.import_module("rdkit.Chem.Descriptors")
        rd_mol_descriptors = importlib.import_module("rdkit.Chem.rdMolDescriptors")
        all_chem = importlib.import_module("rdkit.Chem.AllChem")
        rd_mol_align = importlib.import_module("rdkit.Chem.rdMolAlign")
        return {
            "Chem": chem,
            "Descriptors": descriptors,
            "rdMolDescriptors": rd_mol_descriptors,
            "AllChem": all_chem,
            "rdMolAlign": rd_mol_align,
        }
    except ModuleNotFoundError:
        return None


def _load_meeko() -> dict[str, Any] | None:
    """Load Meeko lazily for optional AutoDock Vina ligand preparation."""
    try:
        meeko = importlib.import_module("meeko")
        molecule_preparation = getattr(meeko, "MoleculePreparation", None)
        writer = getattr(meeko, "PDBQTWriterLegacy", None)
        if molecule_preparation is None:
            return None
        return {
            "MoleculePreparation": molecule_preparation,
            "PDBQTWriterLegacy": writer,
        }
    except ModuleNotFoundError:
        return None


def _load_requests() -> Any | None:
    """Load requests lazily for optional SwissDock HTTP integration."""
    try:
        return importlib.import_module("requests")
    except ModuleNotFoundError:
        return None


def _is_smiles_balanced(smiles: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {value: key for key, value in pairs.items()}
    stack: list[str] = []
    for char in smiles:
        if char in pairs:
            stack.append(char)
        elif char in closing:
            if not stack or stack[-1] != closing[char]:
                return False
            stack.pop()
    return not stack


def _fallback_smiles_summary(smiles: str) -> dict[str, Any]:
    stripped = smiles.strip()
    atom_tokens = re.findall(r"\[.*?\]|Br|Cl|Si|Na|Ca|Li|Mg|Zn|[A-Z][a-z]?", stripped)
    heavy_atoms = [token for token in atom_tokens if token not in {"H"}]
    return {
        "atom_count_estimate": len(atom_tokens),
        "heavy_atom_count_estimate": len(heavy_atoms),
        "ring_digit_count": len(re.findall(r"\d", stripped)),
        "double_bond_count": stripped.count("="),
        "triple_bond_count": stripped.count("#"),
        "aromatic_token_count": len(re.findall(r"[cnops]", stripped)),
        "formal_charge_count": stripped.count("+") + stripped.count("-"),
        "contains_halogen": bool(re.search(r"Cl|Br|F|I", stripped)),
        "contains_nitrogen": "N" in stripped or "n" in stripped,
        "contains_sulfur": "S" in stripped or "s" in stripped,
        "contains_phosphorus": "P" in stripped or "p" in stripped,
        "balanced_brackets": _is_smiles_balanced(stripped),
    }


def _coerce_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return default


def _normalize_vector3(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, dict):
        x = _coerce_float(value.get("x"))
        y = _coerce_float(value.get("y"))
        z = _coerce_float(value.get("z"))
        if None not in {x, y, z}:
            return float(x), float(y), float(z)
        return None
    if isinstance(value, (list, tuple)) and len(value) == 3:
        coords = [_coerce_float(item) for item in value]
        if None not in coords:
            return float(coords[0]), float(coords[1]), float(coords[2])
    return None


def _get_structure_docking_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    structure = config.get("structure")
    if isinstance(structure, dict) and isinstance(structure.get("docking"), dict):
        return structure["docking"]
    docking = config.get("structure_docking")
    return docking if isinstance(docking, dict) else {}


def _get_engine_config(config: dict[str, Any], engine_name: str) -> dict[str, Any]:
    payload = config.get(engine_name)
    return payload if isinstance(payload, dict) else {}


def _normalize_target_payload(target_protein: Any) -> dict[str, Any]:
    if isinstance(target_protein, dict):
        return dict(target_protein)
    if isinstance(target_protein, str):
        stripped = target_protein.strip()
        return {"name": stripped} if stripped else {}
    return {}


def _resolve_engine_order(target_payload: dict[str, Any], config: dict[str, Any]) -> list[str]:
    requested = (
        target_payload.get("preferred_engine")
        or target_payload.get("docking_engine")
        or config.get("preferred_engine")
        or os.getenv("DRUGTOX_DOCKING_ENGINE")
        or "autodock_vina"
    )
    normalized = str(requested).strip().lower().replace("-", "_")
    aliases = {
        "vina": "autodock_vina",
        "autodock": "autodock_vina",
        "autodock_vina": "autodock_vina",
        "swissdock": "swissdock",
        "swissdock_ac": "swissdock",
    }
    preferred = aliases.get(normalized, "autodock_vina")
    fallback = "swissdock" if preferred == "autodock_vina" else "autodock_vina"
    return [preferred, fallback]


def _write_temp_file(directory: str, filename: str, content: str) -> str:
    path = Path(directory) / filename
    path.write_text(content, encoding="utf-8")
    return str(path)


def _parse_vina_pdbqt_poses(pdbqt_text: str, target_name: str) -> list[dict[str, Any]]:
    poses: list[dict[str, Any]] = []
    current_model: int | None = None
    for raw_line in pdbqt_text.splitlines():
        line = raw_line.strip()
        if line.startswith("MODEL"):
            parts = line.split()
            current_model = _coerce_int(parts[1] if len(parts) > 1 else None)
            continue
        if not line.startswith("REMARK VINA RESULT:"):
            continue
        tokens = line.replace("REMARK VINA RESULT:", "").split()
        score = _coerce_float(tokens[0] if tokens else None)
        if score is None:
            continue
        pose = {
            "target": target_name,
            "score": round(score, 4),
            "score_unit": "kcal/mol",
            "pose_rank": current_model or len(poses) + 1,
        }
        if len(tokens) >= 2:
            pose["rmsd_lb"] = _coerce_float(tokens[1])
        if len(tokens) >= 3:
            pose["rmsd_ub"] = _coerce_float(tokens[2])
        poses.append(pose)
    return poses


def _parse_swissdock_scores(result_text: str, target_name: str) -> list[dict[str, Any]]:
    poses: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for raw_line in result_text.splitlines():
        line = raw_line.strip()
        if line.startswith("REMARK FILE_NAME"):
            if current:
                poses.append(current)
            current = {
                "target": target_name,
                "pose_rank": len(poses) + 1,
                "score_unit": "score",
            }
            continue
        if not line.startswith("REMARK"):
            continue
        if "MEMBER_SCORE" in line:
            score = _coerce_float(line.split(":")[-1].strip())
            if score is not None:
                current["raw_member_score"] = round(score, 4)
                current.setdefault("score", round(score, 4))
        elif "SP-dG" in line:
            score = _coerce_float(line.split(":")[-1].strip())
            if score is not None:
                current["score"] = round(score, 4)
                current["score_unit"] = "kcal/mol"
                current["sp_dg"] = round(score, 4)
        elif "CLUSTER_NUM" in line:
            cluster_num = _coerce_int(line.split(":")[-1].strip())
            if cluster_num is not None:
                current["cluster_num"] = cluster_num
        elif "CLUSTER_MEMBER" in line:
            cluster_member = _coerce_int(line.split(":")[-1].strip())
            if cluster_member is not None:
                current["cluster_member"] = cluster_member
    if current:
        poses.append(current)
    return [pose for pose in poses if isinstance(pose.get("score"), (int, float))]


def _extract_session_number(response_text: str) -> str | None:
    match = re.search(r"Session number:\s*(\d+)", response_text, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    match = re.search(r"Using session number:\s*(\d+)", response_text, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _prepare_ligand_pdbqt(docking_preparation: dict[str, Any]) -> tuple[str | None, list[str]]:
    ligand_formats = docking_preparation.get("ligand_formats", {})
    if isinstance(ligand_formats, dict):
        existing = ligand_formats.get("pdbqt_block")
        if isinstance(existing, str) and existing.strip():
            return existing, []

    rdkit = _load_rdkit()
    meeko = _load_meeko()
    if rdkit is None or meeko is None:
        missing = []
        if rdkit is None:
            missing.append("RDKit")
        if meeko is None:
            missing.append("Meeko")
        return None, [f"Unable to prepare ligand PDBQT because {' and '.join(missing)} is not installed."]

    chem = rdkit["Chem"]
    mol_block = ligand_formats.get("mol_block") if isinstance(ligand_formats, dict) else None
    if not isinstance(mol_block, str) or not mol_block.strip():
        return None, ["Ligand preparation did not produce a Mol block for AutoDock Vina."]

    mol = chem.MolFromMolBlock(mol_block, removeHs=False)
    if mol is None:
        return None, ["RDKit could not reconstruct the prepared ligand Mol block."]

    try:
        preparator = meeko["MoleculePreparation"]()
        setups = preparator.prepare(mol) if hasattr(preparator, "prepare") else preparator(mol)
        if hasattr(preparator, "write_pdbqt_string"):
            pdbqt = preparator.write_pdbqt_string()
            return (pdbqt, []) if isinstance(pdbqt, str) and pdbqt.strip() else (None, ["Meeko returned an empty ligand PDBQT string."])

        writer = meeko.get("PDBQTWriterLegacy")
        if writer is None:
            return None, ["Meeko does not expose a PDBQT writer in this environment."]
        setup = setups[0] if isinstance(setups, list) and setups else setups
        payload = writer.write_string(setup)
        if isinstance(payload, tuple):
            pdbqt_text = payload[0] if payload else None
            is_ok = bool(payload[1]) if len(payload) > 1 else bool(pdbqt_text)
            error_message = payload[2] if len(payload) > 2 else None
            if is_ok and isinstance(pdbqt_text, str) and pdbqt_text.strip():
                return pdbqt_text, []
            return None, [str(error_message or "Meeko could not write ligand PDBQT.")]
        if isinstance(payload, str) and payload.strip():
            return payload, []
    except Exception as exc:
        return None, [f"Meeko ligand preparation failed: {type(exc).__name__}: {exc}"]

    return None, ["Meeko could not prepare a ligand PDBQT string."]


def _resolve_target_artifact(
    directory: str,
    target_payload: dict[str, Any],
    path_keys: tuple[str, ...],
    block_keys: tuple[str, ...],
    filename: str,
) -> str | None:
    for key in path_keys:
        value = target_payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for key in block_keys:
        value = target_payload.get(key)
        if isinstance(value, str) and value.strip():
            return _write_temp_file(directory, filename, value)
    return None


def _find_vina_binary(engine_config: dict[str, Any], target_payload: dict[str, Any]) -> str | None:
    candidates = [
        target_payload.get("vina_binary"),
        engine_config.get("binary"),
        os.getenv("AUTODOCK_VINA_BINARY"),
        shutil.which("vina"),
        shutil.which("vina.exe"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return None


def _run_autodock_vina(
    docking_preparation: dict[str, Any],
    target_payload: dict[str, Any],
    engine_config: dict[str, Any],
) -> dict[str, Any]:
    target_name = (
        target_payload.get("name")
        or target_payload.get("pdb_id")
        or target_payload.get("target")
        or "target"
    )
    result = {
        "engine": "autodock_vina",
        "status": "skipped",
        "target": target_name,
        "warnings": [],
        "docking_scores": [],
        "raw": {},
    }

    if not _coerce_bool(engine_config.get("enabled", True), default=True):
        result["status"] = "disabled"
        result["warnings"].append("AutoDock Vina is disabled by configuration.")
        return result

    box_center = _normalize_vector3(target_payload.get("box_center") or target_payload.get("search_center"))
    box_size = _normalize_vector3(target_payload.get("box_size") or target_payload.get("search_size"))
    if box_center is None or box_size is None:
        result["status"] = "invalid_target"
        result["warnings"].append(
            "AutoDock Vina requires target box_center and box_size with x/y/z coordinates."
        )
        return result

    vina_binary = _find_vina_binary(engine_config, target_payload)
    if not vina_binary:
        result["status"] = "not_available"
        result["warnings"].append(
            "AutoDock Vina executable was not found. Set AUTODOCK_VINA_BINARY or add vina to PATH."
        )
        return result

    ligand_pdbqt, ligand_warnings = _prepare_ligand_pdbqt(docking_preparation)
    result["warnings"].extend(ligand_warnings)
    if not ligand_pdbqt:
        result["status"] = "not_ready"
        return result

    with tempfile.TemporaryDirectory(prefix="drugtox-vina-") as workdir:
        receptor_path = _resolve_target_artifact(
            workdir,
            target_payload,
            ("receptor_pdbqt_path", "target_pdbqt_path", "pdbqt_path"),
            ("receptor_pdbqt_block", "target_pdbqt_block", "pdbqt_block"),
            "receptor.pdbqt",
        )
        if receptor_path is None:
            result["status"] = "invalid_target"
            result["warnings"].append(
                "AutoDock Vina requires a receptor PDBQT file or PDBQT block."
            )
            return result

        ligand_path = _write_temp_file(workdir, "ligand.pdbqt", ligand_pdbqt)
        output_path = str(Path(workdir) / "vina_out.pdbqt")

        command = [
            vina_binary,
            "--ligand", ligand_path,
            "--receptor", receptor_path,
            "--center_x", str(box_center[0]),
            "--center_y", str(box_center[1]),
            "--center_z", str(box_center[2]),
            "--size_x", str(box_size[0]),
            "--size_y", str(box_size[1]),
            "--size_z", str(box_size[2]),
            "--out", output_path,
            "--exhaustiveness", str(_coerce_int(target_payload.get("exhaustiveness") or engine_config.get("exhaustiveness")) or 8),
            "--num_modes", str(_coerce_int(target_payload.get("num_modes") or engine_config.get("num_modes")) or 9),
            "--energy_range", str(_coerce_int(target_payload.get("energy_range") or engine_config.get("energy_range")) or 3),
        ]
        cpu_count = _coerce_int(target_payload.get("cpu") or engine_config.get("cpu"))
        if cpu_count is not None and cpu_count > 0:
            command.extend(["--cpu", str(cpu_count)])
        seed = _coerce_int(target_payload.get("seed") or engine_config.get("seed"))
        if seed is not None:
            command.extend(["--seed", str(seed)])

        timeout_seconds = _coerce_int(
            target_payload.get("timeout_seconds") or engine_config.get("timeout_seconds")
        ) or 180

        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            result["status"] = "timeout"
            result["warnings"].append(
                f"AutoDock Vina exceeded the timeout of {timeout_seconds} seconds."
            )
            return result
        except OSError as exc:
            result["status"] = "error"
            result["warnings"].append(f"AutoDock Vina failed to start: {exc}")
            return result

        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        result["raw"] = {
            "return_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
        }
        if completed.returncode != 0:
            result["status"] = "error"
            result["warnings"].append(
                f"AutoDock Vina exited with code {completed.returncode}."
            )
            if stderr.strip():
                result["warnings"].append(stderr.strip())
            return result

        if not Path(output_path).exists():
            result["status"] = "error"
            result["warnings"].append("AutoDock Vina completed without producing vina_out.pdbqt.")
            return result

        poses = _parse_vina_pdbqt_poses(Path(output_path).read_text(encoding="utf-8"), target_name)
        result["docking_scores"] = poses
        result["status"] = "completed" if poses else "completed_no_scores"
        if not poses:
            result["warnings"].append(
                "AutoDock Vina completed, but no REMARK VINA RESULT poses were parsed."
            )
        return result


def _run_swissdock(
    smiles: str,
    target_payload: dict[str, Any],
    engine_config: dict[str, Any],
) -> dict[str, Any]:
    target_name = (
        target_payload.get("name")
        or target_payload.get("pdb_id")
        or target_payload.get("target")
        or "target"
    )
    result = {
        "engine": "swissdock",
        "status": "skipped",
        "target": target_name,
        "warnings": [],
        "docking_scores": [],
        "raw": {},
    }

    if not _coerce_bool(engine_config.get("enabled", True), default=True):
        result["status"] = "disabled"
        result["warnings"].append("SwissDock is disabled by configuration.")
        return result

    allow_remote = _coerce_bool(
        target_payload.get("allow_remote_submission")
        if "allow_remote_submission" in target_payload
        else engine_config.get("allow_remote_submission", False),
        default=False,
    )
    if not allow_remote:
        result["status"] = "disabled"
        result["warnings"].append(
            "SwissDock remote submission is disabled. Set allow_remote_submission to enable it."
        )
        return result

    requests = _load_requests()
    if requests is None:
        result["status"] = "not_available"
        result["warnings"].append("SwissDock integration requires the requests package.")
        return result

    box_center = _normalize_vector3(target_payload.get("box_center") or target_payload.get("search_center"))
    box_size = _normalize_vector3(target_payload.get("box_size") or target_payload.get("search_size"))
    if box_center is None or box_size is None:
        result["status"] = "invalid_target"
        result["warnings"].append(
            "SwissDock requires target box_center and box_size with x/y/z coordinates."
        )
        return result

    base_url = str(
        target_payload.get("swissdock_base_url")
        or engine_config.get("base_url")
        or os.getenv("SWISSDOCK_BASE_URL")
        or "https://swissdock.ch:8443"
    ).rstrip("/")
    method = str(
        target_payload.get("swissdock_method")
        or engine_config.get("method")
        or "AC"
    ).strip().upper()
    if method != "AC":
        result["status"] = "not_supported"
        result["warnings"].append(
            "This SwissDock adapter currently supports the AC workflow via SMILES submission."
        )
        return result

    timeout_seconds = _coerce_int(
        target_payload.get("timeout_seconds") or engine_config.get("timeout_seconds")
    ) or 600
    poll_interval = _coerce_int(
        target_payload.get("poll_interval_seconds") or engine_config.get("poll_interval_seconds")
    ) or 10

    with tempfile.TemporaryDirectory(prefix="drugtox-swissdock-") as workdir:
        target_path = _resolve_target_artifact(
            workdir,
            target_payload,
            ("target_pdb_path", "receptor_pdb_path", "pdb_path"),
            ("target_pdb_block", "receptor_pdb_block", "pdb_block"),
            "target.pdb",
        )
        if target_path is None:
            result["status"] = "invalid_target"
            result["warnings"].append(
                "SwissDock requires a target PDB file or PDB block."
            )
            return result

        try:
            ligand_response = requests.get(
                f"{base_url}/preplig",
                params={"mySMILES": smiles},
                timeout=60,
            )
            ligand_response.raise_for_status()
            session_number = _extract_session_number(ligand_response.text)
            if not session_number:
                result["status"] = "error"
                result["warnings"].append("SwissDock did not return a session number for the ligand.")
                result["raw"]["preplig"] = ligand_response.text
                return result

            with open(target_path, "rb") as handle:
                target_response = requests.post(
                    f"{base_url}/preptarget",
                    params={"sessionNumber": session_number},
                    files={"myTarget": handle},
                    timeout=120,
                )
            target_response.raise_for_status()

            params = {
                "sessionNumber": session_number,
                "exhaust": str(
                    target_payload.get("exhaustiveness")
                    or engine_config.get("exhaustiveness")
                    or 90
                ),
                "cavity": str(
                    target_payload.get("cavity_prioritization")
                    or engine_config.get("cavity_prioritization")
                    or 70
                ),
                "ric": str(target_payload.get("ric") or engine_config.get("ric") or 1),
                "boxCenter": "_".join(str(value) for value in box_center),
                "boxSize": "_".join(str(value) for value in box_size),
            }
            if isinstance(target_payload.get("job_name"), str) and target_payload["job_name"].strip():
                params["name"] = target_payload["job_name"].strip()

            parameter_response = requests.get(
                f"{base_url}/setparameters",
                params=params,
                timeout=60,
            )
            parameter_response.raise_for_status()
            if "Your session can be submitted" not in parameter_response.text:
                result["status"] = "invalid_parameters"
                result["warnings"].append(
                    "SwissDock rejected the session parameters or estimated an unsupported runtime."
                )
                result["raw"]["setparameters"] = parameter_response.text
                return result

            start_response = requests.get(
                f"{base_url}/startdock",
                params={"sessionNumber": session_number},
                timeout=60,
            )
            start_response.raise_for_status()
            result["raw"]["session_number"] = session_number

            deadline = time.time() + timeout_seconds
            latest_status = ""
            while time.time() < deadline:
                status_response = requests.get(
                    f"{base_url}/checkstatus",
                    params={"sessionNumber": session_number},
                    timeout=60,
                )
                status_response.raise_for_status()
                latest_status = status_response.text
                if "Calculation is finished" in latest_status:
                    retrieve_response = requests.get(
                        f"{base_url}/retrievesession",
                        params={"sessionNumber": session_number},
                        timeout=120,
                    )
                    retrieve_response.raise_for_status()
                    with tarfile.open(fileobj=io.BytesIO(retrieve_response.content), mode="r:gz") as archive:
                        member_names = archive.getnames()
                        dock4 = next((name for name in member_names if name.endswith("result.dock4")), None)
                        vina_out = next((name for name in member_names if name.endswith("vina_out.pdbqt")), None)
                        if dock4:
                            extracted = archive.extractfile(dock4)
                            dock4_text = extracted.read().decode("utf-8", errors="replace") if extracted else ""
                            result["docking_scores"] = _parse_swissdock_scores(dock4_text, target_name)
                            result["raw"]["result_file"] = dock4
                        elif vina_out:
                            extracted = archive.extractfile(vina_out)
                            vina_text = extracted.read().decode("utf-8", errors="replace") if extracted else ""
                            result["docking_scores"] = _parse_vina_pdbqt_poses(vina_text, target_name)
                            result["raw"]["result_file"] = vina_out
                        result["raw"]["archive_members"] = member_names
                    result["status"] = "completed"
                    if not result["docking_scores"]:
                        result["warnings"].append(
                            "SwissDock completed, but no docking scores were parsed from the result archive."
                        )
                    return result
                if "error" in latest_status.lower():
                    result["status"] = "error"
                    result["warnings"].append("SwissDock reported an error while processing the job.")
                    result["raw"]["checkstatus"] = latest_status
                    return result
                time.sleep(poll_interval)

            result["status"] = "timeout"
            result["warnings"].append(
                f"SwissDock did not finish within {timeout_seconds} seconds."
            )
            result["raw"]["last_status"] = latest_status
            return result
        except Exception as exc:
            result["status"] = "error"
            result["warnings"].append(f"SwissDock request failed: {type(exc).__name__}: {exc}")
            return result


def run_docking_workflow(
    smiles: str,
    docking_preparation: dict[str, Any],
    target_protein: Any,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run molecular docking with the first available engine.

    Integration policy:
    - Prefer local AutoDock Vina when its executable and receptor assets exist.
    - Fall back to SwissDock when remote submission is explicitly enabled.
    - Never raise to the caller; return a structured degraded result instead.
    """
    target_payload = _normalize_target_payload(target_protein)
    docking_result = {
        "status": "skipped",
        "docking_ready": docking_preparation.get("docking_ready", False),
        "target_protein": target_protein,
        "ligand_formats": docking_preparation.get("ligand_formats", {}),
        "warnings": list(docking_preparation.get("warnings", [])),
        "docking_scores": [],
        "engine": None,
        "raw": {"tool_results": []},
    }

    if not target_payload:
        docking_result["warnings"].append(
            "Docking target was not provided; docking execution skipped."
        )
        return docking_result

    if not docking_preparation.get("docking_ready", False):
        docking_result["warnings"].append(
            "Ligand is not ready for docking preparation."
        )
        return docking_result

    docking_config = _get_structure_docking_config(config)
    final_candidate: dict[str, Any] | None = None

    for engine_name in _resolve_engine_order(target_payload, docking_config):
        engine_config = _get_engine_config(docking_config, engine_name)
        if engine_name == "autodock_vina":
            candidate = _run_autodock_vina(docking_preparation, target_payload, engine_config)
        else:
            candidate = _run_swissdock(smiles, target_payload, engine_config)

        docking_result["raw"]["tool_results"].append(candidate)
        docking_result["warnings"].extend(candidate.get("warnings", []))
        if final_candidate is None:
            final_candidate = candidate
        if candidate.get("status") == "completed":
            final_candidate = candidate
            break

    if final_candidate is None:
        docking_result["status"] = "not_available"
        docking_result["warnings"].append("No docking engines were configured.")
        return docking_result

    docking_result["status"] = final_candidate.get("status", "skipped")
    docking_result["engine"] = final_candidate.get("engine")
    docking_result["docking_scores"] = list(final_candidate.get("docking_scores", []))
    return docking_result


def get_rdkit_features(smiles):
    """
    Computes basic RDKit properties and descriptors.
    """
    stripped = smiles.strip()
    rdkit = _load_rdkit()
    if rdkit is None:
        return {
            "input_smiles": stripped,
            "canonical_smiles": stripped,
            "valid": bool(stripped) and _is_smiles_balanced(stripped),
            "toolkit": "fallback",
            "rdkit_available": False,
            "descriptors": _fallback_smiles_summary(stripped),
            "warnings": [
                "RDKit is not installed; returning heuristic structure summary only."
            ],
        }

    chem = rdkit["Chem"]
    descriptors = rdkit["Descriptors"]
    rd_mol_descriptors = rdkit["rdMolDescriptors"]
    mol = chem.MolFromSmiles(stripped)
    if mol is None:
        return {
            "input_smiles": stripped,
            "canonical_smiles": None,
            "valid": False,
            "toolkit": "rdkit",
            "rdkit_available": True,
            "descriptors": {},
            "warnings": ["RDKit failed to parse the input SMILES."],
        }

    canonical_smiles = chem.MolToSmiles(mol)
    descriptor_map = {
        "molecular_weight": round(descriptors.MolWt(mol), 4),
        "logp": round(descriptors.MolLogP(mol), 4),
        "tpsa": round(rd_mol_descriptors.CalcTPSA(mol), 4),
        "hbond_acceptors": int(rd_mol_descriptors.CalcNumHBA(mol)),
        "hbond_donors": int(rd_mol_descriptors.CalcNumHBD(mol)),
        "rotatable_bonds": int(rd_mol_descriptors.CalcNumRotatableBonds(mol)),
        "ring_count": int(rd_mol_descriptors.CalcNumRings(mol)),
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "fraction_csp3": round(rd_mol_descriptors.CalcFractionCSP3(mol), 4),
        "formal_charge": int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
        "exact_molecular_weight": round(rd_mol_descriptors.CalcExactMolWt(mol), 4),
        "molecular_formula": rd_mol_descriptors.CalcMolFormula(mol),
    }
    return {
        "input_smiles": stripped,
        "canonical_smiles": canonical_smiles,
        "valid": True,
        "toolkit": "rdkit",
        "rdkit_available": True,
        "descriptors": descriptor_map,
        "warnings": [],
    }


def match_smarts_patterns(smiles, patterns=None):
    """
    Checks for the presence of specific structural alerts using SMARTS.
    """
    stripped = smiles.strip()
    pattern_map = patterns or DEFAULT_SMARTS_PATTERNS
    rdkit = _load_rdkit()

    if isinstance(pattern_map, list):
        pattern_map = {
            f"pattern_{index + 1}": value for index, value in enumerate(pattern_map)
        }

    if rdkit is None:
        fallback_results = []
        for name, smarts in pattern_map.items():
            fallback_results.append(
                {
                    "name": name,
                    "smarts": smarts,
                    "matched": False,
                    "match_count": 0,
                    "match_atom_indices": [],
                    "source": "fallback",
                    "warning": "RDKit is required for reliable SMARTS matching.",
                }
            )
        return fallback_results

    chem = rdkit["Chem"]
    mol = chem.MolFromSmiles(stripped)
    if mol is None:
        return [
            {
                "name": name,
                "smarts": smarts,
                "matched": False,
                "match_count": 0,
                "match_atom_indices": [],
                "source": "rdkit",
                "warning": "Input SMILES could not be parsed.",
            }
            for name, smarts in pattern_map.items()
        ]

    results = []
    for name, smarts in pattern_map.items():
        query = chem.MolFromSmarts(smarts)
        if query is None:
            results.append(
                {
                    "name": name,
                    "smarts": smarts,
                    "matched": False,
                    "match_count": 0,
                    "match_atom_indices": [],
                    "source": "rdkit",
                    "warning": "Invalid SMARTS pattern.",
                }
            )
            continue

        matches = mol.GetSubstructMatches(query)
        results.append(
            {
                "name": name,
                "smarts": smarts,
                "matched": bool(matches),
                "match_count": len(matches),
                "match_atom_indices": [list(match) for match in matches],
                "source": "rdkit",
            }
        )
    return results


def run_simg_analysis(smiles):
    """
    Calls the persistent localhost SIMG* worker without blocking the report on
    any adapter, network, model, or contract failure.
    """
    from simg_worker.contract import empty_result
    from tools.simg_client import get_simg_client

    stripped = str(smiles or "").strip()
    try:
        return get_simg_client().analyze(stripped)
    except Exception as exc:
        return empty_result(
            stripped,
            "error",
            warnings=[
                f"SIMG* adapter failed unexpectedly ({type(exc).__name__}: {exc}); "
                "the toxicity report will continue without it."
            ],
            errors=[
                {
                    "code": "adapter_failed",
                    "message": f"{type(exc).__name__}: {exc}",
                    "stage": "host_adapter",
                }
            ],
        )


def prepare_ligand_for_docking(smiles):
    """
    Generates 3D coordinates and prepares ligand files for docking.
    """
    stripped = smiles.strip()
    features = get_rdkit_features(stripped)
    rdkit = _load_rdkit()
    if rdkit is None:
        return {
            "input_smiles": stripped,
            "canonical_smiles": features.get("canonical_smiles", stripped),
            "status": "rdkit_missing",
            "docking_ready": False,
            "ligand_formats": {},
            "three_d_generated": False,
            "warnings": [
                "RDKit is not installed; unable to generate 3D coordinates or ligand files."
            ],
        }

    chem = rdkit["Chem"]
    all_chem = rdkit["AllChem"]
    mol = chem.MolFromSmiles(stripped)
    if mol is None:
        return {
            "input_smiles": stripped,
            "canonical_smiles": None,
            "status": "invalid_smiles",
            "docking_ready": False,
            "ligand_formats": {},
            "three_d_generated": False,
            "warnings": ["Input SMILES could not be parsed by RDKit."],
        }

    mol = chem.AddHs(mol)
    params = all_chem.ETKDGv3()
    params.pruneRmsThresh = 0.5
    conformer_ids = list(
        all_chem.EmbedMultipleConfs(
            mol,
            numConfs=200,
            params=params,
        )
    )
    if not conformer_ids:
        return {
            "input_smiles": stripped,
            "canonical_smiles": chem.MolToSmiles(chem.RemoveHs(mol)),
            "status": "embedding_failed",
            "docking_ready": False,
            "ligand_formats": {},
            "three_d_generated": False,
            "warnings": ["RDKit failed to generate a 3D conformer for this ligand."],
        }

    mmff_props = all_chem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if mmff_props is None:
        return {
            "input_smiles": stripped,
            "canonical_smiles": chem.MolToSmiles(chem.RemoveHs(mol)),
            "status": "mmff_parameterization_failed",
            "docking_ready": False,
            "ligand_formats": {},
            "three_d_generated": True,
            "warnings": [
                "MMFF parameterization failed: could not assign force field parameters to this molecule."
            ],
        }

    energies: dict[int, float] = {}
    for conformer_id in conformer_ids:
        ff = all_chem.MMFFGetMoleculeForceField(mol, mmff_props, confId=int(conformer_id))
        if ff is None:
            continue
        ff.Minimize(maxIts=200)
        energies[int(conformer_id)] = float(ff.CalcEnergy())

    if not energies:
        return {
            "input_smiles": stripped,
            "canonical_smiles": chem.MolToSmiles(chem.RemoveHs(mol)),
            "status": "mmff_minimization_failed",
            "docking_ready": False,
            "three_d_generated": True,
            "ligand_formats": {},
            "conformers": [],
            "atom_positions": [],
            "warnings": ["MMFF force field could not be initialized for any conformer."],
        }

    sorted_confs = sorted(energies.items(), key=lambda item: item[1])
    best_energy = sorted_confs[0][1]
    energy_window = 20.0
    selected = [(cid, e) for cid, e in sorted_confs if (e - best_energy) <= energy_window]
    if len(selected) < 100 and len(sorted_confs) >= 100:
        energy_window = 50.0
        selected = [(cid, e) for cid, e in sorted_confs if (e - best_energy) <= energy_window]
    if len(selected) < 100 and len(sorted_confs) >= 100:
        energy_window = 100.0
        selected = [(cid, e) for cid, e in sorted_confs if (e - best_energy) <= energy_window]
    selected = selected[:100]

    rd_mol_align = rdkit.get("rdMolAlign")
    conformer_records = []
    for index, (conformer_id, energy) in enumerate(selected):
        record = {
            "conformer_id": int(conformer_id),
            "energy": round(float(energy), 4),
        }
        if index > 0 and rd_mol_align is not None:
            try:
                rmsd = float(
                    rd_mol_align.GetConformerRMS(
                        mol,
                        int(selected[0][0]),
                        int(conformer_id),
                        prealigned=False,
                    )
                )
                record["rmsd_to_first"] = round(rmsd, 4)
            except Exception:
                pass
        conformer_records.append(record)

    best_conformer_id = int(selected[0][0])
    conformer = mol.GetConformer(best_conformer_id)
    atom_positions = []
    for atom in mol.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        atom_positions.append(
            {
                "atom_index": atom.GetIdx(),
                "atom_symbol": atom.GetSymbol(),
                "x": round(position.x, 4),
                "y": round(position.y, 4),
                "z": round(position.z, 4),
            }
        )

    return {
        "input_smiles": stripped,
        "canonical_smiles": chem.MolToSmiles(chem.RemoveHs(mol)),
        "status": "ready",
        "docking_ready": True,
        "three_d_generated": True,
        "conformers": conformer_records,
        "energy_window_kcal": energy_window,
        "ligand_formats": {
            "mol_block": chem.MolToMolBlock(mol, confId=best_conformer_id),
            "pdb_block": chem.MolToPDBBlock(mol, confId=best_conformer_id),
        },
        "atom_positions": atom_positions,
        "warnings": [],
    }
