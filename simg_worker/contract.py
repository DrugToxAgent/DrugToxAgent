"""JSON-only response contract shared by the SIMG* worker and adapter.

The contract intentionally carries only the three canonical SIMG*
reference figures plus audit metadata.  The interactive node/interaction
views were removed, so no node, edge, or layout data is serialized.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
from typing import Any, Iterable


CONTRACT_VERSION = "1.0.0"
STATUS_VALUES = frozenset({"ready", "error", "timeout", "unsupported", "unavailable"})
FIGURE_IDS = (
    "interaction_matrix",
    "atomic_charge_graph",
    "element_simg_graph",
)
MAX_FIGURE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_FIGURE_BYTES = 50 * 1024 * 1024

REQUIRED_FIELDS = frozenset(
    {
        "contract_version",
        "status",
        "input_smiles",
        "canonical_smiles",
        "atoms",
        "connectivity",
        "runtime",
        "provenance",
        "warnings",
        "errors",
        "timing",
        "figures",
    }
)


class ContractError(ValueError):
    """Raised when a worker response violates the public JSON contract."""


def empty_result(
    input_smiles: str,
    status: str,
    *,
    canonical_smiles: str | None = None,
    warnings: Iterable[str] | None = None,
    errors: Iterable[dict[str, Any] | str] | None = None,
    runtime: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    timing: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a complete response, including for degraded worker states."""
    if status not in STATUS_VALUES:
        raise ContractError(f"Unsupported SIMG status: {status}")

    return {
        "contract_version": CONTRACT_VERSION,
        "status": status,
        "input_smiles": str(input_smiles or "").strip(),
        "canonical_smiles": canonical_smiles,
        "atoms": [],
        "connectivity": [],
        "figures": [],
        "runtime": dict(runtime or {}),
        "provenance": dict(provenance or {}),
        "warnings": [str(item) for item in warnings or []],
        "errors": [_normalise_error(item) for item in errors or []],
        "timing": dict(timing or {}),
    }


def validate_result(result: dict[str, Any]) -> None:
    """Validate shape, JSON purity, and the reference figure audit."""
    if not isinstance(result, dict):
        raise ContractError("SIMG response must be an object")
    missing = REQUIRED_FIELDS - result.keys()
    if missing:
        raise ContractError(f"Missing SIMG contract fields: {sorted(missing)}")
    if result.get("contract_version") != CONTRACT_VERSION:
        raise ContractError("Unsupported SIMG contract_version")
    if result.get("status") not in STATUS_VALUES:
        raise ContractError(f"Invalid SIMG status: {result.get('status')}")
    if not isinstance(result.get("input_smiles"), str):
        raise ContractError("SIMG input_smiles must be a string")
    if result.get("canonical_smiles") is not None and not isinstance(
        result.get("canonical_smiles"), str
    ):
        raise ContractError("SIMG canonical_smiles must be a string or null")

    for field in ("atoms", "connectivity", "warnings", "errors"):
        if not isinstance(result.get(field), list):
            raise ContractError(f"SIMG {field} must be a list")
    for field in ("runtime", "provenance", "timing"):
        if not isinstance(result.get(field), dict):
            raise ContractError(f"SIMG {field} must be an object")

    figures = result.get("figures", [])
    if not isinstance(figures, list):
        raise ContractError("SIMG figures must be a list")
    _validate_figures(figures, result["status"])

    atoms = result["atoms"]
    atom_indexes: list[int] = []
    atom_symbols: dict[int, str] = {}
    for atom in atoms:
        if not isinstance(atom, dict):
            raise ContractError("Every SIMG atom must be an object")
        atom_index = atom.get("atom_index")
        if not isinstance(atom_index, int) or isinstance(atom_index, bool) or atom_index < 0:
            raise ContractError("Every SIMG atom_index must be a non-negative integer")
        symbol = atom.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            raise ContractError(f"SIMG atom {atom_index} requires a non-empty symbol")
        _require_finite_sequence(atom.get("xyz"), 3, f"atom {atom_index} xyz")
        _require_finite_sequence(atom.get("layout"), 2, f"atom {atom_index} layout")
        atom_indexes.append(atom_index)
        atom_symbols[atom_index] = symbol
    if atom_indexes != list(range(len(atoms))):
        raise ContractError("SIMG atom_index values must be unique and contiguous from zero")

    if result["status"] == "ready":
        if not result["atoms"] or not isinstance(result.get("canonical_smiles"), str):
            raise ContractError("A ready SIMG result requires canonical_smiles and atoms")
        _validate_ready_audit(result)

    connectivity_pairs: set[tuple[int, int]] = set()
    for connection in result["connectivity"]:
        if not isinstance(connection, dict):
            raise ContractError("Every SIMG connectivity record must be an object")
        source_atom = connection.get("source_atom")
        target_atom = connection.get("target_atom")
        if (
            not isinstance(source_atom, int)
            or isinstance(source_atom, bool)
            or not isinstance(target_atom, int)
            or isinstance(target_atom, bool)
            or source_atom not in atom_symbols
            or target_atom not in atom_symbols
            or source_atom == target_atom
        ):
            raise ContractError("SIMG connectivity references an invalid atom")
        order = connection.get("order")
        if not isinstance(order, int) or isinstance(order, bool) or not 1 <= order <= 4:
            raise ContractError("SIMG connectivity order must be an integer from 1 to 4")
        pair = tuple(sorted((source_atom, target_atom)))
        if pair in connectivity_pairs:
            raise ContractError("SIMG connectivity atom pairs must be unique")
        connectivity_pairs.add(pair)

    if not all(isinstance(item, str) for item in result["warnings"]):
        raise ContractError("SIMG warnings must contain strings")
    if not all(isinstance(item, dict) for item in result["errors"]):
        raise ContractError("SIMG errors must contain objects")
    for field, value in result["timing"].items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ContractError(f"SIMG timing value {field} must be finite")

    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"SIMG response is not JSON-compatible: {exc}") from exc


def _normalise_error(item: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(item, dict):
        return {str(key): value for key, value in item.items()}
    return {"code": "simg_error", "message": str(item)}


def _validate_figures(figures: list[Any], status: str) -> None:
    if status != "ready" and figures:
        raise ContractError("A non-ready SIMG result cannot contain reference figures")

    canonical_positions = {figure_id: index for index, figure_id in enumerate(FIGURE_IDS)}
    seen: set[str] = set()
    positions: list[int] = []
    total_bytes = 0
    for figure in figures:
        if not isinstance(figure, dict):
            raise ContractError("Every SIMG reference figure must be an object")
        figure_id = figure.get("figure_id")
        if figure_id not in canonical_positions:
            raise ContractError(f"Unknown SIMG reference figure_id: {figure_id!r}")
        if figure_id in seen:
            raise ContractError(f"Duplicate SIMG reference figure_id: {figure_id}")
        seen.add(figure_id)
        positions.append(canonical_positions[figure_id])

        for field in ("title", "plotter"):
            _require_string(figure, field)
        if figure.get("mime_type") != "image/png":
            raise ContractError("SIMG reference figure mime_type must be image/png")
        encoded = figure.get("data_base64")
        if not isinstance(encoded, str) or not encoded:
            raise ContractError("SIMG reference figure data_base64 must be a non-empty string")
        if len(encoded) > (MAX_FIGURE_BYTES * 4 // 3) + 8:
            raise ContractError("SIMG reference figure exceeds the encoded size limit")
        try:
            png = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError) as exc:
            raise ContractError("SIMG reference figure contains invalid base64") from exc
        byte_length = figure.get("byte_length")
        if (
            not isinstance(byte_length, int)
            or isinstance(byte_length, bool)
            or byte_length != len(png)
            or byte_length > MAX_FIGURE_BYTES
        ):
            raise ContractError("SIMG reference figure byte_length is invalid")
        total_bytes += byte_length
        digest = figure.get("sha256")
        _require_sha256(digest, "reference figure sha256", 64)
        if not hashlib.sha256(png).hexdigest() == digest.lower():
            raise ContractError("SIMG reference figure sha256 does not match its PNG bytes")
        width, height = _png_dimensions(png)
        if figure.get("width") != width or figure.get("height") != height:
            raise ContractError("SIMG reference figure dimensions do not match its PNG bytes")

    if positions != sorted(positions):
        raise ContractError("SIMG reference figures must use canonical order")
    if total_bytes > MAX_TOTAL_FIGURE_BYTES:
        raise ContractError("SIMG reference figures exceed the total size limit")


def _png_dimensions(png: bytes) -> tuple[int, int]:
    if (
        len(png) < 24
        or png[:8] != b"\x89PNG\r\n\x1a\n"
        or png[12:16] != b"IHDR"
    ):
        raise ContractError("SIMG reference figure is not a valid PNG")
    width, height = struct.unpack(">II", png[16:24])
    if width < 1 or height < 1 or width > 10_000 or height > 10_000:
        raise ContractError("SIMG reference figure PNG dimensions are invalid")
    return width, height


def _require_string(item: dict[str, Any], field: str) -> None:
    if not isinstance(item.get(field), str) or not item[field]:
        raise ContractError(f"SIMG {field} must be a non-empty string")


def _require_finite_sequence(value: Any, length: int, label: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ContractError(f"SIMG {label} must contain {length} coordinates")
    if any(not isinstance(item, (int, float)) or not math.isfinite(item) for item in value):
        raise ContractError(f"SIMG {label} coordinates must be finite")


def _validate_ready_audit(result: dict[str, Any]) -> None:
    runtime = result["runtime"]
    for field in (
        "worker_version",
        "device",
        "requested_device",
        "python",
        "torch",
        "torch_geometric",
        "pytorch_lightning",
        "rdkit",
    ):
        _require_string(runtime, field)
    if runtime["requested_device"] not in {"auto", "cpu", "cuda"}:
        raise ContractError("SIMG runtime requested_device must be auto, cpu, or cuda")
    if runtime["device"] != "cpu" and not runtime["device"].startswith("cuda"):
        raise ContractError("SIMG runtime device must be cpu or cuda")

    provenance = result["provenance"]
    for field in ("repository", "configured_repository_commit", "source_verification"):
        _require_string(provenance, field)
    _require_sha256(provenance["configured_repository_commit"], "configured_repository_commit", 40)
    verification = provenance["source_verification"]
    if verification == "git_head_clean":
        _require_string(provenance, "repository_remote")
        _require_string(provenance, "repository_commit")
        _require_sha256(provenance["repository_commit"], "repository_commit", 40)
        if provenance["repository_commit"].lower() != provenance[
            "configured_repository_commit"
        ].lower():
            raise ContractError("SIMG verified repository_commit does not match configured commit")
    elif verification == "disabled":
        if provenance.get("repository_commit") is not None:
            raise ContractError("SIMG disabled source verification cannot claim repository_commit")
        if not any("verification is disabled" in warning.lower() for warning in result["warnings"]):
            raise ContractError("SIMG disabled source verification requires an explicit warning")
    else:
        raise ContractError("SIMG source_verification must be git_head_clean or disabled")

    for field in ("lp_checkpoint", "nbo_checkpoint"):
        checkpoint = provenance.get(field)
        if not isinstance(checkpoint, dict):
            raise ContractError(f"SIMG provenance requires {field}")
        _require_sha256(checkpoint.get("sha256"), f"{field}.sha256", 64)
    _require_string(provenance, "geometry_method")
    seed = provenance.get("conformer_seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ContractError("SIMG provenance conformer_seed must be an integer")

    for field in ("chemistry_ms", "inference_ms", "serialization_ms", "total_ms"):
        value = result["timing"].get(field)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ContractError(f"SIMG ready timing requires non-negative {field}")


def _require_sha256(value: Any, field: str, length: int) -> None:
    if (
        not isinstance(value, str)
        or len(value) != length
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise ContractError(f"SIMG {field} must be a {length}-character hexadecimal digest")
