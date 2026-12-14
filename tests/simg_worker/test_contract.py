import base64
import hashlib
import json

import pytest

from simg_worker.contract import (
    CONTRACT_VERSION,
    FIGURE_IDS,
    ContractError,
    empty_result,
    validate_result,
)


_ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def figure_record(figure_id: str):
    return {
        "figure_id": figure_id,
        "title": figure_id.replace("_", " ").title(),
        "mime_type": "image/png",
        "data_base64": base64.b64encode(_ONE_PIXEL_PNG).decode("ascii"),
        "byte_length": len(_ONE_PIXEL_PNG),
        "sha256": hashlib.sha256(_ONE_PIXEL_PNG).hexdigest(),
        "width": 1,
        "height": 1,
        "plotter": "simg_reference",
    }


def full_ready_result():
    result = empty_result(
        "CCO",
        "ready",
        canonical_smiles="CCO",
        runtime={
            "worker_version": "0.1.0",
            "device": "cpu",
            "requested_device": "cpu",
            "python": "3.10.20",
            "torch": "2.11.0+cu128",
            "torch_geometric": "2.7.0",
            "pytorch_lightning": "2.5.2",
            "rdkit": "2025.3.5",
        },
        provenance={
            "repository": "https://github.com/gomesgroup/simg",
            "repository_remote": "https://github.com/gomesgroup/simg.git",
            "repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "configured_repository_commit": "8667245c122324fda44af1d4966a770b9da7d947",
            "source_verification": "git_head_clean",
            "lp_checkpoint": {"sha256": "a" * 64},
            "nbo_checkpoint": {"sha256": "b" * 64},
            "geometry_method": "ETKDGv3+MMFF94",
            "conformer_seed": 12648430,
        },
        timing={
            "chemistry_ms": 1.0,
            "inference_ms": 2.0,
            "serialization_ms": 1.0,
            "total_ms": 4.0,
        },
    )
    result["atoms"] = [
        {"atom_index": 0, "symbol": "O", "xyz": [0.0, 0.0, 0.0], "layout": [0.0, 0.0]}
    ]
    result["figures"] = [figure_record(figure_id) for figure_id in FIGURE_IDS]
    return result


@pytest.mark.parametrize(
    "status",
    ["ready", "error", "timeout", "unsupported", "unavailable"],
)
def test_empty_result_has_stable_json_shape(status):
    result = empty_result(
        "CCO",
        status,
        canonical_smiles="CCO" if status == "ready" else None,
        warnings=["test warning"],
    )

    assert result["contract_version"] == CONTRACT_VERSION
    assert result["status"] == status
    assert result["input_smiles"] == "CCO"
    assert result["warnings"] == ["test warning"]
    for field in (
        "atoms",
        "connectivity",
        "figures",
        "errors",
    ):
        assert result[field] == []
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    if status == "ready":
        with pytest.raises(ContractError, match="ready"):
            validate_result(result)
    else:
        validate_result(result)


def test_validate_result_rejects_unknown_status():
    result = empty_result("CCO", "error")
    result["status"] = "not_configured"

    with pytest.raises(ContractError, match="status"):
        validate_result(result)


def test_validate_result_accepts_full_ready_result():
    result = full_ready_result()

    validate_result(result)


def test_validate_result_allows_ready_result_when_reference_plotting_degraded():
    result = full_ready_result()
    result["figures"] = []
    result["warnings"].append("SIMG reference figure generation failed: plotting unavailable")

    validate_result(result)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mime_type", "image/jpeg", "mime_type"),
        ("byte_length", 12, "byte_length"),
        ("sha256", "0" * 64, "sha256"),
        ("width", 2, "dimensions"),
        ("height", 2, "dimensions"),
        ("data_base64", "not base64", "base64"),
    ],
)
def test_validate_result_rejects_invalid_reference_figure(field, value, message):
    result = full_ready_result()
    result["figures"][0][field] = value

    with pytest.raises(ContractError, match=message):
        validate_result(result)


def test_validate_result_rejects_reference_figures_out_of_order():
    result = full_ready_result()
    result["figures"][0], result["figures"][1] = (
        result["figures"][1],
        result["figures"][0],
    )

    with pytest.raises(ContractError, match="canonical order"):
        validate_result(result)


def test_validate_result_allows_ordered_partial_reference_figures():
    result = full_ready_result()
    result["figures"] = [result["figures"][0], result["figures"][2]]
    result["warnings"].append("SIMG reference figure generation was partial")

    validate_result(result)


def test_validate_result_rejects_figures_on_non_ready_result():
    result = empty_result("CCO", "error")
    result["figures"] = [figure_record(FIGURE_IDS[0])]

    with pytest.raises(ContractError, match="non-ready"):
        validate_result(result)


def test_validate_result_rejects_invalid_atom_coordinates():
    result = full_ready_result()
    result["atoms"][0]["xyz"] = [0.0, float("nan"), 0.0]

    with pytest.raises(ContractError, match="atom 0 xyz"):
        validate_result(result)


def test_validate_result_rejects_unknown_connectivity_atom():
    result = full_ready_result()
    result["connectivity"] = [
        {
            "source_atom": 0,
            "target_atom": 99,
            "order": 1,
        }
    ]

    with pytest.raises(ContractError, match="connectivity"):
        validate_result(result)


def test_validate_result_requires_ready_audit_metadata():
    result = full_ready_result()
    del result["provenance"]["nbo_checkpoint"]

    with pytest.raises(ContractError, match="nbo_checkpoint"):
        validate_result(result)


def test_validate_result_rejects_non_json_values():
    result = empty_result("CCO", "error")
    result["runtime"] = {"opaque": object()}

    with pytest.raises(ContractError, match="JSON"):
        validate_result(result)
