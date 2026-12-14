import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from simg_worker.contract import validate_result
from simg_worker.runtime import RuntimeConfig, SimgRuntime


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_SIMG_REAL") != "1",
    reason="Set RUN_SIMG_REAL=1 to load the published SIMG* checkpoints.",
)


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"Set {name} to run real-checkpoint tests.", allow_module_level=True)
    return value


REFERENCE_REPO = Path(_required_env("SIMG_REPO_DIR"))
CHECKPOINT_DIR = Path(
    os.getenv("SIMG_CHECKPOINT_DIR", str(REFERENCE_REPO / "simg" / "checkpoints"))
)


@pytest.fixture(scope="module")
def cpu_runtime():
    return SimgRuntime(
        RuntimeConfig(
            source_dir=REFERENCE_REPO,
            checkpoint_dir=CHECKPOINT_DIR,
            requested_device="cpu",
            verify_source=False,
        )
    )


SUPPORTED_SMILES = {
    "acetaminophen": "CC(=O)NC1=CC=C(C=C1)O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "lidocaine": "CCN(CC)CC(=O)NC1=C(C)C=CC=C1C",
    "fostamatinib": "COc1c(F)c(Nc2ncc(F)c(Nc3ccc4c(n3)N(COP(=O)(O)O)C(=O)C(C)(C)O4)n2)c(F)c(OC)c1OC",
}


@pytest.mark.parametrize(("name", "smiles"), SUPPORTED_SMILES.items())
def test_real_cpu_inference_for_supported_molecules_is_json_and_auditable(
    cpu_runtime, name, smiles
):
    result = cpu_runtime.analyze(smiles)

    assert result["status"] == "ready", (name, result["errors"])
    assert result["runtime"]["device"] == "cpu"
    assert [figure["figure_id"] for figure in result["figures"]] == [
        "interaction_matrix",
        "atomic_charge_graph",
        "element_simg_graph",
    ]
    assert all(figure["mime_type"] == "image/png" for figure in result["figures"])
    validate_result(result)
    json.dumps(result, allow_nan=False)


def test_real_runtime_classifies_charged_salt_as_unsupported(cpu_runtime):
    result = cpu_runtime.analyze("CC(=O)[O-].[Na+]")

    assert result["status"] == "unsupported"
    assert result["errors"][0]["code"] == "multiple_components"


def test_published_checkpoint_numerical_regression_for_acetaminophen(cpu_runtime):
    result = cpu_runtime.analyze(SUPPORTED_SMILES["acetaminophen"])

    assert result["canonical_smiles"] == "CC(=O)Nc1ccc(O)cc1"
    assert len(result["atoms"]) == 20
    assert result["provenance"]["lp_checkpoint"]["sha256"] == (
        "f22b67623db176c8b168796ea5f4fd4df81884694397148af7b6e9dcb0680a64"
    )
    assert result["provenance"]["nbo_checkpoint"]["sha256"] == (
        "488b469502b6d8e7674ada0998ddaae1e6f977f4f651cf3f6cc6df0f4d31def0"
    )
    assert [figure["figure_id"] for figure in result["figures"]] == [
        "interaction_matrix",
        "atomic_charge_graph",
        "element_simg_graph",
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_real_cuda_inference_uses_gpu_and_preserves_contract():
    runtime = SimgRuntime(
        RuntimeConfig(
            source_dir=REFERENCE_REPO,
            checkpoint_dir=CHECKPOINT_DIR,
            requested_device="cuda",
            verify_source=False,
        )
    )

    result = runtime.analyze(SUPPORTED_SMILES["acetaminophen"])

    assert result["status"] == "ready", result["errors"]
    assert result["runtime"]["device"].startswith("cuda")
    assert result["runtime"]["cuda_available"] is True
    validate_result(result)
