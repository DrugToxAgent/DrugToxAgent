import hashlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from simg_worker.checkpoint_loader import CheckpointError, load_lightning_checkpoint


class TinyModel(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.linear = torch.nn.Linear(width, 1)


class ModelWithDerivedBuffer(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.register_buffer("derived", torch.tensor([value]))


class ModelWithMergedWeight(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.lin = torch.nn.Linear(width, 1, bias=False)


def _write_checkpoint(path: Path, width: int = 3) -> tuple[TinyModel, str]:
    model = TinyModel(width)
    torch.save(
        {
            "pytorch-lightning_version": "1.6.4",
            "hyper_parameters": {"width": width},
            "state_dict": model.state_dict(),
        },
        path,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return model, digest


def test_load_lightning_checkpoint_restores_strict_state_and_metadata(tmp_path):
    path = tmp_path / "tiny.ckpt"
    original, digest = _write_checkpoint(path)

    loaded, metadata = load_lightning_checkpoint(TinyModel, path, expected_sha256=digest)

    assert metadata["sha256"] == digest
    assert metadata["pytorch_lightning_version"] == "1.6.4"
    assert metadata["hyper_parameters"] == {"width": 3}
    assert metadata["missing_keys"] == []
    assert metadata["unexpected_keys"] == []
    assert torch.equal(loaded.linear.weight, original.linear.weight)


def test_load_lightning_checkpoint_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "tiny.ckpt"
    _write_checkpoint(path)

    with pytest.raises(CheckpointError, match="SHA-256"):
        load_lightning_checkpoint(TinyModel, path, expected_sha256="0" * 64)


def test_load_lightning_checkpoint_rejects_incompatible_state(tmp_path):
    path = tmp_path / "tiny.ckpt"
    _, digest = _write_checkpoint(path, width=3)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["state_dict"].pop("linear.bias")
    torch.save(checkpoint, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(CheckpointError, match="strictly"):
        load_lightning_checkpoint(TinyModel, path, expected_sha256=digest)


def test_load_lightning_checkpoint_injects_only_allowed_derived_buffers(tmp_path):
    path = tmp_path / "derived.ckpt"
    torch.save(
        {
            "hyper_parameters": {"value": 2.5},
            "state_dict": {},
        },
        path,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    model, metadata = load_lightning_checkpoint(
        ModelWithDerivedBuffer,
        path,
        expected_sha256=digest,
        generated_state_keys={"derived"},
    )

    assert model.derived.tolist() == [2.5]
    assert metadata["compatibility"]["generated_state_keys"] == ["derived"]


def test_load_lightning_checkpoint_merges_identical_legacy_weights(tmp_path):
    path = tmp_path / "merged.ckpt"
    weight = torch.tensor([[1.0, 2.0, 3.0]])
    torch.save(
        {
            "hyper_parameters": {"width": 3},
            "state_dict": {"lin_src.weight": weight, "lin_dst.weight": weight.clone()},
        },
        path,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    model, metadata = load_lightning_checkpoint(
        ModelWithMergedWeight,
        path,
        expected_sha256=digest,
        merged_state_keys={"lin.weight": ("lin_src.weight", "lin_dst.weight")},
    )

    assert torch.equal(model.lin.weight, weight)
    assert metadata["compatibility"]["merged_state_keys"] == {
        "lin.weight": ["lin_src.weight", "lin_dst.weight"]
    }


def test_load_lightning_checkpoint_rejects_nonidentical_legacy_weights(tmp_path):
    path = tmp_path / "different.ckpt"
    torch.save(
        {
            "hyper_parameters": {"width": 2},
            "state_dict": {
                "lin_src.weight": torch.tensor([[1.0, 2.0]]),
                "lin_dst.weight": torch.tensor([[1.0, 3.0]]),
            },
        },
        path,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(CheckpointError, match="not identical"):
        load_lightning_checkpoint(
            ModelWithMergedWeight,
            path,
            expected_sha256=digest,
            merged_state_keys={"lin.weight": ("lin_src.weight", "lin_dst.weight")},
        )
