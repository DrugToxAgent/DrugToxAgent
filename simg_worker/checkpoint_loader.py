"""Compatibility loader for SIMG checkpoints written by Lightning 1.x."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, TypeVar

import torch


ModelT = TypeVar("ModelT", bound=torch.nn.Module)


class CheckpointError(RuntimeError):
    """A checkpoint is missing, altered, or incompatible with model code."""


def checkpoint_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_lightning_checkpoint(
    model_class: type[ModelT],
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    generated_state_keys: Iterable[str] = (),
    merged_state_keys: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[ModelT, dict[str, Any]]:
    """Instantiate from saved hyperparameters and restore an exact state dict."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise CheckpointError(f"Checkpoint not found: {checkpoint_path}")

    actual_sha256 = checkpoint_sha256(checkpoint_path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise CheckpointError(
            f"Checkpoint SHA-256 mismatch for {checkpoint_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"Could not read checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise CheckpointError(f"Checkpoint {checkpoint_path} is not a mapping")

    hyper_parameters = checkpoint.get("hyper_parameters")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(hyper_parameters, dict) or not isinstance(state_dict, dict):
        raise CheckpointError(f"Checkpoint {checkpoint_path} lacks hyper_parameters or state_dict")

    try:
        model = model_class(**hyper_parameters)
        effective_state = dict(state_dict)
        merged = _merge_identical_weights(effective_state, merged_state_keys or {})
        current_state = model.state_dict()
        missing = set(current_state) - set(effective_state)
        unexpected = set(effective_state) - set(current_state)
        allowed_generated = set(generated_state_keys)
        unsupported_missing = missing - allowed_generated
        if unsupported_missing or unexpected:
            raise RuntimeError(
                f"missing={sorted(unsupported_missing)}, unexpected={sorted(unexpected)}"
            )
        generated = sorted(missing)
        for key in generated:
            effective_state[key] = current_state[key]
        incompatible = model.load_state_dict(effective_state, strict=True)
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(
            f"Checkpoint {checkpoint_path} could not be restored strictly: {exc}"
        ) from exc

    metadata = {
        "path": str(checkpoint_path.resolve()),
        "sha256": actual_sha256,
        "pytorch_lightning_version": str(checkpoint.get("pytorch-lightning_version", "unknown")),
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "hyper_parameters": _json_value(hyper_parameters),
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "compatibility": {
            "generated_state_keys": generated,
            "merged_state_keys": merged,
        },
    }
    return model, metadata


def _merge_identical_weights(
    state_dict: dict[str, Any],
    merged_state_keys: Mapping[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    applied: dict[str, list[str]] = {}
    for target, sources in merged_state_keys.items():
        missing_sources = [source for source in sources if source not in state_dict]
        if missing_sources:
            raise CheckpointError(
                f"Cannot construct {target}; legacy keys are missing: {missing_sources}"
            )
        values = [state_dict[source] for source in sources]
        if not all(torch.equal(values[0], value) for value in values[1:]):
            raise CheckpointError(
                f"Legacy weights for {target} are not identical: {list(sources)}"
            )
        if target in state_dict:
            raise CheckpointError(f"Checkpoint contains both legacy and modern key {target}")
        for source in sources:
            state_dict.pop(source)
        state_dict[target] = values[0]
        applied[target] = list(sources)
    return applied


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)
