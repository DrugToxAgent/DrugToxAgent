"""Persistent, device-aware adapter around the published SIMG* pipeline."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .checkpoint_loader import load_lightning_checkpoint
from .chemistry import ChemistryConfig, GeometryError, PreparedMolecule, UnsupportedInput, prepare_smiles
from .contract import empty_result, validate_result
from .reference_figures import build_reference_figures


UPSTREAM_REPOSITORY = "https://github.com/gomesgroup/simg"
UPSTREAM_COMMIT = "8667245c122324fda44af1d4966a770b9da7d947"
LP_CHECKPOINT_SHA256 = "F22B67623DB176C8B168796EA5F4FD4DF81884694397148AF7B6E9DCB0680A64"
NBO_CHECKPOINT_SHA256 = "488B469502B6D8E7674ADA0998DDAAE1E6F977F4F651CF3F6CC6DF0F4D31DEF0"
WORKER_VERSION = "0.1.0"


@dataclass(frozen=True)
class RuntimeConfig:
    source_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "SIMG_REPO_DIR",
                str(
                    Path.home()
                    / ".cache"
                    / "drugtoxagent-simg"
                    / "upstream-8667245c1223"
                ),
            )
        )
    )
    checkpoint_dir: Path | None = field(
        default_factory=lambda: (
            Path(value) if (value := os.getenv("SIMG_CHECKPOINT_DIR")) else None
        )
    )
    requested_device: str = field(
        default_factory=lambda: os.getenv("SIMG_DEVICE", "auto")
    )
    max_heavy_atoms: int = field(
        default_factory=lambda: int(os.getenv("SIMG_MAX_HEAVY_ATOMS", "128"))
    )
    max_atoms: int = field(
        default_factory=lambda: int(os.getenv("SIMG_MAX_ATOMS", "256"))
    )
    upstream_commit: str = UPSTREAM_COMMIT
    lp_checkpoint_sha256: str = LP_CHECKPOINT_SHA256
    nbo_checkpoint_sha256: str = NBO_CHECKPOINT_SHA256
    verify_source: bool = field(
        default_factory=lambda: os.getenv("SIMG_VERIFY_SOURCE", "1").strip().lower()
        not in {"0", "false", "no", "off"}
    )

    def resolved_checkpoint_dir(self) -> Path:
        return (
            self.checkpoint_dir
            or Path(__file__).resolve().parents[1] / ".simg-runtime" / "checkpoints"
        )


class SimgRuntime:
    """Load the two published models once and serve repeatable inference."""

    def __init__(self, config: RuntimeConfig | None = None):
        self.config = config or RuntimeConfig()
        self.started_at = time.time()
        self.startup_warnings: list[str] = []
        self.device = _select_device(self.config.requested_device, self.startup_warnings)
        self.cuda_metadata = _cuda_metadata(self.startup_warnings)
        self.source_provenance = _verify_source(self.config, self.startup_warnings)
        self._models_module = self._import_models()
        checkpoint_dir = self.config.resolved_checkpoint_dir()
        self.lp_model, self.lp_checkpoint = load_lightning_checkpoint(
            self._models_module.GNN_LP,
            checkpoint_dir / "lp_pred_model.ckpt",
            expected_sha256=self.config.lp_checkpoint_sha256,
            generated_state_keys={
                "model.layers.0.aggr_module.avg_deg_lin",
                "model.layers.0.aggr_module.avg_deg_log",
                "model.layers.2.aggr_module.avg_deg_lin",
                "model.layers.2.aggr_module.avg_deg_log",
            },
        )
        self.nbo_model, self.nbo_checkpoint = load_lightning_checkpoint(
            self._models_module.GNN,
            checkpoint_dir / "nbo_pred_model.ckpt",
            expected_sha256=self.config.nbo_checkpoint_sha256,
            merged_state_keys={
                f"model.layers.{index}.lin.weight": (
                    f"model.layers.{index}.lin_src.weight",
                    f"model.layers.{index}.lin_dst.weight",
                )
                for index in (0, 2, 4)
            },
        )
        self.lp_model.to(self.device).eval()
        self.nbo_model.to(self.device).eval()
        self._model_utils = self._import_pipeline()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model_loaded": True,
            "worker_version": WORKER_VERSION,
            "device": str(self.device),
            "requested_device": self.config.requested_device,
            **self.cuda_metadata,
            "lp_checkpoint_sha256": self.lp_checkpoint["sha256"],
            "nbo_checkpoint_sha256": self.nbo_checkpoint["sha256"],
            "repository_commit": self.source_provenance["repository_commit"],
            "source_verification": self.source_provenance["source_verification"],
            "warnings": list(self.startup_warnings),
        }

    def analyze(self, smiles: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            chemistry_started = time.perf_counter()
            prepared = prepare_smiles(
                smiles,
                ChemistryConfig(
                    max_heavy_atoms=self.config.max_heavy_atoms,
                    max_atoms=self.config.max_atoms,
                ),
            )
            chemistry_ms = _elapsed_ms(chemistry_started)

            inference_started = time.perf_counter()
            pipeline_result = self._model_utils.pipeline(
                prepared.symbols,
                np.asarray(prepared.coordinates, dtype=float),
                list(prepared.connectivity),
                use_threshold=False,
            )
            inference_ms = _elapsed_ms(inference_started)

            serialization_started = time.perf_counter()
            result = self._serialize(prepared, pipeline_result)
            result["timing"] = {
                **result.get("timing", {}),
                "chemistry_ms": chemistry_ms,
                "inference_ms": inference_ms,
                "serialization_ms": _elapsed_ms(serialization_started),
                "total_ms": _elapsed_ms(started),
            }
            validate_result(result)
            return result
        except UnsupportedInput as exc:
            return self._degraded(smiles, "unsupported", exc.code, str(exc), started)
        except GeometryError as exc:
            return self._degraded(smiles, "error", "geometry_failed", str(exc), started)
        except Exception as exc:
            return self._degraded(
                smiles,
                "error",
                "inference_failed",
                f"{type(exc).__name__}: {exc}",
                started,
            )

    def _import_models(self):
        source_dir = self.config.source_dir.resolve()
        if not (source_dir / "simg" / "models.py").is_file():
            raise RuntimeError(f"SIMG source directory is invalid: {source_dir}")
        source_text = str(source_dir)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
        return importlib.import_module("simg.models")

    def _import_pipeline(self):
        classes = (self._models_module.GNN_LP, self._models_module.GNN)
        models = (self.lp_model, self.nbo_model)
        original_descriptors: list[tuple[bool, Any]] = []
        for model_class, model in zip(classes, models):
            owned = "load_from_checkpoint" in model_class.__dict__
            original_descriptors.append((owned, model_class.__dict__.get("load_from_checkpoint")))
            setattr(
                model_class,
                "load_from_checkpoint",
                classmethod(lambda cls, *args, _model=model, **kwargs: _model),
            )
        try:
            model_utils = importlib.import_module("simg.model_utils")
        finally:
            for model_class, (owned, descriptor) in zip(classes, original_descriptors):
                if owned:
                    setattr(model_class, "load_from_checkpoint", descriptor)
                else:
                    delattr(model_class, "load_from_checkpoint")

        model_utils.lp_model = self.lp_model
        model_utils.gnn = self.nbo_model
        model_utils.predict_lps = self._predict_lps
        model_utils.make_preds_no_gt = self._make_preds_no_gt
        return model_utils

    def _predict_lps(self, molecular_graph):
        graph = molecular_graph.clone().to(self.device)
        with torch.inference_mode():
            prediction = self.lp_model(graph)
        n_lps = prediction[:, :5].argmax(dim=1).detach().cpu().tolist()
        n_conjugated = prediction[:, 5:].argmax(dim=1).detach().cpu().tolist()
        for index, (n_lp, conjugated, atom) in enumerate(
            zip(n_lps, n_conjugated, molecular_graph.symbols)
        ):
            if atom == "H" and n_lp > 0:
                n_lps[index] = 0
                n_conjugated[index] = 0
            if conjugated > n_lp:
                n_conjugated[index] = n_lp
        return n_lps, n_conjugated

    def _make_preds_no_gt(self, data, threshold=0, use_threshold=True):
        graph = data.clone().to(self.device)
        node_count = len(graph.x)
        indexes = torch.arange(node_count, device=self.device)
        all_pairs = torch.stack(
            (indexes.repeat_interleave(node_count), indexes.repeat(node_count)),
            dim=0,
        )
        with torch.inference_mode():
            link, a2b, node, interaction, _, _ = self.nbo_model.forward(
                graph.x,
                graph.edge_index,
                graph.edge_attr,
                graph.interaction_edge_index,
                all_pairs,
                graph.xyz_data,
                graph.vector_data,
                graph.a2b_index,
            )

        matrix = torch.sigmoid(link.reshape((node_count, node_count))).detach().cpu().numpy()
        n_atoms = int(graph.is_atom.sum().item())
        matrix = matrix[n_atoms:, n_atoms:]
        np.fill_diagonal(matrix, 0.0)
        if use_threshold:
            matrix = (matrix >= threshold).astype(float)

        symbols = list(data.symbol[n_atoms:])
        model_indexes = np.arange(node_count)[n_atoms:]
        return (
            (matrix, symbols, model_indexes),
            (
                a2b.detach().cpu().numpy(),
                node.detach().cpu().numpy(),
                interaction.detach().cpu().numpy(),
            ),
        )

    def _serialize(self, prepared: PreparedMolecule, pipeline_result) -> dict[str, Any]:
        graph, (_, _), (matrix, _, _), (_, node_predictions, _) = pipeline_result
        node_values = _denormalize_node_predictions(node_predictions)

        warnings = list(self.startup_warnings) + list(prepared.warnings)
        figure_started = time.perf_counter()
        figure_warnings: list[str] = []
        try:
            figures = build_reference_figures(graph, matrix, node_values)
        except Exception as exc:
            figures = []
            figure_warnings.append(
                f"SIMG reference figure generation failed: {type(exc).__name__}: {exc}"
            )
        figure_rendering_ms = _elapsed_ms(figure_started)
        result = empty_result(
            prepared.input_smiles,
            "ready",
            canonical_smiles=prepared.canonical_smiles,
            warnings=warnings
            + figure_warnings
            + [
                "SIMG* is a learned approximation of NBO-derived SIMG features; predictions require independent validation.",
                "This result represents one deterministic RDKit conformer, not a conformer ensemble.",
            ],
            runtime=self._runtime_metadata(),
            provenance=self._provenance(prepared),
            timing={"figure_rendering_ms": figure_rendering_ms},
        )
        result.update(
            {
                "atoms": prepared.atom_records(),
                "connectivity": [
                    {"source_atom": a, "target_atom": b, "order": order}
                    for a, b, order in prepared.connectivity
                ],
                "figures": figures,
            }
        )
        return result

    def _degraded(
        self,
        smiles: str,
        status: str,
        code: str,
        message: str,
        started: float,
    ) -> dict[str, Any]:
        result = empty_result(
            smiles,
            status,
            warnings=[message],
            errors=[{"code": code, "message": message, "stage": "worker"}],
            runtime=self._runtime_metadata(),
            provenance=self._provenance(None),
            timing={"total_ms": _elapsed_ms(started)},
        )
        validate_result(result)
        return result

    def _runtime_metadata(self) -> dict[str, Any]:
        return {
            "worker_version": WORKER_VERSION,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_geometric": _package_version("torch-geometric"),
            "pytorch_lightning": _package_version("pytorch-lightning"),
            "rdkit": _package_version("rdkit"),
            "requested_device": self.config.requested_device,
            "device": str(self.device),
            **self.cuda_metadata,
        }

    def _provenance(self, prepared: PreparedMolecule | None) -> dict[str, Any]:
        return {
            **self.source_provenance,
            "source_dir": str(self.config.source_dir.resolve()),
            "lp_checkpoint": self.lp_checkpoint,
            "nbo_checkpoint": self.nbo_checkpoint,
            "geometry_method": prepared.geometry_method if prepared else None,
            "conformer_seed": prepared.conformer_seed if prepared else None,
        }


def _verify_source(
    config: RuntimeConfig,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    if not config.verify_source:
        if warnings is not None:
            warnings.append(
                "SIMG source verification is disabled; repository_commit is not claimed."
            )
        return {
            "repository": UPSTREAM_REPOSITORY,
            "repository_remote": None,
            "repository_commit": None,
            "configured_repository_commit": config.upstream_commit,
            "source_verification": "disabled",
        }

    source_dir = config.source_dir.resolve()
    head = _git_output(source_dir, "rev-parse", "HEAD")
    if head.lower() != config.upstream_commit.lower():
        raise RuntimeError(
            f"SIMG source HEAD mismatch: expected {config.upstream_commit}, got {head}"
        )
    remote = _git_output(source_dir, "remote", "get-url", "origin")
    if "gomesgroup/simg" not in remote.lower():
        raise RuntimeError(f"Unexpected SIMG source origin: {remote}")
    dirty = _git_output(
        source_dir, "status", "--porcelain", "--untracked-files=all", "--ignored"
    )
    if dirty:
        raise RuntimeError("SIMG source has unverified files or modifications; refusing to load")
    return {
        "repository": UPSTREAM_REPOSITORY,
        "repository_remote": remote,
        "repository_commit": head,
        "configured_repository_commit": config.upstream_commit,
        "source_verification": "git_head_clean",
    }


def _git_output(source_dir: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(source_dir), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not verify SIMG source at {source_dir}: {exc}") from exc
    return completed.stdout.strip()


def softmax_rows(values: Iterable[Iterable[float]]) -> list[list[float]]:
    array = np.asarray(list(values), dtype=float)
    shifted = array - np.max(array, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return (exponentials / exponentials.sum(axis=1, keepdims=True)).tolist()


def _select_device(requested: str, warnings: list[str]) -> torch.device:
    requested = str(requested or "auto").lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("SIMG_DEVICE must be auto, cpu, or cuda")
    if requested == "cpu":
        return torch.device("cpu")
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        warnings.append(f"CUDA availability probe failed; using CPU: {exc}")
        cuda_available = False
    if cuda_available:
        try:
            probe = torch.ones(1, device="cuda") * 2
            if probe.item() == 2:
                return torch.device("cuda")
        except Exception as exc:
            warnings.append(f"CUDA probe failed; using CPU: {exc}")
    elif requested == "cuda":
        warnings.append("CUDA was requested but is unavailable; using CPU.")
    return torch.device("cpu")


def _cuda_metadata(warnings: list[str]) -> dict[str, Any]:
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:
        warnings.append(f"CUDA availability diagnostics failed: {exc}")
        available = False
    name = None
    capability = None
    if available:
        name_failed = False
        try:
            name = torch.cuda.get_device_name(0)
        except Exception as exc:
            warnings.append(f"CUDA device-name diagnostics failed: {exc}")
            name_failed = True
        if not name_failed:
            try:
                capability = list(torch.cuda.get_device_capability(0))
            except Exception as exc:
                warnings.append(f"CUDA capability diagnostics failed: {exc}")
    return {
        "cuda_available": available,
        "cuda_device_name": name,
        "cuda_capability": capability,
    }


def _denormalize_node_predictions(predictions: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=float).copy()
    values[:, 4:8] = np.asarray(softmax_rows(values[:, 4:8]))
    mean = np.asarray([1.6833026e-05, 9.7693789e-01, 2.6718247, 3.6606803, 0, 0, 0, 0, 1.9150] + [0] * 7)
    std = np.asarray([0.34014496, 0.9994328, 2.0642664, 3.03501, 100, 100, 100, 100, 8.9718e-02] + [1] * 7)
    return values * std + mean


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)
