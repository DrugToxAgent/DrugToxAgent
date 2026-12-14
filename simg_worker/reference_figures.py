"""Canonical SIMG* figures copied from the upstream reference plotting implementation.

The plotting functions intentionally keep the reference project's visual
algorithm.  The JSON wrapper only makes the resulting PNG bytes auditable and
safe to transport across the Windows/WSL boundary.
"""

from __future__ import annotations

import base64
import hashlib
import io
import struct
import threading
from copy import deepcopy
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .contract import FIGURE_IDS


PLOTTER_VERSION = "simg.worker.reference-v1"
_PLOT_LOCK = threading.Lock()
_FALLBACK_COLOR_MAPPER = {
    "H": "lightgray",
    "B": "burlywood",
    "C": "dimgrey",
    "N": "royalblue",
    "O": "crimson",
    "F": "blueviolet",
    "Al": "darkgray",
    "Si": "bisque",
    "P": "darkorange",
    "S": "gold",
    "Cl": "limegreen",
    "As": "darkkhaki",
    "Br": "darkred",
    "I": "darkviolet",
    "Hg": "darkslategray",
    "Bi": "darkslategray",
    "BND": "None",
    "LP": "skyblue",
}


def build_reference_figures(graph: Any, matrix: Any, node_values: Any) -> list[dict[str, Any]]:
    """Render the three canonical reference figures from one real pipeline result."""
    n_atoms = _atom_count(graph)
    orbital_symbols = list(graph.symbol[n_atoms:])
    orbital_indexes = np.arange(len(graph.symbol), dtype=int)[n_atoms:]
    with _PLOT_LOCK:
        payloads = [
            (
                FIGURE_IDS[0],
                "Interaction matrix",
                plot_interaction_matrix(matrix, orbital_symbols, orbital_indexes),
            ),
            (
                FIGURE_IDS[1],
                "Atomic charge graph",
                plot_homo_molecule_targets(graph, _atom_targets(graph, node_values)),
            ),
            (
                FIGURE_IDS[2],
                "Element and SIMG graph",
                plot_homo_molecule(graph),
            ),
        ]
    return [
        _figure_record(figure_id, title, png)
        for figure_id, title, png in payloads
    ]


def plot_homo_molecule(graph: Any) -> bytes:
    """Reference element/SIMG graph plotter."""
    color_mapper = _color_mapper()
    multiplier = 1 if len(graph.symbol) < 200 else 2
    figure, axis = plt.subplots(1, 1, figsize=(10 * multiplier, 7 * multiplier))

    network = nx.Graph()
    network.add_nodes_from(
        [
            (index, {"color": color_mapper[symbol]})
            for index, symbol in enumerate(graph["symbol"])
        ]
    )
    colors = [network.nodes[node]["color"] for node in network.nodes()]
    edges = _edges(graph)
    network.add_edges_from(edges)
    nx.draw_kamada_kawai(network, node_color=colors, with_labels=True, ax=axis)

    unique_symbols = sorted(
        set(graph["symbol"]),
        key=lambda symbol: list(color_mapper.keys()).index(symbol),
    )
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_mapper[symbol],
            markersize=10,
            label=symbol,
        )
        for symbol in unique_symbols
    ]
    axis.legend(handles=handles)
    return _save_png(figure)


def plot_homo_molecule_targets(graph: Any, targets: Any) -> bytes:
    """Reference atomic-charge graph plotter with its original colorbar."""
    color_mapper = _color_mapper()
    values = np.array(targets)[:, 0]
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0:
        max_abs = 1.0
    normalized = values / (max_abs * 2)
    normalized += 0.5

    multiplier = 1 if len(graph.symbol) < 200 else 2
    figure, axis = plt.subplots(1, 1, figsize=(10 * multiplier, 7 * multiplier))
    network = nx.Graph()
    network.add_nodes_from(
        [
            (
                index,
                {
                    "color": (
                        tuple(plt.cm.bwr_r(normalized[index])[:3])
                        if symbol not in ["BND", "LP"]
                        else color_mapper[symbol]
                    )
                },
            )
            for index, symbol in enumerate(graph["symbol"])
        ]
    )
    colors = [network.nodes[node]["color"] for node in network.nodes()]
    network.add_edges_from(_edges(graph))
    nx.draw_kamada_kawai(network, node_color=colors, with_labels=True, ax=axis)

    color_axis = plt.axes([0.85, 0.3, 0.02, 0.4])
    scalar = plt.cm.ScalarMappable(
        cmap=plt.cm.bwr_r,
        norm=plt.Normalize(vmin=-max_abs, vmax=max_abs),
    )
    scalar.set_array([])
    colorbar = plt.colorbar(scalar, cax=color_axis)
    colorbar.set_label("Atomic Charge")

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_mapper["BND"],
            markersize=10,
            label="BND",
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=color_mapper["LP"],
            markersize=10,
            label="LP",
        ),
    ]
    axis.legend(handles=handles)
    return _save_png(figure)


def plot_interaction_matrix(preds: Any, symbol: list[str], index: Any) -> bytes:
    """Reference four-layer LP/BND interaction matrix plotter."""
    figure, axis = plt.subplots(1, 1, figsize=(15, 15))
    lp_lp = deepcopy(preds)
    bnd_lp = deepcopy(preds)
    lp_bnd = deepcopy(preds)
    bnd_bnd = deepcopy(preds)

    matrix_types = np.array([[f"{left}->{right}" for right in symbol] for left in symbol])
    lp_lp[matrix_types != "LP->LP"] = None
    bnd_lp[matrix_types != "LP->BND"] = None
    lp_bnd[matrix_types != "BND->LP"] = None
    bnd_bnd[matrix_types != "BND->BND"] = None

    index = np.asarray(index)
    extent = [index[0] - 0.5, index[-1] + 0.5, index[-1] + 0.5, index[0] - 0.5]
    axis.imshow(lp_lp, cmap="Reds", extent=extent)
    axis.imshow(bnd_lp, cmap="Purples", extent=extent)
    axis.imshow(lp_bnd, cmap="Purples", extent=extent)
    axis.imshow(bnd_bnd, cmap="Blues", extent=extent)
    tick_step = max(1, int(len(index) // 6))
    index_new = np.arange(index[0], index[-1], tick_step)
    axis.set_xticks(index_new)
    axis.set_yticks(index_new)
    # Matplotlib 3.10 no longer accepts fontsize without explicit labels.
    axis.tick_params(axis="both", labelsize=1)
    return _save_png(figure, bbox_inches="tight", dpi=300)


def _atom_count(graph: Any) -> int:
    mask = graph.is_atom
    if hasattr(mask, "sum"):
        value = mask.sum()
        if hasattr(value, "item"):
            return int(value.item())
        return int(value)
    return sum(bool(value) for value in mask)


def _atom_targets(graph: Any, node_values: Any) -> Any:
    mask = graph.is_atom
    return np.asarray(node_values)[np.asarray(mask, dtype=bool)]


def _edges(graph: Any) -> list[tuple[int, int]]:
    edge_index = graph.edge_index
    if isinstance(edge_index, list):
        return [tuple(edge) for edge in edge_index]
    return [tuple(edge) for edge in edge_index.T.tolist()]


def _save_png(figure: Any, **kwargs: Any) -> bytes:
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", **kwargs)
    buffer.seek(0)
    plt.close(figure)
    return buffer.getvalue()


def _color_mapper() -> dict[str, str]:
    try:
        from simg.config import COLOR_MAPPER

        return COLOR_MAPPER
    except (ImportError, ModuleNotFoundError):
        return _FALLBACK_COLOR_MAPPER


def _figure_record(figure_id: str, title: str, png: bytes) -> dict[str, Any]:
    width, height = _png_dimensions(png)
    return {
        "figure_id": figure_id,
        "title": title,
        "mime_type": "image/png",
        "data_base64": base64.b64encode(png).decode("ascii"),
        "byte_length": len(png),
        "sha256": hashlib.sha256(png).hexdigest(),
        "width": width,
        "height": height,
        "plotter": PLOTTER_VERSION,
    }


def _png_dimensions(png: bytes) -> tuple[int, int]:
    if len(png) < 24 or png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError("reference plotter did not return a PNG")
    return struct.unpack(">II", png[16:24])
