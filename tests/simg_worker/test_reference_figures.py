import base64
import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from simg_worker.contract import FIGURE_IDS
from simg_worker.reference_figures import build_reference_figures


@dataclass
class FakeGraph:
    symbol: list[str]
    edge_index: np.ndarray
    is_atom: np.ndarray

    def __getitem__(self, key):
        return getattr(self, key)


def reference_inputs():
    symbols = ["C", "O", "LP", "BND", "LP", "BND", "LP", "BND", "LP", "BND"]
    edge_index = np.asarray(
        [
            [0, 1, 0, 1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9],
            [1, 0, 2, 3, 2, 0, 3, 1, 4, 2, 5, 3, 6, 4, 7, 5, 8, 6, 9, 7],
        ],
        dtype=int,
    )
    graph = FakeGraph(
        symbol=symbols,
        edge_index=edge_index,
        is_atom=np.asarray([True, True] + [False] * 8),
    )
    matrix = np.linspace(0.0, 1.0, 64, dtype=float).reshape(8, 8)
    np.fill_diagonal(matrix, 0.0)
    node_values = np.zeros((10, 16), dtype=float)
    node_values[0, 0] = -0.42
    node_values[1, 0] = 0.37
    return graph, matrix, node_values


def test_build_reference_figures_returns_auditable_png_assets_in_canonical_order():
    graph, matrix, node_values = reference_inputs()

    figures = build_reference_figures(graph, matrix, node_values)

    assert [figure["figure_id"] for figure in figures] == list(FIGURE_IDS)
    for figure in figures:
        png = base64.b64decode(figure["data_base64"], validate=True)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert figure["mime_type"] == "image/png"
        assert figure["byte_length"] == len(png)
        assert figure["sha256"] == hashlib.sha256(png).hexdigest()
        assert figure["plotter"] == "simg.worker.reference-v1"
        with Image.open(io.BytesIO(png)) as image:
            assert image.format == "PNG"
            assert image.size == (figure["width"], figure["height"])
            extrema = image.convert("RGB").getextrema()
            assert any(low != high for low, high in extrema)


def test_reference_interaction_matrix_preserves_reference_high_resolution_output():
    graph, matrix, node_values = reference_inputs()

    figure = build_reference_figures(graph, matrix, node_values)[0]

    assert figure["width"] >= 3_500
    assert figure["height"] >= 3_500
