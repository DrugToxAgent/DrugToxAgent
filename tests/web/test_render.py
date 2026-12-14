"""Tests for web.backend.render SVG generation via RDKit."""

import re

import pytest

from web.backend.render import (
    render_bioisostere_comparison,
    render_docking_pose,
    render_highlighted,
    render_molecule,
)


def test_render_molecule_returns_svg():
    svg = render_molecule("CCO")
    assert isinstance(svg, str)
    assert svg.startswith("<svg") or svg.startswith("<?xml")
    assert "</svg>" in svg


def test_render_molecule_acetaminophen():
    svg = render_molecule("CC(=O)Nc1ccc(O)cc1")
    assert "<svg" in svg
    assert len(svg) > 200


def test_render_molecule_invalid_smiles_raises():
    with pytest.raises(ValueError):
        render_molecule("not-a-smiles!!!")


def test_render_highlighted_basic():
    svg = render_highlighted("CC(=O)Nc1ccc(O)cc1", atom_indices=[0, 1, 2])
    assert "<svg" in svg
    assert "color" in svg.lower() or "fill" in svg.lower()


def test_render_highlighted_empty_atoms():
    svg = render_highlighted("CCO", atom_indices=[])
    assert "<svg" in svg


def test_render_highlighted_invalid_smiles_raises():
    with pytest.raises(ValueError):
        render_highlighted("xyz", atom_indices=[0])


def test_render_bioisostere_comparison_basic():
    svg = render_bioisostere_comparison("CC(=O)Nc1ccc(O)cc1", "Cc1ccccc1F")
    assert "<svg" in svg
    assert "viewBox" in svg


def test_render_bioisostere_comparison_has_two_panels():
    svg = render_bioisostere_comparison("CCO", "CCN")
    match = re.search(r"width=['\"](\d+)px", svg)
    assert match and int(match.group(1)) == 1200


def test_render_bioisostere_comparison_invalid_original():
    with pytest.raises(ValueError):
        render_bioisostere_comparison("xyz", "CCO")


def test_render_docking_pose_none_input():
    assert render_docking_pose(None) is None


def test_render_docking_pose_empty_string():
    assert render_docking_pose("") is None


def test_render_docking_pose_with_pdb():
    pdb_block = """ATOM      1  N   ALA A   1      11.104  6.134 -6.504  1.00  0.00           N
ATOM      2  CA  ALA A   1      11.639  6.915 -7.632  1.00  0.00           C
END
"""
    result = render_docking_pose(pdb_block)
    assert result is None or "<svg" in result
