"""SVG generation via RDKit for baked web case artifacts."""
from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def _mol_from_smiles(smiles: str, label: str = "SMILES") -> Chem.Mol:
    """Parse a non-empty SMILES string or raise a caller-facing ValueError."""
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid {label}: {smiles}")
    return mol


def render_molecule(smiles: str, size: tuple[int, int] = (400, 300)) -> str:
    """Render a molecule as an SVG string from SMILES."""
    mol = _mol_from_smiles(smiles)

    drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_highlighted(
    smiles: str,
    atom_indices: list[int],
    size: tuple[int, int] = (400, 300),
) -> str:
    """Render a molecule with selected atoms highlighted in translucent red."""
    mol = _mol_from_smiles(smiles)
    valid_atoms = [idx for idx in atom_indices if 0 <= idx < mol.GetNumAtoms()]

    drawer = rdMolDraw2D.MolDraw2DSVG(size[0], size[1])
    opts = drawer.drawOptions()
    highlight_color = (0.95, 0.30, 0.30, 0.4)
    if hasattr(opts, "highlightRadius"):
        opts.highlightRadius = 0.35
    if hasattr(opts, "setHighlightColour"):
        opts.setHighlightColour(highlight_color)
    elif hasattr(opts, "highlightColour"):
        opts.highlightColour = highlight_color

    if valid_atoms:
        highlight_colors = {idx: highlight_color for idx in valid_atoms}
        highlight_radii = {idx: 0.35 for idx in valid_atoms}
        drawer.DrawMolecule(
            mol,
            highlightAtoms=valid_atoms,
            highlightAtomColors=highlight_colors,
            highlightAtomRadii=highlight_radii,
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_bioisostere_comparison(
    original: str,
    replacement: str,
    size: tuple[int, int] = (600, 250),
) -> str:
    """Render original and replacement molecules side-by-side.

    The size tuple is the per-panel size. The SVG canvas is twice as wide so
    each molecule gets its own panel instead of sharing a cramped canvas.
    """
    mol_orig = _mol_from_smiles(original, "original SMILES")
    mol_repl = _mol_from_smiles(replacement, "replacement SMILES")

    panel_w, panel_h = size
    drawer = rdMolDraw2D.MolDraw2DSVG(panel_w * 2, panel_h, panel_w, panel_h)
    drawer.DrawMolecules([mol_orig, mol_repl])
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_docking_pose(
    pdb_block: str | None,
    size: tuple[int, int] = (400, 300),
) -> str | None:
    """Render a 3D docking pose from a PDB block, if the optional renderer exists."""
    if not pdb_block or not pdb_block.strip():
        return None

    try:
        import py3Dmol
    except ImportError:
        return None

    view = py3Dmol.view(width=size[0], height=size[1])
    view.addModel(pdb_block, "pdb")
    view.setStyle({"stick": {}})
    view.zoomTo()

    try:
        png_data = view.png()
    except Exception:
        return None

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" '
        f'height="{size[1]}"><image href="{png_data}" width="{size[0]}" '
        f'height="{size[1]}"/></svg>'
    )
