"""Deterministic SMILES validation and 3D preparation for SIMG*."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor


SUPPORTED_ELEMENTS = frozenset(
    {"H", "B", "C", "N", "O", "F", "Al", "Si", "P", "S", "Cl", "As", "Br", "I", "Hg", "Bi"}
)


@dataclass(frozen=True)
class ChemistryConfig:
    max_heavy_atoms: int = 128
    max_atoms: int = 256
    conformer_seed: int = 0xC0FFEE
    max_optimization_iterations: int = 500


@dataclass(frozen=True)
class PreparedMolecule:
    input_smiles: str
    canonical_smiles: str
    symbols: list[str]
    coordinates: list[list[float]]
    connectivity: list[tuple[int, int, int]]
    layout: list[list[float]]
    geometry_method: str
    conformer_seed: int
    warnings: list[str] = field(default_factory=list)

    def atom_records(self) -> list[dict[str, Any]]:
        return [
            {"atom_index": index, "symbol": symbol, "xyz": xyz, "layout": self.layout[index]}
            for index, (symbol, xyz) in enumerate(zip(self.symbols, self.coordinates))
        ]


class UnsupportedInput(ValueError):
    """Input cannot be represented by the published SIMG* model vocabulary."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class GeometryError(RuntimeError):
    """RDKit accepted the input but could not produce a usable 3D conformer."""


def prepare_smiles(
    smiles: str,
    config: ChemistryConfig | None = None,
) -> PreparedMolecule:
    """Validate one neutral closed-shell molecule and generate a conformer."""
    config = config or ChemistryConfig()
    input_smiles = str(smiles or "").strip()
    if not input_smiles:
        raise UnsupportedInput("invalid_smiles", "SMILES input is empty")
    if "." in input_smiles:
        raise UnsupportedInput("multiple_components", "SIMG* accepts one molecular component")

    molecule = Chem.MolFromSmiles(input_smiles)
    if molecule is None:
        raise UnsupportedInput("invalid_smiles", "RDKit could not parse the input SMILES")
    _validate_molecule(molecule, config)

    canonical_smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
    molecule_3d = Chem.AddHs(molecule)
    if molecule_3d.GetNumAtoms() > config.max_atoms:
        raise UnsupportedInput(
            "molecule_too_large",
            f"Molecule has {molecule_3d.GetNumAtoms()} atoms; limit is {config.max_atoms}",
        )

    params = AllChem.ETKDGv3()
    params.randomSeed = config.conformer_seed
    params.useRandomCoords = False
    params.numThreads = 1
    if AllChem.EmbedMolecule(molecule_3d, params) != 0:
        raise GeometryError("RDKit ETKDGv3 failed to generate a conformer")

    geometry_method, warnings = _optimise_geometry(molecule_3d, config)
    connectivity = _kekulized_connectivity(molecule_3d)
    symbols = [atom.GetSymbol() for atom in molecule_3d.GetAtoms()]
    conformer = molecule_3d.GetConformer()
    coordinates = [
        [float(position.x), float(position.y), float(position.z)]
        for position in (conformer.GetAtomPosition(index) for index in range(molecule_3d.GetNumAtoms()))
    ]

    return PreparedMolecule(
        input_smiles=input_smiles,
        canonical_smiles=canonical_smiles,
        symbols=symbols,
        coordinates=coordinates,
        connectivity=connectivity,
        layout=_compute_2d_layout(molecule_3d),
        geometry_method=geometry_method,
        conformer_seed=config.conformer_seed,
        warnings=warnings,
    )


def _validate_molecule(molecule: Chem.Mol, config: ChemistryConfig) -> None:
    charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    if charge:
        raise UnsupportedInput("charged_molecule", f"SIMG* supports neutral molecules; formal charge is {charge}")
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise UnsupportedInput("radical_molecule", "SIMG* supports closed-shell molecules only")

    unsupported = sorted({atom.GetSymbol() for atom in molecule.GetAtoms()} - SUPPORTED_ELEMENTS)
    if unsupported:
        raise UnsupportedInput(
            "unsupported_element",
            f"Elements outside the SIMG* vocabulary: {', '.join(unsupported)}",
        )
    if molecule.GetNumHeavyAtoms() > config.max_heavy_atoms:
        raise UnsupportedInput(
            "molecule_too_large",
            f"Molecule has {molecule.GetNumHeavyAtoms()} heavy atoms; limit is {config.max_heavy_atoms}",
        )


def _optimise_geometry(
    molecule: Chem.Mol,
    config: ChemistryConfig,
) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        status = AllChem.MMFFOptimizeMolecule(
            molecule,
            mmffVariant="MMFF94",
            maxIters=config.max_optimization_iterations,
        )
        if status:
            warnings.append("MMFF94 minimization reached the iteration limit; the conformer was retained.")
        return "ETKDGv3+MMFF94", warnings

    if AllChem.UFFHasAllMoleculeParams(molecule):
        status = AllChem.UFFOptimizeMolecule(
            molecule,
            maxIters=config.max_optimization_iterations,
        )
        if status:
            warnings.append("UFF minimization reached the iteration limit; the conformer was retained.")
        warnings.append("MMFF94 parameters were unavailable; UFF minimization was used.")
        return "ETKDGv3+UFF", warnings

    warnings.append("No MMFF94 or UFF parameters were available; the ETKDGv3 conformer was retained.")
    return "ETKDGv3", warnings


def _kekulized_connectivity(molecule: Chem.Mol) -> list[tuple[int, int, int]]:
    kekulized = Chem.Mol(molecule)
    try:
        Chem.Kekulize(kekulized, clearAromaticFlags=True)
    except Chem.KekulizeException as exc:
        raise UnsupportedInput("unsupported_bonding", "RDKit could not kekulize the molecule") from exc

    connectivity: list[tuple[int, int, int]] = []
    for bond in kekulized.GetBonds():
        order = int(round(bond.GetBondTypeAsDouble()))
        if order not in {1, 2, 3, 4}:
            raise UnsupportedInput("unsupported_bonding", f"Unsupported bond order: {order}")
        a, b = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        connectivity.append((a, b, order))
    return sorted(connectivity, key=lambda item: (item[0], item[1], item[2]))


def _compute_2d_layout(molecule: Chem.Mol) -> list[list[float]]:
    layout_molecule = Chem.Mol(molecule)
    rdDepictor.Compute2DCoords(layout_molecule, clearConfs=True)
    conformer = layout_molecule.GetConformer()
    return [
        [float(position.x), float(position.y)]
        for position in (conformer.GetAtomPosition(index) for index in range(layout_molecule.GetNumAtoms()))
    ]
