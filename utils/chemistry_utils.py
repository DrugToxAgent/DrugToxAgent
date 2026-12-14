"""
Chemistry utility functions for DrugToxAgent.

SMILES canonicalization and validation — extracted from the graph
orchestration layer so that chemical rules do not leak into routing code.
"""

import logging

logger = logging.getLogger(__name__)


def canonicalize_smiles(smiles: str) -> str:
    """Canonicalize a SMILES string for reliable dedup.

    Returns the canonical SMILES on success, empty string when RDKit
    explicitly rejects the input, or the original string when RDKit
    is unavailable entirely (import failure).
    """
    if not smiles or not smiles.strip():
        return smiles
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and mol.GetNumAtoms() > 0:
            return Chem.MolToSmiles(mol)
        logger.warning("RDKit could not parse SMILES: %s", smiles)
        return ""
    except Exception:
        logger.warning("RDKit unavailable for SMILES, returning original: %s", smiles)
        return smiles


def is_valid_smiles(smiles: str) -> bool:
    """Check whether a SMILES string is chemically parseable."""
    if not smiles or not smiles.strip():
        return False
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None and mol.GetNumAtoms() > 0
    except Exception:
        logger.warning("RDKit unavailable or failed — treating SMILES as invalid: %s", smiles)
        return False
