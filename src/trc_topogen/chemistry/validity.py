"""Molecule parsing and sanitization helpers used across the chemistry stack."""

from __future__ import annotations

from typing import Optional

from rdkit import Chem
from rdkit.Chem.rdchem import Mol


def sanitize_mol(mol: Mol | None) -> Optional[Mol]:
    """Return a sanitized copy of a molecule or None if sanitization fails."""
    if mol is None:
        return None
    try:
        mol = Chem.Mol(mol)
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def is_valid_smiles(smiles: str) -> bool:
    """Check whether a SMILES string parses and sanitizes successfully."""
    mol = Chem.MolFromSmiles(smiles)
    return sanitize_mol(mol) is not None


def smiles_to_mol(smiles: str) -> Optional[Mol]:
    """Parse and sanitize a SMILES string into an RDKit molecule."""
    return sanitize_mol(Chem.MolFromSmiles(smiles))
