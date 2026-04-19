"""Aggregate atom attributions over scaffold atoms for scaffold-level explanations."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def scaffold_attribution(mol: Chem.Mol, atom_scores: np.ndarray) -> float:
    """Compute mean attribution over scaffold atoms."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    matches = mol.GetSubstructMatch(scaffold)
    if not matches:
        return float(np.mean(atom_scores))
    return float(np.mean(atom_scores[list(matches)]))
