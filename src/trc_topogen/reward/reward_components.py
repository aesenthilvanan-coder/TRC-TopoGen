"""Reusable reward-component helpers for drug-likeness and similarity scoring."""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Lipinski, QED, rdMolDescriptors

from trc_topogen.chemistry.filters import calculate_sa_score


def lipinski_fraction(mol: Chem.Mol) -> float:
    """Return the fraction of classical Lipinski rules that pass."""
    passes = [
        Crippen.MolLogP(mol) <= 5.0,
        Lipinski.NumHDonors(mol) <= 5,
        Lipinski.NumHAcceptors(mol) <= 10,
        rdMolDescriptors.CalcExactMolWt(mol) <= 500,
    ]
    return float(np.mean(passes))


def druglike_score(mol: Chem.Mol) -> float:
    """Composite drug-likeness score used by the reward function."""
    qed = QED.qed(mol)
    sa = calculate_sa_score(mol)
    sa_norm = (sa - 1.0) / 9.0
    return float(0.4 * qed + 0.3 * (1.0 - sa_norm) + 0.3 * lipinski_fraction(mol))


def max_reference_similarity(query_fp, reference_fps: list) -> float:
    """Return the nearest-neighbor similarity to the reference set."""
    if query_fp is None or not reference_fps:
        return 0.0
    return max(float(DataStructs.TanimotoSimilarity(query_fp, ref)) for ref in reference_fps)
