"""Fingerprint similarity helpers for novelty and nearest-neighbor analysis."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


def fingerprint_from_smiles(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Build a Morgan fingerprint from a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)


def tanimoto_similarity(fp_a, fp_b) -> float:
    """Compute Tanimoto similarity between two RDKit fingerprints."""
    if isinstance(fp_a, np.ndarray) and isinstance(fp_b, np.ndarray):
        numerator = float(np.logical_and(fp_a > 0, fp_b > 0).sum())
        denominator = float(np.logical_or(fp_a > 0, fp_b > 0).sum())
        return 0.0 if denominator == 0.0 else numerator / denominator
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def batch_internal_diversity(fps: list) -> float:
    """Compute mean pairwise Tanimoto distance over a fingerprint batch."""
    valid = [fp for fp in fps if fp is not None]
    if len(valid) < 2:
        return 0.0
    distances = [1.0 - tanimoto_similarity(a, b) for a, b in combinations(valid, 2)]
    return float(np.mean(distances))


def nearest_neighbor_similarity(query_fp, reference_fps: list) -> float:
    """Return the maximum similarity between a query fingerprint and a reference set."""
    if query_fp is None or not reference_fps:
        return 0.0
    return max(tanimoto_similarity(query_fp, ref) for ref in reference_fps)
