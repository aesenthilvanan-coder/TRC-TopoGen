"""Scaffold extraction and scaffold diversity utilities."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.rdchem import Mol


def get_murcko_scaffold(mol: Mol) -> str:
    """Return the Murcko scaffold SMILES for a molecule."""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(scaffold, canonical=True) if scaffold.GetNumAtoms() else ""


def get_generic_scaffold(mol: Mol) -> str:
    """Return the genericized Murcko scaffold with carbon atoms and single bonds."""
    scaffold = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(mol))
    return Chem.MolToSmiles(scaffold, canonical=True) if scaffold.GetNumAtoms() else ""


def compute_scaffold_diversity(
    smiles_list: list[str],
    fingerprint_radius: int = 2,
    n_bits: int = 1024,
) -> float:
    """Compute mean pairwise scaffold Tanimoto distance for a list of molecules."""
    fps = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        scaffold_smiles = get_murcko_scaffold(mol)
        scaffold = Chem.MolFromSmiles(scaffold_smiles) if scaffold_smiles else mol
        fps.append(AllChem.GetMorganFingerprintAsBitVect(scaffold, fingerprint_radius, nBits=n_bits))
    if len(fps) < 2:
        return 0.0
    distances = [
        1.0 - DataStructs.TanimotoSimilarity(fp_a, fp_b)
        for fp_a, fp_b in combinations(fps, 2)
    ]
    return float(np.mean(distances)) if distances else 0.0


def cluster_by_scaffold(df: pd.DataFrame) -> pd.DataFrame:
    """Attach a Murcko scaffold grouping column to a compound dataframe."""
    df = df.copy()
    df["scaffold_id"] = df["canonical_smiles"].map(
        lambda smi: get_murcko_scaffold(Chem.MolFromSmiles(smi)) if pd.notna(smi) else ""
    )
    return df
