"""Simple evolutionary mutation search over SMILES candidates."""

from __future__ import annotations

import random

from rdkit import Chem


def mutate_smiles(smiles: str, atom_choices: list[str] | None = None) -> str:
    """Perform a lightweight atom substitution mutation on a valid SMILES string."""
    atom_choices = atom_choices or ["C", "N", "O", "S", "F", "Cl"]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return smiles
    editable = Chem.RWMol(mol)
    atom_idx = random.randrange(editable.GetNumAtoms())
    editable.GetAtomWithIdx(atom_idx).SetAtomicNum(Chem.GetPeriodicTable().GetAtomicNumber(random.choice(atom_choices)))
    try:
        mutated = editable.GetMol()
        Chem.SanitizeMol(mutated)
        return Chem.MolToSmiles(mutated, canonical=True)
    except Exception:
        return smiles
