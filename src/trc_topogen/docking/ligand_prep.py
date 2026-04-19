"""Ligand preparation from SMILES to 3D conformers and PDBQT files."""

from __future__ import annotations

from pathlib import Path

from meeko import MoleculePreparation, PDBQTWriterLegacy
from rdkit import Chem
from rdkit.Chem import AllChem


def prepare_ligand_pdbqt(smiles: str, output_path: str | Path, num_conformers: int = 10) -> Path | None:
    """Generate a minimized 3D ligand and write it as PDBQT."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.numThreads = 0
    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_conformers, params=params)
    if not conf_ids:
        return None
    AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=200)
    prep = MoleculePreparation()
    setup = prep.prepare(mol)[0]
    pdbqt = PDBQTWriterLegacy.write_string(setup)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(pdbqt, encoding="utf-8")
    return output_path
