"""Chemistry summary metrics over candidate sets."""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, QED, rdMolDescriptors

from trc_topogen.chemistry.filters import ChemistryFilter, calculate_sa_score


def summarize_chemistry(smiles_list: list[str], chemistry_filter: ChemistryFilter) -> dict[str, float]:
    mols = [Chem.MolFromSmiles(smi) for smi in smiles_list if Chem.MolFromSmiles(smi) is not None]
    if not mols:
        return {}
    filter_df = chemistry_filter.filter_batch(smiles_list)
    return {
        "mean_qed": float(np.mean([QED.qed(mol) for mol in mols])),
        "mean_sa": float(np.mean([calculate_sa_score(mol) for mol in mols])),
        "mean_clogp": float(np.mean([Crippen.MolLogP(mol) for mol in mols])),
        "mean_mw": float(np.mean([rdMolDescriptors.CalcExactMolWt(mol) for mol in mols])),
        "mean_tpsa": float(np.mean([rdMolDescriptors.CalcTPSA(mol) for mol in mols])),
        "filter_pass_rate": float(filter_df["passes_hard"].mean()),
    }
