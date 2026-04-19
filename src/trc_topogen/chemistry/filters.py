"""Hard and soft chemistry filters, medicinal chemistry alerts, and summary utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, RDConfig, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.rdchem import Mol

from trc_topogen.chemistry.validity import smiles_to_mol


def _load_sa_scorer():
    try:
        import sys

        contrib = Path(RDConfig.RDContribDir) / "SA_Score"
        if str(contrib) not in sys.path:
            sys.path.append(str(contrib))
        import sascorer  # type: ignore

        return sascorer
    except Exception:
        return None


SA_SCORER = _load_sa_scorer()


def calculate_sa_score(mol: Mol) -> float:
    """Calculate synthetic accessibility score with a heuristic fallback if contrib code is missing."""
    if SA_SCORER is not None:
        return float(SA_SCORER.calculateScore(mol))
    ring_penalty = rdMolDescriptors.CalcNumRings(mol) * 0.3
    stereo_penalty = rdMolDescriptors.CalcNumAtomStereoCenters(mol) * 0.4
    size_penalty = mol.GetNumHeavyAtoms() / 15.0
    hetero_penalty = rdMolDescriptors.CalcNumHBA(mol) / 20.0
    return max(1.0, min(10.0, 1.0 + ring_penalty + stereo_penalty + size_penalty + hetero_penalty))


@dataclass
class AlertCounts:
    pains: int
    brenk: int
    nih: int


class ChemistryFilter:
    """Apply configurable hard and soft medicinal chemistry filters to molecules."""

    def __init__(self, config: DictConfig):
        self.config = config
        self.hard = config.filters.hard_filters
        self.soft = config.filters.soft_filters
        self._catalogs = self._build_catalogs()

    def _build_catalogs(self) -> dict[str, FilterCatalog]:
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
        pains = FilterCatalog(params)

        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
        brenk = FilterCatalog(params)

        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)
        nih = FilterCatalog(params)
        return {"pains": pains, "brenk": brenk, "nih": nih}

    def _alert_counts(self, mol: Mol) -> AlertCounts:
        return AlertCounts(
            pains=len(self._catalogs["pains"].GetMatches(mol)),
            brenk=len(self._catalogs["brenk"].GetMatches(mol)),
            nih=len(self._catalogs["nih"].GetMatches(mol)),
        )

    def _compute_props(self, mol: Mol) -> dict[str, float]:
        return {
            "mw": float(Descriptors.MolWt(mol)),
            "heavy_atoms": int(mol.GetNumHeavyAtoms()),
            "clogp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
            "hbd": int(Lipinski.NumHDonors(mol)),
            "hba": int(Lipinski.NumHAcceptors(mol)),
            "rings": int(rdMolDescriptors.CalcNumRings(mol)),
            "formal_charge": int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
            "qed": float(QED.qed(mol)),
            "sa": float(calculate_sa_score(mol)),
        }

    def apply_hard_filters(self, mol: Mol) -> tuple[bool, list[str]]:
        """Apply mandatory chemistry filters and return failures by name."""
        props = self._compute_props(mol)
        failures: list[str] = []
        if props["mw"] < self.hard.min_molecular_weight:
            failures.append("min_molecular_weight")
        if props["mw"] > self.hard.max_molecular_weight:
            failures.append("max_molecular_weight")
        if props["heavy_atoms"] < self.hard.min_heavy_atoms:
            failures.append("min_heavy_atoms")
        if props["heavy_atoms"] > self.hard.max_heavy_atoms:
            failures.append("max_heavy_atoms")
        if props["clogp"] < self.hard.min_clogp:
            failures.append("min_clogp")
        if props["clogp"] > self.hard.max_clogp:
            failures.append("max_clogp")
        if props["tpsa"] > self.hard.max_tpsa:
            failures.append("max_tpsa")
        if props["rotatable_bonds"] > self.hard.max_rotatable_bonds:
            failures.append("max_rotatable_bonds")
        if props["hbd"] > self.hard.max_hbd:
            failures.append("max_hbd")
        if props["hba"] > self.hard.max_hba:
            failures.append("max_hba")
        if props["rings"] < self.hard.min_rings:
            failures.append("min_rings")
        if props["rings"] > self.hard.max_rings:
            failures.append("max_rings")
        if abs(props["formal_charge"]) > self.hard.max_formal_charge:
            failures.append("max_formal_charge")
        if props["sa"] > self.config.filters.synthesizability.max_sa_score:
            failures.append("max_sa_score")
        try:
            Chem.SanitizeMol(Chem.Mol(mol))
        except Exception:
            failures.append("valence_check")
        return len(failures) == 0, failures

    def apply_soft_filters(self, mol: Mol) -> tuple[bool, list[str]]:
        """Apply alert-based non-fatal filters and return warnings."""
        alerts = self._alert_counts(mol)
        warnings: list[str] = []
        if alerts.pains > self.soft.max_pains_alerts:
            warnings.append(f"pains:{alerts.pains}")
        if alerts.brenk > self.soft.max_brenk_alerts:
            warnings.append(f"brenk:{alerts.brenk}")
        if alerts.nih > self.soft.max_nih_alerts:
            warnings.append(f"nih:{alerts.nih}")
        return len(warnings) == 0, warnings

    def filter_batch(self, smiles_list: list[str]) -> pd.DataFrame:
        """Filter a batch of SMILES strings and return a summary dataframe."""
        records = []
        for smiles in smiles_list:
            mol = smiles_to_mol(smiles)
            if mol is None:
                records.append(
                    {
                        "smiles": smiles,
                        "passes_hard": False,
                        "passes_soft": False,
                        "failed_hard_filters": ["invalid_smiles"],
                        "soft_warnings": ["invalid_smiles"],
                        "qed": 0.0,
                        "sa": 10.0,
                        "clogp": 0.0,
                        "mw": 0.0,
                        "tpsa": 0.0,
                    }
                )
                continue
            props = self._compute_props(mol)
            passes_hard, hard_failures = self.apply_hard_filters(mol)
            passes_soft, soft_warnings = self.apply_soft_filters(mol)
            records.append(
                {
                    "smiles": smiles,
                    "passes_hard": passes_hard,
                    "passes_soft": passes_soft,
                    "failed_hard_filters": json.dumps(hard_failures),
                    "soft_warnings": json.dumps(soft_warnings),
                    "qed": props["qed"],
                    "sa": props["sa"],
                    "clogp": props["clogp"],
                    "mw": props["mw"],
                    "tpsa": props["tpsa"],
                }
            )
        return pd.DataFrame(records)
