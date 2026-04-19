"""Compound standardization, descriptor enrichment, and filter application."""

from __future__ import annotations

import json
import logging
from collections import Counter

import pandas as pd
from omegaconf import DictConfig
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover

from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.chemistry.scaffold import get_murcko_scaffold


LOGGER = logging.getLogger(__name__)


def _neutralize_mol(mol: Chem.Mol) -> Chem.Mol:
    uncharger = rdMolStandardize.Uncharger()
    try:
        return uncharger.uncharge(mol)
    except Exception:
        return mol


def _canonicalize_tautomer(mol: Chem.Mol) -> Chem.Mol:
    enumerator = rdMolStandardize.TautomerEnumerator()
    enumerator.SetMaxTautomers(100)
    return enumerator.Canonicalize(mol)


def _preference_rank(row: pd.Series) -> tuple[float, int, int]:
    activity_value = float(row["activity_value"]) if pd.notna(row["activity_value"]) else float("inf")
    assay_pref = 0 if str(row["assay_type"]).lower().startswith("biochem") else 1
    return (activity_value, -int(row["confidence"]), assay_pref)


def clean_compounds(df: pd.DataFrame, config: DictConfig) -> pd.DataFrame:
    """Standardize compounds in the required order and apply chemistry filters."""
    cleaner_cfg = config.data.processing
    chem_filter = ChemistryFilter(config)
    df = df.copy()
    df["smiles_raw"] = df["smiles"]
    remover = SaltRemover()
    salt_affected = 0
    kept_rows = []
    drop_reasons: Counter[str] = Counter()

    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        if mol is None:
            drop_reasons["invalid_smiles"] += 1
            LOGGER.debug("Dropping %s because invalid_smiles", row.get("smiles"))
            continue
        original_atoms = mol.GetNumAtoms()
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol.GetNumAtoms() != original_atoms:
            salt_affected += 1
        mol = _neutralize_mol(mol) if cleaner_cfg.neutralize_charges else mol
        mol = _canonicalize_tautomer(mol) if cleaner_cfg.standardize_tautomers else mol
        smiles = Chem.MolToSmiles(mol, canonical=True)
        row = row.copy()
        row["canonical_smiles"] = smiles
        row["smiles"] = smiles
        row["_mol"] = mol
        kept_rows.append(row)

    LOGGER.info("Salt removal affected %d molecules.", salt_affected)
    clean_df = pd.DataFrame(kept_rows)
    if clean_df.empty:
        return clean_df

    clean_df["molecular_weight"] = clean_df["_mol"].map(Descriptors.MolWt)
    clean_df["num_heavy_atoms"] = clean_df["_mol"].map(lambda m: int(m.GetNumHeavyAtoms()))
    clean_df["clogp"] = clean_df["_mol"].map(Descriptors.MolLogP)
    clean_df["tpsa"] = clean_df["_mol"].map(rdMolDescriptors.CalcTPSA)
    clean_df["num_hbd"] = clean_df["_mol"].map(Lipinski.NumHDonors)
    clean_df["num_hba"] = clean_df["_mol"].map(Lipinski.NumHAcceptors)
    clean_df["num_rotatable_bonds"] = clean_df["_mol"].map(Lipinski.NumRotatableBonds)
    clean_df["num_rings"] = clean_df["_mol"].map(rdMolDescriptors.CalcNumRings)
    clean_df["num_aromatic_rings"] = clean_df["_mol"].map(rdMolDescriptors.CalcNumAromaticRings)
    clean_df["murcko_scaffold"] = clean_df["_mol"].map(get_murcko_scaffold)
    clean_df["molecular_formula"] = clean_df["_mol"].map(rdMolDescriptors.CalcMolFormula)

    size_mask = clean_df["num_heavy_atoms"].between(
        cleaner_cfg.min_heavy_atoms, cleaner_cfg.max_heavy_atoms
    )
    for _, row in clean_df.loc[~size_mask].iterrows():
        drop_reasons["heavy_atom_threshold"] += 1
        LOGGER.debug("Dropping %s because heavy_atom_threshold", row.get("smiles"))
    clean_df = clean_df.loc[size_mask].copy()

    if cleaner_cfg.remove_duplicates:
        multi_target_counts = clean_df.groupby("canonical_smiles")["target_name"].nunique()
        clean_df["multi_target"] = clean_df["canonical_smiles"].map(lambda x: multi_target_counts.get(x, 0) > 1)
        dedup_rows = []
        for _, group in clean_df.groupby(["canonical_smiles", "target_name"], sort=False):
            group = group.copy()
            group["_pref_rank"] = group.apply(_preference_rank, axis=1)
            dedup_rows.append(group.sort_values("_pref_rank").iloc[0].drop(labels="_pref_rank"))
        clean_df = pd.DataFrame(dedup_rows)

    hard_failures = []
    keep_mask = []
    for _, row in clean_df.iterrows():
        passes, failures = chem_filter.apply_hard_filters(row["_mol"])
        keep_mask.append(passes)
        hard_failures.append(failures)
        if not passes:
            for failure in failures:
                drop_reasons[failure] += 1
            LOGGER.debug("Dropping %s because %s", row.get("smiles"), failures)
    clean_df["failed_hard_filters"] = hard_failures
    clean_df = clean_df.loc[keep_mask].copy()
    clean_df["failed_hard_filters"] = clean_df["failed_hard_filters"].map(json.dumps)
    clean_df = clean_df.drop(columns=["_mol"]).reset_index(drop=True)
    LOGGER.info("Compound cleaning drop summary: %s", dict(drop_reasons))
    return clean_df
