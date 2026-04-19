"""Load raw topoisomerase compound data from configured public and local sources."""

from __future__ import annotations

import logging
import os
import socket
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from omegaconf import DictConfig


LOGGER = logging.getLogger(__name__)


def _ebi_chembl_reachable(timeout_sec: float = 2.0) -> bool:
    """Return True if we can open a TCP connection to ChEMBL (DNS + network)."""
    try:
        with socket.create_connection(("www.ebi.ac.uk", 443), timeout=timeout_sec):
            return True
    except Exception:
        return False


BASE_COLUMNS = [
    "compound_id",
    "smiles",
    "target_name",
    "target_chembl_id",
    "activity_type",
    "activity_value",
    "activity_class",
    "assay_type",
    "mechanistic_class",
    "cell_line",
    "source",
    "confidence",
    "reference",
    "standard_relation",
    "publication_year",
]

TARGET_MAP = {
    "CHEMBL1293269": ("TOP1", "CHEMBL1293269"),
    "CHEMBL3553": ("TOP2A", "CHEMBL3553"),
    "CHEMBL2185": ("TOP2B", "CHEMBL2185"),
    # Human-readable / ChEMBL-style labels
    "Human Topoisomerase I": ("TOP1", "CHEMBL1293269"),
    "Human DNA topoisomerase II alpha": ("TOP2A", "CHEMBL3553"),
    "Human DNA topoisomerase II beta": ("TOP2B", "CHEMBL2185"),
    # BindingDB exports commonly use short biochemical target names instead of the strings above.
    "DNA topoisomerase 1": ("TOP1", "CHEMBL1293269"),
    "DNA topoisomerase I": ("TOP1", "CHEMBL1293269"),
    "DNA topoisomerase I/type IB small subunit": ("TOP1", "CHEMBL1293269"),
    "Topoisomerase I": ("TOP1", "CHEMBL1293269"),
    "Topoisomerase I subunit B": ("TOP1", "CHEMBL1293269"),
    "DNA topoisomerase 2-alpha": ("TOP2A", "CHEMBL3553"),
    "DNA topoisomerase 2-alpha/2-beta": ("TOP2A", "CHEMBL3553"),
    "DNA topoisomerase 2-beta": ("TOP2B", "CHEMBL2185"),
}


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=BASE_COLUMNS)


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for column in BASE_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df.loc[:, BASE_COLUMNS]


def _drop_invalid_rows(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    valid_smiles = df["smiles"].notna() & (df["smiles"].astype(str).str.len() > 0)
    valid_target = df["target_name"].notna()
    valid_activity = df["activity_value"].notna() | df["activity_class"].notna()
    dropped = (~(valid_smiles & valid_target & valid_activity)).sum()
    if dropped:
        LOGGER.warning("%s: dropped %d rows missing smiles, target, or activity fields.", source, int(dropped))
    return df.loc[valid_smiles & valid_target & valid_activity].reset_index(drop=True)


def _chembl_fetch_smiles_map(mol_ids: list[str], molecule_client, chunk_size: int = 200) -> dict[str, str]:
    """Batch-fetch canonical SMILES for ChEMBL molecule IDs to avoid per-activity HTTP calls."""
    smiles_by_id: dict[str, str] = {}
    for start in range(0, len(mol_ids), chunk_size):
        chunk = mol_ids[start : start + chunk_size]
        if not chunk:
            continue
        try:
            for mol in molecule_client.filter(molecule_chembl_id__in=chunk).only(
                "molecule_chembl_id",
                "molecule_structures",
            ):
                mol_id = mol.get("molecule_chembl_id")
                try:
                    smiles_by_id[str(mol_id)] = mol["molecule_structures"]["canonical_smiles"]
                except Exception:
                    continue
        except Exception:
            # Fallback: best-effort per-molecule fetch if batch filter is unavailable.
            for mol_id in chunk:
                try:
                    mol = molecule_client.get(mol_id)
                    smiles_by_id[str(mol_id)] = mol["molecule_structures"]["canonical_smiles"]
                except Exception:
                    continue
    return smiles_by_id


def load_chembl_compounds(config: DictConfig) -> pd.DataFrame:
    """Fetch activity records from ChEMBL for configured targets."""
    source_cfg = config.data.compound_sources.chembl
    if not source_cfg.enabled:
        return _empty_frame()
    if os.environ.get("TRC_TOPOGEN_SKIP_CHEMBL") == "1":
        LOGGER.warning("chembl: skipped because TRC_TOPOGEN_SKIP_CHEMBL=1.")
        return _empty_frame()
    if not _ebi_chembl_reachable():
        LOGGER.warning(
            "chembl: www.ebi.ac.uk is not reachable from this environment (DNS/network). "
            "Skipping ChEMBL; enable other sources (PubChem, BindingDB) to build the dataset."
        )
        return _empty_frame()
    from chembl_webresource_client.new_client import new_client

    rows = []
    activity_client = new_client.activity
    molecule_client = new_client.molecule
    for target_chembl_id in source_cfg.targets:
        target_name, canonical_target_id = TARGET_MAP[target_chembl_id]
        query = activity_client.filter(
            target_chembl_id=target_chembl_id,
            standard_type__in=list(source_cfg.activity_types),
            confidence_score__gte=int(source_cfg.confidence_score_cutoff),
        ).only(
            "molecule_chembl_id",
            "standard_value",
            "standard_units",
            "standard_type",
            "activity_type",
            "confidence_score",
            "document_chembl_id",
            "assay_chembl_id",
            "assay_type",
            "cell_id",
            "year",
            "standard_relation",
        )
        records = [dict(record) for record in query]
        mol_ids = sorted({str(r["molecule_chembl_id"]) for r in records if r.get("molecule_chembl_id")})
        smiles_map = _chembl_fetch_smiles_map(mol_ids, molecule_client)
        for record in records:
            mol_chembl_id = record.get("molecule_chembl_id")
            if not mol_chembl_id:
                continue
            smiles = smiles_map.get(str(mol_chembl_id))
            if not smiles:
                continue
            activity_value = pd.to_numeric(record.get("standard_value"), errors="coerce")
            if str(record.get("standard_units", "")).lower() in {"um", "µm"} and pd.notna(activity_value):
                activity_value *= 1000.0
            rows.append(
                {
                    "compound_id": f"CHEMBL_{mol_chembl_id}",
                    "smiles": smiles,
                    "target_name": target_name,
                    "target_chembl_id": canonical_target_id,
                    "activity_type": record.get("standard_type") or record.get("activity_type") or "unknown",
                    "activity_value": activity_value,
                    "activity_class": 1 if pd.notna(activity_value) and activity_value <= source_cfg.activity_cutoff_nm else 0,
                    "assay_type": record.get("assay_type") or "biochemical",
                    "mechanistic_class": "unknown",
                    "cell_line": record.get("cell_id"),
                    "source": "chembl",
                    "confidence": int(record.get("confidence_score") or 0),
                    "reference": str(record.get("document_chembl_id") or record.get("assay_chembl_id")),
                    "standard_relation": record.get("standard_relation") or "=",
                    "publication_year": record.get("year"),
                }
            )
    return _drop_invalid_rows(_ensure_columns(pd.DataFrame(rows)), "chembl")


def load_bindingdb_compounds(config: DictConfig) -> pd.DataFrame:
    """Load BindingDB TSV exports and normalize them into the common schema."""
    source_cfg = config.data.compound_sources.bindingdb
    if not source_cfg.enabled:
        return _empty_frame()
    file_path = Path(source_cfg.file)
    if not file_path.exists():
        LOGGER.warning("bindingdb: file missing at %s; returning empty dataframe.", file_path)
        return _empty_frame()
    desired_cols = [
        "Target Name",
        "Ligand SMILES",
        "Ki (nM)",
        "IC50 (nM)",
        "BindingDB MonomerID",
        "Target Source Organism According to Curator or DataSource",
        "Article DOI",
        "PMID",
        "Date of publication",
    ]
    header = pd.read_csv(file_path, sep="\t", nrows=0)
    usecols = [column for column in desired_cols if column in header.columns]
    rows = []
    chunk_iter = pd.read_csv(
        file_path,
        sep="\t",
        usecols=usecols,
        chunksize=200_000,
        low_memory=False,
    )
    for raw in chunk_iter:
        for _, row in raw.iterrows():
            target_label = str(row.get("Target Name", "")).strip()
            if target_label not in TARGET_MAP:
                continue
            target_name, chembl_id = TARGET_MAP[target_label]
            ki = pd.to_numeric(row.get("Ki (nM)"), errors="coerce")
            ic50 = pd.to_numeric(row.get("IC50 (nM)"), errors="coerce")
            activity_type = "Ki" if pd.notna(ki) else "IC50"
            activity_value = ki if pd.notna(ki) else ic50
            if pd.isna(activity_value):
                continue
            # BindingDB exports are heavily enriched for measurable binders; using only the coarse
            # `<= ki_cutoff_nm` threshold tends to label essentially everything as "active", which
            # breaks binary training metrics (AUROC). We therefore define a stricter potency split:
            #   active: <= 100 nM
            # inactive: >= 1000 nM
            # and drop ambiguous measurements between those bounds.
            active_nm = float(getattr(source_cfg, "active_nm", 100.0))
            inactive_nm = float(getattr(source_cfg, "inactive_nm", 1000.0))
            if activity_value <= active_nm:
                activity_class = 1
            elif activity_value >= inactive_nm:
                activity_class = 0
            else:
                continue
            rows.append(
                {
                    "compound_id": f"BDB_{row.get('BindingDB MonomerID', row.name)}",
                    "smiles": row.get("Ligand SMILES"),
                    "target_name": target_name,
                    "target_chembl_id": chembl_id,
                    "activity_type": activity_type,
                    "activity_value": activity_value,
                    "activity_class": activity_class,
                    "assay_type": row.get("Assay Type", "biochemical"),
                    "mechanistic_class": "unknown",
                    "cell_line": row.get("Target Source Organism According to Curator or DataSource"),
                    "source": "bindingdb",
                    "confidence": 8,
                    "reference": str(row.get("Article DOI") or row.get("PMID") or "bindingdb"),
                    "standard_relation": "=",
                    "publication_year": row.get("Date of publication"),
                }
            )
    return _drop_invalid_rows(_ensure_columns(pd.DataFrame(rows)), "bindingdb")


def load_pubchem_compounds(config: DictConfig) -> pd.DataFrame:
    """Load PubChem BioAssay outcomes via the REST API for configured assay IDs."""
    source_cfg = config.data.compound_sources.pubchem
    if not source_cfg.enabled:
        return _empty_frame()
    rows = []
    for aid in source_cfg.bioassay_ids:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/CSV"
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            assay_df = pd.read_csv(pd.io.common.StringIO(response.text))
        except Exception as exc:
            LOGGER.warning("pubchem: failed to load assay %s: %s", aid, exc)
            continue
        smiles_col = next((c for c in assay_df.columns if "smiles" in c.lower()), None)
        outcome_col = next((c for c in assay_df.columns if "activity_outcome" in c.lower()), None)
        cid_col = next((c for c in assay_df.columns if c.lower() == "cid"), None)
        if not smiles_col or not outcome_col:
            continue
        for _, row in assay_df.iterrows():
            outcome = str(row[outcome_col]).lower()
            # PubChem uses "Inactive" / "Inconclusive" — check inactive *before* active because
            # the substring "active" appears inside "inactive".
            if "inactive" in outcome:
                activity_class = 0
                activity_type = "inactive"
            elif "active" in outcome:
                activity_class = 1
                activity_type = "active"
            else:
                activity_class = -1
                activity_type = "unknown"
            rows.append(
                {
                    "compound_id": f"PUBCHEM_{row.get(cid_col, row.name)}",
                    "smiles": row[smiles_col],
                    "target_name": "TOP1",
                    "target_chembl_id": "CHEMBL1293269",
                    "activity_type": activity_type,
                    "activity_value": pd.NA,
                    "activity_class": activity_class,
                    "assay_type": "bioassay",
                    "mechanistic_class": "unknown",
                    "cell_line": pd.NA,
                    "source": "pubchem",
                    "confidence": 6,
                    "reference": f"PubChemAID:{aid}",
                    "standard_relation": "=",
                    "publication_year": pd.NA,
                }
            )
    return _drop_invalid_rows(_ensure_columns(pd.DataFrame(rows)), "pubchem")


def load_literature_compounds(config: DictConfig) -> pd.DataFrame:
    """Load locally curated literature compounds from CSV if available."""
    source_cfg = config.data.compound_sources.literature_curated
    if not source_cfg.enabled:
        return _empty_frame()
    file_path = Path(source_cfg.file)
    if not file_path.exists():
        LOGGER.warning("literature: file missing at %s; returning empty dataframe.", file_path)
        return _empty_frame()
    df = pd.read_csv(file_path)
    if "compound_id" not in df.columns:
        df["compound_id"] = [f"LIT_{idx}" for idx in range(len(df))]
    if "source" not in df.columns:
        df["source"] = "literature"
    if "confidence" not in df.columns:
        df["confidence"] = 9
    if "mechanistic_class" not in df.columns:
        df["mechanistic_class"] = "unknown"
    return _drop_invalid_rows(_ensure_columns(df), "literature")


def merge_compound_sources(*dataframes: pd.DataFrame) -> pd.DataFrame:
    """Concatenate source dataframes into a unified schema with deterministic ordering."""
    valid_frames = [df for df in dataframes if df is not None and not df.empty]
    if not valid_frames:
        return _empty_frame()
    merged = pd.concat([_ensure_columns(df) for df in valid_frames], ignore_index=True)
    merged["activity_value"] = pd.to_numeric(merged["activity_value"], errors="coerce")
    merged["activity_class"] = pd.to_numeric(merged["activity_class"], errors="coerce").fillna(-1).astype(int)
    merged["confidence"] = pd.to_numeric(merged["confidence"], errors="coerce").fillna(0).astype(int)
    merged = _drop_invalid_rows(merged, "merged")
    return merged.reset_index(drop=True)
