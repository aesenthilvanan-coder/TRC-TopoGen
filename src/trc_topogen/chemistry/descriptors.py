"""Descriptor calculation, filtering, and training-only scaler utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler

from trc_topogen.utils.io import load_json, save_json, save_pickle


EXCLUDED_3D_DESCRIPTOR_PREFIXES = (
    "PMI",
    "NPR",
    "RadiusOfGyration",
    "InertialShapeFactor",
    "Eccentricity",
    "SpherocityIndex",
    "Asphericity",
    "PBF",
)


def get_rdkit_2d_descriptor_names(limit: int = 200) -> list[str]:
    """Return up to 200 stable RDKit 2D descriptor names, excluding 3D-only terms."""
    names = []
    for name, _ in Descriptors.descList:
        if name.startswith(EXCLUDED_3D_DESCRIPTOR_PREFIXES):
            continue
        names.append(name)
    return names[:limit]


def compute_descriptor_row(mol: Chem.Mol, descriptor_names: Iterable[str]) -> dict[str, float]:
    """Compute one descriptor row for a molecule."""
    row: dict[str, float] = {}
    for name in descriptor_names:
        fn = getattr(Descriptors, name)
        try:
            value = float(fn(mol))
        except Exception:
            value = np.nan
        row[name] = value
    return row


def compute_descriptor_matrix(
    mols: Iterable[Chem.Mol],
    descriptor_names: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute a dense descriptor matrix for a collection of molecules."""
    descriptor_names = list(descriptor_names or get_rdkit_2d_descriptor_names())
    rows = [compute_descriptor_row(mol, descriptor_names) for mol in mols]
    return pd.DataFrame(rows, columns=descriptor_names)


def filter_descriptor_columns(descriptor_df: pd.DataFrame, nan_threshold: float = 0.10) -> pd.DataFrame:
    """Drop descriptor columns with too many NaNs or zero variance."""
    nan_fraction = descriptor_df.isna().mean()
    keep = nan_fraction[nan_fraction <= nan_threshold].index.tolist()
    filtered = descriptor_df.loc[:, keep]
    variances = filtered.var(axis=0, skipna=True)
    keep = variances[variances > 0].index.tolist()
    return filtered.loc[:, keep]


def fit_and_save_descriptor_scaler(
    train_df: pd.DataFrame,
    descriptor_df: pd.DataFrame,
    output_dir: str | Path,
    split_ids_path: str | Path | None = None,
) -> StandardScaler:
    """Fit a descriptor scaler on training compounds only and persist scaler metadata."""
    if split_ids_path is not None and Path(split_ids_path).exists():
        split_ids = load_json(split_ids_path)
        forbidden = set(split_ids.get("val_compound_ids", [])) | set(split_ids.get("test_compound_ids", []))
        overlap = forbidden & set(train_df["compound_id"].astype(str))
        if overlap:
            raise ValueError("Training descriptor scaler received validation/test compound IDs.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean_df = descriptor_df.fillna(descriptor_df.median(numeric_only=True))
    scaler = StandardScaler()
    scaler.fit(clean_df.values)
    save_pickle(scaler, output_dir / "descriptor_scaler.pkl")
    save_json(
        {
            "descriptor_columns": clean_df.columns.tolist(),
            "n_features": int(clean_df.shape[1]),
        },
        output_dir / "descriptor_scaler_metadata.json",
    )
    return scaler


def load_descriptor_scaler(output_dir: str | Path) -> tuple[StandardScaler, list[str]]:
    """Load a previously fitted descriptor scaler and its feature column order."""
    output_dir = Path(output_dir)
    from trc_topogen.utils.io import load_pickle

    scaler = load_pickle(output_dir / "descriptor_scaler.pkl")
    metadata = load_json(output_dir / "descriptor_scaler_metadata.json")
    return scaler, list(metadata["descriptor_columns"])


def transform_descriptor_matrix(
    descriptor_df: pd.DataFrame,
    scaler: StandardScaler,
    descriptor_columns: list[str],
) -> np.ndarray:
    """Reindex and scale descriptor columns using train-only statistics."""
    aligned = descriptor_df.reindex(columns=descriptor_columns)
    aligned = aligned.fillna(aligned.median(numeric_only=True)).fillna(0.0)
    return scaler.transform(aligned.values)
