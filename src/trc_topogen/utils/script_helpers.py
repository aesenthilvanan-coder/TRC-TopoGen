"""Shared helpers for executable scripts in the TRC-TopoGen pipeline."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from trc_topogen.utils.config import load_config, save_config_snapshot
from trc_topogen.utils.logging import setup_logging
from trc_topogen.utils.reproducibility import save_run_metadata, set_global_seed


def bootstrap_run(script_name: str, experiment: str | None = None):
    """Load config, seed RNGs, initialize logging, and create a timestamped output directory."""
    experiment = experiment or os.environ.get("TRC_TOPOGEN_EXPERIMENT")
    config = load_config(experiment=experiment)
    set_global_seed(int(config.training.seed))
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config.training.outputs.root) / script_name / timestamp
    logger = setup_logging(output_dir)
    save_run_metadata(output_dir, config)
    save_config_snapshot(config, output_dir / "config_snapshot.yaml")
    return config, output_dir, logger


def load_compound_splits(root: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load standard train/val/test compound splits."""
    root = root or Path(".")
    base = root / "data" / "processed" / "compounds"
    return {
        "train": pd.read_parquet(base / "train.parquet"),
        "val": pd.read_parquet(base / "val.parquet"),
        "test": pd.read_parquet(base / "test.parquet"),
    }


def load_windows(root: Path | None = None) -> pd.DataFrame:
    """Load processed genomic windows."""
    root = root or Path(".")
    return pd.read_parquet(root / "data" / "processed" / "genomic_windows" / "windows.parquet")
