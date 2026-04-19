"""Helpers for loading processed genomic windows and raw track configuration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import DictConfig


def get_track_files(config: DictConfig) -> dict[str, list[str]]:
    """Return configured genomic track file paths by assay name."""
    return {track_name: list(track_cfg.files) for track_name, track_cfg in config.data.genomics.signal_tracks.items()}


def load_processed_windows(path: str | Path) -> pd.DataFrame:
    """Load processed genomic windows from parquet."""
    return pd.read_parquet(path)
