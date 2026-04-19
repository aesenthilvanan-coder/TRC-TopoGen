"""Genomic context vectors for conditional generation and RL (spec Part 17: context selection)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


def _feature_columns(config: DictConfig, windows: pd.DataFrame) -> list[str]:
    cols = [c for c in list(config.genomics.trc_score.include_features) if c in windows.columns]
    if cols:
        return cols
    return [c for c in windows.columns if c not in {"window_id", "chromosome", "start", "end", "trc_hotspot", "trc_score"}]


def _load_custom_vector(path: str | Path, dim: int) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"custom context file not found: {p}")
    if p.suffix.lower() in {".npy"}:
        vec = np.load(p).astype(np.float32).reshape(-1)
    elif p.suffix.lower() in {".pt", ".pth"}:
        t = torch.load(p, map_location="cpu")
        if isinstance(t, dict) and "vector" in t:
            t = t["vector"]
        vec = np.asarray(t, dtype=np.float32).reshape(-1)
    else:
        row = pd.read_csv(p, nrows=1).select_dtypes(include=[np.number]).values
        vec = row.astype(np.float32).reshape(-1)
    out = np.zeros(dim, dtype=np.float32)
    n = min(len(vec), dim)
    out[:n] = vec[:n]
    return out


def build_condition_vector_numpy(config: DictConfig, windows: pd.DataFrame) -> np.ndarray:
    """Return a ``condition_dim`` float vector from ``windows`` per ``training.rl_optimization.context_mode``."""
    dim = int(config.model.generator.condition_dim)
    ro = config.training.rl_optimization
    mode = str(getattr(ro, "context_mode", "hotspot_mean")).lower().replace("-", "_")
    feature_cols = _feature_columns(config, windows)
    if not feature_cols:
        logger.warning("No numeric feature columns for context vector; returning zeros.")
        return np.zeros(dim, dtype=np.float32)

    def _mean_of(subset: pd.DataFrame) -> np.ndarray:
        if subset.empty:
            return np.zeros(dim, dtype=np.float32)
        base = subset[feature_cols].fillna(0.0).mean().values.astype(np.float32)
        out = np.zeros(dim, dtype=np.float32)
        out[: min(len(base), dim)] = base[: min(len(base), dim)]
        return out

    if mode in {"custom", "custom_file", "custom_context_file"}:
        path = getattr(ro, "custom_context_file", None) or getattr(ro, "context_custom_file", None)
        if not path:
            raise ValueError("context_mode=custom requires training.rl_optimization.custom_context_file")
        return _load_custom_vector(str(path), dim)

    if mode in {"cancer_subtype", "cancer", "subtype"}:
        col = getattr(ro, "cancer_context_column", None)
        val = getattr(ro, "cancer_context_value", None)
        if not col or val is None:
            raise ValueError("cancer_subtype context_mode requires cancer_context_column and cancer_context_value in config.")
        if col not in windows.columns:
            logger.warning("cancer_context_column %r missing; falling back to hotspot_mean.", col)
            mode = "hotspot_mean"
        else:
            sub = windows.loc[windows[col].astype(str) == str(val), feature_cols]
            if sub.empty:
                logger.warning("No windows for cancer filter %s=%r; falling back to global_mean.", col, val)
                return _mean_of(windows)
            return _mean_of(sub)

    if mode in {"neutral_mean", "non_hotspot_mean"}:
        if "trc_hotspot" not in windows.columns:
            logger.warning("trc_hotspot column missing; using global_mean for neutral_mean.")
            return _mean_of(windows)
        sub = windows.loc[~windows["trc_hotspot"].astype(bool), feature_cols]
        if sub.empty:
            logger.warning("No non-hotspot windows; using global_mean.")
            return _mean_of(windows)
        return _mean_of(sub)

    if mode in {"global_mean", "all_windows", "mean"}:
        return _mean_of(windows)

    # hotspot_mean (default): mean over hotspot windows, else global
    if "trc_hotspot" in windows.columns:
        hot = windows.loc[windows["trc_hotspot"].astype(bool), feature_cols]
        if not hot.empty:
            return _mean_of(hot)
        logger.warning("No hotspot windows; using global_mean for context.")
    return _mean_of(windows)


def build_condition_vector_torch(config: DictConfig, windows: pd.DataFrame, device: torch.device | None = None) -> torch.Tensor:
    arr = build_condition_vector_numpy(config, windows)
    t = torch.from_numpy(arr)
    return t if device is None else t.to(device)
