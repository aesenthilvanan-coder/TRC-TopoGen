"""Metrics specific to context-bias prediction quality."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from trc_topogen.training.metrics import compute_auroc, compute_rank_enrichment


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    r, _ = spearmanr(x, y, nan_policy="omit")
    return float(r) if np.isfinite(r) else 0.0


def compute_bias_metrics(
    hotspot_true: np.ndarray,
    hotspot_pred: np.ndarray,
    neutral_true: np.ndarray,
    neutral_pred: np.ndarray,
    ratio_true: np.ndarray,
    ratio_pred: np.ndarray,
) -> dict[str, float]:
    """Proxy labels are continuous probabilities; use rank/MSE metrics. AUROC only for strict binaries."""
    out: dict[str, float] = {
        "hotspot_spearman": _spearman(hotspot_true, hotspot_pred),
        "neutral_spearman": _spearman(neutral_true, neutral_pred),
        "hotspot_mse": float(np.mean((hotspot_true - hotspot_pred) ** 2)),
        "neutral_mse": float(np.mean((neutral_true - neutral_pred) ** 2)),
        "bias_ratio_correlation": float(np.corrcoef(ratio_true, ratio_pred)[0, 1]) if len(ratio_true) > 1 else 0.0,
    }
    hu, cu = np.unique(hotspot_true), np.unique(neutral_true)
    if len(hu) == 2 and set(hu.tolist()) == {0, 1}:
        out["hotspot_auroc"] = compute_auroc(hotspot_true, hotspot_pred)
    if len(cu) == 2 and set(cu.tolist()) == {0, 1}:
        out["neutral_auroc"] = compute_auroc(neutral_true, neutral_pred)
    if len(np.unique((hotspot_true > np.median(hotspot_true)).astype(int))) > 1:
        out["rank_enrichment_hotspot"] = compute_rank_enrichment(
            hotspot_pred, (hotspot_true > np.median(hotspot_true)).astype(int), top_fraction=0.1
        )
    # MVP Part 22: binary proxy for "bias" separability using median split on true proxy ratio.
    if len(ratio_true) > 4 and len(np.unique(ratio_true)) > 1:
        med = float(np.median(ratio_true))
        labels = (ratio_true > med).astype(int)
        if len(np.unique(labels)) == 2:
            out["bias_proxy_auroc"] = float(compute_auroc(labels, ratio_pred))
    return out
