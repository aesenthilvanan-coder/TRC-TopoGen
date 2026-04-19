"""Predictive-model metric bundles."""

from __future__ import annotations

import numpy as np

from trc_topogen.training.metrics import (
    compute_auprc,
    compute_auroc,
    compute_mae,
    compute_pearson_r,
    compute_r2,
    compute_rmse,
    compute_spearman_r,
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"auroc": compute_auroc(y_true, y_pred), "auprc": compute_auprc(y_true, y_pred)}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
        "r2": compute_r2(y_true, y_pred),
        "pearson_r": compute_pearson_r(y_true, y_pred),
        "spearman_r": compute_spearman_r(y_true, y_pred),
    }
