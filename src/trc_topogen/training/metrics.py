"""Evaluation metrics for classification, regression, ranking, and uncertainty calibration."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from scipy.stats import pearsonr, spearmanr


def compute_auroc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_pred))


def compute_auprc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_pred))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def compute_pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(pearsonr(y_true, y_pred)[0])


def compute_spearman_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(spearmanr(y_true, y_pred)[0])


def compute_calibration_error(
    y_true: np.ndarray,
    y_pred_mean: np.ndarray,
    y_pred_std: np.ndarray,
    n_bins: int = 10,
) -> float:
    abs_error = np.abs(y_true - y_pred_mean)
    uncertainty = np.asarray(y_pred_std)
    bins = np.linspace(uncertainty.min(), uncertainty.max() + 1e-8, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (uncertainty >= lower) & (uncertainty < upper)
        if mask.sum() == 0:
            continue
        ece += abs(abs_error[mask].mean() - uncertainty[mask].mean()) * mask.mean()
    return float(ece)


def compute_generator_token_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
) -> float:
    """Top-1 accuracy over sequence positions (SELFIES tokens), excluding padding."""
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        mask = targets != ignore_index
        denom = int(mask.sum().item())
        if denom == 0:
            return 0.0
        correct = ((preds == targets) & mask).sum().item()
        return float(correct / denom)


def compute_rank_enrichment(scores: np.ndarray, labels: np.ndarray, top_fraction: float = 0.1) -> float:
    n_top = max(1, int(len(scores) * top_fraction))
    order = np.argsort(scores)[::-1]
    top_hits = labels[order][:n_top].sum()
    baseline = labels.mean() * n_top if len(labels) else 1.0
    if baseline == 0:
        return 0.0
    return float(top_hits / baseline)
