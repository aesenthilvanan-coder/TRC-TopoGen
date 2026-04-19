"""Bias MVP proxy AUROC."""

from __future__ import annotations

import numpy as np

from trc_topogen.evaluation.bias_metrics import compute_bias_metrics


def test_bias_proxy_auroc_perfect_ranking():
    rng = np.random.default_rng(0)
    n = 40
    ratio_true = rng.normal(size=n).astype(np.float64)
    order = np.argsort(ratio_true)
    ratio_pred = np.zeros(n, dtype=np.float64)
    ratio_pred[order] = np.linspace(0.01, 0.99, n)
    m = compute_bias_metrics(
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        np.zeros(n),
        ratio_true,
        ratio_pred,
    )
    assert m["bias_proxy_auroc"] > 0.85
