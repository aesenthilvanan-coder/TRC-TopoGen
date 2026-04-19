"""Tests for training metrics."""

from __future__ import annotations

import numpy as np

from trc_topogen.training.metrics import compute_rank_enrichment, compute_rmse


def test_rmse_zero_for_identical_vectors():
    y = np.array([1.0, 2.0, 3.0])
    assert compute_rmse(y, y) == 0.0


def test_rank_enrichment_is_nonnegative():
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    assert compute_rank_enrichment(scores, labels) >= 0.0
