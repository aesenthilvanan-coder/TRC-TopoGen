"""Tests for core loss functions."""

from __future__ import annotations

import torch

from trc_topogen.training.losses import activity_regression_loss, bias_predictor_loss
from trc_topogen.utils.config import load_config


def test_activity_regression_loss_is_nonnegative():
    pred = torch.tensor([1.0, 2.0])
    target = torch.tensor([10.0, 100.0])
    mask = torch.tensor([True, True])
    loss = activity_regression_loss(pred, target, mask)
    assert loss.item() >= 0.0


def test_bias_predictor_loss_returns_components():
    config = load_config()
    total, parts = bias_predictor_loss(
        torch.tensor([0.8, 0.2]),
        torch.tensor([0.3, 0.2]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.5, 0.0]),
        config.training.bias_predictor.loss_weights,
    )
    assert total.item() >= 0.0
    assert set(parts.keys()) == {"hotspot_bce", "neutral_bce", "ratio_mse"}
