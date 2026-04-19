"""Cleavage complex stabilization predictor."""

from __future__ import annotations

from omegaconf import DictConfig

from trc_topogen.models.predictors.activity_predictor import ActivityPredictor


class TrapPredictor(ActivityPredictor):
    """Predict trapping propensity with the same encoder-head pattern as activity prediction."""

    def __init__(self, config: DictConfig):
        super().__init__(config, predictor_key="trap_predictor")
