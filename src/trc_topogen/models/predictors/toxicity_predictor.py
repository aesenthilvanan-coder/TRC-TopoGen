"""Global toxicity risk predictor."""

from __future__ import annotations

from omegaconf import DictConfig

from trc_topogen.models.predictors.activity_predictor import ActivityPredictor


class ToxicityPredictor(ActivityPredictor):
    """Predict toxicity-related probability with the shared molecular predictor architecture."""

    def __init__(self, config: DictConfig):
        super().__init__(config, predictor_key="toxicity_predictor")
