"""MC Dropout wrapper for uncertainty-aware inference."""

from __future__ import annotations

import torch
from torch import nn


class MCDropoutWrapper:
    """Run repeated stochastic forward passes with dropout enabled at inference time."""

    def __init__(self, model: nn.Module, n_samples: int = 20):
        self.model = model
        self.n_samples = n_samples

    @staticmethod
    def enable_dropout(model: nn.Module) -> None:
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def predict(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        self.enable_dropout(self.model)
        outputs = []
        for _ in range(self.n_samples):
            pred = self.model(*args, **kwargs)
            if isinstance(pred, dict):
                pred = pred["bias_ratio"]
            outputs.append(pred)
        stacked = torch.stack(outputs, dim=0)
        return stacked.mean(dim=0), stacked.std(dim=0)
