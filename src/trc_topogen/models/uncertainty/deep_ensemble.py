"""Deep ensemble utility for aggregating independent predictive models."""

from __future__ import annotations

import torch
from torch import nn


class DeepEnsemble(nn.Module):
    """Aggregate multiple independently trained models into mean and variance estimates."""

    def __init__(self, models: list[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, *args, **kwargs) -> dict[str, torch.Tensor]:
        outputs = [model(*args, **kwargs) for model in self.models]
        logits = torch.stack([out["logits"] if isinstance(out, dict) else out for out in outputs], dim=0)
        return {"mean": logits.mean(dim=0), "std": logits.std(dim=0)}
