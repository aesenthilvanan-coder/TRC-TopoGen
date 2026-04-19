"""Factory for common learning-rate schedulers used by TRC-TopoGen."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, ReduceLROnPlateau


def build_scheduler(optimizer: Optimizer, scheduler_name: str, **kwargs):
    """Create a named scheduler with sensible defaults."""
    if scheduler_name == "cosine_with_warmup":
        total_epochs = int(kwargs.get("epochs", 100))
        warmup_epochs = int(kwargs.get("warmup_epochs", 5))
        min_lr = float(kwargs.get("min_lr", 1e-6))

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return max(epoch + 1, 1) / max(warmup_epochs, 1)
            progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return max(min_lr / kwargs.get("lr", 1e-3), cosine)

        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    if scheduler_name == "reduce_on_plateau":
        return ReduceLROnPlateau(
            optimizer,
            patience=int(kwargs.get("patience", 10)),
            factor=float(kwargs.get("factor", 0.5)),
            min_lr=float(kwargs.get("min_lr", 1e-7)),
        )
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=int(kwargs.get("epochs", 100)))
    return None
