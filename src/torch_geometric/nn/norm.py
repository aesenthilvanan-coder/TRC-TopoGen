"""Normalization layers (subset)."""

from __future__ import annotations

import torch
from torch import nn


class GraphNorm(nn.Module):
    """Per-graph feature normalization.

This approximates PyG's GraphNorm: normalize node features per graph in a batch.
"""

    def __init__(self, hidden_dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if batch is None:
            mean = x.mean(dim=0, keepdim=True)
            var = x.var(dim=0, unbiased=False, keepdim=True)
            return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias

        out = torch.empty_like(x)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        for g in range(num_graphs):
            mask = batch == g
            if not torch.any(mask):
                continue
            xg = x[mask]
            mean = xg.mean(dim=0, keepdim=True)
            var = xg.var(dim=0, unbiased=False, keepdim=True)
            out[mask] = (xg - mean) / torch.sqrt(var + self.eps)
        return out * self.weight + self.bias

