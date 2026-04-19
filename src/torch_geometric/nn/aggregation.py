"""Aggregation operators (subset)."""

from __future__ import annotations

import torch
from torch import nn


class AttentionalAggregation(nn.Module):
    """Attentional readout over nodes.

Given gate network `gate_nn` producing a scalar per node, compute softmax weights
per graph and return weighted sum of node embeddings.
"""

    def __init__(self, gate_nn: nn.Module):
        super().__init__()
        self.gate_nn = gate_nn

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        if batch is None:
            logits = self.gate_nn(x).squeeze(-1)
            weights = torch.softmax(logits, dim=0).unsqueeze(-1)
            return (weights * x).sum(dim=0, keepdim=True)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
        out = torch.zeros((num_graphs, x.shape[-1]), dtype=x.dtype, device=x.device)
        logits = self.gate_nn(x).squeeze(-1)
        for g in range(num_graphs):
            mask = batch == g
            if not torch.any(mask):
                continue
            lg = logits[mask]
            w = torch.softmax(lg, dim=0).unsqueeze(-1)
            out[g] = (w * x[mask]).sum(dim=0)
        return out

