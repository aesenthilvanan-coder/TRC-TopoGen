"""Global pooling helpers."""

from __future__ import annotations

import torch


def global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Mean pool node embeddings per graph."""
    if batch is None:
        return x.mean(dim=0, keepdim=True)
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    out = torch.zeros((num_graphs, x.shape[-1]), dtype=x.dtype, device=x.device)
    counts = torch.zeros((num_graphs, 1), dtype=x.dtype, device=x.device)
    out.index_add_(0, batch, x)
    ones = torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
    counts.index_add_(0, batch, ones)
    return out / torch.clamp(counts, min=1.0)


def global_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """Max pool node embeddings per graph."""
    if batch is None:
        return x.max(dim=0, keepdim=True).values
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
    out = torch.full((num_graphs, x.shape[-1]), -torch.inf, dtype=x.dtype, device=x.device)
    for g in range(num_graphs):
        mask = batch == g
        if torch.any(mask):
            out[g] = x[mask].max(dim=0).values
    out = torch.nan_to_num(out, neginf=0.0)
    return out

