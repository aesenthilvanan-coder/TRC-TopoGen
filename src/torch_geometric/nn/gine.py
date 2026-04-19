"""A minimal edge-aware GINE convolution.

This is *not* a full reproduction of PyG's implementation, but matches the calling
convention used by TRC-TopoGen (`conv(x, edge_index, edge_attr)`).
"""

from __future__ import annotations

import torch
from torch import nn


class GINEConv(nn.Module):
    """Graph Isomorphism Network with Edge features (simplified)."""

    def __init__(self, nn_module: nn.Module, edge_dim: int, train_eps: bool = True):
        super().__init__()
        self.nn = nn_module
        self.edge_lin = nn.Linear(edge_dim, nn_module[0].in_features, bias=False) if edge_dim else None
        if train_eps:
            self.eps = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("eps", torch.zeros(1))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.nn((1.0 + self.eps) * x)

        src = edge_index[0]
        dst = edge_index[1]
        msg = x[src]
        if edge_attr is not None and edge_attr.numel() > 0:
            if self.edge_lin is None:
                raise ValueError("edge_attr provided but edge_dim was not set.")
            msg = msg + self.edge_lin(edge_attr)
        msg = torch.relu(msg)
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, msg)
        out = (1.0 + self.eps) * x + agg
        return self.nn(out)

