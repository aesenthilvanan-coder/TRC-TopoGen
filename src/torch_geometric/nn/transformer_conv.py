"""A lightweight edge-aware TransformerConv approximation.

Implements the call signature used in this repo:
`TransformerConv(in_channels, out_channels, heads, concat, dropout, edge_dim, beta)`
and forward: `conv(x, edge_index, edge_attr) -> x_out`.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TransformerConv(nn.Module):
    """Neighborhood attention with edge conditioning (simplified)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        edge_dim: int | None = None,
        beta: bool = False,  # kept for API compatibility
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.heads = int(heads)
        self.concat = bool(concat)
        self.dropout = float(dropout)
        self.edge_dim = int(edge_dim) if edge_dim is not None else 0

        hidden = self.heads * self.out_channels
        self.q = nn.Linear(self.in_channels, hidden, bias=False)
        self.k = nn.Linear(self.in_channels, hidden, bias=False)
        self.v = nn.Linear(self.in_channels, hidden, bias=False)
        self.edge_k = nn.Linear(self.edge_dim, hidden, bias=False) if self.edge_dim else None
        self.edge_v = nn.Linear(self.edge_dim, hidden, bias=False) if self.edge_dim else None
        self.out = nn.Linear(hidden if self.concat else self.out_channels, hidden if self.concat else self.out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        if edge_index.numel() == 0:
            # No edges: return a linear projection so downstream shapes are stable.
            h = self.v(x).view(x.shape[0], self.heads, self.out_channels)
            h = h.reshape(x.shape[0], -1) if self.concat else h.mean(dim=1)
            return self.out(h)

        src = edge_index[0]
        dst = edge_index[1]

        q = self.q(x).view(x.shape[0], self.heads, self.out_channels)
        k = self.k(x).view(x.shape[0], self.heads, self.out_channels)
        v = self.v(x).view(x.shape[0], self.heads, self.out_channels)

        k_e = 0.0
        v_e = 0.0
        if self.edge_dim and edge_attr is not None and edge_attr.numel() > 0:
            k_e = self.edge_k(edge_attr).view(edge_attr.shape[0], self.heads, self.out_channels)
            v_e = self.edge_v(edge_attr).view(edge_attr.shape[0], self.heads, self.out_channels)

        # Compute attention logits per edge, per head.
        # logits_e = <q_dst, k_src + k_edge>
        logits = (q[dst] * (k[src] + k_e)).sum(dim=-1) / math.sqrt(self.out_channels)

        # Softmax per destination node and head.
        # We implement a stable softmax by grouping edges by dst.
        num_nodes = x.shape[0]
        attn = torch.zeros_like(logits)
        for node in range(num_nodes):
            mask = dst == node
            if not torch.any(mask):
                continue
            l = logits[mask]  # (E_node, H)
            l = l - l.max(dim=0, keepdim=True).values
            a = torch.softmax(l, dim=0)
            attn[mask] = a

        attn = torch.dropout(attn, self.dropout, train=self.training)
        messages = attn.unsqueeze(-1) * (v[src] + v_e)  # (E, H, C)

        out = torch.zeros((x.shape[0], self.heads, self.out_channels), dtype=x.dtype, device=x.device)
        out.index_add_(0, dst, messages)

        out = out.reshape(x.shape[0], -1) if self.concat else out.mean(dim=1)
        return self.out(out)

