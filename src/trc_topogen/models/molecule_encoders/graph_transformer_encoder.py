"""Graph Transformer encoder using edge-aware TransformerConv and GraphNorm."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import AttentionalAggregation, GraphNorm, TransformerConv


class GraphTransformerEncoder(nn.Module):
    """Encode molecular graphs with edge-aware neighborhood attention."""

    def __init__(self, config: DictConfig):
        super().__init__()
        cfg = config.model.molecule_encoder.graph_transformer
        atom_dim = int(config.model.atom_features.total_dim)
        bond_dim = int(config.model.bond_features.total_dim)
        self.hidden_dim = int(cfg.hidden_dim)
        self.output_dim = int(cfg.output_dim)
        self.num_layers = int(cfg.num_layers)
        self.num_heads = int(cfg.num_heads)
        self.dropout = float(cfg.dropout)
        self.edge_dim = int(cfg.edge_dim)

        self.atom_proj = nn.Linear(atom_dim, self.hidden_dim)
        self.edge_proj = nn.Linear(bond_dim, self.edge_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        head_dim = self.hidden_dim // self.num_heads
        for _ in range(self.num_layers):
            self.layers.append(
                TransformerConv(
                    self.hidden_dim,
                    head_dim,
                    heads=self.num_heads,
                    concat=True,
                    dropout=self.dropout,
                    edge_dim=self.edge_dim,
                    beta=False,
                )
            )
            self.norms.append(GraphNorm(self.hidden_dim))
            self.ffns.append(
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim * 2),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                )
            )
        self.readout = AttentionalAggregation(nn.Linear(self.hidden_dim, 1))
        self.output_proj = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.atom_proj(data.x)
        edge_attr = self.edge_proj(data.edge_attr)
        for conv, norm, ffn in zip(self.layers, self.norms, self.ffns):
            attn_out = conv(x, data.edge_index, edge_attr)
            x = norm(x + attn_out, data.batch)
            x = norm(x + ffn(x), data.batch)
        pooled = self.readout(x, data.batch)
        return self.output_proj(pooled), x
