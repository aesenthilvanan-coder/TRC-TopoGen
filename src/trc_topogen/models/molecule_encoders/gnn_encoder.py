"""Message-passing GNN encoder for molecular graphs with edge-aware updates."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool


class GNNEncoder(nn.Module):
    """Encode molecular graphs with stacked edge-aware GINE layers."""

    def __init__(self, config: DictConfig):
        super().__init__()
        gnn_cfg = config.model.molecule_encoder.gnn
        atom_dim = int(config.model.atom_features.total_dim)
        bond_dim = int(config.model.bond_features.total_dim)
        self.num_layers = int(gnn_cfg.num_layers)
        self.hidden_dim = int(gnn_cfg.hidden_dim)
        self.output_dim = int(gnn_cfg.output_dim)
        self.dropout = float(gnn_cfg.dropout)

        self.input_proj = nn.Linear(atom_dim, self.hidden_dim)
        self.edge_proj = nn.Linear(bond_dim, self.hidden_dim)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.eps = nn.ParameterList()
        for _ in range(self.num_layers):
            mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
            )
            conv = GINEConv(mlp, edge_dim=self.hidden_dim, train_eps=True)
            self.layers.append(conv)
            self.norms.append(nn.BatchNorm1d(self.hidden_dim))
            self.eps.append(nn.Parameter(torch.zeros(1)))
        self.out_proj = nn.Linear(self.hidden_dim * 2, self.output_dim)

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.input_proj(data.x)
        edge_attr = self.edge_proj(data.edge_attr)
        for idx, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            residual = x
            update = layer((1.0 + self.eps[idx]) * x, data.edge_index, edge_attr)
            x = norm(update)
            x = torch.relu(x)
            x = torch.dropout(x, self.dropout, train=self.training)
            x = x + residual
        pooled = torch.cat([global_mean_pool(x, data.batch), global_max_pool(x, data.batch)], dim=-1)
        return self.out_proj(pooled), x
