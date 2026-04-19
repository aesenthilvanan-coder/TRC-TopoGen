"""Simple concatenation-plus-MLP fusion baseline."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


class ConcatMLPFusion(nn.Module):
    """Fuse embeddings by concatenation followed by an MLP."""

    def __init__(self, config: DictConfig):
        super().__init__()
        mol_dim = int(config.model.bias_predictor.mol_dim)
        context_dim = int(config.model.bias_predictor.context_dim)
        target_dim = int(config.model.bias_predictor.target_dim)
        out_dim = int(config.model.fusion.output_dim)
        self.network = nn.Sequential(
            nn.Linear(mol_dim + context_dim + target_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(float(config.model.fusion.dropout)),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, mol_emb: torch.Tensor, context_emb: torch.Tensor, target_emb: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([mol_emb, context_emb, target_emb], dim=-1))
