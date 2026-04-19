"""Gated bilinear fusion as an alternative to attention-based multimodal fusion."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


class GatedBilinearFusion(nn.Module):
    """Fuse modality embeddings with bilinear interactions and a learned gate."""

    def __init__(self, config: DictConfig):
        super().__init__()
        mol_dim = int(config.model.bias_predictor.mol_dim)
        context_dim = int(config.model.bias_predictor.context_dim)
        target_dim = int(config.model.bias_predictor.target_dim)
        out_dim = int(config.model.fusion.output_dim)
        self.context_proj = nn.Linear(context_dim, out_dim)
        self.target_proj = nn.Linear(target_dim, out_dim)
        self.bilinear = nn.Bilinear(mol_dim, context_dim + target_dim, out_dim)
        self.gate = nn.Sequential(nn.Linear(mol_dim + context_dim + target_dim, out_dim), nn.Sigmoid())

    def forward(self, mol_emb: torch.Tensor, context_emb: torch.Tensor, target_emb: torch.Tensor) -> torch.Tensor:
        joint = torch.cat([context_emb, target_emb], dim=-1)
        fused = self.bilinear(mol_emb, joint) + self.context_proj(context_emb) + self.target_proj(target_emb)
        gate = self.gate(torch.cat([mol_emb, context_emb, target_emb], dim=-1))
        return fused * gate
