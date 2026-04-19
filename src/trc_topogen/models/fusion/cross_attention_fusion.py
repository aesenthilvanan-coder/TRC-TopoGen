"""Multi-head cross-attention fusion for molecule, context, and target embeddings."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


class CrossAttentionFusion(nn.Module):
    """Fuse molecular, context, and target embeddings through cross-attention."""

    def __init__(self, config: DictConfig):
        super().__init__()
        self.mol_dim = int(config.model.molecule_encoder.graph_transformer.output_dim)
        self.context_dim = int(config.model.context_encoder.output_dim)
        self.target_dim = int(config.model.target_encoder.embedding_dim)
        self.num_heads = int(config.model.fusion.num_heads)
        self.output_dim = int(config.model.fusion.output_dim)
        self.query = nn.Linear(self.mol_dim, self.output_dim)
        self.context_key = nn.Linear(self.context_dim, self.output_dim)
        self.context_value = nn.Linear(self.context_dim, self.output_dim)
        self.target_key = nn.Linear(self.target_dim, self.output_dim)
        self.target_value = nn.Linear(self.target_dim, self.output_dim)
        self.attn = nn.MultiheadAttention(self.output_dim, self.num_heads, batch_first=True)
        self.out = nn.Linear(self.output_dim + self.mol_dim, self.output_dim)

    def forward(
        self,
        mol_emb: torch.Tensor,
        context_emb: torch.Tensor,
        target_emb: torch.Tensor,
    ) -> torch.Tensor:
        query = self.query(mol_emb).unsqueeze(1)
        key_tokens = torch.stack(
            [self.context_key(context_emb), self.target_key(target_emb)],
            dim=1,
        )
        value_tokens = torch.stack(
            [self.context_value(context_emb), self.target_value(target_emb)],
            dim=1,
        )
        attended, _ = self.attn(query=query, key=key_tokens, value=value_tokens)
        attended = attended.squeeze(1)
        return self.out(torch.cat([mol_emb, attended], dim=-1))
