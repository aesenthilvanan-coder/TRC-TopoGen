"""Context encoders that map genomic feature vectors to dense embeddings."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn


class MLPContextEncoder(nn.Module):
    """Encode 32-dimensional genomic feature vectors with an MLP."""

    def __init__(self, config: DictConfig):
        super().__init__()
        cfg = config.model.context_encoder
        dims = [cfg.input_dim, *list(cfg.hidden_dims), cfg.output_dim]
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            if out_dim != cfg.output_dim:
                if cfg.use_layer_norm:
                    layers.append(nn.LayerNorm(out_dim))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(cfg.dropout))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TransformerContextEncoder(nn.Module):
    """Encode genomic context either as feature tokens or neighboring-window sequences."""

    def __init__(self, config: DictConfig):
        super().__init__()
        ctx_cfg = config.model.context_encoder
        tr_cfg = ctx_cfg.transformer
        self.input_dim = int(ctx_cfg.input_dim)
        self.output_dim = int(ctx_cfg.output_dim)
        self.hidden_dim = int(tr_cfg.hidden_dim)
        self.feature_projection = nn.Linear(1, self.hidden_dim)
        self.position_embedding = nn.Parameter(torch.randn(128, self.hidden_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=int(tr_cfg.num_heads),
            dropout=float(tr_cfg.dropout),
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(tr_cfg.num_layers))
        self.output_projection = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            tokens = x.unsqueeze(-1)
            tokens = self.feature_projection(tokens)
            tokens = tokens + self.position_embedding[: tokens.size(1)].unsqueeze(0)
            encoded = self.encoder(tokens)
            pooled = encoded.mean(dim=1)
            return self.output_projection(pooled)
        if x.dim() == 3:
            batch, windows, features = x.shape
            flattened = x.reshape(batch, windows * features, 1)
            tokens = self.feature_projection(flattened)
            tokens = tokens + self.position_embedding[: tokens.size(1)].unsqueeze(0)
            encoded = self.encoder(tokens)
            pooled = encoded.mean(dim=1)
            return self.output_projection(pooled)
        raise ValueError(f"Unexpected context input shape: {tuple(x.shape)}")
