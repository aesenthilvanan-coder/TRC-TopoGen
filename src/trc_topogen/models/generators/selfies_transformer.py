"""Conditional Transformer SELFIES generator matching ``ConditionalGraphVAE`` training / RL APIs."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from omegaconf import DictConfig

from trc_topogen.models.generators.conditional_graph_vae import ConditionalGraphVAE


class SELFIESTransformerGenerator(ConditionalGraphVAE):
    """Same encoder / latent / edge heads / sequential graph stack; causal Transformer replaces GRU."""

    def __init__(self, config: DictConfig):
        super().__init__(config)
        n_layers = int(getattr(config.model.generator, "transformer_decoder_layers", 4))
        nhead = int(getattr(config.model.generator, "transformer_nhead", 8))
        if self.hidden_dim % nhead != 0:
            raise ValueError("model.generator.hidden_dim must be divisible by transformer_nhead.")
        self.pos_emb = nn.Embedding(self.vocab.max_length, self.hidden_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=nhead,
            dim_feedforward=self.hidden_dim * 4,
            dropout=self.dropout,
            batch_first=True,
        )
        self.tf_decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.tf_mem_proj = nn.Linear(self.latent_dim + self.condition_dim, self.hidden_dim)

    def _decode_logits(self, z: torch.Tensor, condition: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        b, seq = tokens.size(0), tokens.size(1) - 1
        device = tokens.device
        mem = self.tf_mem_proj(torch.cat([z, condition], dim=-1)).unsqueeze(1)
        pos = torch.arange(seq, device=device).clamp(max=self.vocab.max_length - 1)
        x = self.token_embedding(tokens[:, :-1]) + self.pos_emb(pos).unsqueeze(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq, device=device, dtype=x.dtype)
        out = self.tf_decoder(x, mem, tgt_mask=tgt_mask)
        return self.token_head(out)
