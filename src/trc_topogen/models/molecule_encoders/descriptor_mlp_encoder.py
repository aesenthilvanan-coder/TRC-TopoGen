"""Descriptor-only MLP encoder used for ablations and descriptor baselines."""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn


class DescriptorMLPEncoder(nn.Module):
    """Project concatenated molecular descriptors and fingerprints into a dense embedding."""

    def __init__(self, config: DictConfig, input_dim: int | None = None):
        super().__init__()
        cfg = config.model.molecule_encoder.descriptor_mlp
        current_input_dim = int(input_dim or cfg.input_dim)
        dims = [current_input_dim, *list(cfg.hidden_dims), int(cfg.output_dim)]
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            if out_dim != dims[-1]:
                layers.extend([nn.ReLU(), nn.Dropout(float(cfg.dropout))])
        self.network = nn.Sequential(*layers)

    def forward(self, descriptors):
        return self.network(descriptors)
