"""Construct generator models from ``config.model.generator.type``."""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn


def build_conditional_generator(config: DictConfig) -> nn.Module:
    """Return the configured generative model (default: ``ConditionalGraphVAE``)."""
    kind = str(getattr(config.model.generator, "type", "conditional_graph_vae")).lower()
    if kind == "conditional_graph_vae":
        from trc_topogen.models.generators.conditional_graph_vae import ConditionalGraphVAE

        return ConditionalGraphVAE(config)
    if kind == "selfies_transformer":
        from trc_topogen.models.generators.selfies_transformer import SELFIESTransformerGenerator

        return SELFIESTransformerGenerator(config)
    if kind in {"diffusion_graph", "diffusion"}:
        from trc_topogen.models.generators.diffusion_graph import LatentDiffusionConditionalGraphVAE

        return LatentDiffusionConditionalGraphVAE(config)
    raise ValueError(f"Unknown config.model.generator.type: {kind!r}")
