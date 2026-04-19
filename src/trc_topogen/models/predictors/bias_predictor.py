"""Proxy-supervised predictor of hotspot versus neutral topoisomerase trapping preference."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import nn
from torch_geometric.data import Data

from trc_topogen.genomics.genomic_embedder import MLPContextEncoder, TransformerContextEncoder
from trc_topogen.models.fusion.concat_mlp_fusion import ConcatMLPFusion
from trc_topogen.models.fusion.cross_attention_fusion import CrossAttentionFusion
from trc_topogen.models.fusion.gated_bilinear_fusion import GatedBilinearFusion
from trc_topogen.models.molecule_encoders.graph_transformer_encoder import GraphTransformerEncoder


def _build_head(input_dim: int, hidden_dims: list[int], dropout: float) -> nn.Sequential:
    dims = [input_dim, *hidden_dims, 1]
    layers = []
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(in_dim, out_dim))
        if out_dim != 1:
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)


class BiasPredictor(nn.Module):
    """Predict proxy hotspot trapping, neutral trapping, and their log-ratio with MC dropout support."""

    def __init__(self, config: DictConfig):
        super().__init__()
        self.config = config
        self.eps = float(config.reward.components.trc_bias.epsilon)
        self.molecule_encoder = GraphTransformerEncoder(config)
        if str(config.model.context_encoder.type) == "transformer":
            self.context_encoder = TransformerContextEncoder(config)
        else:
            self.context_encoder = MLPContextEncoder(config)
        target_dim = int(config.model.target_encoder.embedding_dim)
        self.target_encoder = nn.Embedding(len(config.model.target_encoder.targets), target_dim)
        fusion_type = str(config.model.fusion.type)
        if fusion_type == "gated_bilinear":
            self.fusion = GatedBilinearFusion(config)
        elif fusion_type == "concat_mlp":
            self.fusion = ConcatMLPFusion(config)
        else:
            self.fusion = CrossAttentionFusion(config)
        fusion_dim = int(config.model.fusion.output_dim)
        hidden_dims = list(config.model.bias_predictor.hidden_dims)
        dropout = float(config.model.bias_predictor.dropout)
        self.hotspot_head = _build_head(fusion_dim, hidden_dims, dropout)
        self.neutral_head = _build_head(fusion_dim, hidden_dims, dropout)
        self.mc_samples = int(config.model.bias_predictor.mc_samples)

    def _single_forward(
        self,
        mol_graph: Data,
        context_features: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mol_emb, node_emb = self.molecule_encoder(mol_graph)
        context_emb = self.context_encoder(context_features)
        target_emb = self.target_encoder(target_ids)
        fused = self.fusion(mol_emb, context_emb, target_emb)
        hotspot = torch.sigmoid(self.hotspot_head(fused).squeeze(-1))
        neutral = torch.sigmoid(self.neutral_head(fused).squeeze(-1))
        bias_ratio = torch.log((hotspot + self.eps) / (neutral + self.eps))
        return {
            "hotspot_trap_prob": hotspot,
            "neutral_trap_prob": neutral,
            "bias_ratio": bias_ratio,
            "fused_emb": fused,
            "mol_emb": mol_emb,
            "context_emb": context_emb,
            "node_embeddings": node_emb,
        }

    def forward(
        self,
        mol_graph: Data,
        context_features: torch.Tensor,
        target_ids: torch.Tensor,
        return_uncertainty: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not return_uncertainty:
            return self._single_forward(mol_graph, context_features, target_ids)

        original_modes = {module: module.training for module in self.modules()}
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
        predictions = [self._single_forward(mol_graph, context_features, target_ids) for _ in range(self.mc_samples)]
        hotspot_stack = torch.stack([pred["hotspot_trap_prob"] for pred in predictions], dim=-1)
        neutral_stack = torch.stack([pred["neutral_trap_prob"] for pred in predictions], dim=-1)
        ratio_stack = torch.stack([pred["bias_ratio"] for pred in predictions], dim=-1)
        for module, mode in original_modes.items():
            module.train(mode)
        return {
            "hotspot_trap_prob": hotspot_stack,
            "neutral_trap_prob": neutral_stack,
            "bias_ratio": ratio_stack,
            "hotspot_trap_prob_mean": hotspot_stack.mean(dim=-1),
            "hotspot_trap_prob_std": hotspot_stack.std(dim=-1),
            "neutral_trap_prob_mean": neutral_stack.mean(dim=-1),
            "neutral_trap_prob_std": neutral_stack.std(dim=-1),
            "bias_ratio_mean": ratio_stack.mean(dim=-1),
            "bias_ratio_std": ratio_stack.std(dim=-1),
            "fused_emb": predictions[0]["fused_emb"],
            "mol_emb": predictions[0]["mol_emb"],
            "context_emb": predictions[0]["context_emb"],
        }
