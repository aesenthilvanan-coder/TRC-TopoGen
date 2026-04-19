"""Compound activity prediction model."""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn

from trc_topogen.models.molecule_encoders.descriptor_mlp_encoder import DescriptorMLPEncoder
from trc_topogen.models.molecule_encoders.gnn_encoder import GNNEncoder
from trc_topogen.models.molecule_encoders.graph_transformer_encoder import GraphTransformerEncoder


class _PredictorMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float):
        super().__init__()
        dims = [input_dim, *hidden_dims, output_dim]
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            if out_dim != output_dim:
                layers.extend([nn.ReLU(), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class ActivityPredictor(nn.Module):
    """Predict topoisomerase activity from molecular structure."""

    def __init__(self, config: DictConfig, predictor_key: str = "activity_predictor"):
        super().__init__()
        self.config = config
        self.predictor_key = predictor_key
        encoder_type = str(config.model.molecule_encoder.type)
        if encoder_type == "gnn":
            self.encoder = GNNEncoder(config)
            input_dim = int(config.model.molecule_encoder.gnn.output_dim)
            self.uses_graph = True
        elif encoder_type == "graph_transformer":
            self.encoder = GraphTransformerEncoder(config)
            input_dim = int(config.model.molecule_encoder.graph_transformer.output_dim)
            self.uses_graph = True
        else:
            self.encoder = DescriptorMLPEncoder(config, input_dim=int(config.model.molecule_encoder.descriptor_mlp.input_dim))
            input_dim = int(config.model.molecule_encoder.descriptor_mlp.output_dim)
            self.uses_graph = False
        cfg = getattr(config.model, predictor_key)
        self.head = _PredictorMLP(input_dim, list(cfg.hidden_dims), int(cfg.output_dim), float(cfg.dropout))

    def forward(self, batch):
        if self.uses_graph:
            emb, node_emb = self.encoder(batch)
            logits = self.head(emb)
            return {"logits": logits.squeeze(-1), "embedding": emb, "node_embeddings": node_emb}
        descriptor_features = batch.combined_features if hasattr(batch, "combined_features") else batch.descriptors
        emb = self.encoder(descriptor_features)
        logits = self.head(emb)
        return {"logits": logits.squeeze(-1), "embedding": emb}
