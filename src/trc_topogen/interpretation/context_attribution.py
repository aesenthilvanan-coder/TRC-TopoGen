"""Gradient saliency for genomic context features in the bias predictor."""

from __future__ import annotations

import numpy as np
import torch


class ContextFeatureAttribution:
    """Compute average absolute gradient saliency over genomic input features."""

    def __init__(self, bias_predictor):
        self.bias_predictor = bias_predictor

    def attribute_context_features(self, dataset, feature_names: list[str], n_samples: int = 500) -> dict[str, float]:
        attributions = []
        limit = min(len(dataset), n_samples)
        for idx in range(limit):
            mol_graph, context, _ = dataset[idx]
            mol_graph.batch = torch.zeros(mol_graph.x.size(0), dtype=torch.long)
            context = context.unsqueeze(0).requires_grad_(True)
            outputs = self.bias_predictor(mol_graph, context, mol_graph.target_id.view(1))
            outputs["bias_ratio"].sum().backward()
            attributions.append(context.grad.abs().detach().cpu().numpy().ravel())
            self.bias_predictor.zero_grad(set_to_none=True)
        mean_attr = np.mean(np.vstack(attributions), axis=0) if attributions else np.zeros(len(feature_names))
        return {name: float(score) for name, score in zip(feature_names, mean_attr)}
