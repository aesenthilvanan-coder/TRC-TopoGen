"""Tests for multi-objective reward computation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.reward.reward_function import RewardFunction
from trc_topogen.utils.config import load_config


class DummyGraphModel(nn.Module):
    def forward(self, batch):
        return {"logits": torch.zeros(batch.num_graphs)}


class DummyBiasModel(nn.Module):
    def forward(self, mol_graph, context_features, target_ids):
        n = context_features.shape[0]
        return {
            "hotspot_trap_prob": torch.full((n,), 0.7, device=context_features.device),
            "neutral_trap_prob": torch.full((n,), 0.3, device=context_features.device),
            "bias_ratio": torch.full((n,), 0.5, device=context_features.device),
        }


def test_reward_function_shapes_and_invalid_penalty():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    reward_fn = RewardFunction(
        DummyGraphModel(),
        DummyGraphModel(),
        DummyGraphModel(),
        DummyBiasModel(),
        featurizer,
        ChemistryFilter(config),
        reference_fps=[],
        config=config,
    )
    condition = torch.zeros(2, int(config.model.generator.condition_dim))
    rewards, components = reward_fn.compute_reward(["CCO", "C1CC"], condition)
    assert rewards.shape == (2,)
    assert rewards[1].item() == -1.0
    assert "validity" in components
