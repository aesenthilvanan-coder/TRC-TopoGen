"""Tests for the bias predictor forward pass."""

from __future__ import annotations

import torch
from torch_geometric.data import Batch

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.models.predictors.bias_predictor import BiasPredictor
from trc_topogen.utils.config import load_config


def test_bias_predictor_output_shapes():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    model = BiasPredictor(config)
    mols = [featurizer.smiles_to_mol(smi) for smi in ["CCO", "CCN"]]
    graphs = [featurizer.mol_to_graph(mol) for mol in mols]
    for idx, graph in enumerate(graphs):
        graph.target_id = torch.tensor(idx % 3, dtype=torch.long)
    batch = Batch.from_data_list(graphs)
    context = torch.randn(2, int(config.model.context_encoder.input_dim))
    target_ids = torch.tensor([0, 1], dtype=torch.long)
    outputs = model(batch, context, target_ids)
    assert outputs["hotspot_trap_prob"].shape == (2,)
    assert outputs["neutral_trap_prob"].shape == (2,)
    assert outputs["bias_ratio"].shape == (2,)
