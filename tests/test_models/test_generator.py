"""Tests for the conditional generator."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.models.generators.conditional_graph_vae import ConditionalGraphVAE
from trc_topogen.models.generators.factory import build_conditional_generator
from trc_topogen.training.metrics import compute_generator_token_accuracy
from trc_topogen.utils.config import load_config


def test_generator_forward_runs():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    model = ConditionalGraphVAE(config)
    mols = [featurizer.smiles_to_mol("CCO"), featurizer.smiles_to_mol("CCN")]
    graphs = [featurizer.mol_to_graph(mol) for mol in mols]
    for graph, smiles in zip(graphs, ["CCO", "CCN"]):
        graph.smiles = smiles
    batch = Batch.from_data_list(graphs)
    batch.smiles = ["CCO", "CCN"]
    condition = torch.zeros(2, int(config.model.generator.condition_dim))
    outputs = model(batch, condition)
    assert outputs["mu"].shape == (2, int(config.model.generator.latent_dim))
    assert outputs["recon_atom_types_logits"].shape[0] == 2
    assert outputs["recon_edge_presence_target"].sum() > 0
    assert outputs["recon_edge_presence_logits"].shape == outputs["recon_edge_presence_target"].shape
    assert outputs["recon_edge_types_logits"].shape[-1] == len(model.edge_type_vocab)


def test_selfies_transformer_generator_forward():
    base = load_config()
    cfg = OmegaConf.merge(base, OmegaConf.create({"model": {"generator": {"type": "selfies_transformer"}}}))
    featurizer = MolecularFeaturizer(cfg)
    model = build_conditional_generator(cfg)
    mols = [featurizer.smiles_to_mol("CCO")]
    graphs = [featurizer.mol_to_graph(mol) for mol in mols]
    graphs[0].smiles = "CCO"
    batch = Batch.from_data_list(graphs)
    batch.smiles = ["CCO"]
    condition = torch.zeros(1, int(cfg.model.generator.condition_dim))
    out = model(batch, condition)
    assert out["recon_atom_types_logits"].shape[0] == 1
    assert "latent_z" in out


def test_diffusion_graph_generator_forward():
    base = load_config()
    cfg = OmegaConf.merge(base, OmegaConf.create({"model": {"generator": {"type": "diffusion_graph"}}}))
    featurizer = MolecularFeaturizer(cfg)
    model = build_conditional_generator(cfg)
    mols = [featurizer.smiles_to_mol("CCO")]
    graphs = [featurizer.mol_to_graph(mol) for mol in mols]
    graphs[0].smiles = "CCO"
    batch = Batch.from_data_list(graphs)
    batch.smiles = ["CCO"]
    condition = torch.zeros(1, int(cfg.model.generator.condition_dim))
    out = model(batch, condition)
    assert "diffusion_loss" in out
    assert out["diffusion_loss"].ndim == 0


def test_generator_token_accuracy_perfect_when_logits_match_targets():
    logits = torch.tensor([[[0.0, 10.0], [10.0, 0.0]], [[10.0, 0.0], [0.0, 10.0]]])
    targets = torch.tensor([[1, 0], [0, 1]])
    acc = compute_generator_token_accuracy(logits, targets, ignore_index=-100)
    assert acc == 1.0


def test_generator_token_accuracy_ignores_padding_index():
    logits = torch.tensor([[[0.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 10.0]]])
    targets = torch.tensor([[1, 0, 2]])
    pad = 2
    acc = compute_generator_token_accuracy(logits, targets, ignore_index=pad)
    assert acc == 1.0
