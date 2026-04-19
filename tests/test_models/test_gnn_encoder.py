"""Tests for graph-based molecular encoders."""

from __future__ import annotations

from torch_geometric.data import Batch

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.models.molecule_encoders.gnn_encoder import GNNEncoder
from trc_topogen.utils.config import load_config


def test_gnn_encoder_forward_shapes():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    encoder = GNNEncoder(config)
    mols = [featurizer.smiles_to_mol(smi) for smi in ["CCO", "CCN", "c1ccccc1O", "CC(=O)O"]]
    batch = Batch.from_data_list([featurizer.mol_to_graph(mol) for mol in mols])
    graph_emb, node_emb = encoder(batch)
    assert graph_emb.shape[0] == 4
    assert node_emb.shape[0] == batch.x.shape[0]
