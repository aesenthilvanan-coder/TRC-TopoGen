"""Tests for molecular featurization."""

from __future__ import annotations

from rdkit import Chem

from trc_topogen.chemistry.featurizer import MolecularFeaturizer
from trc_topogen.utils.config import load_config


# Canonical camptothecin SMILES (PubChem CID 2538).
CAMPTOTHECIN = "CCC1(C2=C(COC1=O)C(=O)N3CC4=CC5=CC=CC=C5N=C4C3=C2)O"


def test_feature_dimensions_match_spec():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    assert featurizer.atom_feature_dim == 55
    assert featurizer.bond_feature_dim == 21


def test_camptothecin_graph_shapes_follow_rdkit_counts():
    config = load_config()
    featurizer = MolecularFeaturizer(config)
    mol = Chem.MolFromSmiles(CAMPTOTHECIN)
    graph = featurizer.mol_to_graph(mol)
    assert graph.x.shape[0] == mol.GetNumAtoms()
    assert graph.edge_index.shape[1] == mol.GetNumBonds() * 2
    assert graph.edge_attr.shape[1] == featurizer.bond_feature_dim
