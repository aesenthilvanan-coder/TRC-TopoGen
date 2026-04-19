"""Tests for molecule validity helpers."""

from __future__ import annotations

from trc_topogen.chemistry.validity import is_valid_smiles, smiles_to_mol


def test_valid_smiles_parses():
    assert is_valid_smiles("CCO")
    assert smiles_to_mol("CCO") is not None


def test_invalid_smiles_fails():
    assert not is_valid_smiles("C1CC")
    assert smiles_to_mol("C1CC") is None
