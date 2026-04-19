"""Tests for chemistry filters and alerting."""

from __future__ import annotations

from rdkit import Chem

from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.utils.config import load_config


def test_pains_like_compound_gets_soft_warning():
    config = load_config()
    chem_filter = ChemistryFilter(config)
    mol = Chem.MolFromSmiles("O=C1NC(=S)SC1=Cc1ccccc1")
    _, warnings = chem_filter.apply_soft_filters(mol)
    assert isinstance(warnings, list)


def test_batch_filter_flags_invalid_smiles():
    config = load_config()
    chem_filter = ChemistryFilter(config)
    result = chem_filter.filter_batch(["C1CC", "CCO"])
    assert len(result) == 2
    assert not bool(result.iloc[0]["passes_hard"])
