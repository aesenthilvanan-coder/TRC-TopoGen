"""Tests for DNA-containing receptor validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from trc_topogen.docking.receptor_validation import pdbqt_text_suggests_dna, validate_topoisomerase_receptor_for_docking


def test_pdbqt_detects_dna_markers():
    text = "ATOM      1  P   DA A 501      0.000   0.000   0.000  0.00  0.00    0.000 P\n"
    assert pdbqt_text_suggests_dna(text) is True


def test_protein_only_raises_without_override(tmp_path):
    p = tmp_path / "rec.pdbqt"
    p.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  0.00  0.00    0.000 C\n", encoding="utf-8")
    cfg = SimpleNamespace(prepared_receptor=str(p), dna_included=True)
    with pytest.raises(ValueError, match="DNA"):
        validate_topoisomerase_receptor_for_docking(cfg, "TOP1", allow_protein_only_receptor=False)


def test_allow_protein_only_skips(tmp_path):
    p = tmp_path / "rec.pdbqt"
    p.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  0.00  0.00    0.000 C\n", encoding="utf-8")
    cfg = SimpleNamespace(prepared_receptor=str(p), dna_included=True)
    validate_topoisomerase_receptor_for_docking(cfg, "TOP1", allow_protein_only_receptor=True)
