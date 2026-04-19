"""Tests for genomic window building and feature-matrix extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyBigWig

from trc_topogen.data.genomic_window_builder import build_genomic_windows
from trc_topogen.genomics.window_featurizer import GENOMIC_FEATURE_COLUMNS, window_df_to_feature_matrix
from trc_topogen.utils.config import load_config


def test_feature_matrix_has_expected_width():
    df = pd.DataFrame([{name: 0.0 for name in GENOMIC_FEATURE_COLUMNS}])
    matrix = window_df_to_feature_matrix(df)
    assert matrix.shape == (1, 32)


def test_build_genomic_windows_with_synthetic_bigwig(tmp_path: Path):
    config = load_config()
    bw_path = tmp_path / "signal.bw"
    with pyBigWig.open(str(bw_path), "w") as bw:
        bw.addHeader([("chr1", 10000)])
        bw.addEntries(["chr1"], [0], ends=[10000], values=[1.0])
    config.data.genomics.chromosomes = ["chr1"]
    config.data.genomics.chromosome_sizes = {"chr1": 10000}
    config.data.genomics.bin_size_kb = 5
    config.data.genomics.signal_tracks.drip_seq.files = [str(bw_path)]
    config.data.genomics.signal_tracks.gro_seq.files = [str(bw_path)]
    config.data.genomics.signal_tracks.repli_seq.files = [str(bw_path)]
    df = build_genomic_windows(config, tmp_path)
    assert not df.empty
    assert "trc_score" in df.columns
