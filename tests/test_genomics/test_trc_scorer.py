"""Tests for TRC hotspot scoring behavior."""

from __future__ import annotations

import pandas as pd

from trc_topogen.genomics.trc_scorer import TRCScorer
from trc_topogen.utils.config import load_config


def test_trc_score_increases_with_r_loops_and_transcription():
    config = load_config()
    scorer = TRCScorer(config)
    df = pd.DataFrame(
        {
            "drip_seq_mean": [0.1, 1.0],
            "gro_seq_mean": [0.1, 1.0],
            "repli_timing_score": [0.8, -0.8],
            "gamma_h2ax_mean": [0.1, 1.0],
            "rpa_mean": [0.1, 1.0],
            "head_on_conflict_count": [0, 5],
            "tes_distance_min": [10.0, 10.0],
            "transcription_termination_density": [0.5, 0.5],
            "mappability": [1.0, 1.0],
            "blacklisted": [False, False],
        }
    )
    scored = scorer.compute_trc_scores(df)
    assert scored.loc[1, "trc_score_raw"] > scored.loc[0, "trc_score_raw"]


def test_early_replication_reduces_conflict_score():
    config = load_config()
    scorer = TRCScorer(config)
    df = pd.DataFrame({"repli_timing_score": [1.0, -1.0], "gro_seq_mean": [1.0, 1.0]})
    scores = scorer._compute_repli_conflict_score(df)
    assert scores.iloc[1] >= scores.iloc[0]
