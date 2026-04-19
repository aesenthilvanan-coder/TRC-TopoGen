"""Tests for genomic context vector construction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from trc_topogen.utils.context_vectors import build_condition_vector_numpy
from trc_topogen.utils.config import load_config


def _minimal_windows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "window_id": [0, 1, 2],
            "chromosome": ["chr1", "chr1", "chr1"],
            "start": [0, 100, 200],
            "end": [99, 199, 299],
            "trc_hotspot": [True, True, False],
            "feat_a": [1.0, 3.0, 10.0],
            "feat_b": [0.0, 2.0, 8.0],
            "tissue": ["lung", "lung", "brain"],
        }
    )


def test_hotspot_mean_differs_from_global():
    base = load_config()
    cfg = OmegaConf.merge(
        base,
        OmegaConf.create(
            {
                "model": {"generator": {"condition_dim": 4}},
                "training": {
                    "rl_optimization": {
                        "context_mode": "hotspot_mean",
                    }
                },
                "genomics": {"trc_score": {"include_features": ["feat_a", "feat_b"]}},
            }
        ),
    )
    w = _minimal_windows()
    hot = build_condition_vector_numpy(cfg, w)
    cfg.training.rl_optimization.context_mode = "global_mean"
    glob = build_condition_vector_numpy(cfg, w)
    assert not np.allclose(hot, glob)


def test_neutral_mean_uses_non_hotspot():
    base = load_config()
    cfg = OmegaConf.merge(
        base,
        OmegaConf.create(
            {
                "model": {"generator": {"condition_dim": 4}},
                "training": {"rl_optimization": {"context_mode": "neutral_mean"}},
                "genomics": {"trc_score": {"include_features": ["feat_a", "feat_b"]}},
            }
        ),
    )
    w = _minimal_windows()
    vec = build_condition_vector_numpy(cfg, w)
    assert vec[0] == pytest.approx(10.0)
    assert vec[1] == pytest.approx(8.0)


def test_cancer_subtype_filter():
    base = load_config()
    cfg = OmegaConf.merge(
        base,
        OmegaConf.create(
            {
                "model": {"generator": {"condition_dim": 4}},
                "training": {
                    "rl_optimization": {
                        "context_mode": "cancer_subtype",
                        "cancer_context_column": "tissue",
                        "cancer_context_value": "lung",
                    }
                },
                "genomics": {"trc_score": {"include_features": ["feat_a", "feat_b"]}},
            }
        ),
    )
    w = _minimal_windows()
    vec = build_condition_vector_numpy(cfg, w)
    assert vec[0] == pytest.approx(2.0)
    assert vec[1] == pytest.approx(1.0)
