"""Window-level genomic feature assembly and feature name management."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from omegaconf import DictConfig


GENOMIC_FEATURE_COLUMNS = [
    "drip_seq_mean",
    "drip_seq_max",
    "gro_seq_mean",
    "gro_seq_max",
    "repli_timing_score",
    "repli_conflict_score",
    "atac_mean",
    "pol2_mean",
    "gamma_h2ax_mean",
    "rpa_mean",
    "gc_content",
    "gene_density",
    "tss_distance_min",
    "tes_distance_min",
    "origin_distance_min",
    "orientation_conflict_proxy",
    "r_loop_formation_propensity",
    "mappability",
    "cpg_density",
    "repeat_fraction",
    "domain_boundary_proximity",
    "compartment_score",
    "lad_distance",
    "tad_size",
    "ctcf_density",
    "cohesin_density",
    "fork_direction_bias",
    "replication_origin_score",
    "p53_binding_score",
    "transcription_termination_density",
    "head_on_conflict_count",
    "co_directional_conflict_count",
]


@dataclass
class ProxyAnnotationFeatures:
    """Deterministic coordinate-derived proxies used when real annotations are absent."""

    gc_content: float
    gene_density: float
    tss_distance_min: float
    tes_distance_min: float
    origin_distance_min: float
    orientation_conflict_proxy: float
    r_loop_formation_propensity: float
    mappability: float
    cpg_density: float
    repeat_fraction: float
    domain_boundary_proximity: float
    compartment_score: float
    lad_distance: float
    tad_size: float
    ctcf_density: float
    cohesin_density: float
    fork_direction_bias: float
    replication_origin_score: float
    p53_binding_score: float
    transcription_termination_density: float
    head_on_conflict_count: int
    co_directional_conflict_count: int


def _chrom_hash(chrom: str) -> int:
    return sum(ord(ch) for ch in chrom)


def compute_proxy_annotation_features(chrom: str, start: int, end: int, config: DictConfig) -> ProxyAnnotationFeatures:
    """Create deterministic feature proxies from genomic coordinates when annotations are unavailable."""
    center = (start + end) / 2.0
    chrom_hash = _chrom_hash(chrom)
    phase = (center + chrom_hash * 1000) / 1_000_000.0
    gc_content = float(np.clip(0.45 + 0.12 * math.sin(phase), 0.2, 0.8))
    gene_density = float(max(0.0, 8.0 + 6.0 * math.cos(phase / 2.0)))
    tss_distance = float(np.log1p(abs(25000 * math.sin(phase) + 5000)))
    tes_distance = float(np.log1p(abs(30000 * math.cos(phase / 1.5) + 8000)))
    origin_distance = float(np.log1p(abs(18000 * math.sin(phase / 3.0) + 4000)))
    fork_bias = float(np.clip(math.sin(phase / 4.0), -1.0, 1.0))
    orientation_conflict = float(np.clip((fork_bias + 1.0) / 2.0, 0.0, 1.0))
    r_loop = float(np.clip(gc_content * (0.6 + 0.4 * abs(fork_bias)), 0.0, 1.0))
    mappability = float(np.clip(0.75 + 0.2 * math.cos(phase / 5.0), 0.4, 1.0))
    cpg_density = float(np.clip(gc_content * 2.5, 0.1, 2.5))
    repeat_fraction = float(np.clip(0.35 + 0.2 * math.sin(phase / 7.0), 0.0, 1.0))
    boundary = float(np.log1p(abs(50000 * math.sin(phase / 6.0)) + 1000))
    compartment = float(np.clip(math.cos(phase / 2.7), -1.0, 1.0))
    lad_distance = float(np.log1p(abs(70000 * math.cos(phase / 3.2)) + 2000))
    tad_size = float(np.log1p(300000 + 150000 * (1 + math.sin(phase / 4.5))))
    ctcf_density = float(np.clip(5.0 + 4.0 * abs(math.sin(phase / 2.0)), 0.0, 12.0))
    cohesin_density = float(np.clip(4.0 + 3.5 * abs(math.cos(phase / 2.0)), 0.0, 10.0))
    origin_score = float(np.clip(0.4 + 0.5 * (1 - abs(fork_bias)), 0.0, 1.0))
    p53_score = float(np.clip(0.2 + 0.5 * max(compartment, 0.0), 0.0, 1.0))
    termination_density = float(np.clip(2.0 + 4.0 * abs(math.cos(phase)), 0.0, 8.0))
    head_on = int(max(0, round(10 * orientation_conflict)))
    co_directional = int(max(0, round(10 * (1 - orientation_conflict))))
    return ProxyAnnotationFeatures(
        gc_content=gc_content,
        gene_density=gene_density,
        tss_distance_min=tss_distance,
        tes_distance_min=tes_distance,
        origin_distance_min=origin_distance,
        orientation_conflict_proxy=orientation_conflict,
        r_loop_formation_propensity=r_loop,
        mappability=mappability,
        cpg_density=cpg_density,
        repeat_fraction=repeat_fraction,
        domain_boundary_proximity=boundary,
        compartment_score=compartment,
        lad_distance=lad_distance,
        tad_size=tad_size,
        ctcf_density=ctcf_density,
        cohesin_density=cohesin_density,
        fork_direction_bias=fork_bias,
        replication_origin_score=origin_score,
        p53_binding_score=p53_score,
        transcription_termination_density=termination_density,
        head_on_conflict_count=head_on,
        co_directional_conflict_count=co_directional,
    )


def window_df_to_feature_matrix(window_df: pd.DataFrame) -> np.ndarray:
    """Extract the canonical 32-feature matrix used by context models."""
    feature_df = window_df.reindex(columns=GENOMIC_FEATURE_COLUMNS).fillna(0.0)
    return feature_df.values.astype(np.float32)
