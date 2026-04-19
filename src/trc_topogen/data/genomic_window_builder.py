"""Build fixed-width genomic windows with signal summaries and TRC-related contextual features."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig

from trc_topogen.genomics.track_processor import TrackProcessor
from trc_topogen.genomics.trc_scorer import TRCScorer
from trc_topogen.genomics.window_featurizer import compute_proxy_annotation_features


LOGGER = logging.getLogger(__name__)


def _blacklist_overlap(blacklist_path: Path, chrom: str, start: int, end: int) -> bool:
    if not blacklist_path.exists():
        return False
    try:
        with blacklist_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                c = parts[0]
                if c != chrom:
                    continue
                try:
                    s = int(parts[1])
                    e = int(parts[2])
                except ValueError:
                    continue
                if not (e <= start or s >= end):
                    return True
    except FileNotFoundError:
        return False
    return False


def build_genomic_windows(config: DictConfig, output_dir: Path) -> pd.DataFrame:
    """Construct the genomic window dataframe and compute TRC scores."""
    output_dir.mkdir(parents=True, exist_ok=True)
    genomics_cfg = config.data.genomics
    bin_size = int(genomics_cfg.bin_size_kb) * 1000
    blacklist_path = Path(genomics_cfg.blacklist_regions)

    track_processors = {}
    for track_name, track_cfg in genomics_cfg.signal_tracks.items():
        existing = [path for path in track_cfg.files if Path(path).exists()]
        if len(existing) < len(track_cfg.files):
            LOGGER.warning(
                "Track %s has missing files; missing values will be imputed as NaN for absent signals.",
                track_name,
            )
        track_processors[track_name] = TrackProcessor(existing, track_cfg.normalization, track_cfg.log_transform)

    records = []
    for chrom in genomics_cfg.chromosomes:
        chrom_size = int(genomics_cfg.chromosome_sizes[chrom])
        for start in range(0, chrom_size, bin_size):
            end = min(start + bin_size, chrom_size)
            proxy = compute_proxy_annotation_features(chrom, start, end, config)
            drip_stats = track_processors["drip_seq"].summarize(chrom, start, end)
            gro_stats = track_processors["gro_seq"].summarize(chrom, start, end)
            repli_stats = track_processors["repli_seq"].summarize(chrom, start, end)
            atac_stats = track_processors["atac_seq"].summarize(chrom, start, end)
            pol2_stats = track_processors["pol2_chip"].summarize(chrom, start, end)
            gamma_stats = track_processors["gamma_h2ax"].summarize(chrom, start, end)
            rpa_stats = track_processors["rpa_chip"].summarize(chrom, start, end)

            record = {
                "window_id": f"{chrom}_{start}_{end}",
                "chrom": chrom,
                "start": start,
                "end": end,
                "bin_size_kb": int(genomics_cfg.bin_size_kb),
                "drip_seq_mean": drip_stats.mean,
                "drip_seq_max": drip_stats.max,
                "drip_seq_std": drip_stats.std,
                "gro_seq_mean": gro_stats.mean,
                "gro_seq_max": gro_stats.max,
                "gro_seq_std": gro_stats.std,
                "repli_timing_score": float(np.clip(2 * repli_stats.mean - 1 if not np.isnan(repli_stats.mean) else np.nan, -1, 1)),
                "repli_conflict_score": np.nan,
                "atac_mean": atac_stats.mean,
                "pol2_mean": pol2_stats.mean,
                "gamma_h2ax_mean": gamma_stats.mean,
                "rpa_mean": rpa_stats.mean,
                "gc_content": proxy.gc_content,
                "gene_density": proxy.gene_density,
                "tss_distance_min": proxy.tss_distance_min,
                "tes_distance_min": proxy.tes_distance_min,
                "origin_distance_min": proxy.origin_distance_min,
                "orientation_conflict_proxy": proxy.orientation_conflict_proxy,
                "r_loop_formation_propensity": proxy.r_loop_formation_propensity,
                "mappability": proxy.mappability,
                "cpg_density": proxy.cpg_density,
                "repeat_fraction": proxy.repeat_fraction,
                "domain_boundary_proximity": proxy.domain_boundary_proximity,
                "compartment_score": proxy.compartment_score,
                "lad_distance": proxy.lad_distance,
                "tad_size": proxy.tad_size,
                "ctcf_density": proxy.ctcf_density,
                "cohesin_density": proxy.cohesin_density,
                "fork_direction_bias": proxy.fork_direction_bias,
                "replication_origin_score": proxy.replication_origin_score,
                "p53_binding_score": proxy.p53_binding_score,
                "transcription_termination_density": proxy.transcription_termination_density,
                "head_on_conflict_count": proxy.head_on_conflict_count,
                "co_directional_conflict_count": proxy.co_directional_conflict_count,
                "mappability_above_threshold": proxy.mappability >= genomics_cfg.min_mappability,
                "blacklisted": _blacklist_overlap(blacklist_path, chrom, start, end),
            }
            records.append(record)
    df = pd.DataFrame.from_records(records)
    scorer = TRCScorer(config)
    df = scorer.compute_trc_scores(df)
    df.to_parquet(output_dir / "windows.parquet", index=False)
    return df
