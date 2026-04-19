"""Computation of transcription-replication conflict hotspot scores across genomic windows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf


class TRCScorer:
    """Compute weighted, percentile-normalized TRC scores and hotspot labels."""

    def __init__(self, config: DictConfig):
        trc_cfg = config.genomics.trc_score
        self.config = config
        self.weights = dict(trc_cfg.weights)
        self.normalization = trc_cfg.normalization
        self.hotspot_threshold = float(trc_cfg.hotspot_threshold)
        self.version = str(trc_cfg.version)
        self.mappability_threshold = float(config.data.genomics.min_mappability)

    @staticmethod
    def _percentile_minmax(series: pd.Series, low: float = 0.01, high: float = 0.99) -> pd.Series:
        valid = series.dropna()
        if valid.empty:
            return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
        lo = valid.quantile(low)
        hi = valid.quantile(high)
        if hi <= lo:
            return pd.Series(np.zeros(len(series)), index=series.index, dtype=float)
        return ((series.clip(lo, hi) - lo) / (hi - lo)).fillna(0.0)

    def _compute_repli_conflict_score(self, window_df: pd.DataFrame) -> pd.Series:
        """Late-replication plus high-transcription proxy for transcription-replication conflicts."""
        late_rep = self._percentile_minmax(1.0 - ((window_df["repli_timing_score"] + 1.0) / 2.0))
        transcription = self._percentile_minmax(window_df["gro_seq_mean"])
        return late_rep * transcription

    def _compute_fork_stress_proxy(self, window_df: pd.DataFrame) -> pd.Series:
        """Fork stress proxy from damage, ssDNA-binding, and head-on conflict burden."""
        gamma = self._percentile_minmax(window_df["gamma_h2ax_mean"])
        rpa = self._percentile_minmax(window_df["rpa_mean"])
        head_on = self._percentile_minmax(window_df["head_on_conflict_count"].astype(float))
        return (gamma + rpa + head_on) / 3.0

    def _compute_termination_proximity_score(self, window_df: pd.DataFrame) -> pd.Series:
        """Termination-associated topological stress score."""
        termination_density = self._percentile_minmax(window_df["transcription_termination_density"])
        distance_term = np.exp(-window_df["tes_distance_min"].fillna(0.0) / 10000.0)
        return distance_term * termination_density

    def compute_trc_scores(self, window_df: pd.DataFrame) -> pd.DataFrame:
        """Add intermediate TRC terms, raw score, normalized score, hotspot flag, and uncertainty."""
        df = window_df.copy()
        df["drip_seq_mean_norm"] = self._percentile_minmax(df["drip_seq_mean"])
        df["gro_seq_mean_norm"] = self._percentile_minmax(df["gro_seq_mean"])
        df["repli_conflict_score"] = self._compute_repli_conflict_score(df)
        df["fork_stress_proxy"] = self._compute_fork_stress_proxy(df)
        df["termination_proximity_score"] = self._compute_termination_proximity_score(df)
        df["trc_score_raw"] = (
            self.weights["drip_seq"] * df["drip_seq_mean_norm"]
            + self.weights["gro_seq"] * df["gro_seq_mean_norm"]
            + self.weights["repli_seq_conflict"] * df["repli_conflict_score"]
            + self.weights["fork_stress"] * df["fork_stress_proxy"]
            + self.weights["termination_proximity"] * df["termination_proximity_score"]
        )
        if self.normalization == "percentile_rank":
            df["trc_score"] = df["trc_score_raw"].rank(pct=True, method="average").fillna(0.0)
        elif self.normalization == "minmax":
            df["trc_score"] = self._percentile_minmax(df["trc_score_raw"])
        else:
            df["trc_score"] = df["trc_score_raw"].fillna(0.0)
        df["trc_score_percentile"] = df["trc_score"].rank(pct=True, method="average").fillna(0.0)

        required_tracks = {
            "drip_seq": "drip_seq_mean",
            "gro_seq": "gro_seq_mean",
            "repli_seq_conflict": "repli_timing_score",
            "fork_stress": "gamma_h2ax_mean",
            "termination_proximity": "transcription_termination_density",
        }
        uncertainty = []
        total_weight = float(sum(self.weights.values()))
        for _, row in df.iterrows():
            score = 0.0
            for weight_key, column in required_tracks.items():
                if pd.isna(row.get(column)):
                    score += float(self.weights[weight_key])
            uncertainty.append(score / total_weight if total_weight > 0 else 1.0)
        df["trc_score_uncertainty"] = uncertainty
        df["trc_hotspot"] = df["trc_score"] >= self.hotspot_threshold
        return df

    def get_hotspot_windows(self, window_df: pd.DataFrame) -> pd.DataFrame:
        """Return high-TRC, mappable, non-blacklisted hotspot windows."""
        df = window_df.copy()
        return df.loc[
            (df["trc_hotspot"])
            & (df["mappability"] >= self.mappability_threshold)
            & (~df["blacklisted"].astype(bool))
        ].copy()

    def get_neutral_windows(self, window_df: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
        """Return bottom-quartile neutral windows, optionally sampled to size n."""
        df = window_df.copy()
        neutral = df.loc[df["trc_score"] <= 0.25].copy()
        if n is not None and len(neutral) > n:
            neutral = neutral.sample(n=n, random_state=42)
        return neutral

    def save_score_config(self, output_path: Path) -> None:
        """Persist the score version, weights, and thresholds for exact reproducibility."""
        payload = {
            "version": self.version,
            "weights": self.weights,
            "normalization": self.normalization,
            "hotspot_threshold": self.hotspot_threshold,
            "mappability_threshold": self.mappability_threshold,
            "resolved_config": OmegaConf.to_container(self.config.genomics, resolve=True),
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
