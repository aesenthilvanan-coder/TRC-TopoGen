"""Composite ranking of candidate molecules from predictor and chemistry outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


class CandidateRanker:
    """Rank candidates by a normalized multi-objective composite score."""

    def rank(self, candidates: pd.DataFrame, predictor_outputs: dict[str, np.ndarray], uncertainty_outputs: dict[str, np.ndarray]) -> pd.DataFrame:
        df = candidates.copy()
        for key, value in predictor_outputs.items():
            df[key] = value
        for key, value in uncertainty_outputs.items():
            df[key] = value
        for key in ["bias_ratio", "trap_prob", "topo_bind_prob", "druglike_score", "novelty_score"]:
            if key not in df:
                df[key] = 0.0
        if "bias_ratio_uncertainty" not in df:
            df["bias_ratio_uncertainty"] = 0.0

        def norm(series):
            if series.max() == series.min():
                return pd.Series(np.zeros(len(series)), index=series.index)
            return (series - series.min()) / (series.max() - series.min())

        df["rank_score"] = (
            0.30 * norm(df["bias_ratio"])
            + 0.20 * norm(df["trap_prob"])
            + 0.15 * norm(df["topo_bind_prob"])
            + 0.15 * (1 - norm(df.get("tox_prob", pd.Series(np.zeros(len(df))))))
            + 0.10 * norm(df["druglike_score"])
            + 0.05 * norm(df["novelty_score"])
            + 0.05 * (1 - norm(df["bias_ratio_uncertainty"]))
        )
        pareto_points = []
        objective_cols = ["bias_ratio", "druglike_score", "novelty_score"]
        values = df[objective_cols].fillna(0.0).values
        for i, point in enumerate(values):
            dominated = False
            for j, other in enumerate(values):
                if i == j:
                    continue
                if np.all(other >= point) and np.any(other > point):
                    dominated = True
                    break
            pareto_points.append(not dominated)
        df["pareto_front"] = pareto_points
        return df.sort_values("rank_score", ascending=False).reset_index(drop=True)
