"""Ablation experiment bookkeeping and summary collection."""

from __future__ import annotations

import numpy as np
import pandas as pd


class AblationRunner:
    """Run named ablations through a user-supplied callable and collect results."""

    ABLATIONS = [
        "no_context",
        "no_trc_score",
        "no_rl",
        "no_docking_rescore",
        "descriptor_baseline",
        "random_proxy_labels",
        "top1_only",
        "top1_plus_top2a",
    ]

    def __init__(self, run_fn):
        self.run_fn = run_fn

    @staticmethod
    def bootstrap_metric_difference(
        base_scores: np.ndarray,
        ablation_scores: np.ndarray,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
    ) -> dict[str, float]:
        """Compute bootstrap CI and a two-sided significance estimate for a metric difference."""
        rng = np.random.default_rng(42)
        diffs = []
        for _ in range(n_bootstrap):
            base_sample = rng.choice(base_scores, size=len(base_scores), replace=True)
            ablation_sample = rng.choice(ablation_scores, size=len(ablation_scores), replace=True)
            diffs.append(float(np.mean(base_sample) - np.mean(ablation_sample)))
        lower = float(np.quantile(diffs, alpha / 2))
        upper = float(np.quantile(diffs, 1 - alpha / 2))
        significant = not (lower <= 0.0 <= upper)
        p_value = float(2 * min(np.mean(np.array(diffs) <= 0.0), np.mean(np.array(diffs) >= 0.0)))
        return {
            "difference_mean": float(np.mean(diffs)),
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value,
            "significant_p_lt_0_05": bool(significant and p_value < 0.05),
        }

    def run(self, seed: int = 42) -> pd.DataFrame:
        rows = []
        base_result = self.run_fn(name="base", seed=seed)
        for name in self.ABLATIONS:
            result = self.run_fn(name=name, seed=seed)
            base_scores = np.array(base_result.get("replicate_scores", [base_result.get("primary_metric", 0.0)]), dtype=float)
            ablation_scores = np.array(result.get("replicate_scores", [result.get("primary_metric", 0.0)]), dtype=float)
            result.update(self.bootstrap_metric_difference(base_scores, ablation_scores))
            result["ablation"] = name
            rows.append(result)
        return pd.DataFrame(rows)
