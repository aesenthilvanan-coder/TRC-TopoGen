"""Rank filtered candidates by composite multi-objective score."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trc_topogen.ranking.candidate_ranker import CandidateRanker
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    _, _, logger = bootstrap_run("rank_candidates")
    rescore_path = Path("data/processed/candidates/rescored_candidates.parquet")
    filtered_path = Path("data/processed/candidates/filtered_candidates.parquet")
    input_path = rescore_path
    if rescore_path.exists() and len(pd.read_parquet(rescore_path)) > 0:
        input_path = rescore_path
    else:
        input_path = filtered_path
    df = pd.read_parquet(input_path)
    predictor_outputs = {
        "bias_ratio": df.get("bias_ratio", pd.Series(np.zeros(len(df)))).values,
        "trap_prob": df.get("trap_prob", pd.Series(np.zeros(len(df)))).values,
        "topo_bind_prob": df.get("topo_bind_prob", pd.Series(np.zeros(len(df)))).values,
        "tox_prob": df.get("tox_prob", pd.Series(np.zeros(len(df)))).values,
        "druglike_score": df.get("qed", pd.Series(np.zeros(len(df)))).values,
        "novelty_score": df.get("novelty_score", pd.Series(np.zeros(len(df)))).values,
    }
    uncertainty_outputs = {"bias_ratio_uncertainty": df.get("bias_ratio_uncertainty", pd.Series(np.zeros(len(df)))).values}
    ranked = CandidateRanker().rank(df, predictor_outputs, uncertainty_outputs)
    ranked.to_parquet("data/processed/candidates/ranked_candidates.parquet", index=False)
    logger.info("Ranked %d candidates.", len(ranked))


if __name__ == "__main__":
    main()
