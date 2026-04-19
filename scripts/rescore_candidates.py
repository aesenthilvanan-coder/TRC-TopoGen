"""Apply optional ML docking rescoring to docked candidates."""

from __future__ import annotations

import pandas as pd

from trc_topogen.docking.rescorer import MLDockingRescorer
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("rescore_candidates")
    df = pd.read_parquet("data/processed/candidates/docked_candidates.parquet")
    rescorer = MLDockingRescorer(config.docking.rescoring.ml_rescore_model)
    df["rescored_docking_score"] = df.apply(lambda row: rescorer.rescore({"docking_score": row.get("docking_score", 0.0)}), axis=1)
    df.to_parquet("data/processed/candidates/rescored_candidates.parquet", index=False)
    logger.info("Rescored %d docked candidates.", len(df))


if __name__ == "__main__":
    main()
