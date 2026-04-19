"""Apply hard and soft chemistry filters to generated candidates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from trc_topogen.chemistry.filters import ChemistryFilter
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("filter_candidates")
    input_path = Path("data/processed/candidates/generated_candidates.parquet")
    if not input_path.exists():
        input_path = Path("data/processed/candidates/rl_candidates.parquet")
    df = pd.read_parquet(input_path)
    chem_filter = ChemistryFilter(config)
    filter_df = chem_filter.filter_batch(df["smiles"].tolist())
    merged = df.merge(filter_df, on="smiles", how="left")
    output_path = Path("data/processed/candidates/filtered_candidates.parquet")
    merged.to_parquet(output_path, index=False)
    logger.info("Filtered %d candidates; hard-pass rate %.3f", len(merged), float(merged["passes_hard"].mean()))


if __name__ == "__main__":
    main()
