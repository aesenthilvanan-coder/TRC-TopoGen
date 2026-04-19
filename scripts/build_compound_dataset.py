"""Build the cleaned, split compound dataset used across the platform."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from trc_topogen.data.compound_cleaner import clean_compounds
from trc_topogen.data.compound_loader import (
    load_bindingdb_compounds,
    load_chembl_compounds,
    load_literature_compounds,
    load_pubchem_compounds,
    merge_compound_sources,
)
from trc_topogen.data.splits import (
    ScaffoldLeakageError,
    build_scaffold_split,
    scaffold_leakage_check_recommended,
    verify_scaffold_split_integrity,
)
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("build_compound_dataset")
    merged = merge_compound_sources(
        load_chembl_compounds(config),
        load_bindingdb_compounds(config),
        load_pubchem_compounds(config),
        load_literature_compounds(config),
    )
    cleaned = clean_compounds(merged, config)
    output_dir = Path("data/processed/compounds")
    splits = build_scaffold_split(cleaned, config, output_dir)
    strategy = str(config.data.splits.strategy)
    if scaffold_leakage_check_recommended(strategy):
        try:
            verify_scaffold_split_integrity(splits["train"], splits["val"], splits["test"])
        except ScaffoldLeakageError as exc:
            logger.error("Critical split integrity failure: %s", exc)
            sys.exit(1)
    else:
        logger.info("temporal_split: skipping Murcko scaffold overlap check (time-based split).")

    def _n_scaffold(df: pd.DataFrame) -> int:
        if df.empty or "murcko_scaffold" not in df.columns:
            return 0
        return int(df["murcko_scaffold"].nunique())

    summary = pd.DataFrame(
        {
            split: {
                "n_compounds": len(df),
                "n_scaffolds": _n_scaffold(df),
                "active_fraction": float((df["activity_class"] == 1).mean()) if not df.empty else 0.0,
            }
            for split, df in splits.items()
        }
    ).T
    logger.info("\n%s", summary.to_string())
    top1_train_actives = int(((splits["train"]["target_name"] == "TOP1") & (splits["train"]["activity_class"] == 1)).sum())
    if top1_train_actives < 500:
        logger.error("MVP failure: train split has only %d TOP1 actives.", top1_train_actives)
        sys.exit(2)


if __name__ == "__main__":
    main()
