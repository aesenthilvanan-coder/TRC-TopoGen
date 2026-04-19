"""Rebuild compound splits from a cleaned compound table (scaffold or temporal strategy)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from trc_topogen.data.splits import (
    ScaffoldLeakageError,
    build_scaffold_split,
    scaffold_leakage_check_recommended,
    verify_scaffold_split_integrity,
)
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("build_splits")
    input_path = Path("data/interim/cleaned_compounds.parquet")
    if not input_path.exists():
        logger.error("Missing %s — run compound cleaning / merge pipeline first.", input_path)
        sys.exit(1)
    df = pd.read_parquet(input_path)
    out_dir = Path("data/processed/compounds")
    splits = build_scaffold_split(df, config, out_dir)
    strategy = str(config.data.splits.strategy)
    if scaffold_leakage_check_recommended(strategy):
        try:
            verify_scaffold_split_integrity(splits["train"], splits["val"], splits["test"])
        except ScaffoldLeakageError as exc:
            logger.error("Scaffold leakage: %s", exc)
            sys.exit(1)
    logger.info("Rebuilt splits (strategy=%s) with sizes: %s", strategy, {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
