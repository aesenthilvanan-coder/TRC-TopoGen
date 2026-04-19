"""Dock filtered candidates into the configured topoisomerase-DNA receptor."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from trc_topogen.docking.docking_runner import DockingRunner
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("dock_candidates")
    df = pd.read_parquet("data/processed/candidates/filtered_candidates.parquet")
    runner = DockingRunner(config)
    n_jobs = max(1, int(config.docking.parallel_jobs))
    try:
        docked = runner.dock_smiles_list(
            df.loc[df["passes_hard"], "smiles"].tolist(),
            getattr(config.experiment, "target", "TOP1"),
            n_jobs=n_jobs,
        )
    except FileNotFoundError as exc:
        logger.error(
            "Docking failed: %s. Stage prepared receptors with download_structures.py / your structure prep pipeline.",
            exc,
        )
        sys.exit(1)
    except ImportError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("Docking failed: %s", exc)
        sys.exit(1)
    out = Path("data/processed/candidates/docked_candidates.parquet")
    docked.to_parquet(out, index=False)
    logger.info("Saved docking results for %d candidates.", len(docked))


if __name__ == "__main__":
    main()
