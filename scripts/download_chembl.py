"""Download raw ChEMBL compound records for configured topoisomerase targets."""

from __future__ import annotations

from pathlib import Path

from trc_topogen.data.compound_loader import load_chembl_compounds
from trc_topogen.utils.script_helpers import bootstrap_run


def main() -> None:
    config, _, logger = bootstrap_run("download_chembl")
    df = load_chembl_compounds(config)
    output_path = Path("data/raw/chembl/chembl_topo_compounds.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved %d ChEMBL records to %s", len(df), output_path)


if __name__ == "__main__":
    main()
