"""Download PDB structures required for DNA-containing topoisomerase docking."""

from __future__ import annotations

from pathlib import Path

import requests

from trc_topogen.utils.script_helpers import bootstrap_run


def _download_pdb(pdb_id: str, output_path: Path) -> None:
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    output_path.write_text(response.text, encoding="utf-8")


def main() -> None:
    _, _, logger = bootstrap_run("download_structures")
    out_dir = Path("data/raw/structures")
    out_dir.mkdir(parents=True, exist_ok=True)
    for pdb_id in ["1T8I", "4FM9"]:
        output_path = out_dir / f"{pdb_id}.pdb"
        _download_pdb(pdb_id, output_path)
        logger.info("Downloaded %s to %s", pdb_id, output_path)


if __name__ == "__main__":
    main()
