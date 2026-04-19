"""Download BindingDB public TSV export into `data/raw/bindingdb/bindingdb.tsv`.

This script never creates empty placeholder files. If download or extraction fails, it exits
non-zero so downstream `build_compound_dataset.py` does not silently train on fake data.

Override the URL with env `BINDINGDB_URL` (direct link to a `.zip` or `.tsv` file).
"""

from __future__ import annotations

import io
import os
import sys
import zipfile
from pathlib import Path

import requests

from trc_topogen.utils.script_helpers import bootstrap_run

DEFAULT_ZIP_URLS = [
    "https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202604_tsv.zip",
    "https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202601_tsv.zip",
    "https://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202511_tsv.zip",
]


def _download_bytes(url: str, dest: Path, logger) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", "0") or 0)
        written = 0
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if total and written % (50 * 1024 * 1024) < 1024 * 1024:
                    logger.info("BindingDB download progress: %.1f / %.1f MB", written / 1e6, total / 1e6)
    logger.info("Downloaded %s bytes to %s", written, dest)


def _extract_binding_tsv(zip_path: Path, out_tsv: Path, logger) -> None:
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".tsv")]
        if not members:
            raise RuntimeError(f"No .tsv member found inside {zip_path}")
        preferred = [name for name in members if "bindingdb" in name.lower() and "all" in name.lower()]
        member = preferred[0] if preferred else sorted(members)[0]
        logger.info("Extracting %s from zip archive", member)
        data = archive.read(member)
    out_tsv.write_bytes(data)


def main() -> None:
    _, _, logger = bootstrap_run("download_bindingdb")
    output_path = Path("data/raw/bindingdb/bindingdb.tsv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    url = os.environ.get("BINDINGDB_URL")
    if url and url.lower().endswith(".tsv"):
        _download_bytes(url, output_path, logger)
        logger.info("BindingDB TSV saved to %s", output_path)
        return

    if url:
        zip_path = Path("data/raw/bindingdb/bindingdb_download.zip")
        _download_bytes(url, zip_path, logger)
        _extract_binding_tsv(zip_path, output_path, logger)
        logger.info("BindingDB TSV saved to %s", output_path)
        return

    zip_path = Path("data/raw/bindingdb/bindingdb_download.zip")
    last_error: Exception | None = None
    for candidate in DEFAULT_ZIP_URLS:
        try:
            logger.info("Attempting BindingDB download from %s", candidate)
            _download_bytes(candidate, zip_path, logger)
            _extract_binding_tsv(zip_path, output_path, logger)
            logger.info("BindingDB TSV saved to %s", output_path)
            return
        except Exception as exc:  # pragma: no cover - network variability
            last_error = exc
            logger.warning("BindingDB download failed for %s: %s", candidate, exc)
    logger.error("BindingDB download failed for all default URLs. Set BINDINGDB_URL. Last error: %s", last_error)
    sys.exit(1)


if __name__ == "__main__":
    main()
