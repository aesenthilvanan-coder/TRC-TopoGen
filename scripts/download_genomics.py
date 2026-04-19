"""Fetch real reference assets used by the genomics pipeline.

Downloads:
  - hg38 blacklist BED used by `configs/data.yaml` (`data.external.hg38_blacklist.bed`)
  - One released ENCODE DNase-seq `bigWig` (GRCh38) used as a real signal track

Writes `configs/local.yaml` (gitignored) overriding `data.genomics.signal_tracks.atac_seq.files` to point
at the downloaded bigWig so `preprocess_genomics.py` runs with at least one real track (MVP requirement).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests
import yaml

from trc_topogen.utils.script_helpers import bootstrap_run

BLACKLIST_URL = "https://raw.githubusercontent.com/Boyle-Lab/Blacklist/master/lists/hg38-blacklist.v2.bed.gz"

def _download(url: str, dest: Path, logger) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=600) as response:
        response.raise_for_status()
        written = 0
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
    logger.info("Downloaded %d bytes to %s", written, dest)


def _gunzip_to(gz_path: Path, out_path: Path, logger) -> None:
    import gzip

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(gz_path, "rb") as src, out_path.open("wb") as dst:
        dst.write(src.read())
    gz_path.unlink(missing_ok=True)
    logger.info("Decompressed %s -> %s", gz_path, out_path)


def _encode_first_bigwig_url(logger) -> str:
    params = {
        "type": "File",
        "status": "released",
        "assembly": "GRCh38",
        "file_format": "bigWig",
        "limit": "50",
        "format": "json",
    }
    response = requests.get(
        "https://www.encodeproject.org/search/",
        params=params,
        headers={"Accept": "application/json"},
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    graph = payload.get("@graph") or []
    if not graph:
        raise RuntimeError("ENCODE search returned no files.")
    preferred = [
        item
        for item in graph
        if isinstance(item, dict) and "dnase" in str(item.get("assay_title", "")).lower()
    ]
    record = preferred[0] if preferred else graph[0]
    accession = record.get("accession")
    if not accession:
        raise RuntimeError(f"ENCODE record missing accession: {record}")
    href = f"https://www.encodeproject.org/files/{accession}/@@download/{accession}.bigWig"
    logger.info("Selected ENCODE bigWig %s (%s)", accession, record.get("assay_title", ""))
    return href


def main() -> None:
    config, _, logger = bootstrap_run("download_genomics")
    repo_root = Path(__file__).resolve().parents[1]

    blacklist_cfg = Path(str(config.data.genomics.blacklist_regions))
    if not blacklist_cfg.is_absolute():
        blacklist_cfg = repo_root / blacklist_cfg
    blacklist_cfg.parent.mkdir(parents=True, exist_ok=True)
    gz_path = blacklist_cfg.with_name(blacklist_cfg.name + ".gz")
    logger.info("Downloading hg38 blacklist to %s", gz_path)
    _download(BLACKLIST_URL, gz_path, logger)
    _gunzip_to(gz_path, blacklist_cfg, logger)

    bigwig_url = _encode_first_bigwig_url(logger)
    bigwig_path = repo_root / "data" / "raw" / "genomics" / "encode_dnase_signal.bigWig"
    _download(bigwig_url, bigwig_path, logger)

    local_cfg_path = repo_root / "configs" / "local.yaml"
    rel_bw = str(bigwig_path.relative_to(repo_root))
    local_cfg = {
        "data": {
            "genomics": {
                "signal_tracks": {
                    "atac_seq": {
                        "files": [rel_bw],
                    }
                }
            }
        }
    }
    local_cfg_path.write_text(yaml.safe_dump(local_cfg, sort_keys=False), encoding="utf-8")
    logger.info("Wrote %s with atac_seq track path %s", local_cfg_path, rel_bw)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover - network variability
        print(f"download_genomics failed: {exc}", file=sys.stderr)
        sys.exit(1)
