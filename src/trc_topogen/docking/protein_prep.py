"""Protein preparation helpers for DNA-containing topoisomerase receptor structures."""

from __future__ import annotations

from pathlib import Path


def resolve_receptor_path(path: str | Path) -> Path:
    """Resolve a prepared receptor path and raise if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prepared receptor not found: {path}")
    return path
