"""Filesystem and serialization helpers for TRC-TopoGen."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Write JSON data with deterministic formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def load_json(path: str | Path) -> dict[str, Any]:
    """Load JSON from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_pickle(obj: Any, path: str | Path) -> None:
    """Pickle an object to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(obj, handle)


def load_pickle(path: str | Path) -> Any:
    """Load a pickled object from disk."""
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame to parquet or CSV depending on suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported dataframe suffix: {path.suffix}")
