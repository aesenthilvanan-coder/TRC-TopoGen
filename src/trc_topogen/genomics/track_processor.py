"""Signal-track readers and window-level summary statistics for genomic assays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pyBigWig


@dataclass
class TrackStats:
    """Container for mean, max, and std statistics from a windowed genomic track."""

    mean: float
    max: float
    std: float


class TrackProcessor:
    """Read bigWig or BED-like genomic tracks and summarize them over windows."""

    def __init__(self, files: Iterable[str], normalization: str = "rpm", log_transform: bool = False):
        self.files = [Path(path) for path in files]
        self.normalization = normalization
        self.log_transform = log_transform

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        values = np.nan_to_num(values, nan=0.0)
        if self.normalization == "rpm":
            scale = max(values.sum(), 1.0)
            values = values / scale * 1_000_000.0
        elif self.normalization == "quantile":
            ranks = values.argsort().argsort()
            values = ranks / max(len(values) - 1, 1)
        if self.log_transform:
            values = np.log1p(np.clip(values, a_min=0.0, a_max=None))
        return values

    def _summarize_array(self, values: np.ndarray) -> TrackStats:
        if values.size == 0:
            return TrackStats(np.nan, np.nan, np.nan)
        values = self._normalize(values)
        return TrackStats(float(np.mean(values)), float(np.max(values)), float(np.std(values)))

    def _read_bigwig(self, file_path: Path, chrom: str, start: int, end: int) -> np.ndarray:
        with pyBigWig.open(str(file_path)) as handle:
            values = handle.values(chrom, start, end, numpy=True)
        return np.asarray(values, dtype=float)

    def _read_bed(self, file_path: Path, chrom: str, start: int, end: int) -> np.ndarray:
        coverage = np.zeros(max(end - start, 1), dtype=float)
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip() or line.startswith(("#", "track", "browser")):
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    c, s, e = parts[0], parts[1], parts[2]
                    if c != chrom:
                        continue
                    try:
                        s_i = int(s)
                        e_i = int(e)
                    except ValueError:
                        continue
                    if e_i <= start or s_i >= end:
                        continue
                    local_start = max(s_i, start) - start
                    local_end = min(e_i, end) - start
                    coverage[local_start:local_end] = 1.0
        except FileNotFoundError:
            return coverage
        return coverage

    def summarize(self, chrom: str, start: int, end: int) -> TrackStats:
        """Aggregate one or more track files across a genomic interval."""
        arrays = []
        for file_path in self.files:
            if not file_path.exists():
                continue
            if file_path.suffix.lower() in {".bw", ".bigwig"}:
                arrays.append(self._read_bigwig(file_path, chrom, start, end))
            else:
                arrays.append(self._read_bed(file_path, chrom, start, end))
        if not arrays:
            return TrackStats(np.nan, np.nan, np.nan)
        stacked = np.vstack([np.nan_to_num(arr, nan=0.0) for arr in arrays])
        return self._summarize_array(np.mean(stacked, axis=0))
