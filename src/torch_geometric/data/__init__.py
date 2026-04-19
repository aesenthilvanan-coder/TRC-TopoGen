"""Data containers compatible with a subset of PyG.

Only the features required by this repository are implemented.
"""

from __future__ import annotations

from .data import Data
from .batch import Batch

__all__ = ["Data", "Batch"]

