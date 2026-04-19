"""Docking pose rescoring with optional fallback to raw Vina scores."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np


LOGGER = logging.getLogger(__name__)
_FALLBACK_WARNED = False


class MLDockingRescorer:
    """Apply an ML rescorer if present, otherwise return the raw docking score."""

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path is not None else None
        self.model = None
        if self.model_path is not None and self.model_path.exists():
            try:
                import pickle

                with self.model_path.open("rb") as handle:
                    self.model = pickle.load(handle)
            except Exception as exc:
                LOGGER.warning("Failed to load docking rescorer %s: %s", self.model_path, exc)

    def rescore(self, features: dict) -> float:
        global _FALLBACK_WARNED
        if self.model is None:
            if not _FALLBACK_WARNED:
                LOGGER.info(
                    "No ML docking rescorer model loaded; using measured docking_score only (see configs/docking.yaml rescoring)."
                )
                _FALLBACK_WARNED = True
            raw = features.get("vina_score", features.get("docking_score", 0.0))
            return float(raw) if raw is not None and raw == raw else 0.0  # NaN check via x==x
        vector = np.array(
            [
                features.get("vina_score", 0.0),
                features.get("num_hbonds", 0.0),
                features.get("num_pi_stacks", 0.0),
                features.get("num_hydrophobic_contacts", 0.0),
                features.get("distance_to_scissile_phosphate", 0.0),
                features.get("planarity_score", 0.0),
                features.get("molecular_weight", 0.0),
                features.get("key_charge", 0.0),
            ],
            dtype=float,
        ).reshape(1, -1)
        return float(self.model.predict(vector)[0])
