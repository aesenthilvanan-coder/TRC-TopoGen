"""Reward logging utilities for RL iterations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class RewardLogger:
    """Persist per-iteration reward summaries and rolling histories."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []

    def log_iteration(self, iteration: int, rewards, components: dict[str, np.ndarray | list | None]) -> None:
        record = {"iteration": iteration, "reward_mean": float(np.mean(rewards)), "reward_std": float(np.std(rewards))}
        for key, values in components.items():
            if values is None:
                continue
            arr = np.asarray(values)
            record[f"{key}_mean"] = float(np.mean(arr))
            record[f"{key}_std"] = float(np.std(arr))
            record[f"{key}_min"] = float(np.min(arr))
            record[f"{key}_max"] = float(np.max(arr))
        self.records.append(record)
        pd.DataFrame(self.records).to_csv(self.output_dir / "reward_history.csv", index=False)
        (self.output_dir / "reward_history.json").write_text(json.dumps(self.records, indent=2), encoding="utf-8")
