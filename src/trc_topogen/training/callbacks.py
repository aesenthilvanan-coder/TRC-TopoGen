"""Minimal training callbacks for early stopping and checkpoint bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStoppingState:
    """Track best metric and patience consumption for early stopping."""

    best_metric: float
    epochs_without_improvement: int = 0


def update_early_stopping(state: EarlyStoppingState, current: float, mode: str = "min") -> tuple[EarlyStoppingState, bool]:
    """Update early stopping state and return whether the metric improved."""
    improved = current < state.best_metric if mode == "min" else current > state.best_metric
    if improved:
        return EarlyStoppingState(best_metric=current, epochs_without_improvement=0), True
    return EarlyStoppingState(state.best_metric, state.epochs_without_improvement + 1), False
