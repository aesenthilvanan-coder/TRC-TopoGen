"""Split conformal prediction intervals for regression outputs."""

from __future__ import annotations

import numpy as np


class ConformalPredictor:
    """Fit and apply split conformal intervals with marginal finite-sample coverage guarantees."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q_hat: float | None = None

    def calibrate(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        residuals = np.abs(np.asarray(y_true) - np.asarray(y_pred))
        quantile = np.ceil((len(residuals) + 1) * (1 - self.alpha)) / max(len(residuals), 1)
        self.q_hat = float(np.quantile(residuals, min(quantile, 1.0)))

    def predict(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.q_hat is None:
            raise ValueError("ConformalPredictor must be calibrated before prediction.")
        y_pred = np.asarray(y_pred)
        return y_pred - self.q_hat, y_pred + self.q_hat

    def coverage(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        lower, upper = self.predict(y_pred)
        y_true = np.asarray(y_true)
        return float(np.mean((y_true >= lower) & (y_true <= upper)))
