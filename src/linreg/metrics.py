"""Regression metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if t.shape != p.shape:
        raise ValueError(f"y_true has {t.size} values and y_pred has {p.size}.")
    if t.size == 0:
        raise ValueError("Cannot compute a metric on empty arrays.")
    return t, p


def mse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean squared error: MSE = (1/n) * sum((y_i - yhat_i)^2)."""
    t, p = _pair(y_true, y_pred)
    return float(np.mean((t - p) ** 2))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error: RMSE = sqrt(MSE). Same unit as the target."""
    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination.

    R^2 = 1 - sum((y_i - yhat_i)^2) / sum((y_i - mean(y))^2)

    1 is a perfect fit, 0 is as good as always predicting mean(y), and the
    value is negative when the model is worse than that.
    """
    t, p = _pair(y_true, y_pred)
    ss_res = float(np.sum((t - p) ** 2))
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot == 0.0:
        raise ValueError("R^2 is undefined when y_true is constant.")
    return 1.0 - ss_res / ss_tot
