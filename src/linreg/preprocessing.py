"""Feature scaling and a train/test split."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


class StandardScaler:
    """Standardise features: z = (x - mean) / std, column by column.

    The mean and the standard deviation are learned in `fit` (from the
    training data only) and reused in `transform`, so that new data is scaled
    with exactly the same numbers. A constant column has std = 0; it is
    divided by 1 instead, which turns it into a column of zeros.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: ArrayLike) -> "StandardScaler":
        X = _as_2d(X)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)  # population std (divide by n)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Call fit before transform.")
        X = _as_2d(X)
        if X.shape[1] != self.mean_.size:
            raise ValueError(
                f"X has {X.shape[1]} columns, the scaler was fitted on {self.mean_.size}."
            )
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        return self.fit(X).transform(X)


def train_test_split(
    X: ArrayLike,
    y: ArrayLike,
    test_size: float = 0.2,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the rows and split them into a training and a test part.

    Returns X_train, X_test, y_train, y_test. `test_size` is the fraction of
    rows that goes to the test part (rounded up, at least one row on each side).
    """
    X = _as_2d(X)
    y = np.asarray(y, dtype=float).ravel()
    n = X.shape[0]
    if y.size != n:
        raise ValueError(f"X has {n} rows and y has {y.size} values.")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")
    n_test = int(np.ceil(n * test_size))
    if n_test >= n:
        raise ValueError("Not enough rows to keep at least one for training.")
    order = np.random.default_rng(random_state).permutation(n)
    test, train = order[:n_test], order[n_test:]
    return X[train], X[test], y[train], y[test]


def _as_2d(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(
            f"X must be 2-dimensional (rows, features), got shape {X.shape}. "
            "For a single feature use X.reshape(-1, 1)."
        )
    return X
