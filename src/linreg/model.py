"""Linear regression fitted in three ways: normal equation, batch GD, stochastic GD.

Model
    yhat = X w + b

Cost (ridge penalty is optional, l2 = 0 gives ordinary least squares)
    J(w, b) = 1/(2n) * sum_i (x_i . w + b - y_i)^2  +  (l2 / 2) * sum_j w_j^2

The intercept b is never penalised.

Gradient
    dJ/dw = (1/n) * X^T (X w + b - y) + l2 * w
    dJ/db = (1/n) * sum_i (x_i . w + b - y_i)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .preprocessing import _as_2d

METHODS = ("normal", "bgd", "sgd")

_DIVERGED = (
    "Gradient descent diverged (the cost is growing instead of shrinking). "
    "Standardise the features and/or use a smaller learning rate alpha."
)


class LinearRegression:
    """Linear regression with an optional ridge (L2) penalty.

    Parameters
    ----------
    method : "normal", "bgd" or "sgd"
        "normal" solves the normal equation directly.
        "bgd" is batch gradient descent: one update per pass, using all rows.
        "sgd" is stochastic gradient descent: one update per row, rows
        reshuffled at the start of every epoch.
    l2 : float
        Ridge strength in the cost above. With n training rows it corresponds
        to scikit-learn's Ridge(alpha = n * l2).
    alpha : float
        Learning rate for "bgd" and "sgd".
    max_iter : int
        Maximum number of iterations ("bgd") or epochs ("sgd").
    tol : float
        Gradient descent stops when the Euclidean norm of the full gradient
        (penalty included) is below tol. For "sgd" this is checked once per epoch.
    lr_decay : float
        Only for "sgd". The step in epoch t (t = 0, 1, ...) is
        alpha / (1 + lr_decay * t). 0 keeps the step constant.
    fit_intercept : bool
        If False, b is fixed at 0.
    random_state : int or None
        Seed for the shuffling in "sgd".

    Attributes after fit
    --------------------
    coef_ : weights w, one per feature
    intercept_ : b
    loss_history_ : cost J after every iteration ("bgd") or epoch ("sgd");
        element 0 is the cost at the starting point w = 0, b = 0.
        For "normal" it holds the single final cost.
    n_iter_ : iterations or epochs actually run (0 for "normal")
    converged_ : whether the gradient norm went below tol (True for "normal")
    """

    def __init__(
        self,
        method: str = "normal",
        l2: float = 0.0,
        alpha: float = 0.01,
        max_iter: int = 10_000,
        tol: float = 1e-6,
        lr_decay: float = 0.0,
        fit_intercept: bool = True,
        random_state: int | None = 0,
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
        if l2 < 0:
            raise ValueError("l2 must be >= 0.")
        if alpha <= 0:
            raise ValueError("alpha must be > 0.")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1.")
        if lr_decay < 0:
            raise ValueError("lr_decay must be >= 0.")
        self.method = method
        self.l2 = float(l2)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.lr_decay = float(lr_decay)
        self.fit_intercept = fit_intercept
        self.random_state = random_state

        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0
        self.converged_: bool = False

    # ------------------------------------------------------------------ public

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        """Estimate w and b from X (n rows, d features) and y (n values)."""
        X = _as_2d(X)
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.size:
            raise ValueError(f"X has {X.shape[0]} rows and y has {y.size} values.")
        if X.shape[0] == 0:
            raise ValueError("Cannot fit on zero rows.")
        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("X and y must not contain NaN or infinite values.")

        self.loss_history_ = []
        self.n_iter_ = 0
        self.converged_ = False

        if self.method == "normal":
            w, b = self._fit_normal(X, y)
            self.converged_ = True
        elif self.method == "bgd":
            w, b = self._fit_bgd(X, y)
        else:
            w, b = self._fit_sgd(X, y)

        self.coef_, self.intercept_ = w, float(b)
        if self.method == "normal":
            self.loss_history_ = [self._cost(X @ w + b - y, w)]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return yhat = X w + b."""
        if self.coef_ is None:
            raise RuntimeError("Call fit before predict.")
        X = _as_2d(X)
        if X.shape[1] != self.coef_.size:
            raise ValueError(
                f"X has {X.shape[1]} features, the model was fitted on {self.coef_.size}."
            )
        return X @ self.coef_ + self.intercept_

    # ----------------------------------------------------------------- solvers

    def _fit_normal(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Closed-form solution.

        Let A = [X, 1] (a column of ones for the intercept) and theta = [w, b].
        Setting the gradient to zero gives

            (A^T A / n + l2 * D) theta = A^T y / n

        where D is the identity with a 0 in the intercept position, so that b
        is not shrunk. The inverse is never formed:

        - l2 = 0: least squares on A with np.linalg.lstsq (SVD based). If the
          columns are linearly dependent it returns the minimum-norm solution
          instead of failing.
        - l2 > 0: the matrix on the left is symmetric positive definite on the
          penalised part, and the system is solved with np.linalg.solve.
        """
        n, d = X.shape
        A = np.hstack([X, np.ones((n, 1))]) if self.fit_intercept else X
        if self.l2 == 0.0:
            theta = np.linalg.lstsq(A, y, rcond=None)[0]
        else:
            D = np.eye(A.shape[1])
            if self.fit_intercept:
                D[-1, -1] = 0.0
            theta = np.linalg.solve(A.T @ A / n + self.l2 * D, A.T @ y / n)
        if self.fit_intercept:
            return theta[:d], float(theta[d])
        return theta, 0.0

    def _fit_bgd(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Batch gradient descent.

        Repeat:  w <- w - alpha * dJ/dw,   b <- b - alpha * dJ/db
        with the gradient computed on all n rows. Start from w = 0, b = 0
        (the cost is convex, so the starting point does not change the answer).
        """
        n, d = X.shape
        w, b = np.zeros(d), 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            for it in range(self.max_iter):
                errors = X @ w + b - y
                self.loss_history_.append(self._cost(errors, w))
                grad_w, grad_b = self._gradient(X, errors, w)
                self._check_finite(grad_w, grad_b)
                # With a small enough step the cost of batch GD can only go down.
                if it > 0 and self.loss_history_[-1] > self.loss_history_[-2] * (1 + 1e-6):
                    raise FloatingPointError(_DIVERGED)
                if np.linalg.norm(np.append(grad_w, grad_b)) < self.tol:
                    self.converged_ = True
                    return w, b
                w = w - self.alpha * grad_w
                b = b - self.alpha * grad_b
                self.n_iter_ = it + 1
            self.loss_history_.append(self._cost(X @ w + b - y, w))
        self._check_finite(w, b)
        if self.loss_history_[-1] > self.loss_history_[0]:
            raise FloatingPointError(_DIVERGED)
        return w, b

    def _fit_sgd(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
        """Stochastic gradient descent.

        For one row i the gradient of its own cost is
            g_w = (x_i . w + b - y_i) * x_i + l2 * w
            g_b = (x_i . w + b - y_i)
        and the weights are updated after every row. Each epoch visits all
        rows once in a new random order. A single row's gradient says nothing
        about convergence, so the stopping rule looks at the full gradient
        once per epoch.
        """
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        w, b = np.zeros(d), 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            for epoch in range(self.max_iter):
                errors = X @ w + b - y
                self.loss_history_.append(self._cost(errors, w))
                grad_w, grad_b = self._gradient(X, errors, w)
                self._check_finite(grad_w, grad_b)
                if np.linalg.norm(np.append(grad_w, grad_b)) < self.tol:
                    self.converged_ = True
                    return w, b
                step = self.alpha / (1.0 + self.lr_decay * epoch)
                for i in rng.permutation(n):
                    error = X[i] @ w + b - y[i]
                    w = w - step * (error * X[i] + self.l2 * w)
                    if self.fit_intercept:
                        b = b - step * error
                self.n_iter_ = epoch + 1
            self.loss_history_.append(self._cost(X @ w + b - y, w))
        self._check_finite(w, b)
        if self.loss_history_[-1] > self.loss_history_[0]:
            raise FloatingPointError(_DIVERGED)
        return w, b

    # ----------------------------------------------------------------- helpers

    def _cost(self, errors: np.ndarray, w: np.ndarray) -> float:
        """J = 1/(2n) * sum(errors^2) + (l2/2) * sum(w^2)."""
        return float(errors @ errors / (2 * errors.size) + 0.5 * self.l2 * (w @ w))

    def _gradient(
        self, X: np.ndarray, errors: np.ndarray, w: np.ndarray
    ) -> tuple[np.ndarray, float]:
        grad_w = X.T @ errors / errors.size + self.l2 * w
        grad_b = float(errors.mean()) if self.fit_intercept else 0.0
        return grad_w, grad_b

    def _check_finite(self, w: np.ndarray, b: float) -> None:
        if not (np.isfinite(w).all() and np.isfinite(b)):
            raise FloatingPointError(_DIVERGED)
