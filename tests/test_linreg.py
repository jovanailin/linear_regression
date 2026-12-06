from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from linreg import LinearRegression, StandardScaler, mse, r2_score, rmse, train_test_split

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = X @ np.array([1.5, -2.0, 0.0, 0.7]) + 3.0 + rng.normal(scale=0.3, size=200)
    return X, y


@pytest.fixture
def boston():
    df = pd.read_csv(DATA / "boston_train.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df.iloc[:, :-1].to_numpy(), df.iloc[:, -1].to_numpy(), test_size=0.2, random_state=0
    )
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


# ---------------------------------------------------------------- hand checks


@pytest.mark.parametrize("method", ["normal", "bgd"])
def test_exact_line(method):
    X = np.array([[0.0], [1.0], [2.0]])
    y = 2 * X.ravel() + 1
    model = LinearRegression(method=method, alpha=0.1, max_iter=20_000, tol=1e-10).fit(X, y)
    assert model.coef_ == pytest.approx([2.0], abs=1e-6)
    assert model.intercept_ == pytest.approx(1.0, abs=1e-6)


def test_three_points_by_hand():
    # x = 0, 1, 2 and y = 1, 2, 4.
    # slope = sum((x - 1)(y - 7/3)) / sum((x - 1)^2) = 3 / 2
    # intercept = 7/3 - 1.5 * 1 = 5/6
    model = LinearRegression().fit([[0.0], [1.0], [2.0]], [1.0, 2.0, 4.0])
    assert model.coef_ == pytest.approx([1.5])
    assert model.intercept_ == pytest.approx(5 / 6)
    assert model.predict([[3.0]]) == pytest.approx([5 / 6 + 4.5])


def test_ridge_by_hand_and_intercept_not_penalised():
    # x = -1, 0, 1 (mean 0), y = 8, 10, 12.
    # w = (sum(x*y)/n) / (sum(x^2)/n + l2) = (4/3) / (2/3 + 2/3) = 1
    # b = mean(y) = 10, whatever l2 is.
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([8.0, 10.0, 12.0])
    model = LinearRegression(l2=2 / 3).fit(X, y)
    assert model.coef_ == pytest.approx([1.0])
    assert model.intercept_ == pytest.approx(10.0)
    huge = LinearRegression(l2=1e9).fit(X, y)
    assert huge.coef_ == pytest.approx([0.0], abs=1e-6)
    assert huge.intercept_ == pytest.approx(10.0)


def test_no_intercept():
    model = LinearRegression(fit_intercept=False).fit([[1.0], [2.0]], [2.0, 4.0])
    assert model.intercept_ == 0.0
    assert model.coef_ == pytest.approx([2.0])


def test_metrics_by_hand():
    y, p = [1.0, 2.0, 3.0], [1.0, 2.0, 6.0]
    assert mse(y, p) == pytest.approx(3.0)
    assert rmse(y, p) == pytest.approx(np.sqrt(3.0))
    assert r2_score(y, p) == pytest.approx(1 - 9 / 2)
    assert r2_score(y, y) == 1.0
    assert r2_score(y, [2.0, 2.0, 2.0]) == pytest.approx(0.0)


# ------------------------------------------------------- solvers agree


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_bgd_matches_normal_equation(synthetic, l2):
    X, y = synthetic
    exact = LinearRegression(l2=l2).fit(X, y)
    bgd = LinearRegression(method="bgd", l2=l2, alpha=0.1, tol=1e-9).fit(X, y)
    assert bgd.converged_
    assert bgd.n_iter_ < bgd.max_iter
    assert bgd.coef_ == pytest.approx(exact.coef_, abs=1e-6)
    assert bgd.intercept_ == pytest.approx(exact.intercept_, abs=1e-6)


def test_bgd_loss_never_increases(synthetic):
    X, y = synthetic
    model = LinearRegression(method="bgd", alpha=0.1, max_iter=200).fit(X, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_sgd_gets_close_to_normal_equation(synthetic, l2):
    X, y = synthetic
    exact = LinearRegression(l2=l2).fit(X, y)
    sgd = LinearRegression(method="sgd", l2=l2, alpha=0.01, lr_decay=0.1, max_iter=300).fit(X, y)
    assert sgd.coef_ == pytest.approx(exact.coef_, abs=0.01)
    assert sgd.intercept_ == pytest.approx(exact.intercept_, abs=0.01)
    assert sgd.loss_history_[-1] == pytest.approx(exact.loss_history_[-1], rel=1e-3)


def test_sgd_is_reproducible(synthetic):
    X, y = synthetic
    a = LinearRegression(method="sgd", max_iter=5, random_state=3).fit(X, y)
    b = LinearRegression(method="sgd", max_iter=5, random_state=3).fit(X, y)
    c = LinearRegression(method="sgd", max_iter=5, random_state=4).fit(X, y)
    assert np.array_equal(a.coef_, b.coef_)
    assert not np.array_equal(a.coef_, c.coef_)
    assert len(a.loss_history_) == 6 and a.n_iter_ == 5


# ------------------------------------------------------- scikit-learn reference


def test_ols_matches_sklearn(synthetic):
    X, y = synthetic
    ours = LinearRegression().fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    assert ours.coef_ == pytest.approx(ref.coef_, abs=1e-10)
    assert ours.intercept_ == pytest.approx(ref.intercept_, abs=1e-10)
    assert ours.predict(X) == pytest.approx(ref.predict(X), abs=1e-10)


@pytest.mark.parametrize("l2", [0.01, 0.5, 5.0])
def test_ridge_matches_sklearn(synthetic, l2):
    X, y = synthetic
    ours = LinearRegression(l2=l2).fit(X, y)
    ref = SkRidge(alpha=l2 * len(y)).fit(X, y)
    assert ours.coef_ == pytest.approx(ref.coef_, abs=1e-8)
    assert ours.intercept_ == pytest.approx(ref.intercept_, abs=1e-8)


def test_boston_matches_sklearn(boston):
    X_train, X_test, y_train, y_test = boston
    ours = LinearRegression().fit(X_train, y_train)
    ref = SkLinearRegression().fit(X_train, y_train)
    assert ours.coef_ == pytest.approx(ref.coef_, abs=1e-8)
    assert ours.predict(X_test) == pytest.approx(ref.predict(X_test), abs=1e-8)
    assert 0.5 < r2_score(y_test, ours.predict(X_test)) < 1.0


def test_boston_bgd_matches_normal_equation(boston):
    X_train, _, y_train, _ = boston
    exact = LinearRegression().fit(X_train, y_train)
    bgd = LinearRegression(method="bgd", alpha=0.1, max_iter=20_000, tol=1e-8).fit(X_train, y_train)
    assert bgd.converged_
    assert bgd.coef_ == pytest.approx(exact.coef_, abs=1e-5)


def test_scaler_matches_sklearn(synthetic):
    X, _ = synthetic
    X = X * [1.0, 50.0, 0.01, 300.0] + [0.0, 10.0, -3.0, 400.0]
    assert StandardScaler().fit_transform(X) == pytest.approx(SkStandardScaler().fit_transform(X))


# ------------------------------------------------------- edge cases


def test_step_just_above_the_stable_limit_is_reported(boston):
    # Batch GD is stable only for alpha < 2 / (largest eigenvalue of the Hessian).
    X_train, _, y_train, _ = boston
    A = np.hstack([X_train, np.ones((len(y_train), 1))])
    limit = 2 / np.linalg.eigvalsh(A.T @ A / len(y_train)).max()
    ok = LinearRegression(method="bgd", alpha=0.95 * limit, max_iter=500).fit(X_train, y_train)
    assert ok.loss_history_[-1] < ok.loss_history_[0]
    with pytest.raises(FloatingPointError):
        LinearRegression(method="bgd", alpha=1.05 * limit, max_iter=5000).fit(X_train, y_train)


def test_duplicated_column_does_not_break_normal_equation(synthetic):
    X, y = synthetic
    X_dup = np.hstack([X, X[:, [0]]])  # X^T X is singular
    plain = LinearRegression().fit(X, y)
    dup = LinearRegression().fit(X_dup, y)
    assert np.isfinite(dup.coef_).all()
    assert dup.predict(X_dup) == pytest.approx(plain.predict(X), abs=1e-8)
    # the minimum-norm solution shares the weight between the two copies
    assert dup.coef_[0] == pytest.approx(dup.coef_[4])
    assert dup.coef_[0] + dup.coef_[4] == pytest.approx(plain.coef_[0])


def test_unscaled_features_diverge_with_a_clear_error():
    rng = np.random.default_rng(0)
    X = rng.uniform(200, 700, size=(50, 2))
    y = X @ [0.01, 0.02] + 1
    with pytest.raises(FloatingPointError, match="Standardise"):
        LinearRegression(method="bgd", alpha=0.01).fit(X, y)
    with pytest.raises(FloatingPointError, match="Standardise"):
        LinearRegression(method="sgd", alpha=0.01, max_iter=50).fit(X, y)


def test_scaler_uses_training_statistics_and_handles_constant_column():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    scaler = StandardScaler().fit(X)
    assert scaler.mean_ == pytest.approx([2.0, 5.0])
    assert scaler.scale_ == pytest.approx([1.0, 1.0])
    assert scaler.transform([[4.0, 5.0]]) == pytest.approx(np.array([[2.0, 0.0]]))


def test_train_test_split():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.arange(10, dtype=float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=1)
    assert len(y_te) == 3 and len(y_tr) == 7
    assert sorted(np.concatenate([y_tr, y_te])) == list(y)
    assert np.array_equal(X_tr[:, 0] / 2, y_tr)  # rows stay aligned
    again = train_test_split(X, y, test_size=0.25, random_state=1)
    assert np.array_equal(again[3], y_te)


def test_input_validation():
    with pytest.raises(ValueError):
        LinearRegression(method="batch")
    with pytest.raises(ValueError):
        LinearRegression(l2=-1)
    with pytest.raises(ValueError):
        LinearRegression().fit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])  # 1-D X
    with pytest.raises(ValueError):
        LinearRegression().fit([[1.0], [2.0]], [1.0])
    with pytest.raises(ValueError):
        LinearRegression().fit([[1.0], [np.nan]], [1.0, 2.0])
    with pytest.raises(RuntimeError):
        LinearRegression().predict([[1.0]])
    model = LinearRegression().fit([[1.0, 2.0], [2.0, 1.0], [0.0, 0.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        model.predict([[1.0]])
    with pytest.raises(RuntimeError):
        StandardScaler().transform([[1.0]])
