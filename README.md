# Linear regression from scratch

My own implementation of linear regression for numerical data, written with NumPy only. I wrote it to understand the maths and what a library does in the background when I call `fit`. scikit-learn is used only in the tests and in the notebook, as a reference to compare against.

The same model can be fitted in three ways: with the normal equation, with batch gradient descent and with stochastic gradient descent. An optional ridge (L2) penalty is supported in all three.

## The maths

The model predicts a weighted sum of the features plus an intercept:

```
yhat = X w + b
```

The cost that is minimised (n rows, `l2 = 0` gives ordinary least squares):

```
J(w, b) = 1/(2n) * sum_i (x_i . w + b - y_i)^2  +  (l2 / 2) * sum_j w_j^2
```

The gradient:

```
dJ/dw = (1/n) * X^T (X w + b - y) + l2 * w
dJ/db = (1/n) * sum_i (x_i . w + b - y_i)
```

- **Normal equation.** With `A = [X, 1]` and `theta = [w, b]`, setting the gradient to zero gives `(A^T A / n + l2 * D) theta = A^T y / n`, where `D` is the identity with a 0 in the intercept position. I solve this system with `np.linalg.lstsq` (for `l2 = 0`) or `np.linalg.solve` (for `l2 > 0`) and never compute the inverse.
- **Batch gradient descent.** Repeat `w <- w - alpha * dJ/dw` and `b <- b - alpha * dJ/db`, with the gradient computed on all rows.
- **Stochastic gradient descent.** The same update, but after every single row, using only that row's gradient. Rows are reshuffled in every epoch and the step can shrink over time: `alpha / (1 + lr_decay * epoch)`.

The intercept is never penalised. Gradient descent stops when the norm of the full gradient, penalty included, is below `tol`.

## How the code is organised

| File | What is in it |
| --- | --- |
| `src/linreg/model.py` | `LinearRegression(method="normal" / "bgd" / "sgd", l2, alpha, max_iter, tol, lr_decay, fit_intercept, random_state)` with `fit` and `predict`. After fitting: `coef_`, `intercept_`, `loss_history_`, `n_iter_`, `converged_`. |
| `src/linreg/preprocessing.py` | `StandardScaler` (`fit`, `transform`, `fit_transform`) and `train_test_split`. |
| `src/linreg/metrics.py` | `mse`, `rmse`, `r2_score`. |
| `tests/test_linreg.py` | 25 tests: small cases worked out by hand, agreement between the three solvers, comparison with scikit-learn, edge cases. |
| `notebooks/walkthrough.ipynb` | Step by step walkthrough on the data, with charts. |

```python
import pandas as pd
from linreg import LinearRegression, StandardScaler, train_test_split, rmse

df = pd.read_csv("data/boston_train.csv")
X, y = df.iloc[:, :-1].to_numpy(), df.iloc[:, -1].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

scaler = StandardScaler().fit(X_train)          # statistics from the training rows only
model = LinearRegression(method="bgd", alpha=0.1).fit(scaler.transform(X_train), y_train)
print(rmse(y_test, model.predict(scaler.transform(X_test))))
```

## Results

Data: Boston housing, 506 rows, 13 features, target `MEDV` (median home value in thousands of dollars). I split it 80/20 with a fixed seed (404 training rows, 102 test rows) and standardise the features with the training mean and standard deviation.

| Model | Test RMSE | Test R^2 |
| --- | --- | --- |
| Always predict the training mean | 9.3618 | |
| Normal equation | 4.5540 | 0.7618 |
| Batch GD, alpha 0.1 (stops after 2,044 iterations) | 4.5540 | 0.7618 |
| SGD, alpha 0.01 with decay 0.1, 200 epochs | 4.5542 | |
| SGD, constant alpha 0.01, 200 epochs | 4.6647 | |
| scikit-learn `LinearRegression` | 4.5540 | 0.7618 |

The training RMSE of the normal equation is 4.7268.

How close the weights are to scikit-learn (largest absolute difference over all weights and the intercept):

| Comparison | Largest difference |
| --- | --- |
| Normal equation vs `LinearRegression` | 1.8e-14 |
| Normal equation with `l2 = 0.1` vs `Ridge(alpha = 0.1 * n)` | 1.4e-14 |
| Batch GD (2,044 iterations) vs `LinearRegression` | 1.2e-05 |
| Batch GD with `l2 = 0.1` (760 iterations) vs `Ridge` | 4.5e-06 |
| SGD with decaying step (200 epochs) vs `LinearRegression` | 7.9e-03 |

A few things I measured along the way:

- **Scaling.** On the raw features, batch gradient descent with alpha 0.01 diverges. The largest eigenvalue of the Hessian `A^T A / n` is about 314,853 on the raw data, so the step would have to be below 6.35e-06. After standardising it is 6.08 and any alpha below 0.329 is stable: 0.3 converges in 678 iterations, 0.35 diverges.
- **Learning rate.** With alpha 0.01 and 10,000 iterations (my original settings) batch gradient descent has still not reached the tolerance. The weights are within 6.4e-03 of the exact solution, and the remaining error sits in `RAD` and `TAX`, which have a correlation of 0.92. With alpha 0.001 the same 10,000 iterations leave a difference of 1.27.
- **Conditioning.** The condition number of `A^T A` is 2.25e+08 on the raw features and 101.9 on the standardised ones. With a duplicated column the explicit inverse fails with "Singular matrix", while `lstsq` returns the same predictions and splits the weight between the two copies (2.4537 becomes 1.2268 + 1.2268).
- **Intercept.** If the intercept is penalised together with the weights (with `l2 = 1/14`), it drops from 22.3812 to 20.8891, every prediction is on average 1.49 too low and the training MSE goes from 22.86 to 25.09.
- **Ridge.** On this data a small penalty barely changes the test RMSE (4.5540 at `l2 = 0`, 4.5450 at 0.01, 4.5507 at 1/14) and a large one hurts (5.2067 at `l2 = 1`). I did not tune `l2` on the test set.
- **Split.** 102 test rows is a small sample. With five different split seeds the test RMSE of the same model ranges from 4.07 to 6.01, so the fourth decimal in the table above says more about the agreement between solvers than about how good the model is.

## What changed from the first version

The first version was a single notebook with batch and stochastic gradient descent, trained on all 506 rows. These are the problems I found in it and fixed. The numbers in this table come from rerunning that notebook's code.

| First version | Why it was a problem | Now |
| --- | --- | --- |
| The test row was scaled with `X_test - X_mean / X_std`. | Division binds tighter than subtraction, so this computed `x - (mean / std)`. The model received inputs on a different scale from training and the prediction was meaningless (the printed 24.87 only looked plausible). | `StandardScaler` stores the training mean and std and applies `(x - mean) / std`. The correctly scaled prediction for that row is 40.36. |
| The regularisation term multiplied all weights, including the intercept. | The intercept was pulled from 22.53 (the mean of the target) down to 21.03, so predictions were on average 1.50 too low and the training MSE was 24.65 instead of 21.89. | The intercept is excluded from the penalty in all three solvers. |
| The penalty was divided by the number of columns (`beta / m`). | The strength of the regularisation depended on how many features the table had, which has nothing to do with the cost being minimised. | One parameter `l2` with the cost written out. It maps to scikit-learn as `alpha = n * l2`, and a test checks that. |
| SGD stopped when the gradient of a single row was small. | That only means one row is predicted well. Training ended after 181 to 999 updates depending on the seed (less than two epochs) and the training MSE ranged from 24.6 to 37.4. | The stopping rule uses the norm of the full gradient, checked once per epoch. |
| Batch GD checked the data gradient without the penalty term. | With a penalty that part of the gradient is not zero at the minimum (it stayed at 2.76), so the check never fired and all 10,000 iterations always ran. | The check uses the full gradient, penalty included, and `converged_` and `n_iter_` report what happened. |
| Batch GD was regularised and SGD was not, and their MSE was compared. | The two were minimising different costs, so the comparison said nothing about the optimisers. | Both use the same cost and the same `l2`. |
| The only reported number was the MSE on the training data. | It says nothing about new data. | 80/20 split, scaler fitted on the training part only, RMSE and R^2 on the test part, plus a mean baseline. |
| There was no exact solution to compare against. | I could not tell whether gradient descent had arrived at the right weights. | A normal equation solver, and tests that the three solvers and scikit-learn agree. |
| `linear_regression(...)` had the default `method='batch'`, which the function itself rejected. | Calling it with the defaults raised an error. | Valid methods are `"normal"`, `"bgd"` and `"sgd"`, validated in the constructor. |
| Nothing checked for divergence. | With unscaled features or a large alpha the result would be `nan` or very large weights without a message. | A `FloatingPointError` that says to standardise the features or lower alpha. |
| Random seed set through the global `np.random.seed` inside the function. | It changed the random state of everything else in the session. | A local `np.random.default_rng(random_state)`. |
| Everything lived in notebook cells and global variables. | Not reusable and not testable. | A small package with tests. The notebook only imports it. |

## How to run

```bash
git clone https://github.com/jovanailin/linear_regression
cd linear_regression
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                   # 25 tests
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
linear_regression/
├── data/
│   ├── boston_train.csv      506 rows with the target MEDV in the last column
│   └── boston_test.csv       one row without a target
├── notebooks/
│   └── walkthrough.ipynb
├── src/linreg/
│   ├── __init__.py
│   ├── model.py
│   ├── preprocessing.py
│   └── metrics.py
├── tests/
│   └── test_linreg.py
├── pyproject.toml
└── README.md
```

## A note on the data

The Boston housing dataset is a classic teaching dataset, but it has known problems. The column `B` is built from the share of Black residents in a town, which is why scikit-learn removed the dataset in version 1.2, and the target is capped at 50 (16 rows have exactly that value). I kept it because the first version used it and it is fine for showing how the algorithm works. I would not use it to say anything about housing. The single row in `boston_test.csv` also has two values outside the range of the training data (`NOX` 0.238 and `B` 496.9), so its prediction is an extrapolation.
