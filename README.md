# Linear regression from scratch

Linear regression for numerical data, written with NumPy only. The same model can be fitted with the normal equation, with batch gradient descent or with stochastic gradient descent, each with an optional ridge (L2) penalty. scikit-learn is used only in the tests and in the notebook, as a reference to compare against.

Read the full explanation in the blog post [Linear regression from scratch in Python with NumPy](https://jovanailin.github.io/posts/learn/03-linear-regression/). For a step-by-step run with outputs, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

Boston housing, 506 rows, 13 features, target `MEDV`. 80/20 split with a fixed seed (404 training rows, 102 test rows), features standardised with the training mean and standard deviation.

| Model | Test RMSE | Test R^2 |
| --- | --- | --- |
| Always predict the training mean | 9.3618 | |
| Normal equation | 4.5540 | 0.7618 |
| Batch GD, alpha 0.1 (stops after 2,044 iterations) | 4.5540 | 0.7618 |
| SGD, alpha 0.01 with decay 0.1, 200 epochs | 4.5542 | |
| scikit-learn `LinearRegression` | 4.5540 | 0.7618 |

## Usage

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

## Run it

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
data/boston_train.csv          506 rows with the target MEDV in the last column
data/boston_test.csv           one row without a target
notebooks/walkthrough.ipynb    step by step run, with charts
src/linreg/model.py            LinearRegression (normal, bgd, sgd)
src/linreg/preprocessing.py    StandardScaler, train_test_split
src/linreg/metrics.py          mse, rmse, r2_score
tests/test_linreg.py           pytest suite
pyproject.toml
```

## A note on the data

The Boston housing dataset is a classic teaching dataset, but it has known problems. The column `B` is built from the share of Black residents in a town, which is why scikit-learn removed the dataset in version 1.2, and the target is capped at 50 (16 rows have exactly that value). It is fine for showing how the algorithm works, but I would not use it to say anything about housing. The single row in `boston_test.csv` has two values outside the range of the training data (`NOX` 0.238 and `B` 496.9), so its prediction is an extrapolation.
