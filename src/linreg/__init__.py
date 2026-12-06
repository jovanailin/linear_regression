"""Linear regression from scratch with NumPy."""

from .metrics import mse, r2_score, rmse
from .model import LinearRegression
from .preprocessing import StandardScaler, train_test_split

__all__ = [
    "LinearRegression",
    "StandardScaler",
    "train_test_split",
    "mse",
    "rmse",
    "r2_score",
]
