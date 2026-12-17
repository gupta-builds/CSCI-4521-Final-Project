"""Ridge regression in NumPy, closed form."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from goodput.metrics import mean_absolute_error


class RidgeRegression:
    """Ridge closed form, ISL Section 6.2: minimise RSS + penalty * sum(coef^2), intercept not penalised."""

    def __init__(self, penalty: float = 1.0) -> None:
        if penalty < 0:
            raise ValueError("penalty must be at least 0")
        self.penalty = penalty
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "RidgeRegression":
        """Solve (Xc'Xc + penalty I) coef = Xc'yc on centred data; penalty 0 is ordinary least squares."""
        features, targets = np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)
        x_mean, y_mean = features.mean(axis=0), targets.mean()
        centred = features - x_mean  # centring takes the intercept out of the penalised problem
        gram = centred.T @ centred + self.penalty * np.eye(features.shape[1])
        self.coef_ = np.linalg.solve(gram, centred.T @ (targets - y_mean))  # raises LinAlgError if singular, which only happens at penalty 0
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Weighted sum of the inputs plus the intercept."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("fit the model first")
        return np.asarray(features, dtype=np.float64) @ self.coef_ + self.intercept_


def select_penalty(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
    penalties: Sequence[float] = tuple(10.0 ** k for k in range(-3, 4)),
) -> tuple[RidgeRegression, float]:
    """Fit one model per penalty on training windows and keep the one with the lowest validation MAE."""
    best_model, best_error = None, np.inf
    for penalty in penalties:
        model = RidgeRegression(penalty).fit(train_features, train_targets)
        error = mean_absolute_error(validation_targets, model.predict(validation_features))
        if error < best_error:  # strict: on a tie the earlier (smaller) penalty stays
            best_model, best_error = model, error
    if best_model is None:
        raise ValueError("no penalties given")
    return best_model, float(best_error)
