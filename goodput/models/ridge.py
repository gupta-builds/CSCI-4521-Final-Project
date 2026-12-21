"""Ridge regression in NumPy: the closed form (the default) and, as a check, gradient descent."""

import numpy as np

import config
from goodput.models.metrics import mean_absolute_error
from goodput.schedule.windows import Standardizer


class RidgeRegression:
    """Ridge closed form: minimise RSS + penalty * sum(coef^2), with the intercept not penalised."""

    def __init__(self, penalty=1.0):
        if penalty < 0:
            raise ValueError("penalty must be at least 0")
        self.penalty = penalty
        self.coef_ = None
        self.intercept_ = None

    def fit(self, features, targets):
        """Solve (Xc'Xc + penalty I) coef = Xc'yc on centred data; penalty 0 is ordinary least squares."""
        features, targets = np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)
        x_mean, y_mean = features.mean(axis=0), targets.mean()
        centred = features - x_mean  # centring takes the intercept out of the penalised problem
        gram = centred.T @ centred + self.penalty * np.eye(features.shape[1])
        # outside the course: the closed-form ridge fit solved directly with np.linalg.solve, with no iteration
        self.coef_ = np.linalg.solve(gram, centred.T @ (targets - y_mean))  # raises LinAlgError if singular, which only happens at penalty 0
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        return self

    def predict(self, features):
        """Weighted sum of the inputs plus the intercept."""
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("fit the model first")
        return np.asarray(features, dtype=np.float64) @ self.coef_ + self.intercept_


def fit_ridge_gd(features, targets, penalty, tol=1e-10, max_steps=100000):
    """Ridge by gradient descent with step size 1 over L, on features standardized with the training rows; a check on the closed form, not the default fit."""
    if penalty < 0:
        raise ValueError("penalty must be at least 0")
    features, targets = np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64)
    scaler = Standardizer().fit(features)  # training statistics only
    z = scaler.transform(features)  # each column has training mean 0 and std 1
    yc = targets - targets.mean()  # centred, so the intercept is the training mean and is not penalised
    hessian = 2 * (z.T @ z + penalty * np.eye(z.shape[1]))  # of rss + penalty * |w|^2, the same at every w
    # outside the course: the largest eigenvalue of the hessian (np.linalg.eigvalsh) sets the largest safe step
    step = 1.0 / np.linalg.eigvalsh(hessian).max()  # 1 over L, with L the largest eigenvalue of the hessian
    w = np.zeros(z.shape[1])
    start = np.linalg.norm(2 * z.T @ yc)  # size of the gradient at w = 0
    for k in range(max_steps):
        grad = 2 * (z.T @ (z @ w - yc) + penalty * w)
        if np.linalg.norm(grad) <= tol * start:  # the gradient has shrunk to a tiny share of where it began
            break
        w = w - step * grad
    model = RidgeRegression(penalty)
    model.coef_ = w / scaler.std  # back to the raw scale, so predict takes raw features
    model.intercept_ = float(targets.mean() - scaler.mean @ model.coef_)
    model.steps_, model.step_ = k, step  # how many steps it took and the step size used
    return model


def select_penalty(
    train_features,
    train_targets,
    validation_features,
    validation_targets,
    penalties=config.RIDGE_PENALTIES,
):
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
