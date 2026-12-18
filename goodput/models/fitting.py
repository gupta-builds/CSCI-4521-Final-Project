"""Fit the two models on window tables: ridge with a validated penalty, and the network with a validated grid and several seeds."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
from goodput.models.metrics import mean_absolute_error
from goodput.models.mlp import FeedForward, TrainingHistory, predict_network, train_network
from goodput.models.ridge import RidgeRegression, select_penalty
from goodput.schedule.windows import Standardizer


@dataclass
class FittedRidge:
    """A ridge model that standardizes raw features with the training statistics before predicting."""
    scaler: Standardizer
    model: RidgeRegression
    penalty: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Goodput in requests per second."""
        return self.model.predict(self.scaler.transform(features))


@dataclass
class FittedNetwork:
    """A trained network plus the scalers needed to use it on raw features and to read its output in requests per second."""
    network: FeedForward
    feature_scaler: Standardizer
    label_scaler: Standardizer
    history: TrainingHistory
    hidden_sizes: tuple[int, ...]
    learning_rate: float
    batch_size: int
    seed: int

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Goodput in requests per second (the label standardization is undone)."""
        scaled = predict_network(self.network, self.feature_scaler.transform(features))
        return self.label_scaler.inverse_transform(scaled)


def fit_ridge(train_x: np.ndarray, train_y: np.ndarray, validation_x: np.ndarray, validation_y: np.ndarray) -> FittedRidge:
    """Standardize with training statistics, then pick the penalty with the lowest validation MAE."""
    scaler = Standardizer().fit(train_x)  # training rows only, so nothing from validation or test leaks into the scaling
    model, _ = select_penalty(scaler.transform(train_x), train_y, scaler.transform(validation_x), validation_y, config.RIDGE_PENALTIES)
    return FittedRidge(scaler, model, model.penalty)


def fit_network(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    hidden_sizes: Sequence[int] = config.HIDDEN_SIZES,
    learning_rate: float = config.LEARNING_RATE,
    batch_size: int = config.BATCH_SIZE,
    seed: int = config.SEED,
    checkpoint_dir=None,
) -> FittedNetwork:
    """Train one network on standardized features and standardized labels, with early stopping on validation loss."""
    feature_scaler = Standardizer().fit(train_x)  # both scalers see training rows only; the labels are scaled so one learning rate suits every run
    label_scaler = Standardizer().fit(np.asarray(train_y, dtype=np.float64).reshape(-1, 1))

    def scale_labels(y):
        return label_scaler.transform(np.asarray(y, dtype=np.float64).reshape(-1, 1)).ravel()

    network = FeedForward(train_x.shape[1], hidden_sizes, seed)
    history = train_network(network, feature_scaler.transform(train_x), scale_labels(train_y),
                            feature_scaler.transform(validation_x), scale_labels(validation_y),
                            learning_rate=learning_rate, batch_size=batch_size, seed=seed, checkpoint_dir=checkpoint_dir)
    return FittedNetwork(network, feature_scaler, label_scaler, history, tuple(hidden_sizes), learning_rate, batch_size, seed)


def grid_search(train_x, train_y, validation_x, validation_y, seed: int = config.SEED, checkpoint_dir=None) -> tuple[dict, list[dict]]:
    """Train one network per grid setting (one seed) and return the setting with the lowest validation MAE, and every row tried."""
    rows = []
    for hidden, rate, batch in itertools.product(config.GRID_HIDDEN_SIZES, config.GRID_LEARNING_RATES, config.GRID_BATCH_SIZES):
        fitted = fit_network(train_x, train_y, validation_x, validation_y, hidden, rate, batch, seed, checkpoint_dir)
        error = mean_absolute_error(validation_y, fitted.predict(validation_x))
        rows.append({"hidden_sizes": list(hidden), "learning_rate": rate, "batch_size": batch, "validation_mae": error,
                     "best_epoch": fitted.history.best_epoch})
    return dict(min(rows, key=lambda row: row["validation_mae"])), rows  # min keeps the first of any tie


def retrain_winner(setting: dict, train_x, train_y, validation_x, validation_y, seeds: Sequence[int] = config.FINAL_SEEDS,
                   checkpoint_dir=None) -> list[FittedNetwork]:
    """The winning setting trained again with each seed, so the report can show how much the seed matters."""
    return [fit_network(train_x, train_y, validation_x, validation_y, tuple(setting["hidden_sizes"]), setting["learning_rate"],
                        setting["batch_size"], seed, checkpoint_dir) for seed in seeds]
