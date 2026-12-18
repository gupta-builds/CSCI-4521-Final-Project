"""Train the baseline, ridge and network on the train and validation window tables and score them on the test table."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import config
from goodput.models import evaluation, fitting, metrics
from goodput.models.dataset import features_of, goodput_of
from goodput.schedule.windows import FEATURE_NAMES

OptionalModel = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]  # (train features, train goodput, test features) -> test predictions


def train_and_score(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    use_grid: bool = True,
    extra_models: dict[str, OptionalModel] | None = None,
    checkpoint_dir=None,
) -> tuple[dict, pd.DataFrame]:
    """Train the baseline, ridge and network, score them on the test windows, and return the report and a table of test predictions."""
    # use_grid False trains one network with the config defaults (dry runs); extra_models maps a name to a function of raw features (TabPFN)
    x_train, y_train = features_of(train), goodput_of(train)  # models are fitted on train and tuned on validation; test is only scored
    x_val, y_val = features_of(validation), goodput_of(validation)
    x_test, y_test = features_of(test), goodput_of(test)

    predictions = {evaluation.BASELINE: metrics.mean_baseline(y_train, len(test))}
    ridge = fitting.fit_ridge(x_train, y_train, x_val, y_val)
    predictions["ridge"] = ridge.predict(x_test)

    if use_grid:
        winner, grid_rows = fitting.grid_search(x_train, y_train, x_val, y_val, checkpoint_dir=checkpoint_dir)
    else:
        winner = {"hidden_sizes": list(config.HIDDEN_SIZES), "learning_rate": config.LEARNING_RATE, "batch_size": config.BATCH_SIZE}
        grid_rows = []
    networks = fitting.retrain_winner(winner, x_train, y_train, x_val, y_val, checkpoint_dir=checkpoint_dir)
    seed_maes = [metrics.mean_absolute_error(y_test, net.predict(x_test)) for net in networks]
    predictions["network"] = networks[0].predict(x_test)  # the intervals and figures use the first seed (4521)

    for name, fit_and_predict in (extra_models or {}).items():
        predictions[name] = np.asarray(fit_and_predict(x_train, y_train, x_test), dtype=np.float64)

    report = evaluation.evaluate(test, predictions)
    report.update({
        "feature_names": list(FEATURE_NAMES),
        "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        "train_mean_goodput": float(y_train.mean()),
        "ridge": {"penalty": ridge.penalty, "validation_mae": metrics.mean_absolute_error(y_val, ridge.predict(x_val))},
        "network": {
            "winner": winner, "grid": grid_rows, "seeds": list(config.FINAL_SEEDS), "test_mae_over_seeds": evaluation.seed_summary(seed_maes),
            "layer_sizes": [x_train.shape[1], *winner["hidden_sizes"], 1],
            "train_loss": networks[0].history.train_loss, "validation_loss": networks[0].history.validation_loss,
            "best_epoch": networks[0].history.best_epoch,
        },
    })
    table = test[non_feature_columns(test)].copy()
    for name, predicted in predictions.items():
        table[f"pred_{name}"] = predicted
    return report, table


def non_feature_columns(test: pd.DataFrame) -> list[str]:
    """Label columns and the measured goodput, kept next to the predictions."""
    return [c for c in test.columns if c not in FEATURE_NAMES]
