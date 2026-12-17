"""Score predictions on the test windows: MAE with block-bootstrap intervals, per-run MAE, and small-versus-large decisions."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from goodput import metrics

BASELINE = "baseline"


def evaluate(test: pd.DataFrame, predictions: Mapping[str, np.ndarray], baseline_name: str = BASELINE) -> dict:
    """Test-window MAE of each model against the training-mean baseline, with block-bootstrap intervals and small-versus-large decisions."""
    # `test` needs the columns goodput, replay_run, window_index, split, stretch, arm and limit; `predictions` maps a model name to one value per row
    truth = test["goodput"].to_numpy(dtype=np.float64)
    runs, indices = test["replay_run"].to_numpy(), test["window_index"].to_numpy()
    report = {"n_windows": int(len(test)), "n_runs": int(len(np.unique(runs))), "models": {}, "decisions": {}}
    for name, predicted in predictions.items():
        entry = {
            "mae": metrics.mean_absolute_error(truth, predicted),
            "mae_interval": metrics.block_mae_interval(truth, predicted, runs, indices),
            "per_run_mae": metrics.per_run_mae(truth, predicted, runs),
        }
        if name != baseline_name:
            entry["gain_over_baseline"] = report["models"][baseline_name]["mae"] - entry["mae"]  # the baseline is scored first
            entry["gain_interval"] = metrics.block_gain_interval(truth, predicted, predictions[baseline_name], runs, indices)
        report["models"][name] = entry
    report["decisions"] = decision_report(test, predictions)
    return report


def decision_report(test: pd.DataFrame, predictions: Mapping[str, np.ndarray]) -> dict:
    """For each model: how often it picks the limit with the higher goodput, and the goodput lost on average, over paired windows."""
    frame = test.copy()
    for name, predicted in predictions.items():
        frame[f"pred_{name}"] = np.asarray(predicted, dtype=np.float64)
    pairs = metrics.pair_windows(frame)
    result = {}
    for name in predictions:
        accuracy, regret = metrics.decision_scores(pairs["goodput_small"], pairs["goodput_large"],
                                                   pairs[f"pred_{name}_small"], pairs[f"pred_{name}_large"])
        result[name] = {"accuracy": accuracy, "mean_regret": regret, "n_pairs": int(len(pairs))}
    return result


def seed_summary(maes: Sequence[float]) -> dict:
    """Mean and standard deviation (n - 1) of the test MAE over the seeds."""
    values = np.asarray(maes, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "values": [float(v) for v in values]}
