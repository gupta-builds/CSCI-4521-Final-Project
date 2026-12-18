"""Score predictions on the test windows: per-run MAE with its spread and gaps (primary), a block-bootstrap extension, and small-versus-large decisions."""
from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from goodput.models import metrics

BASELINE = "baseline"


def evaluate(test, predictions, baseline_name=BASELINE):
    """Test MAE of each model against the baseline: per-run mean and spread and gaps (primary), block-bootstrap extension, decisions."""
    # `test` needs the columns goodput, replay_run, window_index, split, stretch, arm and limit; `predictions` maps a model name to one value per row
    truth = test["goodput"].to_numpy(dtype=np.float64)
    runs, indices = test["replay_run"].to_numpy(), test["window_index"].to_numpy()
    report = {"n_windows": int(len(test)), "n_runs": int(len(np.unique(runs))), "models": {}, "decisions": {}}
    for name, predicted in predictions.items():
        per_run = metrics.per_run_mae(truth, predicted, runs)
        entry = {
            "mae": metrics.mean_absolute_error(truth, predicted),
            "per_run_mae": per_run,
            "run_mae_summary": metrics.run_summary(list(per_run.values())),  # primary: mean and spread of the per-run mae
            "mae_interval_ext_block_bootstrap": metrics.block_mae_interval(truth, predicted, runs, indices),  # extension, not in the course
        }
        if name != baseline_name:
            entry["gain_over_baseline"] = report["models"][baseline_name]["mae"] - entry["mae"]  # the baseline is scored first
            entry["gain_interval_ext_block_bootstrap"] = metrics.block_gain_interval(truth, predicted, predictions[baseline_name], runs, indices)
        report["models"][name] = entry
    report["run_gaps"] = run_gaps(report["models"], baseline_name)
    report["decisions"] = decision_report(test, predictions)
    return report


def run_gaps(models, baseline_name):
    """Paired per-run gaps in mae, baseline against every model and every pair of models, each as 'first minus second'."""
    others = [name for name in models if name != baseline_name]
    pairs = [(baseline_name, name) for name in others] + list(itertools.combinations(others, 2))
    gaps = {}
    for first, second in pairs:
        a, b = models[first]["per_run_mae"], models[second]["per_run_mae"]
        ids = sorted(a)  # the same test runs for every model
        gaps["{} minus {}".format(first, second)] = metrics.paired_gap([a[i] for i in ids], [b[i] for i in ids])
    return gaps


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
    """Mean, median and standard deviation (n - 1) of the test MAE over the seeds."""
    values = np.asarray(maes, dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "values": [float(v) for v in values]}
