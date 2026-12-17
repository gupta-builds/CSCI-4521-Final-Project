"""Metrics: MAE, the training-mean baseline, per-run MAE with its spread and gaps (the course method), a block-bootstrap extension, and the small-versus-large decision scores."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import config


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of |y_true - y_pred|, in requests per second for goodput."""
    y_true, y_pred = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("no windows to score")
    return float(np.abs(y_true - y_pred).mean())


def mean_baseline(train_goodput: np.ndarray, n_windows: int) -> np.ndarray:
    """Baseline prediction: the training-set mean goodput for every window."""
    return np.full(n_windows, float(np.mean(train_goodput)))  # a model that cannot beat this has learned nothing


def block_pool(replay_run: np.ndarray, window_index: np.ndarray, block_length: int = config.BLOCK_LENGTH) -> list[np.ndarray]:
    """Every block of block_length neighbouring windows inside one run (a run shorter than that gives one short block)."""
    replay_run, window_index = np.asarray(replay_run), np.asarray(window_index)
    blocks = []
    for run in np.unique(replay_run):
        members = np.flatnonzero(replay_run == run)
        members = members[np.argsort(window_index[members], kind="stable")]  # time order within the run
        for start in range(max(1, len(members) - block_length + 1)):
            blocks.append(members[start:start + block_length])  # blocks stop at the run's end, so they never cross a run boundary
    return blocks


def block_bootstrap(
    statistic: Callable[[np.ndarray], float],
    replay_run: np.ndarray,
    window_index: np.ndarray,
    block_length: int = config.BLOCK_LENGTH,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    confidence: float = config.CONFIDENCE_LEVEL,
    seed: int = config.SEED,
) -> tuple[float, float]:
    """extension, not in the course: moving-block bootstrap percentile interval, since test windows of one run are not independent (isl 3.3.3)"""
    blocks = block_pool(replay_run, window_index, block_length)
    n_windows = len(np.asarray(replay_run))
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for b in range(n_resamples):
        picked: list[np.ndarray] = []
        total = 0
        while total < n_windows:
            block = blocks[int(rng.integers(len(blocks)))]
            picked.append(block)
            total += len(block)
        values[b] = statistic(np.concatenate(picked)[:n_windows])  # cut the last block so every resample has the original size
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(values, [tail, 100.0 - tail])
    return float(low), float(high)


def block_mae_interval(y_true, y_pred, replay_run, window_index, **options) -> tuple[float, float]:
    """extension, not in the course: moving-block bootstrap interval of the mae"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return block_bootstrap(lambda idx: mean_absolute_error(y_true[idx], y_pred[idx]), replay_run, window_index, **options)


def block_gain_interval(y_true, model_pred, baseline_pred, replay_run, window_index, **options) -> tuple[float, float]:
    """extension, not in the course: block-bootstrap interval of baseline mae minus model mae, above 0 when the model wins"""
    y_true, model_pred, baseline_pred = np.asarray(y_true), np.asarray(model_pred), np.asarray(baseline_pred)
    gain = lambda idx: mean_absolute_error(y_true[idx], baseline_pred[idx]) - mean_absolute_error(y_true[idx], model_pred[idx])
    return block_bootstrap(gain, replay_run, window_index, **options)


def per_run_mae(y_true: np.ndarray, y_pred: np.ndarray, replay_run: np.ndarray) -> dict[int, float]:
    """MAE of each replay run on its own."""
    y_true, y_pred, replay_run = np.asarray(y_true), np.asarray(y_pred), np.asarray(replay_run)
    return {int(run): mean_absolute_error(y_true[replay_run == run], y_pred[replay_run == run]) for run in np.unique(replay_run)}


def run_summary(values):
    """mean and spread (std with n - 1) of one score over the runs, the way homework 3 question 4 reports repeated runs"""
    values = np.asarray(values, dtype=np.float64)
    spread = float(values.std(ddof=1)) if len(values) > 1 else float("nan")  # one run has no spread
    return {"n_runs": int(len(values)), "mean": float(values.mean()), "std": spread}


def paired_gap(a, b):
    """gap a minus b over paired runs, compared with the spread inside each (homework 3 question 4); for mae a positive gap means b has the lower error"""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("the two models need the same, non-empty set of runs")
    gap = a - b  # the runs pair up because every model is scored on the same test runs
    within = (run_summary(a)["std"] + run_summary(b)["std"]) / 2  # average spread of the two models across runs
    ratio = float(gap.mean() / within) if within > 0 else float("nan")  # nan when a spread is undefined or zero
    spread = float(gap.std(ddof=1)) if len(gap) > 1 else float("nan")
    return {"n_runs": int(len(gap)), "mean_gap": float(gap.mean()), "std_gap": spread, "gap_over_within_std": ratio,
            "runs_a_above_b": int((gap > 0).sum())}


def pair_windows(frame: pd.DataFrame, pair_keys: tuple[str, ...] = ("split", "stretch", "arm", "window_index")) -> pd.DataFrame:
    """One row per window shared by the small-limit and large-limit runs (same stretch, arm and window index); columns *_small and *_large."""
    small = frame[frame["limit"] == "small"].set_index(list(pair_keys))
    large = frame[frame["limit"] == "large"].set_index(list(pair_keys))
    return small.join(large, how="inner", lsuffix="_small", rsuffix="_large").reset_index()


def decision_scores(true_small, true_large, predicted_small, predicted_large) -> tuple[float, float]:
    """(accuracy, mean regret) of picking the limit with the higher predicted goodput in each paired window.
    Accuracy is the share of windows where the pick equals the truly better limit; regret is the goodput lost against that best limit."""
    true_small, true_large = np.asarray(true_small, dtype=np.float64), np.asarray(true_large, dtype=np.float64)
    predicted_small, predicted_large = np.asarray(predicted_small, dtype=np.float64), np.asarray(predicted_large, dtype=np.float64)
    if true_small.size == 0:
        raise ValueError("no paired windows to score")
    pick_large = predicted_large > predicted_small  # a tie goes to the small limit
    best_is_large = true_large > true_small
    picked_goodput = np.where(pick_large, true_large, true_small)
    regret = np.maximum(true_small, true_large) - picked_goodput
    return float(np.mean(pick_large == best_is_large)), float(regret.mean())
