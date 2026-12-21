"""Check a window length against the schedule alone: how many requests are scheduled in each window of the start span."""

import math

import numpy as np

import config
from goodput.schedule import plan, runs
from goodput.schedule.replay import build_schedule


def requests_per_window(schedule, window_seconds, span=config.SPAN_SECONDS):
    """Scheduled sends in each window that lies inside the start span (the drain windows after the span are left out)."""
    n_windows = int(span // window_seconds)
    sends = np.array([r.send_time for r in schedule])
    index = (sends // window_seconds).astype(int)
    return np.bincount(index[index < n_windows], minlength=n_windows)


def summarize_counts(counts, window_seconds, span=config.SPAN_SECONDS):
    """Mean, median, 10th percentile, sparse share, empty share, smallest label step and expected windows per run."""
    return {
        "mean": float(counts.mean()), "median": float(np.median(counts)), "p10": float(np.percentile(counts, 10)),
        "share_sparse": float(np.mean(counts < config.SPARSE_WINDOW_REQUESTS)), "share_empty": float(np.mean(counts == 0)),
        "label_step": 1.0 / window_seconds,  # goodput moves in steps of one request per window
        "windows_per_run": plan.expected_windows(span, window_seconds),
    }


def check_windows(train_sessions, rungs, lengths, n_stretches=config.TRAIN_STRETCHES,
                  span=config.SPAN_SECONDS):
    """One row per (rung, window length, arm), pooling the windows of the train stretches. Stretch size is rung x 1200 / 600."""
    rows = []
    for rung in rungs:
        n_sessions = round(rung * span / config.PILOT_SPAN_SECONDS)
        stretches = runs.choose_stretches(train_sessions, n_sessions, n_stretches)
        arms = [runs.make_arms(block, span) for block in stretches]
        for length in lengths:
            for arm in ("original", "uniform"):
                counts = np.concatenate([requests_per_window(build_schedule(a[arm]), length, span) for a in arms])
                rows.append({"rung": rung, "n_sessions": n_sessions, "window_seconds": length, "arm": arm, **summarize_counts(counts, length, span)})
    return rows


def keeps_thirty_seconds(rows):
    """The decision rule: 30 s stays if the reference rung, original arm, has a high enough median and few enough sparse windows."""
    row = next((r for r in rows if r["rung"] == config.WINDOW_RULE_RUNG and math.isclose(r["window_seconds"], 30.0) and r["arm"] == "original"), None)
    if row is None:
        raise ValueError(f"no 30-second row for rung {config.WINDOW_RULE_RUNG} in the original arm")
    return row["median"] >= config.WINDOW_RULE_MIN_MEDIAN and row["share_sparse"] < config.WINDOW_RULE_MAX_SPARSE_SHARE
