"""The experiment question: does the better token limit change when session starts are evenly spaced?"""

import numpy as np

from goodput.models import metrics

# Outside the course: two-sided 95 percent critical values of Student's t by degrees of freedom, typed in so that no extra package is needed.
T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
LARGE_SAMPLE_T = 1.96  # above 30 degrees of freedom the normal value is close enough


def t_interval(values):
    """Return (mean, low, high) of a 95 percent t interval for the mean; the interval is nan with fewer than two values."""
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    critical = T_CRITICAL_95.get(len(values) - 1, LARGE_SAMPLE_T)
    half_width = critical * values.std(ddof=1) / np.sqrt(len(values))
    return mean, float(mean - half_width), float(mean + half_width)


def stretch_differences(windows):
    """One row per (split, stretch, arm): mean window goodput at each limit and large minus small."""
    # outside the course: pandas groupby and unstack lay the two limits side by side for each stretch
    per_run = windows.groupby(["split", "stretch", "arm", "limit"])["goodput"].mean().unstack("limit")
    per_run = per_run.reindex(columns=["small", "large"]).reset_index()  # keeps both columns even if one limit has no runs at all
    per_run = per_run.dropna(subset=["small", "large"])  # a stretch needs both limits to give a difference
    per_run["difference"] = per_run["large"] - per_run["small"]
    return per_run


def left_out_stretches(windows):
    """One line for each stretch that has windows at only one limit, so it cannot give a difference."""
    # outside the course: pandas groupby with a custom aggregation lists the limits each stretch has
    seen = windows.groupby(["split", "stretch", "arm"])["limit"].agg(lambda limits: sorted(set(limits)))
    return [f"{split} stretch {stretch} {arm}: only the {limits[0]} limit has finished" for (split, stretch, arm), limits in seen.items() if len(limits) < 2]


def arm_summary(differences):
    """Per arm: mean and spread of goodput per limit across stretches, the large minus small gap against that spread, and a t interval."""
    summary = {}
    for arm, rows in differences.groupby("arm"):  # outside the course: pandas groupby gives one table per arm
        mean, low, high = t_interval(rows["difference"])
        gap = metrics.paired_gap(rows["large"], rows["small"])  # large minus small, the stretches pair up
        summary[arm] = {"n_stretches": len(rows), "mean_difference": mean, "low": low, "high": high,
                        "best_limit": "large" if mean > 0 else "small",
                        "small": metrics.run_summary(rows["small"]), "large": metrics.run_summary(rows["large"]),
                        "std_difference": gap["std_gap"], "gap_over_within_std": gap["gap_over_within_std"],
                        "stretches_large_better": gap["runs_a_above_b"]}
    return summary


def interaction(differences):
    """Uniform difference minus original difference on the stretches that ran in both arms, with its spread; None when no stretch did."""
    # outside the course: pandas pivot_table puts the two arms of a stretch in one row
    wide = differences.pivot_table(index=["split", "stretch"], columns="arm", values="difference").dropna()
    if wide.empty or not {"original", "uniform"} <= set(wide.columns):
        return None
    mean, low, high = t_interval(wide["uniform"] - wide["original"])
    gap = metrics.paired_gap(wide["uniform"], wide["original"])  # the spread of the interaction across stretches
    return {"n_stretches": len(wide), "mean": mean, "low": low, "high": high, "std": gap["std_gap"]}


def flips(differences):
    """Plain-text lines for every place where the better limit differs between arms."""
    lines = []
    summary = arm_summary(differences)
    if {"original", "uniform"} <= set(summary) and summary["original"]["best_limit"] != summary["uniform"]["best_limit"]:
        lines.append(f"The best limit flips between arms on average: {summary['original']['best_limit']} under original timing, "
                     f"{summary['uniform']['best_limit']} under even spacing.")
    # outside the course: pandas pivot_table puts the two arms of a stretch in one row
    wide = differences.pivot_table(index=["split", "stretch"], columns="arm", values="difference").dropna()
    for (split, stretch), row in wide.iterrows() if {"original", "uniform"} <= set(wide.columns) else []:
        if (row["original"] > 0) != (row["uniform"] > 0):
            lines.append(f"{split} stretch {stretch}: the better limit flips ({'large' if row['original'] > 0 else 'small'} original, "
                         f"{'large' if row['uniform'] > 0 else 'small'} uniform).")
    return lines
