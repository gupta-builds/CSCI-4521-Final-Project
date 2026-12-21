"""Draw the report figures and write the report tables from the curated files in report/data; --collect-from refreshes those files from a results folder first."""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.models import metrics
from goodput.reporting import analysis

REPORT_DIR = config.PROJECT_DIR / "report"
MODELS = ("baseline", "ridge", "network", "tabpfn")
MODEL_LABEL = {"baseline": "Training mean", "ridge": "Ridge", "network": "Neural network", "tabpfn": "TabPFN"}
MODEL_COLOR = {"baseline": "#666666", "ridge": "#0072B2", "network": "#E69F00", "tabpfn": "#009E73"}  # Okabe-Ito, one colour per model in every figure
LIMIT_COLOR = {"small": "#56B4E9", "large": "#D55E00"}
LIMIT_LABEL = {"small": "2,048 tokens", "large": "8,192 tokens"}
ARM_COLOR = {"original": "#333333", "uniform": "#CC79A7"}
STRETCH_COLOR = {0: "#CC79A7", 1: "#333333"}
BLOCK_LENGTHS = (3, 5, 8)
EXAMPLE_RUN = "test-s0-original-large"
EXAMPLE_WINDOWS = (11, 18, 21)  # 5.5, 9 and 10.5 minutes into the run
FIGURE_WIDTH = 6.5
FIGURE_HEIGHT = 2.8
FEATURE_LABEL = {
    "request_count": "Requests", "mean_arrival_gap": "Mean gap", "max_arrival_gap": "Longest gap", "peak_rate": "Peak rate",
    "mean_new_tokens": "Mean new tokens", "max_new_tokens": "Longest new prompt part", "total_new_tokens": "Total new tokens",
    "mean_input_tokens": "Mean input tokens", "mean_output_tokens": "Mean output tokens", "max_output_tokens": "Longest output",
    "active_sessions": "Active sessions", "prev_total_new_tokens": "New tokens, previous window", "token_limit": "Token limit",
    "total_new_tokens_over_limit": "New tokens / limit",
}
FEATURE_MEANING = {
    "request_count": "Requests scheduled in the window",
    "mean_arrival_gap": "Mean seconds between consecutive scheduled sends (30 when fewer than two)",
    "max_arrival_gap": "Longest seconds between consecutive scheduled sends (30 when fewer than two)",
    "peak_rate": "Most requests scheduled in any one second",
    "mean_new_tokens": "Mean new prompt tokens per request",
    "max_new_tokens": "Largest new prompt token count of one request",
    "total_new_tokens": "Sum of new prompt tokens",
    "mean_input_tokens": "Mean whole prompt length, cached prefix included",
    "mean_output_tokens": "Mean generated tokens per request",
    "max_output_tokens": "Largest generated token count of one request",
    "active_sessions": "Sessions with a send in the window or whose first and last sends surround its start",
    "prev_total_new_tokens": "total_new_tokens of the previous window, 0 for the first",
    "token_limit": "max_num_batched_tokens of the run (2,048 or 8,192)",
    "total_new_tokens_over_limit": "total_new_tokens divided by token_limit",
}
COPIED_FROM_RESULTS = {
    "windows/train.csv": "windows/train.csv", "windows/validation.csv": "windows/validation.csv", "windows/test.csv": "windows/test.csv",
    "models/metrics.json": "metrics.json", "models/test_predictions.csv": "test_predictions.csv", "analysis.json": "analysis.json",
    "run_status.csv": "run_status.csv", "targets.json": "targets.json", "pilot_support/summary.csv": "pilot_summary.csv",
    "environment.json": "environment.json", "server_small.json": "server_small.json", "server_large.json": "server_large.json",
}


# ---- collecting the data (needs a results folder) ----

def outstanding_peak(logs):
    """Most requests sent and not yet finished at any one moment."""
    events = np.concatenate([np.c_[logs["send_time"], np.ones(len(logs))], np.c_[logs["finish_time"], -np.ones(len(logs))]])
    events = events[np.lexsort((events[:, 1], events[:, 0]))]  # a finish at the same instant as a send is counted first
    return int(np.cumsum(events[:, 1]).max())


def good_mask(logs, targets):
    """Requests that completed and met both frozen latency targets."""
    return (logs["ok"] & (logs["first_token_latency"] <= targets["first_token"]) & (logs["mean_inter_token_latency"] <= targets["inter_token"])).to_numpy()


def collect(results_dir, data_dir):
    """Copy the files the report needs from a results folder and add the per-run, per-window and session-start summaries read from the request logs."""
    results_dir, data_dir = Path(results_dir), Path(data_dir)
    for source, target in COPIED_FROM_RESULTS.items():
        (data_dir / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results_dir / source, data_dir / target)
    targets = json.loads((results_dir / "targets.json").read_text())
    status = pd.read_csv(results_dir / "run_status.csv")
    windows = pd.concat([pd.read_csv(results_dir / f"windows/{name}.csv") for name in config.SPLIT_NAMES])
    run_rows, window_rows, start_rows = [], [], []
    for run_id in status["run_id"]:
        logs = pd.read_csv(results_dir / "runs" / run_id / "logs.csv")
        good = good_mask(logs, targets)
        run_rows.append({"run_id": run_id, "requests": len(logs), "good": int(good.sum()), "max_outstanding": outstanding_peak(logs)})
        for index in windows.loc[windows["run_id"] == run_id, "window_index"]:
            start, end = index * config.WINDOW_SECONDS, (index + 1) * config.WINDOW_SECONDS
            finished = ((logs["finish_time"] >= start) & (logs["finish_time"] < end)).to_numpy()
            window_rows.append({"run_id": run_id, "window_index": int(index), "scheduled": int(((logs["scheduled_time"] >= start) & (logs["scheduled_time"] < end)).sum()),
                                "finished": int(finished.sum()), "finished_good": int((finished & good).sum()),
                                "outstanding_at_start": int(((logs["send_time"] <= start) & (logs["finish_time"] > start)).sum())})
        if run_id in ("train-s0-original-small", "train-s0-uniform-small"):
            starts = np.sort(logs.groupby("session_id")["scheduled_time"].min().to_numpy())  # session ids are dropped: only the start times are kept
            start_rows += [{"arm": run_id.split("-")[2], "session": i + 1, "start_seconds": float(t)} for i, t in enumerate(starts)]
    pd.DataFrame(run_rows).to_csv(data_dir / "run_requests.csv", index=False)
    pd.DataFrame(window_rows).to_csv(data_dir / "window_queue.csv", index=False)
    pd.DataFrame(start_rows).to_csv(data_dir / "session_starts.csv", index=False)


# ---- reading the data ----

def load(data_dir):
    """Every curated file as one dictionary of frames and parsed JSON."""
    data_dir = Path(data_dir)
    windows = {name: pd.read_csv(data_dir / f"windows/{name}.csv") for name in config.SPLIT_NAMES}
    return {
        "windows": windows, "all_windows": pd.concat(windows.values(), ignore_index=True),
        "metrics": json.loads((data_dir / "metrics.json").read_text()), "analysis": json.loads((data_dir / "analysis.json").read_text()),
        "targets": json.loads((data_dir / "targets.json").read_text()), "predictions": pd.read_csv(data_dir / "test_predictions.csv"),
        "status": pd.read_csv(data_dir / "run_status.csv"), "pilot": pd.read_csv(data_dir / "pilot_summary.csv"),
        "run_requests": pd.read_csv(data_dir / "run_requests.csv"), "window_queue": pd.read_csv(data_dir / "window_queue.csv"),
        "starts": pd.read_csv(data_dir / "session_starts.csv"),
    }


# ---- tables ----

def clopper_pearson(successes, trials, alpha=0.05):
    """Exact two-sided interval for a share, found by bisection on the binomial tail (outside the course)."""
    def upper_tail(k, p):
        return sum(math.comb(trials, i) * p ** i * (1 - p) ** (trials - i) for i in range(k, trials + 1))

    def solve(function, increasing):
        low, high = 0.0, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if (function(middle) < 0) == increasing:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    lower = 0.0 if successes == 0 else solve(lambda p: upper_tail(successes, p) - alpha / 2, True)
    upper = 1.0 if successes == trials else solve(lambda p: (1 - upper_tail(successes + 1, p)) - alpha / 2, False)
    return lower, upper


def table_goodput_by_timing(data):
    """Table 1: mean goodput per limit across stretches, by timing, with the t interval of the gain."""
    differences = analysis.stretch_differences(data["all_windows"])
    original = differences[differences["arm"] == "original"]
    groups = {"Real, matched": original[original["split"] != "test"], "Even, matched": differences[differences["arm"] == "uniform"], "Real, all": original}
    rows = []
    for label, group in groups.items():
        gain, low, high = analysis.t_interval(group["difference"])
        rows.append({"timing": label, "stretches": len(group), "small_2048": group["small"].mean(), "large_8192": group["large"].mean(), "gain": gain, "low": low, "high": high})
    return pd.DataFrame(rows)


def stretch_error(data, model, stretch):
    """MAE of one model pooled over the windows of one test stretch."""
    frame = data["predictions"]
    frame = frame[frame["stretch"] == stretch]
    return metrics.mean_absolute_error(frame["goodput"], frame[f"pred_{model}"])


def table_test_mae(data):
    """Table 2: pooled test MAE with its block-bootstrap interval, the per-run mean and spread, and the two test stretches."""
    rows = []
    for model in MODELS:
        entry = data["metrics"]["models"][model]
        per_run = entry["per_run_mae"]
        rows.append({"model": MODEL_LABEL[model], "mae": entry["mae"], "low": entry["mae_interval_ext_block_bootstrap"][0], "high": entry["mae_interval_ext_block_bootstrap"][1],
                     "per_run_mean": entry["run_mae_summary"]["mean"], "per_run_std": entry["run_mae_summary"]["std"],
                     "test0_mean_of_runs": (per_run["22"] + per_run["23"]) / 2, "test1_mean_of_runs": (per_run["24"] + per_run["25"]) / 2,
                     "test0_pooled": stretch_error(data, model, 0), "test1_pooled": stretch_error(data, model, 1)})
    return pd.DataFrame(rows)


def table_per_run_mae(data):
    """MAE of every model in each of the four test runs."""
    frame = data["predictions"]
    rows = []
    for run_id, group in frame.groupby("run_id", sort=False):
        row = {"run_id": run_id, "replay_run": int(group["replay_run"].iloc[0]), "stretch": int(group["stretch"].iloc[0]), "limit": group["limit"].iloc[0], "windows": len(group)}
        row.update({model: metrics.mean_absolute_error(group["goodput"], group[f"pred_{model}"]) for model in MODELS})
        rows.append(row)
    return pd.DataFrame(rows)


def table_network_seeds(data):
    """Network test MAE for each of the five seeds, with mean and spread."""
    summary = data["metrics"]["network"]["test_mae_over_seeds"]
    rows = [{"seed": seed, "test_mae": value} for seed, value in zip(data["metrics"]["network"]["seeds"], summary["values"])]
    rows += [{"seed": "mean", "test_mae": summary["mean"]}, {"seed": "median", "test_mae": summary["median"]}, {"seed": "std (n-1)", "test_mae": summary["std"]}]
    return pd.DataFrame(rows)


def table_paired_gaps(data):
    """Paired per-run gaps in MAE, first model minus second."""
    rows = [{"pair": pair, **{key: value for key, value in gap.items()}} for pair, gap in data["metrics"]["run_gaps"].items()]
    return pd.DataFrame(rows).rename(columns={"runs_a_above_b": "runs_first_above_second"})


def table_gain_over_baseline(data):
    """Gain over the training mean with its block-bootstrap interval, at the configured block length."""
    rows = []
    for model in MODELS[1:]:
        entry = data["metrics"]["models"][model]
        rows.append({"model": MODEL_LABEL[model], "gain": entry["gain_over_baseline"], "low": entry["gain_interval_ext_block_bootstrap"][0], "high": entry["gain_interval_ext_block_bootstrap"][1]})
    return pd.DataFrame(rows)


def table_block_sensitivity(data):
    """Lower and upper end of the gain interval at several block lengths."""
    frame = data["predictions"]
    rows = []
    for length in BLOCK_LENGTHS:
        for model in MODELS[1:]:
            low, high = metrics.block_gain_interval(frame["goodput"], frame[f"pred_{model}"], frame["pred_baseline"], frame["replay_run"], frame["window_index"], block_length=length)
            rows.append({"block_length": length, "model": MODEL_LABEL[model], "low": low, "high": high})
    return pd.DataFrame(rows)


def table_two_by_two(data):
    """Mean goodput per arm and limit across stretches, the gain, and the arm-by-limit interaction."""
    summary = analysis.arm_summary(analysis.stretch_differences(data["all_windows"]))
    rows = [{"timing": arm, "stretches": s["n_stretches"], "small_2048": s["small"]["mean"], "large_8192": s["large"]["mean"], "gain": s["mean_difference"], "low": s["low"], "high": s["high"],
             "stretches_large_better": s["stretches_large_better"]} for arm, s in summary.items()]
    interaction = data["analysis"]["interaction"]
    rows.append({"timing": "interaction (uniform minus original gain)", "stretches": interaction["n_stretches"], "gain": interaction["mean"], "low": interaction["low"], "high": interaction["high"]})
    return pd.DataFrame(rows)


def table_stretches(data):
    """Mean goodput at each limit and the share of requests that met both targets, for every stretch and arm."""
    differences = analysis.stretch_differences(data["all_windows"])
    status = data["status"].merge(data["run_requests"], on="run_id")
    rows = []
    for _, row in differences.iterrows():
        runs = status[(status["split"] == row["split"]) & (status["stretch"] == row["stretch"]) & (status["arm"] == row["arm"])].set_index("limit")
        rows.append({"split": row["split"], "stretch": int(row["stretch"]), "arm": row["arm"], "goodput_2048": row["small"], "goodput_8192": row["large"], "gain": row["difference"],
                     "requests": int(runs.loc["small", "requests_y"]), "met_both_2048": runs.loc["small", "good"] / runs.loc["small", "requests_y"],
                     "met_both_8192": runs.loc["large", "good"] / runs.loc["large", "requests_y"]})
    return pd.DataFrame(rows)


def table_zero_windows(data):
    """Windows with zero measured goodput: how many, the mean prediction, and their share of each model's total error."""
    frame = data["predictions"]
    zero = frame["goodput"] == 0
    rows = []
    for model in MODELS:
        error = (frame["goodput"] - frame[f"pred_{model}"]).abs()
        stretch0 = frame["stretch"] == 0
        rows.append({"model": MODEL_LABEL[model], "zero_windows": int(zero.sum()), "zero_at_2048": int((zero & (frame["limit"] == "small")).sum()), "zero_at_8192": int((zero & (frame["limit"] == "large")).sum()),
                     "mean_prediction_on_zero": frame.loc[zero, f"pred_{model}"].mean(), "share_of_error_on_zero": error[zero].sum() / error.sum(), "share_of_error_in_stretch0": error[stretch0].sum() / error.sum()})
    return pd.DataFrame(rows)


def table_picking_the_limit(data):
    """Choosing the better limit per window pair: ties, correct picks among the untied pairs with an exact interval, and decision regret."""
    pairs = metrics.pair_windows(data["predictions"])
    tied = pairs["goodput_small"] == pairs["goodput_large"]
    untied = pairs[~tied]
    large_better = untied["goodput_large"] > untied["goodput_small"]
    rows = []
    for model in MODELS:
        pick_large = untied[f"pred_{model}_large"] > untied[f"pred_{model}_small"]  # a tie in the prediction goes to the small limit
        correct = int((pick_large == large_better).sum())
        low, high = clopper_pearson(correct, len(untied))
        decision = data["metrics"]["decisions"][model]
        rows.append({"chooser": MODEL_LABEL[model], "pairs": len(pairs), "ties": int(tied.sum()), "untied": len(untied), "correct_untied": correct, "share": correct / len(untied), "low": low, "high": high,
                     "accuracy_all_pairs": decision["accuracy"], "mean_regret": decision["mean_regret"]})
    always = int(large_better.sum())
    low, high = clopper_pearson(always, len(untied))
    regret = float((np.maximum(pairs["goodput_small"], pairs["goodput_large"]) - pairs["goodput_large"]).mean())
    rows.append({"chooser": "Always 8,192", "pairs": len(pairs), "ties": int(tied.sum()), "untied": len(untied), "correct_untied": always, "share": always / len(untied), "low": low, "high": high,
                 "accuracy_all_pairs": float((pairs["goodput_large"] >= pairs["goodput_small"]).mean()), "mean_regret": regret})
    return pd.DataFrame(rows)


def table_pilot(data):
    """Pilot summary per rung and limit."""
    frame = data["pilot"][["rung", "limit", "requests", "failed_fraction", "first_token_p90", "inter_token_p90", "job_id"]].copy()
    frame["limit"] = frame["limit"].map({"small": "2,048", "large": "8,192"})
    return frame.sort_values(["rung", "limit"]).reset_index(drop=True)


def table_features(data):
    """The 14 features, what each means, and its Pearson correlation with goodput over the training windows."""
    train = data["windows"]["train"]
    rows = [{"feature": name, "label": FEATURE_LABEL[name], "meaning": FEATURE_MEANING[name], "correlation_with_goodput": train[name].corr(train["goodput"])} for name in data["metrics"]["feature_names"]]
    return pd.DataFrame(rows)


def table_example_windows(data):
    """The three windows of one test run discussed in the error analysis, with the network prediction."""
    queue = data["window_queue"]
    queue = queue[queue["run_id"] == EXAMPLE_RUN].set_index("window_index")
    predictions = data["predictions"]
    predictions = predictions[predictions["run_id"] == EXAMPLE_RUN].set_index("window_index")
    rows = []
    for index in EXAMPLE_WINDOWS:
        rows.append({"run_id": EXAMPLE_RUN, "window_index": index, "start_minutes": index * config.WINDOW_SECONDS / 60.0, "scheduled": int(queue.loc[index, "scheduled"]),
                     "finished": int(queue.loc[index, "finished"]), "finished_good": int(queue.loc[index, "finished_good"]), "outstanding_at_start": int(queue.loc[index, "outstanding_at_start"]),
                     "measured_goodput": predictions.loc[index, "goodput"], "network_prediction": predictions.loc[index, "pred_network"]})
    return pd.DataFrame(rows)


def table_outstanding(data):
    """Most requests outstanding at one moment, per run."""
    merged = data["status"][["run_id", "split", "stretch", "arm", "limit"]].merge(data["run_requests"][["run_id", "requests", "max_outstanding"]], on="run_id")
    return merged


def table_cache(data):
    """Prefix cache hit rate of each run."""
    frame = data["status"][["run_id", "split", "stretch", "arm", "limit", "metrics.prefix_hit_rate"]].rename(columns={"metrics.prefix_hit_rate": "prefix_hit_rate"})
    return frame


def table_grid(data):
    """The 36 hyperparameter settings with their validation MAE."""
    rows = [{"hidden_sizes": "x".join(str(n) for n in cell["hidden_sizes"]), "learning_rate": cell["learning_rate"], "batch_size": cell["batch_size"], "best_epoch": cell["best_epoch"], "validation_mae": cell["validation_mae"]}
            for cell in data["metrics"]["network"]["grid"]]
    return pd.DataFrame(rows)


def table_timing_effect(data):
    """Validation goodput under uniform timing against original timing, per limit, with the prefix hit rates that go with it."""
    status = data["status"].set_index("run_id")
    rows = []
    for limit in ("small", "large"):
        windows = data["all_windows"]
        original = windows[(windows["run_id"] == f"validation-s0-original-{limit}")]["goodput"].mean()
        uniform = windows[(windows["run_id"] == f"validation-s0-uniform-{limit}")]["goodput"].mean()
        rows.append({"limit": LIMIT_LABEL[limit], "original": original, "uniform": uniform, "change_percent": 100 * (uniform / original - 1),
                     "hit_rate_original": status.loc[f"validation-s0-original-{limit}", "metrics.prefix_hit_rate"], "hit_rate_uniform": status.loc[f"validation-s0-uniform-{limit}", "metrics.prefix_hit_rate"]})
    pooled = {k: sum(r[k] for r in rows) for k in ("original", "uniform")}
    rows.append({"limit": "both limits pooled", "original": pooled["original"], "uniform": pooled["uniform"], "change_percent": 100 * (pooled["uniform"] / pooled["original"] - 1)})
    return pd.DataFrame(rows)


TABLES = {
    "table1_goodput_by_timing": ("Table 1: average goodput (requests per second) by timing, across stretches; gain is 8,192 minus 2,048 with a 95% t interval", table_goodput_by_timing),
    "table2_test_mae": ("Table 2: MAE on the 208 test windows (requests per second); interval is a block bootstrap; per-run columns are mean and std over four runs; the two stretch columns are given as mean of the stretch's two runs and as pooled over its windows", table_test_mae),
    "per_run_mae": ("MAE of each model in each test run", table_per_run_mae),
    "network_five_seeds": ("Network test MAE over seeds 4521 to 4525", table_network_seeds),
    "paired_gaps": ("Paired per-run MAE gaps, first minus second, over the four test runs", table_paired_gaps),
    "gain_over_baseline": ("Pooled MAE gain over the training mean, with the block bootstrap interval (blocks of 5 windows)", table_gain_over_baseline),
    "block_length_sensitivity": ("Gain-over-baseline interval at three block lengths", table_block_sensitivity),
    "two_by_two_and_interaction": ("Goodput by timing and limit across stretches, and the interaction", table_two_by_two),
    "stretch_goodput": ("Goodput at each limit and share of requests that met both targets, per stretch and timing", table_stretches),
    "zero_goodput_windows": ("The 30 test windows with zero measured goodput", table_zero_windows),
    "picking_the_limit": ("Choosing the better limit on the 104 test window pairs; correct picks among the untied pairs with a 95% Clopper-Pearson interval", table_picking_the_limit),
    "pilot": ("Pilot: failed share and 90th percentile latencies per rung (sessions per 10 minutes) and limit", table_pilot),
    "features": ("The 14 features and their Pearson correlation with goodput over the 396 training windows", table_features),
    "example_windows": ("Example windows of test-s0-original-large", table_example_windows),
    "outstanding_requests": ("Most requests outstanding at one moment, per run", table_outstanding),
    "cache_hit_rates": ("Prefix cache hit rate per run", table_cache),
    "timing_effect_validation": ("Validation goodput, uniform against original timing, with cache hit rates", table_timing_effect),
    "network_grid": ("The 36 network settings tried, validation MAE of each", table_grid),
}


def markdown_table(frame):
    """A frame as a Markdown table, floats to four decimals."""
    def cell(value):
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)

    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_tables(data, folder):
    """One CSV per table plus tables.md with all of them in Markdown."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sections = ["# Tables", "", "Written by scripts/make_report_assets.py from report/data. Values are in requests per second unless a column says otherwise.", ""]
    for name, (title, builder) in TABLES.items():
        frame = builder(data)
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")
        sections += [f"## {title}", "", markdown_table(frame), ""]
    (folder / "tables.md").write_text("\n".join(sections), encoding="utf-8", newline="\n")


# ---- figures ----

def style():
    """Font sizes that stay readable at 6.5 inches wide."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42})


def save(fig, folder, name):
    """Write a 300 dpi PNG and a vector PDF without a creation date, so reruns give identical files."""
    fig.savefig(Path(folder) / f"{name}.png", dpi=300, metadata={"Software": None})
    fig.savefig(Path(folder) / f"{name}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


def figure_schedule_and_correlations(data):
    """Figure 1: session starts of the first training stretch under both timings, and feature correlations with goodput."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), gridspec_kw={"width_ratios": [1, 1.25]}, constrained_layout=True)
    for arm, label, linestyle in (("original", "Real timing", "-"), ("uniform", "Even timing", "--")):
        starts = data["starts"][data["starts"]["arm"] == arm].sort_values("start_seconds")
        left.step(starts["start_seconds"] / 60.0, starts["session"], where="post", color=ARM_COLOR[arm], linestyle=linestyle, linewidth=1.6)
    left.text(8.3, 33, "Real timing", color=ARM_COLOR["original"], ha="left", va="top")
    left.text(0.8, 104, "Even timing", color=ARM_COLOR["uniform"], ha="left", va="center")
    left.set(xlabel="Minutes since the run began", ylabel="Sessions started", title="Session starts, training stretch 0", xlim=(0, 20.5), ylim=(0, 125))
    train = data["windows"]["train"]
    names = data["metrics"]["feature_names"]
    correlation = pd.Series({FEATURE_LABEL[name]: train[name].corr(train["goodput"]) for name in names}).sort_values()
    right.barh(correlation.index, correlation.values, color="#4d4d4d", height=0.7)
    for position, value in enumerate(correlation.values):
        right.text(max(value, 0) + 0.02, position, f"{value:.2f}", ha="left", va="center", fontsize=6.5)  # negative bars are labelled on the right of zero so the text stays inside the axes
    right.axvline(0, color="#999999", linewidth=0.6)
    right.set(xlabel="Pearson correlation with goodput", title="14 features, 396 training windows", xlim=(-0.85, 1.12))
    right.tick_params(axis="y", length=0)
    return fig


def figure_network_and_loss(data):
    """Figure 2: the network drawn from its layer sizes, and the loss curves of seed 4521."""
    sizes = data["metrics"]["network"]["layer_sizes"]
    parameters = [sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1)]
    if sum(parameters) != 3073:
        raise ValueError(f"the drawn network has {sum(parameters)} parameters, not 3,073")
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), gridspec_kw={"width_ratios": [1.25, 1]}, constrained_layout=True)
    names = ["Input", "Hidden 1", "Hidden 2", "Output"]
    notes = ["14 features", "64 units\nReLU", "32 units\nReLU", "1 unit\nlinear"]
    shown = 7
    positions = {}
    for column, size in enumerate(sizes):
        count = min(size, shown)
        ys = np.linspace(0.78, 0.30, count) if count > 1 else np.array([0.54])
        positions[column] = ys
    for column in range(len(sizes) - 1):
        for y0 in positions[column]:
            for y1 in positions[column + 1]:
                left.plot([column, column + 1], [y0, y1], color="#bbbbbb", linewidth=0.3, zorder=1)
    colors = ["#999999", MODEL_COLOR["network"], MODEL_COLOR["network"], "#333333"]
    for column, ys in positions.items():
        left.scatter([column] * len(ys), ys, s=34, color=colors[column], edgecolor="#222222", linewidth=0.5, zorder=3)
        if sizes[column] > shown:
            left.text(column, 0.215, "...", ha="center", va="center", fontsize=10, rotation=90)
        left.text(column, 0.93, names[column], ha="center", va="center", fontweight="bold")
        left.text(column, 0.08, notes[column], ha="center", va="center")
    for column, count in enumerate(parameters):
        left.text(column + 0.5, 0.995, f"{sizes[column]}x{sizes[column + 1]}+{sizes[column + 1]}\n= {count:,}", ha="center", va="bottom", fontsize=6.5, color="#444444")
    left.text(1.5, -0.14, f"{sum(parameters):,} trainable parameters", ha="center", va="center", fontweight="bold")
    left.set(xlim=(-0.45, 3.45), ylim=(-0.2, 1.12), title="Network architecture")
    left.axis("off")
    left.set_title("Network architecture", pad=12)
    train, validation = data["metrics"]["network"]["train_loss"], data["metrics"]["network"]["validation_loss"]
    epochs = np.arange(1, len(train) + 1)
    best = data["metrics"]["network"]["best_epoch"]
    right.plot(epochs, validation, color=MODEL_COLOR["network"], linewidth=1.6)
    right.plot(epochs, train, color=MODEL_COLOR["network"], linewidth=1.6, linestyle="--")
    right.axvline(best, color="#777777", linewidth=0.8, linestyle=":")
    right.text(best + 0.15, right.get_ylim()[1] * 0.97, f"kept: epoch {best}", color="#555555", va="top")
    right.text(epochs[-1], validation[-1] + 0.05, "Validation", color="#8a5a00", ha="right", va="bottom")
    right.text(epochs[-1], train[-1] + 0.05, "Training", color="#8a5a00", ha="right", va="bottom")
    right.set(xlabel="Epoch", ylabel="MSE (standardized goodput)", title="Loss, seed 4521", xticks=epochs)
    return fig


def figure_goodput_by_limit_and_arm(data):
    """Figure 3: mean goodput and share of requests meeting both targets, for every stretch, timing and limit."""
    table = table_stretches(data)
    order = [("train", 0, "original"), ("train", 0, "uniform"), ("train", 1, "original"), ("train", 1, "uniform"),
             ("validation", 0, "original"), ("validation", 0, "uniform"), ("test", 0, "original"), ("test", 1, "original")]
    labels = [f"{split.capitalize()} {stretch}, {'real' if arm == 'original' else 'even'}" for split, stretch, arm in order]
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), sharey=True, constrained_layout=True)
    rows = [table[(table["split"] == s) & (table["stretch"] == k) & (table["arm"] == a)].iloc[0] for s, k, a in order]
    y = np.arange(len(order))
    height = 0.38
    series = {"small": ("goodput_2048", "met_both_2048"), "large": ("goodput_8192", "met_both_8192")}
    for offset, limit in ((-height / 2, "small"), (height / 2, "large")):
        hatch = "" if limit == "small" else "////"
        goodput = [row[series[limit][0]] for row in rows]
        share = [100 * row[series[limit][1]] for row in rows]
        left.barh(y + offset, goodput, height=height, color=LIMIT_COLOR[limit], edgecolor="#222222", linewidth=0.4, hatch=hatch, label=LIMIT_LABEL[limit])
        right.barh(y + offset, share, height=height, color=LIMIT_COLOR[limit], edgecolor="#222222", linewidth=0.4, hatch=hatch)
        for position, value in enumerate(goodput):
            left.text(value + 0.008, position + offset, f"{value:.3f}", va="center", fontsize=6)
        for position, value in enumerate(share):
            right.text(value + 1, position + offset, f"{value:.0f}", va="center", fontsize=6)
    left.set(yticks=y, yticklabels=labels, xlabel="Requests per second (window mean)", xlim=(0, 0.75), title="Goodput")
    left.invert_yaxis()
    right.set(xlabel="Percent of requests", xlim=(0, 115), title="Requests that met both targets")
    fig.legend(*left.get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, handlelength=1.2)
    return fig


def figure_test_mae_and_scatter(data):
    """Figure 4: MAE of each model in each test run, and network predictions against measured goodput for all test windows."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), gridspec_kw={"width_ratios": [1, 1]}, constrained_layout=True)
    per_run = data["metrics"]["models"]
    stretch_of_run = {"22": 0, "23": 0, "24": 1, "25": 1}
    for row, model in enumerate(MODELS):
        values = per_run[model]["per_run_mae"]
        for run, value in values.items():
            left.scatter(value, row + {"22": 0.22, "23": 0.1, "24": -0.1, "25": -0.22}[run], s=20, color=STRETCH_COLOR[stretch_of_run[run]], edgecolor="white", linewidth=0.4, zorder=3)
        mean = per_run[model]["run_mae_summary"]["mean"]
        left.plot([mean, mean], [row - 0.38, row + 0.38], color=MODEL_COLOR[model], linewidth=2.2, zorder=2)
    left.set(yticks=range(len(MODELS)), yticklabels=[MODEL_LABEL[m] for m in MODELS], xlabel="MAE per test run (requests per second)", xlim=(0, 0.52), title="Test error")
    left.invert_yaxis()
    left.text(0.455, 3.55, "Test stretch 0", color=STRETCH_COLOR[0], ha="center", va="center", fontsize=7)
    left.text(0.11, 3.55, "Test stretch 1", color=STRETCH_COLOR[1], ha="center", va="center", fontsize=7)
    left.text(0.5, -0.62, "Bar: mean of the 4 runs", ha="right", va="center", color="#555555", fontsize=7)
    left.set_ylim(3.85, -0.9)
    frame = data["predictions"]
    for stretch in (0, 1):
        group = frame[frame["stretch"] == stretch]
        right.scatter(group["goodput"], group["pred_network"], s=9, color=STRETCH_COLOR[stretch], alpha=0.75, edgecolor="none", label=f"Test stretch {stretch}", zorder=3)
    top = 1.9
    right.plot([0, top], [0, top], color="#888888", linestyle=":", linewidth=1)
    right.text(0.8, 1.82, "predicted = measured", color="#666666", fontsize=7, ha="left")
    zero = frame[frame["goodput"] == 0]
    right.annotate(f"{len(zero)} windows with zero\nmeasured goodput", xy=(0.05, 1.1), xytext=(0.22, 1.36), fontsize=7, arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.6}, va="center")
    right.set(xlabel="Measured goodput (requests per second)", ylabel="Predicted (requests per second)", xlim=(-0.05, top), ylim=(-0.05, top), title="Network, 208 test windows", aspect="equal")
    right.legend(loc="lower right", frameon=False, handletextpad=0.2, markerscale=1.3)
    return fig


def figure_pilot_latency(data):
    """Figure 5: pilot first-token latency (90th percentile) and failed share per rung and limit."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), constrained_layout=True)
    pilot = data["pilot"]
    rungs = sorted(pilot["rung"].unique())
    x = np.arange(len(rungs))
    width = 0.36
    for offset, limit in ((-width / 2, "small"), (width / 2, "large")):
        rows = pilot[pilot["limit"] == limit].sort_values("rung")
        hatch = "" if limit == "small" else "////"
        left.bar(x + offset, rows["first_token_p90"], width=width, color=LIMIT_COLOR[limit], edgecolor="#222222", linewidth=0.4, hatch=hatch, label=LIMIT_LABEL[limit])
        right.bar(x + offset, 100 * rows["failed_fraction"], width=width, color=LIMIT_COLOR[limit], edgecolor="#222222", linewidth=0.4, hatch=hatch)
        for position, value in zip(x + offset, rows["first_token_p90"]):
            left.text(position, value * 1.15, f"{value:.2f}" if value < 10 else f"{value:.0f}", ha="center", fontsize=6.5)
        for position, value in zip(x + offset, 100 * rows["failed_fraction"]):
            right.text(position, value + 0.6, f"{value:.1f}", ha="center", fontsize=6.5)
    left.axhline(data["targets"]["first_token"], color="#555555", linestyle=":", linewidth=0.9)
    left.text(-0.45, data["targets"]["first_token"] * 1.12, f"target {data['targets']['first_token']:.2f} s", ha="left", fontsize=6.5, color="#555555")
    left.set(yscale="log", ylim=(0.1, 3000), xticks=x, xticklabels=rungs, xlabel="Sessions started in the 10-minute pilot", ylabel="First-token latency, 90th percentile (s)", title="First-token wait")
    right.set(xticks=x, xticklabels=rungs, xlabel="Sessions started in the 10-minute pilot", ylabel="Requests that failed (%)", title="Failed requests", ylim=(0, 26))
    left.legend(loc="upper left", frameon=False, handlelength=1.2)
    return fig


FIGURES = {
    "fig1_schedule_and_correlations": figure_schedule_and_correlations,
    "fig2_network_and_loss": figure_network_and_loss,
    "fig3_goodput_by_limit_and_arm": figure_goodput_by_limit_and_arm,
    "fig4_test_mae_and_scatter": figure_test_mae_and_scatter,
    "fig5_pilot_latency": figure_pilot_latency,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR, help="folder holding data/, written into figures/report/ and tables/")
    parser.add_argument("--collect-from", type=Path, default=None, help="results folder to copy the report data from before drawing")
    args = parser.parse_args()
    if args.collect_from is not None:
        collect(args.collect_from, args.report_dir / "data")
    data = load(args.report_dir / "data")
    figures_dir = args.report_dir / "figures" / "report"
    figures_dir.mkdir(parents=True, exist_ok=True)
    style()
    write_tables(data, args.report_dir / "tables")
    for name, draw in FIGURES.items():
        save(draw(data), figures_dir, name)
    print(f"wrote {len(TABLES)} tables and {len(FIGURES)} figures under {args.report_dir}")


if __name__ == "__main__":
    main()
