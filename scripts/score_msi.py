"""Rebuild the window tables, ridge scores and chart from a complete Tier A export."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from goodput.models import dataset, metrics, ridge
from goodput.reporting import analysis
from goodput.schedule import plan, results, windows


def draw_chart(stats, folder):
    fig, ax = plt.subplots(figsize=(10, 6.1))
    fig.subplots_adjust(left=.11, right=.98, top=.765, bottom=.245)
    ink = "#162D45"
    fig.text(.045, .925, "Validation goodput by session timing", color=ink, fontsize=21, weight="bold")
    fig.text(.045, .863, "Mean qualifying requests per second   /   30-second windows per condition",
             fontsize=12, color="#445A6C")

    for i, (limit, label, color) in enumerate([("small", "2,048", "#006B66"), ("large", "8,192", "#3857AE")]):
        rows = stats.xs(limit, level="limit").loc[["original", "uniform"]]
        x = np.arange(2) + (i - 0.5) * .37
        ax.bar(x, rows["mean"], width=.33, color=color, label=label + " tokens per step", zorder=2)
        # Standard deviation uses the same units as the bars.
        ax.errorbar(x, rows["mean"], yerr=rows["std"], fmt="none", capsize=7,
                    ecolor=ink, elinewidth=1.5, capthick=1.5, zorder=3)
        for pos, row in zip(x, rows.itertuples()):
            ax.text(pos, row.mean * .58, f"{row.mean:.3f}", ha="center", va="center",
                    fontsize=14, weight="bold", color="white", bbox=dict(facecolor=color, edgecolor="none", pad=3))
            ax.text(pos, row.mean + row.std + .045, f"Var {row.var:.3f}", ha="center", fontsize=10, color=ink)
    ax.set_xticks([0, 1], ["Original timing", "Uniform timing"], fontsize=13, weight="bold")
    ax.set_ylabel("Goodput (requests/s)", fontsize=12, color=ink)
    ax.set_ylim(0, max(1.29, (stats["mean"] + stats["std"]).max() + .15))
    ax.set_yticks(np.arange(0, 1.21, .2))
    ax.tick_params(length=0, pad=8, colors=ink)
    ax.spines[:].set_visible(False)
    ax.axhline(0, color=ink, lw=1)
    ax.grid(axis="y", color="#DAE1E7", linewidth=.8, zorder=0)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, -.36), frameon=False, fontsize=12)
    fig.text(.045, .034, "Whiskers show ±1 sample SD across windows. Var is the sample variance in (requests/s)².",
             fontsize=11, color="#445A6C")
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(folder / ("Validation_Goodput." + ext), dpi=300, facecolor="white")
    plt.close(fig)


def test_latency(destination, specs):
    tables = []
    for spec in specs:
        if spec.split == "test":
            log = pd.read_csv(results.run_log_path(destination, spec.run_id))
            tables.append(log.assign(limit=spec.limit))
    raw = pd.concat(tables, ignore_index=True)
    # outside the course: pandas groupby gives the mean latency of the completed requests at each limit
    summary = raw[raw.ok].groupby("limit")[["first_token_latency", "mean_inter_token_latency"]].mean() * 1000
    summary.columns = ["ttft_ms", "tpot_ms"]
    summary["failed"] = (~raw.ok).groupby(raw.limit).sum()
    return summary


def fit(train, val, interaction=False):
    def features(frame):
        x = dataset.features_of(frame)
        if interaction:
            x = np.column_stack([x, frame.peak_rate * frame.token_limit])  # outside the course: an interaction feature for a second ridge fit
        return x

    # Fit the scaler on training windows only.
    x_train = features(train)
    scaler = windows.Standardizer().fit(x_train)
    model, error = ridge.select_penalty(
        scaler.transform(x_train), train.goodput.to_numpy(),
        scaler.transform(features(val)), val.goodput.to_numpy(), config.RIDGE_PENALTIES
    )
    return model, scaler, error


def analyze(out):
    manifest = plan.load_manifest(out / "manifest.csv")
    runs = [r for r in manifest if r.kind == "benchmark" and r.tier == "A"]
    expected = [r for r in plan.build_manifest(120, rungs=[30, 60, 120])
                if r.kind == "benchmark" and r.tier == "A"]
    if runs != expected:
        raise ValueError("A complete 120-session Tier A benchmark is required.")
    for run in runs:
        state = dataset.run_state(out, run.run_id)
        if state != dataset.FINISHED:
            raise ValueError(f"{run.run_id} is unusable ({state})")
        if not results.run_log_path(out, run.run_id).is_file():
            raise ValueError(f"Missing log for {run.run_id}")
    targets = dataset.load_targets(out)
    meta = [results.read_json(results.run_meta_path(out, r.run_id)) for r in runs]
    status = pd.json_normalize(meta)  # outside the course: pandas json_normalize flattens the nested run records into columns
    status.to_csv(out / "run_status.csv", index=False)
    print(status[["run_id", "requests", "failed", "p95_dispatch_lag"]].to_string(index=False))
    if status.requests.sum() != 15054 or (status.failed >= status.requests).any():
        raise ValueError("Unexpected request totals or an empty run.")

    counts = dataset.write_split_tables(out, runs, targets)
    train = dataset.read_split(out, "train")
    val = dataset.read_split(out, "validation")
    # outside the course: pandas groupby with agg gives the mean goodput at each arm and limit
    stats = val.groupby(["arm", "limit"]).goodput.agg(["mean", "std", "var", "size"])
    stats.to_csv(out / "chart_data.csv")
    draw_chart(stats, out)

    # Select on validation only. The smaller limit wins an exact tie.
    # outside the course: pandas unstack and idxmax pick the limit with the higher validation goodput
    scores = stats["mean"].unstack()[["small", "large"]]
    choice = scores.idxmax(axis=1)
    scores.to_csv(out / "validation_goodput.csv")
    model, scaler, val_error = fit(train, val)
    _, _, extra_error = fit(train, val, interaction=True)

    test = dataset.read_split(out, "test")
    assert set(test.arm) == {"original"}
    test["pred_ridge"] = model.predict(scaler.transform(dataset.features_of(test)))
    test["pred_mean"] = train.goodput.mean()
    test.to_csv(out / "ridge_predictions.csv", index=False)
    paired = analysis.stretch_differences(test)
    paired["choice_gap"] = paired[choice.original] - paired[choice.uniform]
    paired.to_csv(out / "paired_goodput.csv", index=False)
    report = test_latency(out, runs)
    report["goodput"] = paired[["small", "large"]].mean()
    report.to_csv(out / "test_summary.csv")

    # Compare models on the same four held-out replay runs.
    errors = pd.DataFrame({name: metrics.per_run_mae(test.goodput, test[col], test.replay_run)
                           for name, col in [("baseline", "pred_mean"), ("ridge", "pred_ridge")]})
    errors.to_csv(out / "run_mae.csv", index_label="replay_run")
    gap = metrics.paired_gap(errors.baseline, errors.ridge)
    if not np.isfinite(gap["gap_over_within_std"]):
        gap["gap_over_within_std"] = None
    matches = metrics.pair_windows(test)
    accuracy, regret = metrics.decision_scores(matches.goodput_small, matches.goodput_large,
                                             matches.pred_ridge_small, matches.pred_ridge_large)
    summary = dict(requests=int(status.requests.sum()), failed=int(status.failed.sum()),
                   windows=counts, selected_limits=choice.to_dict(),
                   validation_tie=bool(scores.small.eq(scores.large).any()),
                   original_minus_uniform_choice=float(paired.choice_gap.mean()),
                   ridge_penalty=model.penalty, validation_mae=val_error,
                   validation_mae_with_interaction=extra_error,
                   ridge_mae=metrics.mean_absolute_error(test.goodput, test.pred_ridge),
                   baseline_mae=metrics.mean_absolute_error(test.goodput, test.pred_mean),
                   run_mae_summary={k: metrics.run_summary(errors[k]) for k in errors},
                   baseline_minus_ridge=gap, decision_accuracy=accuracy, mean_regret=regret)
    results.write_json(out / "summary.json", summary)
    print("Validation choices", choice.to_dict(), "Test ridge MAE", summary["ridge_mae"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR / "msi")
    analyze(parser.parse_args().results_dir)
