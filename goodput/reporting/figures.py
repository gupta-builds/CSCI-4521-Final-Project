"""The seven figures, each a function from plain tables and dictionaries to a matplotlib figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from goodput.reporting import analysis

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"  # text, secondary text, faint grid
LIMIT_COLOR = {"small": "#257de0", "large": "#f47230"}  # blue and orange stay apart for colorblind readers
MODEL_COLOR = {"baseline": "#9c9c9c", "ridge": "#257de0", "network": "#f47230", "tabpfn": "#00b894"}
MODEL_LABEL = {"baseline": "Training mean", "ridge": "Ridge", "network": "Neural network", "tabpfn": "TabPFN"}
ARM_COLOR = {"original": "#6a4ce2", "uniform": "#00b894"}  # violet and aqua, so arms are not confused with the blue and orange limits
ARM_LABEL = {"original": "Original timing", "uniform": "Evenly spaced"}


def clean_axes(ax) -> None:
    """Thin axes, light horizontal grid, no top and right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)


def goodput_by_limit_and_arm(differences: pd.DataFrame):
    """Figure 1: mean goodput per limit within each arm, one dot per stretch, bar = mean, whisker = 95 percent interval across stretches."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    arms = [a for a in ("original", "uniform") if a in set(differences["arm"])]
    width = 0.36
    for a, arm in enumerate(arms):
        rows = differences[differences["arm"] == arm]
        for k, limit in enumerate(("small", "large")):
            x = a + (k - 0.5) * (width + 0.04)
            values = rows[limit].to_numpy()
            mean, low, high = analysis.t_interval(values)
            ax.bar(x, mean, width, color=LIMIT_COLOR[limit], label=f"{limit} limit" if a == 0 else None, alpha=0.9)
            if not np.isnan(low):
                ax.plot([x, x], [low, high], color=INK, linewidth=1.5)
            ax.scatter(np.full(len(values), x) + np.linspace(-0.07, 0.07, len(values)), values, s=18, color="white", edgecolor=INK, linewidth=1, zorder=3)
    ax.set_xticks(range(len(arms)), [ARM_LABEL[a] for a in arms])
    ax.set_ylabel("Goodput (requests per second)", color=INK)
    ax.set_title("Goodput by token limit and arm", color=INK, loc="left", fontsize=11)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)  # headroom so the legend clears the whiskers
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.text(0, -0.17, "Bars: mean over stretches. Whiskers: 95% interval. Dots: single stretches.", transform=ax.transAxes, fontsize=8, color=MUTED)
    clean_axes(ax)
    fig.tight_layout()
    return fig


def mae_bars(report: dict):
    """Figure 2: test MAE of each model, one dot per test run, whiskers from the block-bootstrap extension."""
    models = list(report["models"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, name in enumerate(models):
        entry = report["models"][name]
        low, high = entry["mae_interval_ext_block_bootstrap"]
        ax.bar(i, entry["mae"], 0.6, color=MODEL_COLOR.get(name, "#6a4ce2"))
        ax.plot([i, i], [low, high], color=INK, linewidth=1.5)
        runs = list(entry["per_run_mae"].values())
        ax.scatter(np.full(len(runs), i) + np.linspace(-0.12, 0.12, len(runs)), runs, s=18, color="white", edgecolor=INK, linewidth=1, zorder=3)
        ax.text(i, high, f"{entry['mae']:.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
    ax.set_ylabel("Test MAE (requests per second)", color=INK)
    ax.set_title("Test error against the training-mean baseline", color=INK, loc="left", fontsize=11)
    ax.text(0, -0.17, "Dots: MAE of single test runs. Lower is better.\nWhiskers: 95% moving-block bootstrap interval (an extension beyond the course).", transform=ax.transAxes, fontsize=8, color=MUTED)
    clean_axes(ax)
    fig.tight_layout()
    return fig


def predicted_vs_measured(table: pd.DataFrame):
    """Figure 3: one panel per model, predicted goodput against measured goodput, with the perfect-prediction line."""
    models = [c[len("pred_"):] for c in table.columns if c.startswith("pred_")]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4), sharex=True, sharey=True, squeeze=False)
    top = float(max(table["goodput"].max(), *(table[f"pred_{m}"].max() for m in models)))
    for ax, name in zip(axes[0], models):
        ax.scatter(table["goodput"], table[f"pred_{name}"], s=10, alpha=0.6, color=MODEL_COLOR.get(name, "#6a4ce2"), linewidth=0)
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--")
        ax.set_title(MODEL_LABEL.get(name, name), color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Measured goodput", color=INK, fontsize=9)
        clean_axes(ax)
    axes[0][0].set_ylabel("Predicted goodput", color=INK, fontsize=9)
    fig.tight_layout()
    return fig


def network_diagram(layer_sizes: list[int], max_drawn: int = 12):
    """Figure 4: the network from its real layer sizes (a layer with more than max_drawn units shows max_drawn and its true size)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    drawn = [min(n, max_drawn) for n in layer_sizes]
    positions = []
    for layer, count in enumerate(drawn):
        ys = (np.arange(count) - (count - 1) / 2) * 0.9
        positions.append([(layer * 2.0, y) for y in ys])
    for layer in range(len(positions) - 1):
        for (x0, y0) in positions[layer]:
            for (x1, y1) in positions[layer + 1]:
                ax.plot([x0, x1], [y0, y1], color=GRID, linewidth=0.5, zorder=1)
    top = max(p[1] for points in positions for p in points)
    bottom = min(p[1] for points in positions for p in points)
    names = ["Input"] + [f"Hidden {i}" for i in range(1, len(layer_sizes) - 1)] + ["Output"]
    for layer, points in enumerate(positions):
        color = "#257de0" if layer == 0 else "#f47230" if layer == len(positions) - 1 else "#6a4ce2"
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=60, color=color, zorder=2, edgecolor="white", linewidth=1.5)
        suffix = "" if layer_sizes[layer] <= max_drawn else f" (showing {max_drawn})"
        ax.text(layer * 2.0, top + 1.0, f"{names[layer]}\n{layer_sizes[layer]} unit{'s' if layer_sizes[layer] != 1 else ''}{suffix}", ha="center", fontsize=9, color=INK)
        if 0 < layer < len(positions) - 1:
            ax.text(layer * 2.0, bottom - 0.9, "Linear + ReLU", ha="center", fontsize=8, color=MUTED)
    ax.set_axis_off()
    ax.set_ylim(bottom - 1.5, top + 2.2)
    fig.tight_layout()
    return fig


def loss_by_epoch(train_loss: list[float], validation_loss: list[float], best_epoch: int):
    """Figure 5: training and validation loss (MSE on standardized goodput) by epoch, with the epoch whose weights were kept."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    epochs = np.arange(1, len(train_loss) + 1)
    ax.plot(epochs, train_loss, color="#257de0", linewidth=2, label="Training")
    ax.plot(epochs, validation_loss, color="#f47230", linewidth=2, label="Validation")
    ax.axvline(best_epoch, color=MUTED, linestyle=":", linewidth=1)
    ax.text(best_epoch, ax.get_ylim()[1], f" kept epoch {best_epoch}", va="top", fontsize=8, color=MUTED)
    ax.set_xlabel("Epoch", color=INK)
    ax.set_ylabel("MSE (standardized goodput)", color=INK)
    ax.set_title("Network loss by epoch (first seed)", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    clean_axes(ax)
    fig.tight_layout()
    return fig


def pilot_latency(rows: list[dict]):
    """Figure 6: first-token and inter-token latency by pilot rung for both limits (P90 solid, P50 dashed)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    panels = (("first_token", "First-token latency (s)"), ("inter_token", "Mean inter-token latency (s)"))
    for ax, (key, label) in zip(axes, panels):
        for limit in ("small", "large"):
            subset = sorted((r for r in rows if r["limit"] == limit), key=lambda r: r["rung"])
            rungs = [r["rung"] for r in subset]
            ax.plot(rungs, [r[f"{key}_p90"] for r in subset], color=LIMIT_COLOR[limit], linewidth=2, marker="o", markersize=5, label=f"{limit} limit, P90")
            ax.plot(rungs, [r[f"{key}_p50"] for r in subset], color=LIMIT_COLOR[limit], linewidth=1.2, linestyle="--", marker="o", markersize=3, label=f"{limit} limit, P50")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["rung"] for r in rows}), [str(r) for r in sorted({r["rung"] for r in rows})])
        ax.minorticks_off()
        ax.set_xlabel("Sessions in the pilot run (rung)", color=INK, fontsize=9)
        ax.set_ylabel(label, color=INK, fontsize=9)
        clean_axes(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Pilot: latency by load", color=INK, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def schedule_by_arm(counts: dict[str, np.ndarray], bin_seconds: float, span: float):
    """Figure 7: scheduled requests per time bin for one stretch, original arm against uniform arm (request schedule only, no server)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for arm in ("original", "uniform"):
        if arm in counts:
            minutes = np.arange(len(counts[arm])) * bin_seconds / 60.0
            ax.step(minutes, counts[arm], where="post", color=ARM_COLOR[arm], linewidth=2 if arm == "original" else 1.6, label=ARM_LABEL[arm])
    ax.axvline(span / 60.0, color=MUTED, linestyle=":", linewidth=1)
    ax.text(span / 60.0, ax.get_ylim()[1], " last session starts", va="top", fontsize=8, color=MUTED)
    ax.set_xlabel("Minutes since the first session start", color=INK)
    ax.set_ylabel(f"Scheduled requests per {bin_seconds:.0f} s", color=INK)
    ax.set_title("What the manipulation changes: the same sessions, two start schedules", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    clean_axes(ax)
    fig.tight_layout()
    return fig
