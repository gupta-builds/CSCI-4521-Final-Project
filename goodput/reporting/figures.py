"""The seven figures, each a function from plain tables and dictionaries to a matplotlib figure, sized and lettered to be read on a poster."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from goodput.reporting import analysis
from goodput.schedule import results

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2, "lines.markersize": 8, "savefig.dpi": 300,
})

INK, MUTED, GRID = "#191919", "#555555", "#e3e3e3"  # text, secondary text, faint grid
# Every palette keeps its colors apart in grayscale (checked in the tests); the markers, line styles and hatches carry the rest.
LIMIT_COLOR = {"small": "#1b4f9c", "large": "#f4a03a"}
LIMIT_MARKER = {"small": "o", "large": "s"}
LIMIT_LINESTYLE = {"small": "-", "large": "--"}
LIMIT_HATCH = {"small": "", "large": "//"}
MODEL_COLOR = {"baseline": "#dcdcdc", "ridge": "#2d6ab5", "network": "#f4a03a", "tabpfn": "#0a0a0a"}
MODEL_HATCH = {"baseline": "", "ridge": "//", "network": "..", "tabpfn": "xx"}
MODEL_MARKER = {"baseline": "D", "ridge": "o", "network": "s", "tabpfn": "^"}
MODEL_LABEL = {"baseline": "Training mean", "ridge": "Ridge", "network": "Neural network", "tabpfn": "TabPFN"}
ARM_COLOR = {"original": "#5a3fc0", "uniform": "#f4a03a"}
ARM_LINESTYLE = {"original": "-", "uniform": "--"}
ARM_LABEL = {"original": "Original timing", "uniform": "Evenly spaced"}
STUB_NOTE = "Stub server: not a result"


def stub_run(results_dir: Path) -> bool:
    """True when a server record in the results folder says the server was a stub (a dry run)."""
    return any(results.read_json(path).get("dry_run") for path in Path(results_dir).glob("server_*.json"))


def mark_stub(fig) -> None:
    """Write a small note in the top right corner saying the figure comes from a stub server."""
    fig.text(0.985, 0.985, STUB_NOTE, ha="right", va="top", fontsize=11, color="#b00020", fontweight="bold",
             bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#b00020"})


def save_figure(fig, folder: Path, name: str) -> list[Path]:
    """Save a figure as PNG and as PDF (300 dpi) and return both paths."""
    paths = [Path(folder) / f"{name}.png", Path(folder) / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=300)
    return paths


def clean_axes(ax) -> None:
    """Thin axes, light horizontal grid, no top and right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)


def goodput_by_limit_and_arm(differences: pd.DataFrame):
    """Figure 1: mean goodput per limit within each arm, one dot per stretch, bar = mean, whisker = 95 percent interval across stretches."""
    fig, ax = plt.subplots(figsize=(8, 5.4))
    arms = [a for a in ("original", "uniform") if a in set(differences["arm"])]
    width = 0.36
    for a, arm in enumerate(arms):
        rows = differences[differences["arm"] == arm]
        for k, limit in enumerate(("small", "large")):
            x = a + (k - 0.5) * (width + 0.04)
            values = rows[limit].to_numpy()
            mean, low, high = analysis.t_interval(values)
            ax.bar(x, mean, width, color=LIMIT_COLOR[limit], hatch=LIMIT_HATCH[limit], edgecolor=INK, linewidth=1, label=f"{limit} limit" if a == 0 else None)
            if not np.isnan(low):
                ax.plot([x, x], [low, high], color=INK, linewidth=2)
            ax.scatter(np.full(len(values), x) + np.linspace(-0.07, 0.07, len(values)), values, s=36, color="white", edgecolor=INK, linewidth=1.2, zorder=3)
    ax.set_xticks(range(len(arms)), [ARM_LABEL[a] for a in arms])
    ax.set_ylabel("Goodput (requests per second)", color=INK)
    ax.set_title("Goodput by token limit and arm", color=INK, loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)  # headroom so the legend clears the whiskers
    ax.legend(frameon=False, loc="upper left", ncol=2)
    clean_axes(ax)
    fig.text(0.01, 0.01, "Bars: mean over stretches. Whiskers: 95% interval. Dots: single stretches.", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def mae_bars(report: dict):
    """Figure 2: test MAE of each model, one dot per test run, whiskers from the block-bootstrap extension."""
    models = sorted(report["models"], key=lambda m: list(MODEL_LABEL).index(m) if m in MODEL_LABEL else len(MODEL_LABEL))  # baseline first, then the models in a fixed order
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for i, name in enumerate(models):
        entry = report["models"][name]
        low, high = entry["mae_interval_ext_block_bootstrap"]
        ax.bar(i, entry["mae"], 0.6, color=MODEL_COLOR.get(name, "#808080"), hatch=MODEL_HATCH.get(name, ""), edgecolor=INK, linewidth=1)
        ax.plot([i, i], [low, high], color=INK, linewidth=2)
        runs = list(entry["per_run_mae"].values())
        ax.scatter(np.full(len(runs), i) + np.linspace(-0.12, 0.12, len(runs)), runs, s=36, color="white", edgecolor=INK, linewidth=1.2, zorder=3)
    ax.set_xticks(range(len(models)), [f"{MODEL_LABEL.get(m, m).replace(' ', chr(10))}\n{report['models'][m]['mae']:.3f}" for m in models])  # the MAE under each name, clear of the dots
    ax.set_ylabel("Test MAE (requests per second)", color=INK)
    ax.set_title("Test error against the training-mean baseline", color=INK, loc="left")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    clean_axes(ax)
    fig.text(0.01, 0.01, "Dots: MAE of single test runs. Lower is better. Whiskers: 95% block bootstrap.", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def predicted_vs_measured(table: pd.DataFrame):
    """Figure 3: one panel per model, predicted goodput against measured goodput, with the perfect-prediction line."""
    models = [c[len("pred_"):] for c in table.columns if c.startswith("pred_")]
    columns = 2 if len(models) > 1 else 1
    rows = math.ceil(len(models) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(8, 3.6 * rows + 0.6), sharex=True, sharey=True, squeeze=False)
    top = float(max(table["goodput"].max(), *(table[f"pred_{m}"].max() for m in models)))
    for ax, name in zip(axes.flat, models):
        ax.scatter(table["goodput"], table[f"pred_{name}"], s=22, alpha=0.7, color=MODEL_COLOR.get(name, "#808080"), edgecolor=INK, linewidth=0.4, marker=MODEL_MARKER.get(name, "o"))
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1.5, linestyle="--")
        ax.set_title(MODEL_LABEL.get(name, name), color=INK, loc="left")
        clean_axes(ax)
    for ax in axes.flat[len(models):]:
        fig.delaxes(ax)  # an unused slot in the grid
    for ax in axes[-1]:
        if ax in fig.axes:
            ax.set_xlabel("Measured goodput\n(requests per second)", color=INK)
    for row in axes:
        row[0].set_ylabel("Predicted goodput\n(requests per second)", color=INK)
    fig.tight_layout()
    return fig


def network_diagram(layer_sizes: list[int], max_drawn: int = 12, input_names: list[str] | None = None):
    """Figure 4: the network from its real layer sizes; the input layer is drawn in full with its feature names, a larger hidden layer shows max_drawn units and its true size."""
    names_given = input_names is not None and len(input_names) == layer_sizes[0]
    fig, ax = plt.subplots(figsize=(10, 6.4) if names_given else (8, 5))
    drawn = [layer_sizes[0] if names_given and layer == 0 else min(n, max_drawn) for layer, n in enumerate(layer_sizes)]
    positions = []
    for layer, count in enumerate(drawn):
        ys = (np.arange(count) - (count - 1) / 2) * 0.9
        positions.append([(layer * 2.4, y) for y in ys])
    for layer in range(len(positions) - 1):
        for (x0, y0) in positions[layer]:
            for (x1, y1) in positions[layer + 1]:
                ax.plot([x0, x1], [y0, y1], color=GRID, linewidth=0.6, zorder=1)
    top = max(p[1] for points in positions for p in points)
    bottom = min(p[1] for points in positions for p in points)
    layer_names = ["Input"] + [f"Hidden {i}" for i in range(1, len(layer_sizes) - 1)] + ["Output"]
    fills = ["#ffffff"] + ["#9ab8e0"] * (len(layer_sizes) - 2) + [LIMIT_COLOR["large"]]
    for layer, points in enumerate(positions):
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=110, color=fills[layer], zorder=2, edgecolor=INK, linewidth=1.5)
        suffix = "" if layer_sizes[layer] <= drawn[layer] else f"\n({max_drawn} shown)"
        ax.text(layer * 2.4, top + 1.0, f"{layer_names[layer]}\n{layer_sizes[layer]} unit{'s' if layer_sizes[layer] != 1 else ''}{suffix}", ha="center", fontsize=12, color=INK)
        if 0 < layer < len(positions) - 1:
            ax.text(layer * 2.4, bottom - 0.9, "Linear + ReLU", ha="center", fontsize=12, color=MUTED)
    if names_given:
        for name, (x, y) in zip(input_names, positions[0]):
            ax.text(x - 0.2, y, name, ha="right", va="center", fontsize=10.5, color=INK)
    ax.set_axis_off()
    ax.set_ylim(bottom - 1.5, top + 3.0)
    if names_given:
        ax.set_xlim(-4.3, (len(positions) - 1) * 2.4 + 0.5)
    fig.tight_layout()
    return fig


def loss_by_epoch(train_loss: list[float], validation_loss: list[float], best_epoch: int):
    """Figure 5: training and validation loss (MSE on standardized goodput) by epoch, with the epoch whose weights were kept."""
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = np.arange(1, len(train_loss) + 1)
    ax.plot(epochs, train_loss, color=LIMIT_COLOR["small"], linestyle=LIMIT_LINESTYLE["small"], marker="o", markersize=5, label="Training")
    ax.plot(epochs, validation_loss, color=LIMIT_COLOR["large"], linestyle=LIMIT_LINESTYLE["large"], marker="s", markersize=5, label="Validation")
    ax.axvline(best_epoch, color=MUTED, linestyle=":", linewidth=2)
    ax.text(best_epoch, ax.get_ylim()[1], f" kept epoch {best_epoch}", va="top", color=MUTED)
    ax.set_xticks(list(range(1, len(train_loss) + 1, max(1, len(train_loss) // 8))))  # whole epochs only
    ax.set_xlabel("Epoch", color=INK)
    ax.set_ylabel("MSE (standardized goodput)", color=INK)
    ax.set_title("Network loss by epoch (first seed)", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9))
    clean_axes(ax)
    fig.tight_layout()
    return fig


def pilot_latency(rows: list[dict]):
    """Figure 6: first-token and inter-token latency by pilot rung for both limits (P90 solid, P50 dashed); the vertical axes start at 0."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.2))
    panels = (("first_token", "First-token latency (s)"), ("inter_token", "Mean inter-token\nlatency (s)"))
    rungs_run = sorted({r["rung"] for r in rows})
    for ax, (key, label) in zip(axes, panels):
        for limit in ("small", "large"):
            subset = sorted((r for r in rows if r["limit"] == limit), key=lambda r: r["rung"])
            rungs = [r["rung"] for r in subset]
            ax.plot(rungs, [r[f"{key}_p90"] for r in subset], color=LIMIT_COLOR[limit], linestyle="-", marker=LIMIT_MARKER[limit], label=f"{limit} limit, P90")
            ax.plot(rungs, [r[f"{key}_p50"] for r in subset], color=LIMIT_COLOR[limit], linestyle=":", marker=LIMIT_MARKER[limit], markerfacecolor="white", label=f"{limit} limit, P50")
        ax.set_xscale("log", base=2)
        ax.set_xticks(rungs_run, [str(r) for r in rungs_run])
        ax.minorticks_off()
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)  # starts at zero, with room so the top markers are not cut
        ax.set_xlabel("Sessions in the pilot run (rung)", color=INK)
        ax.set_ylabel(label, color=INK)
        clean_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle("Pilot: latency by load", color=INK, x=0.01, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def schedule_by_arm(counts: dict[str, np.ndarray], bin_seconds: float, span: float):
    """Figure 7: scheduled requests per time bin for one stretch, original arm against uniform arm (request schedule only, no server)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for arm in ("original", "uniform"):
        if arm in counts:
            minutes = np.arange(len(counts[arm])) * bin_seconds / 60.0
            ax.step(minutes, counts[arm], where="post", color=ARM_COLOR[arm], linestyle=ARM_LINESTYLE[arm], label=ARM_LABEL[arm])
    ax.set_ylim(bottom=0)
    ax.axvline(span / 60.0, color=MUTED, linestyle=":", linewidth=2)
    ax.text(span / 60.0, ax.get_ylim()[1], " last session starts", va="top", color=MUTED)
    ax.set_xlabel("Minutes since the first session start", color=INK)
    ax.set_ylabel(f"Scheduled requests per {bin_seconds:.0f} s", color=INK)
    ax.set_title("The same sessions under two start schedules", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)  # below the axes, clear of both lines
    clean_axes(ax)
    fig.tight_layout()
    return fig
