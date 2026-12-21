"""Tests for the figure functions on synthetic results, and for the figure script end to end."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from goodput.reporting import analysis, figures
from goodput.schedule import results
from support.helpers import synthetic_table
from support.dry_run import write_synthetic_trace
from goodput.models import training, dataset
from goodput.schedule import runs, window_choice
from goodput.schedule.replay import build_schedule
from support.helpers import random_sessions


def rows():
    return [{"limit": limit, "rung": rung, "first_token_p50": rung / 100, "first_token_p90": rung / 40 * (2 if limit == "small" else 1),
             "inter_token_p50": 0.01, "inter_token_p90": 0.02} for limit in ("small", "large") for rung in (30, 60, 120, 240)]


class FigureTests(unittest.TestCase):
    def setUp(self):
        self.train, self.validation, self.test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        self.report, self.table = training.train_and_score(self.train, self.validation, self.test, use_grid=False)

    def test_goodput_figure_has_a_bar_per_limit_and_arm(self):
        differences = analysis.stretch_differences(pd.concat([self.train, self.validation, self.test]))
        fig = figures.goodput_by_limit_and_arm(differences)
        heights = sorted(round(p.get_height(), 6) for p in fig.axes[0].patches)
        expected = sorted(round(differences[differences["arm"] == a][limit].mean(), 6) for a in ("original", "uniform") for limit in ("small", "large"))
        self.assertEqual(heights, expected)

    def test_mae_figure_bar_heights_are_the_reported_mae(self):
        fig = figures.mae_bars(self.report)
        order = ["baseline", "ridge", "network"]  # the bars follow a fixed order, not the order of the report
        self.assertEqual([round(p.get_height(), 9) for p in fig.axes[0].patches], [round(self.report["models"][m]["mae"], 9) for m in order])

    def test_scatter_has_one_panel_per_model(self):
        fig = figures.predicted_vs_measured(self.table)
        self.assertEqual(len(fig.axes), 3)

    def test_scatter_without_a_prediction_column_says_so(self):
        with self.assertRaisesRegex(ValueError, "pred_"):
            figures.predicted_vs_measured(self.table[["goodput"]])

    def test_scatter_axes_say_the_unit(self):
        fig = figures.predicted_vs_measured(self.table)
        self.assertIn("requests per second", fig.axes[0].get_ylabel())
        self.assertIn("requests per second", fig.axes[-1].get_xlabel())

    def test_network_diagram_names_all_inputs(self):
        names = [f"feature_{i}" for i in range(14)]
        fig = figures.network_diagram([14, 32, 16, 1], input_names=names)
        text = " ".join(t.get_text() for t in fig.axes[0].texts)
        for name in names:
            self.assertIn(name, text)
        self.assertEqual(len(fig.axes[0].collections[0].get_offsets()), 14)  # every input unit is drawn

    def test_pilot_axes_start_at_zero(self):
        fig = figures.pilot_latency(rows())
        self.assertEqual([ax.get_ylim()[0] for ax in fig.axes], [0.0, 0.0])

    def test_palettes_stay_apart_in_grayscale(self):
        def luminance(color):
            red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
            return 0.2126 * red + 0.7152 * green + 0.0722 * blue
        for name in ("LIMIT_COLOR", "MODEL_COLOR", "ARM_COLOR"):
            with self.subTest(palette=name):
                levels = sorted(luminance(c) for c in getattr(figures, name).values())
                self.assertGreater(min(b - a for a, b in zip(levels, levels[1:])), 0.1)

    def test_a_stub_run_is_marked_on_the_figure_and_a_real_run_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(figures.stub_run(Path(tmp)))
            results.write_json(Path(tmp) / "server_small.json", {"limit": "small", "max_num_batched_tokens": 2048})
            self.assertFalse(figures.stub_run(Path(tmp)))
            results.write_json(Path(tmp) / "server_large.json", {"limit": "large", "max_num_batched_tokens": 8192, "dry_run": True})
            self.assertTrue(figures.stub_run(Path(tmp)))
        fig = figures.loss_by_epoch([1.0, 0.5], [1.1, 0.6], 2)
        self.assertEqual(fig.texts, [])
        figures.mark_stub(fig)
        self.assertEqual([t.get_text() for t in fig.texts], [figures.STUB_NOTE])

    def test_network_diagram_labels_real_sizes(self):
        fig = figures.network_diagram([14, 64, 32, 1])
        text = " ".join(t.get_text() for t in fig.axes[0].texts)
        self.assertIn("14 units", text)
        self.assertIn("64 units\n(12 shown)", text)
        self.assertIn("1 unit\n", text + "\n")

    def test_loss_figure_draws_both_curves(self):
        fig = figures.loss_by_epoch([1.0, 0.5, 0.3], [1.1, 0.6, 0.7], 2)
        self.assertEqual(len(fig.axes[0].lines), 3)  # two curves and the kept-epoch line

    def test_pilot_figure_has_two_panels_with_four_lines_each(self):
        fig = figures.pilot_latency(rows())
        self.assertEqual([len(ax.lines) for ax in fig.axes], [4, 4])


class ScheduleFigureTests(unittest.TestCase):
    def test_two_lines_that_count_every_scheduled_request(self):
        block = random_sessions(30, seed=5)
        arms = runs.make_arms(block, 600.0)
        counts = {}
        for arm, sessions in arms.items():
            schedule = build_schedule(sessions)
            counts[arm] = window_choice.requests_per_window(schedule, 60.0, 60.0 * (int(max(r.send_time for r in schedule) // 60) + 1))
            self.assertEqual(int(counts[arm].sum()), len(schedule))
        fig = figures.schedule_by_arm(counts, 60.0, 600.0)
        lines = fig.axes[0].lines
        self.assertEqual(len(lines), 3)  # original, uniform, and the line marking the last session start
        self.assertEqual([int(line_artist.get_ydata().sum()) for line_artist in lines[:2]], [int(counts["original"].sum()), int(counts["uniform"].sum())])
        self.assertEqual(sum(counts["original"]), sum(counts["uniform"]))  # same sessions, so the same number of requests

    def test_original_arm_is_burstier_than_uniform_on_clumped_starts(self):
        block = random_sessions(60, seed=2)
        arms = runs.make_arms(block, 600.0)
        spread = {arm: np.std(window_choice.requests_per_window(build_schedule(s), 30.0, 600.0)) for arm, s in arms.items()}
        self.assertGreater(spread["original"], spread["uniform"])


class ScriptTests(unittest.TestCase):
    def test_make_figures_writes_seven_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, seed, n in (("train", 1, 8), ("validation", 2, 4), ("test", 3, 4)):
                path = dataset.windows_path(root, split)
                path.parent.mkdir(parents=True, exist_ok=True)
                synthetic_table(split, seed, n).to_csv(path, index=False)
            train, validation, test = (dataset.read_split(root, s) for s in config.SPLIT_NAMES)
            report, table = training.train_and_score(train, validation, test, use_grid=False)
            results.write_json(root / "models" / "metrics.json", report)
            table.to_csv(root / "models" / "test_predictions.csv", index=False)
            for r in rows():
                results.write_json(results.pilot_summary_path(root, r["limit"], r["rung"]), {**r, "requests": 10, "failed_fraction": 0.0, "throughput": 1.0, "prefix_hit_rate": None, "kv_usage_max": None})
            trace = root / "synthetic_trace.jsonl.gz"
            write_synthetic_trace(trace, 700)
            results.write_json(root / "plan.json", {"n_sessions": 20, "span": 60.0, "pilot_size": 20, "rung": None})
            command = [sys.executable, str(config.PROJECT_DIR / "scripts" / "make_figures.py"), "--results-dir", str(root)]
            done = subprocess.run(command + ["--trace", str(trace)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            pngs = sorted(p.name for p in (root / "figures").glob("*.png"))
            self.assertEqual(len(pngs), 7)
            self.assertEqual(len(list((root / "figures").glob("*.pdf"))), 7)
            self.assertNotIn("dry run", done.stdout)  # no server record, so no stub note
            self.assertIn("7_schedule_by_arm.png", pngs)
            (root / "plan.json").unlink()  # without a plan, figure 7 is skipped with a message and the other six are still drawn
            skipped = subprocess.run(command + ["--trace", str(trace)], capture_output=True, text=True)
            self.assertEqual(skipped.returncode, 0, skipped.stderr)
            self.assertIn("figure 7 skipped", skipped.stdout)
            self.assertTrue(all(p.stat().st_size > 5000 for p in (root / "figures").glob("*.png")))


if __name__ == "__main__":
    unittest.main()
