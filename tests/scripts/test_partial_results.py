"""Tests that the scripts which read results say what is missing instead of failing or pretending when only part of a benchmark has finished."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import config
from goodput.models import dataset
from goodput.reporting import analysis
from goodput.schedule import plan, results
from goodput.schedule.replay import RequestLog
from support.helpers import synthetic_table

SCRIPTS = config.PROJECT_DIR / "scripts"


def run_script(name, results_dir, *args):
    return subprocess.run([sys.executable, str(SCRIPTS / name), "--results-dir", str(results_dir), *args], capture_output=True, text=True)


def write_tables(root, splits):
    for split, seed, n_runs in (("train", 1, 8), ("validation", 2, 4), ("test", 3, 4)):
        if split in splits:
            path = dataset.windows_path(root, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            synthetic_table(split, seed, n_runs).to_csv(path, index=False)


class SplitHelperTests(unittest.TestCase):
    def test_missing_splits_and_read_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(dataset.missing_splits(root), ["train", "validation", "test"])
            self.assertTrue(dataset.read_available(root).empty)
            write_tables(root, ("train", "test"))
            self.assertEqual(dataset.missing_splits(root), ["validation"])
            self.assertEqual(set(dataset.read_available(root)["split"]), {"train", "test"})

    def test_a_stretch_with_one_limit_is_listed_as_left_out(self):
        table = synthetic_table("train", 1, 8)
        table = table[~((table["stretch"] == 1) & (table["limit"] == "large"))]
        left_out = analysis.left_out_stretches(table)
        self.assertTrue(left_out and all("only the small limit has finished" in line for line in left_out))
        self.assertEqual(len(analysis.stretch_differences(table)), len(analysis.stretch_differences(synthetic_table("train", 1, 8))) - len(left_out))
        self.assertEqual(analysis.left_out_stretches(synthetic_table("train", 1, 8)), [])


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_train_models_names_the_missing_split(self):
        write_tables(self.root, ("train", "test"))
        done = run_script("train_models.py", self.root, "--no-grid")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("validation", done.stderr)
        self.assertIn("build_windows.py", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_train_models_says_when_no_test_window_has_both_limits(self):
        write_tables(self.root, ("train", "validation", "test"))
        path = dataset.windows_path(self.root, "test")
        table = pd.read_csv(path)
        table[table["limit"] == "small"].to_csv(path, index=False)
        done = run_script("train_models.py", self.root, "--no-grid")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("both token limits", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_build_windows_without_frozen_targets_names_the_script_to_run(self):
        done = run_script("build_windows.py", self.root)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("freeze_targets.py", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_analyze_experiment_without_any_window_table_says_so(self):
        done = run_script("analyze_experiment.py", self.root)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("build_windows.py", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_analyze_experiment_reports_what_it_leaves_out(self):
        write_tables(self.root, ("train",))
        path = dataset.windows_path(self.root, "train")
        table = dataset.read_split(self.root, "train")
        table[~((table["stretch"] == 1) & (table["limit"] == "large"))].to_csv(path, index=False)
        done = run_script("analyze_experiment.py", self.root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("left out: train stretch 1", done.stdout)

    def test_analyze_experiment_with_one_arm_does_not_compare_arms(self):
        write_tables(self.root, ("train",))
        path = dataset.windows_path(self.root, "train")
        table = dataset.read_split(self.root, "train")
        table[table["arm"] == "original"].to_csv(path, index=False)
        done = run_script("analyze_experiment.py", self.root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("cannot be compared yet", done.stdout)
        self.assertNotIn("same under both arms", done.stdout)
        self.assertNotIn("interaction", done.stdout)

    def test_make_figures_draws_what_it_can_and_names_the_rest(self):
        write_tables(self.root, ("train", "validation", "test"))
        done = run_script("make_figures.py", self.root, "--trace", str(self.root / "missing.jsonl.gz"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("figures 2 to 5 skipped", done.stdout)
        self.assertIn("figure 6 skipped", done.stdout)
        self.assertEqual([p.name for p in (self.root / "figures").glob("*.png")], ["1_goodput_by_limit_and_arm.png"])

    def test_build_windows_lists_the_runs_that_have_not_finished(self):
        specs = plan.build_manifest(10, span=10.0, rungs=(5,))
        plan.save_manifest(self.root / results.MANIFEST_NAME, specs)
        results.write_json(self.root / results.TARGETS_NAME, {"first_token": 0.5, "inter_token": 0.05})
        benchmark = [s for s in specs if s.kind == "benchmark"]
        finished = [s for s in benchmark if s.split == "train" and s.tier == "A"][:2]
        logs = [RequestLog("A", 1.0, 100, 50, 10, 1.0, 0.1, 0.01, 3.0, True), RequestLog("A", 4.0, 100, 50, 10, 4.0, 0.1, 0.01, 25.0, True)]
        for spec in finished:
            results.save_logs(results.run_log_path(self.root, spec.run_id), logs)
            results.write_json(results.run_meta_path(self.root, spec.run_id), {"run_id": spec.run_id, "requests": 1, "failed": 0})
        done = run_script("build_windows.py", self.root, "--window-seconds", "10")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"{len(finished)} of {len(benchmark)} benchmark runs are finished", done.stdout)
        unfinished = next(s.run_id for s in benchmark if s not in finished)
        self.assertIn(unfinished, done.stdout)
        line = next(text_line for text_line in done.stdout.splitlines() if text_line.startswith("validation"))
        self.assertTrue(line.endswith("no windows: no usable run in this split has a full window, no file written"), line)
        self.assertFalse(dataset.windows_path(self.root, "validation").exists())

    def finish_every_tier_a_run(self, logs, meta):
        """Write a manifest, targets, and the same logs and meta record for every tier A benchmark run."""
        specs = plan.build_manifest(10, span=10.0, rungs=(5,))
        plan.save_manifest(self.root / results.MANIFEST_NAME, specs)
        results.write_json(self.root / results.TARGETS_NAME, {"first_token": 0.5, "inter_token": 0.05})
        runs = [s for s in specs if s.kind == "benchmark" and s.tier == "A"]
        for spec in runs:
            results.save_logs(results.run_log_path(self.root, spec.run_id), logs)
            results.write_json(results.run_meta_path(self.root, spec.run_id), {"run_id": spec.run_id, **meta})
        return runs

    def test_build_windows_says_no_windows_and_train_models_stops_with_one_message(self):
        short_run = [RequestLog("A", 1.0, 100, 50, 10, 1.0, 0.1, 0.01, 3.0, True)]  # 3 s long, so no full 10 s window
        self.finish_every_tier_a_run(short_run, {"requests": 1, "failed": 0})
        built = run_script("build_windows.py", self.root, "--window-seconds", "10")
        self.assertEqual(built.returncode, 0, built.stderr)
        self.assertIn("no windows", built.stdout)
        self.assertEqual(dataset.missing_splits(self.root), list(config.SPLIT_NAMES))  # no header-only file was written
        trained = run_script("train_models.py", self.root, "--no-grid")
        self.assertNotEqual(trained.returncode, 0)
        self.assertIn("build_windows.py", trained.stderr)
        self.assertNotIn("Traceback", trained.stderr)
        self.assertNotIn("Warning", trained.stderr)

    def test_train_models_stops_with_one_message_on_a_table_with_no_rows(self):
        for split in config.SPLIT_NAMES:  # header-only tables, as an earlier build_windows could have left them
            path = dataset.windows_path(self.root, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            synthetic_table(split, 1, 4).iloc[:0].to_csv(path, index=False)
        trained = run_script("train_models.py", self.root, "--no-grid")
        self.assertNotEqual(trained.returncode, 0)
        self.assertIn("no windows", trained.stderr)
        self.assertNotIn("Traceback", trained.stderr)
        self.assertNotIn("Warning", trained.stderr)

    def test_build_windows_does_not_use_a_run_whose_requests_mostly_failed(self):
        failed_run = [RequestLog("A", 1.0, 100, 50, 10, 1.0, float("nan"), float("nan"), 25.0, False)] * 5
        runs = self.finish_every_tier_a_run(failed_run, {"requests": 5, "failed": 5})
        done = run_script("build_windows.py", self.root, "--window-seconds", "10")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"0 of {len([s for s in plan.load_manifest(self.root / results.MANIFEST_NAME) if s.kind == 'benchmark'])} benchmark runs are finished", done.stdout)
        self.assertIn("too many failed requests", done.stdout)
        self.assertIn(runs[0].run_id, done.stdout)
        self.assertEqual(dataset.missing_splits(self.root), list(config.SPLIT_NAMES))  # nothing from those runs reached a table


if __name__ == "__main__":
    unittest.main()
