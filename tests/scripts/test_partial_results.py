"""Tests that the scripts which read results say what is missing instead of failing or pretending when only part of a benchmark has finished."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
            results.write_json(results.run_meta_path(self.root, spec.run_id), {"run_id": spec.run_id})
        done = run_script("build_windows.py", self.root, "--window-seconds", "10")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"{len(finished)} of {len(benchmark)} benchmark runs are finished", done.stdout)
        unfinished = next(s.run_id for s in benchmark if s not in finished)
        self.assertIn(unfinished, done.stdout)
        line = next(l for l in done.stdout.splitlines() if l.startswith("validation"))
        self.assertTrue(line.endswith("0 windows: no finished run in this split, no file written"), line)
        self.assertFalse(dataset.windows_path(self.root, "validation").exists())


if __name__ == "__main__":
    unittest.main()
