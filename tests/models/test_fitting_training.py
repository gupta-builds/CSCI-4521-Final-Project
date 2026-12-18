"""Tests for fitting, the test report and the training pipeline."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import config
from goodput.models import dataset, evaluation, fitting, metrics, training
from goodput.schedule import results
from goodput.schedule.windows import FEATURE_NAMES
from support.helpers import synthetic_table


class FittingTests(unittest.TestCase):
    def setUp(self):
        self.train, self.validation, self.test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        self.arrays = [f(t) for t in (self.train, self.validation) for f in (dataset.features_of, dataset.goodput_of)]

    def test_ridge_uses_training_statistics_and_beats_the_mean(self):
        fitted = fitting.fit_ridge(*self.arrays)
        self.assertIn(fitted.penalty, config.RIDGE_PENALTIES)
        x, y = dataset.features_of(self.test), dataset.goodput_of(self.test)
        self.assertLess(metrics.mean_absolute_error(y, fitted.predict(x)), metrics.mean_absolute_error(y, np.full(len(y), self.arrays[1].mean())))
        self.assertTrue(np.allclose(fitted.scaler.mean, self.arrays[0].mean(axis=0)))  # fitted on training rows only

    def test_network_output_is_in_original_units_after_label_standardization(self):
        fitted = fitting.fit_network(*self.arrays, hidden_sizes=(8,), seed=7)
        predicted = fitted.predict(dataset.features_of(self.validation))
        self.assertAlmostEqual(float(predicted.mean()), float(self.arrays[3].mean()), delta=0.5)  # not in standard units around 0
        self.assertLess(metrics.mean_absolute_error(self.arrays[3], predicted), 0.5 * self.arrays[3].std())

    def test_same_seed_same_network(self):
        a = fitting.fit_network(*self.arrays, hidden_sizes=(8,), seed=3).predict(dataset.features_of(self.test))
        b = fitting.fit_network(*self.arrays, hidden_sizes=(8,), seed=3).predict(dataset.features_of(self.test))
        self.assertTrue(np.array_equal(a, b))

    def test_retrain_gives_one_network_per_seed_with_different_weights(self):
        setting = {"hidden_sizes": [8], "learning_rate": 0.01, "batch_size": 16}
        nets = fitting.retrain_winner(setting, *self.arrays, seeds=(1, 2, 3))
        self.assertEqual([n.seed for n in nets], [1, 2, 3])
        self.assertFalse(np.array_equal(nets[0].predict(self.arrays[2]), nets[1].predict(self.arrays[2])))

    def test_grid_covers_every_setting_and_picks_the_lowest_validation_mae(self):
        original = (config.GRID_HIDDEN_SIZES, config.GRID_LEARNING_RATES, config.GRID_BATCH_SIZES)
        config.GRID_HIDDEN_SIZES, config.GRID_LEARNING_RATES, config.GRID_BATCH_SIZES = ((4,), (8, 4)), (0.01, 0.003), (16,)
        self.addCleanup(lambda: setattr(config, "GRID_HIDDEN_SIZES", original[0]))
        self.addCleanup(lambda: setattr(config, "GRID_LEARNING_RATES", original[1]))
        self.addCleanup(lambda: setattr(config, "GRID_BATCH_SIZES", original[2]))
        winner, rows = fitting.grid_search(*self.arrays)
        self.assertEqual(len(rows), 4)
        self.assertEqual(winner["validation_mae"], min(r["validation_mae"] for r in rows))


class EvaluationTests(unittest.TestCase):
    def test_report_structure_and_gain_sign(self):
        test = synthetic_table("test", 3, 4)
        truth = test["goodput"].to_numpy()
        predictions = {"baseline": np.full(len(test), truth.mean()), "oracle": truth + 0.001}
        report = evaluation.evaluate(test, predictions)
        self.assertEqual((report["n_windows"], report["n_runs"]), (len(test), 4))
        self.assertAlmostEqual(report["models"]["oracle"]["mae"], 0.001)
        self.assertGreater(report["models"]["oracle"]["gain_over_baseline"], 0)
        self.assertGreater(report["models"]["oracle"]["gain_interval_ext_block_bootstrap"][0], 0)
        self.assertNotIn("gain_over_baseline", report["models"]["baseline"])
        self.assertEqual(set(report["models"]["oracle"]["per_run_mae"]), {0, 1, 2, 3})
        self.assertEqual(report["decisions"]["oracle"]["accuracy"], 1.0)
        self.assertEqual(report["decisions"]["oracle"]["mean_regret"], 0.0)
        self.assertGreater(report["decisions"]["oracle"]["n_pairs"], 0)

    def test_report_carries_the_course_method_first_and_labels_the_bootstrap_as_an_extension(self):
        test = synthetic_table("test", 3, 4)
        truth = test["goodput"].to_numpy()
        predictions = {"baseline": np.full(len(test), truth.mean()), "ridge": truth + 0.05, "network": truth + 0.2}
        report = evaluation.evaluate(test, predictions)
        for name, entry in report["models"].items():
            runs = list(entry["per_run_mae"].values())
            self.assertEqual(entry["run_mae_summary"], metrics.run_summary(runs))
            self.assertEqual(entry["run_mae_summary"]["n_runs"], 4)
            self.assertIn("mae_interval_ext_block_bootstrap", entry)
            self.assertNotIn("mae_interval", entry)
            self.assertEqual("gain_interval_ext_block_bootstrap" in entry, name != "baseline")
            self.assertNotIn("gain_interval", entry)
        self.assertEqual(set(report["run_gaps"]), {"baseline minus ridge", "baseline minus network", "ridge minus network"})
        by_hand = metrics.paired_gap(list(report["models"]["baseline"]["per_run_mae"].values()), list(report["models"]["ridge"]["per_run_mae"].values()))
        self.assertEqual(report["run_gaps"]["baseline minus ridge"], by_hand)
        self.assertGreater(report["run_gaps"]["baseline minus ridge"]["mean_gap"], 0)  # ridge has the lower error
        self.assertLess(report["run_gaps"]["ridge minus network"]["mean_gap"], 0)  # the network has the higher error
        self.assertAlmostEqual(report["run_gaps"]["ridge minus network"]["mean_gap"], 0.05 - 0.2)

    def test_seed_summary_uses_sample_standard_deviation(self):
        summary = evaluation.seed_summary([1.0, 2.0, 3.0])
        self.assertEqual((summary["mean"], summary["std"]), (2.0, 1.0))
        self.assertEqual(evaluation.seed_summary([5.0])["std"], 0.0)

    def test_seed_summary_reports_the_median_seed(self):
        self.assertEqual(evaluation.seed_summary([1.0, 9.0, 2.0, 100.0, 3.0])["median"], 3.0)  # one outlier seed moves the mean to 23 and leaves the median


class TrainAndScoreTests(unittest.TestCase):
    def test_end_to_end_on_a_learnable_signal(self):
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        report, table = training.train_and_score(train, validation, test, use_grid=False)
        self.assertEqual(set(report["models"]), {"baseline", "ridge", "network"})
        self.assertLess(report["models"]["ridge"]["mae"], report["models"]["baseline"]["mae"])
        self.assertGreater(report["models"]["ridge"]["gain_interval_ext_block_bootstrap"][0], 0)
        self.assertEqual(report["network"]["layer_sizes"], [len(FEATURE_NAMES), *config.HIDDEN_SIZES, 1])
        self.assertEqual(len(report["network"]["test_mae_over_seeds"]["values"]), 5)
        self.assertEqual(report["split_sizes"], {"train": len(train), "validation": len(validation), "test": len(test)})
        self.assertEqual(list(table.columns[-3:]), ["pred_baseline", "pred_ridge", "pred_network"])
        self.assertEqual(len(table), len(test))
        self.assertNotIn(FEATURE_NAMES[0], table.columns)  # features are not copied into the prediction table
        self.assertEqual(table["pred_baseline"].nunique(), 1)

    def test_extra_model_is_scored_like_the_others(self):
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        calls = []
        def fake(x_train, y_train, x_test):
            calls.append((x_train.shape, x_test.shape))
            return np.full(len(x_test), y_train.mean())
        report, table = training.train_and_score(train, validation, test, use_grid=False, extra_models={"fake": fake})
        self.assertIn("fake", report["models"])
        self.assertEqual(calls, [((len(train), len(FEATURE_NAMES)), (len(test), len(FEATURE_NAMES)))])  # one call, raw features
        self.assertAlmostEqual(report["models"]["fake"]["mae"], report["models"]["baseline"]["mae"])

    def test_checkpoints_go_to_the_folder_that_is_given(self):
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        with tempfile.TemporaryDirectory() as tmp, mock.patch("tempfile.mkstemp", wraps=tempfile.mkstemp) as spy:
            training.train_and_score(train, validation, test, use_grid=False, checkpoint_dir=Path(tmp) / "checkpoints")
            self.assertEqual(len(config.FINAL_SEEDS), spy.call_count)
            self.assertTrue(all(Path(call.kwargs["dir"]) == Path(tmp) / "checkpoints" for call in spy.call_args_list))

    def test_report_is_json_serialisable(self):
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        report, _ = training.train_and_score(train, validation, test, use_grid=False)
        with tempfile.TemporaryDirectory() as tmp:
            results.write_json(Path(tmp) / "m.json", report)
            self.assertEqual(results.read_json(Path(tmp) / "m.json")["n_windows"], len(test))


class TrainModelsScriptTests(unittest.TestCase):
    def test_prints_the_course_method_first_and_counts_the_runs_where_the_second_model_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, seed, n_runs in (("train", 1, 8), ("validation", 2, 4), ("test", 3, 4)):
                path = dataset.windows_path(Path(tmp), name)
                path.parent.mkdir(parents=True, exist_ok=True)
                synthetic_table(name, seed, n_runs).to_csv(path, index=False)
            script = config.PROJECT_DIR / "scripts" / "train_models.py"
            done = subprocess.run([sys.executable, str(script), "--no-grid", "--results-dir", tmp], capture_output=True, text=True, cwd=config.PROJECT_DIR)
            self.assertEqual(done.returncode, 0, done.stderr)
            models = results.read_json(Path(tmp) / "models" / "metrics.json")["models"]
            base, ridge = models["baseline"]["per_run_mae"], models["ridge"]["per_run_mae"]
            wins = sum(ridge[run] < base[run] for run in base)  # counted from the per-run scores, not from the report's own gap
            line = [text_line for text_line in done.stdout.splitlines() if text_line.strip().startswith("baseline minus ridge")][0]
            self.assertIn("second better in {} of {} runs".format(wins, len(base)), line)
            self.assertLess(done.stdout.index("the course method"), done.stdout.index("(extension)"))


if __name__ == "__main__":
    unittest.main()
