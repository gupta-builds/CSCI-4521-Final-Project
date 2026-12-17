"""Tests for scoring, model fitting and the experiment analysis.
Covers goodput/metrics.py (block bootstrap, per-run MAE, decision scores), goodput/fitting.py, goodput/evaluation.py, goodput/training.py and goodput/analysis.py."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from goodput import analysis, dataset, evaluation, fitting, metrics, results, training
from goodput.windows import FEATURE_NAMES

try:
    from scipy import stats  # reference t values, used only in this test
except ImportError:  # pragma: no cover
    stats = None


class BlockBootstrapTests(unittest.TestCase):
    def test_blocks_never_cross_a_run_boundary_and_follow_time_order(self):
        runs = np.array([0] * 8 + [1] * 6)
        order = np.array([3, 2, 1, 0, 4, 5, 6, 7] + list(range(6)))  # run 0 is stored out of order on purpose
        for block in metrics.block_pool(runs, order, block_length=5):
            self.assertEqual(len(set(runs[block])), 1)
            self.assertEqual(len(block), 5)
            self.assertTrue(np.all(np.diff(order[block]) == 1))  # consecutive windows
        self.assertEqual(len(metrics.block_pool(runs, order, 5)), 4 + 2)  # 8 - 5 + 1 and 6 - 5 + 1

    def test_short_run_gives_one_short_block(self):
        pool = metrics.block_pool(np.array([0, 0, 1, 1, 1, 1, 1, 1]), np.arange(8) % 6, block_length=5)
        self.assertEqual(sorted(len(b) for b in pool), [2, 5, 5])

    def test_resamples_have_the_original_size_and_are_reproducible(self):
        runs, order = np.repeat([0, 1, 2], 12), np.tile(np.arange(12), 3)
        sizes = []
        statistic = lambda idx: sizes.append(len(idx)) or float(len(idx))
        first = metrics.block_bootstrap(statistic, runs, order, n_resamples=50)
        self.assertEqual(set(sizes), {36})
        self.assertEqual(first, metrics.block_bootstrap(statistic, runs, order, n_resamples=50))

    def test_constant_data_gives_a_zero_width_interval_and_noise_gives_a_wider_one(self):
        runs, order = np.repeat([0, 1, 2, 3], 20), np.tile(np.arange(20), 4)
        truth = np.zeros(80)
        self.assertEqual(metrics.block_mae_interval(truth, np.full(80, 0.5), runs, order, n_resamples=100), (0.5, 0.5))
        noisy = np.abs(np.random.default_rng(0).normal(size=80))
        low, high = metrics.block_mae_interval(truth, noisy, runs, order, n_resamples=200)
        self.assertLess(low, noisy.mean())
        self.assertGreater(high, noisy.mean())

    def test_gain_interval_is_positive_for_a_clearly_better_model(self):
        runs, order = np.repeat([0, 1, 2], 30), np.tile(np.arange(30), 3)
        truth = np.random.default_rng(1).normal(size=90)
        low, high = metrics.block_gain_interval(truth, truth + 0.01, np.zeros(90), runs, order, n_resamples=200)
        self.assertGreater(low, 0.0)

    def test_lower_confidence_gives_a_narrower_interval(self):
        runs, order = np.repeat([0, 1, 2, 3], 20), np.tile(np.arange(20), 4)
        noisy = np.abs(np.random.default_rng(0).normal(size=80))
        wide = metrics.block_mae_interval(np.zeros(80), noisy, runs, order, n_resamples=200, confidence=0.95)
        narrow = metrics.block_mae_interval(np.zeros(80), noisy, runs, order, n_resamples=200, confidence=0.5)
        self.assertLess(narrow[1] - narrow[0], wide[1] - wide[0])

    def test_identical_predictions_never_gain(self):
        runs, order = np.repeat([0, 1, 2], 30), np.tile(np.arange(30), 3)
        truth = np.random.default_rng(4).normal(size=90)
        baseline = np.full(90, truth.mean())
        self.assertEqual(metrics.block_gain_interval(truth, baseline.copy(), baseline, runs, order, n_resamples=100), (0.0, 0.0))

    def test_per_run_mae(self):
        result = metrics.per_run_mae([1.0, 1.0, 5.0, 7.0], [2.0, 3.0, 5.0, 5.0], [10, 10, 20, 20])
        self.assertEqual(result, {10: 1.5, 20: 1.0})


class DecisionTests(unittest.TestCase):
    def test_hand_computed_accuracy_and_regret(self):
        # window 0: truth large (3 vs 1), model picks large: right, regret 0
        # window 1: truth small (2 vs 1), model picks large: wrong, regret 1
        # window 2: truth large (5 vs 4), model picks small: wrong, regret 1
        # window 3: truth small (2 vs 0), model picks small: right, regret 0
        accuracy, regret = metrics.decision_scores([1, 2, 4, 2], [3, 1, 5, 0], [0.0, 0.0, 9.0, 9.0], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual((accuracy, regret), (0.5, 0.5))

    def test_perfect_predictions_never_regret(self):
        small, large = np.array([1.0, 3.0, 2.0]), np.array([2.0, 1.0, 5.0])
        self.assertEqual(metrics.decision_scores(small, large, small, large), (1.0, 0.0))

    def test_ties_go_to_the_small_limit(self):
        accuracy, regret = metrics.decision_scores([1.0], [1.0], [2.0], [2.0])
        self.assertEqual((accuracy, regret), (1.0, 0.0))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            metrics.decision_scores([], [], [], [])

    def test_pairing_matches_on_split_stretch_arm_and_window(self):
        rows = []
        for limit, offset in (("small", 0.0), ("large", 1.0)):
            for window in range(3):
                rows.append({"split": "test", "stretch": 0, "arm": "original", "limit": limit, "window_index": window, "goodput": window + offset})
        rows.append({"split": "test", "stretch": 0, "arm": "original", "limit": "large", "window_index": 3, "goodput": 9.0})  # no small partner
        pairs = metrics.pair_windows(pd.DataFrame(rows))
        self.assertEqual(len(pairs), 3)
        self.assertEqual((pairs["goodput_large"] - pairs["goodput_small"]).tolist(), [1.0, 1.0, 1.0])


def synthetic_table(split, seed, n_runs=4, n_windows=14, noise=0.05):
    """A window table whose goodput is a clear function of two features, with the large limit better in the busy windows."""
    rng = np.random.default_rng(seed)
    rows = []
    run_id = 0
    for stretch in range(n_runs // 4 + 1):
        for arm in ("original", "uniform"):
            for limit in ("small", "large"):
                if run_id >= n_runs:
                    break
                for window in range(n_windows):
                    features = rng.random(len(FEATURE_NAMES)) * 10
                    features[FEATURE_NAMES.index("token_limit")] = config.TOKEN_LIMITS[limit]
                    busy = features[0]
                    goodput = 0.3 * busy + (0.5 if limit == "large" and busy > 5 else 0.0) + rng.normal(0, noise)
                    rows.append({"run_id": f"{split}-{run_id}", "replay_run": run_id, "split": split, "stretch": stretch, "arm": arm,
                                 "limit": limit, "window_index": window, **dict(zip(FEATURE_NAMES, features)), "goodput": goodput})
                run_id += 1
    return pd.DataFrame(rows)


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

    def test_full_grid_size_is_thirty_six(self):
        self.assertEqual(len(config.GRID_HIDDEN_SIZES) * len(config.GRID_LEARNING_RATES) * len(config.GRID_BATCH_SIZES), 36)
        self.assertEqual(config.FINAL_SEEDS, (4521, 4522, 4523, 4524, 4525))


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
            line = [l for l in done.stdout.splitlines() if l.strip().startswith("baseline minus ridge")][0]
            self.assertIn("second better in {} of {} runs".format(wins, len(base)), line)
            self.assertLess(done.stdout.index("the course method"), done.stdout.index("(extension)"))


class AnalysisTests(unittest.TestCase):
    def frame(self, small_large_by_run):
        rows = []
        for (split, stretch, arm), (small, large) in small_large_by_run.items():
            for limit, value in (("small", small), ("large", large)):
                for window in range(3):
                    rows.append({"split": split, "stretch": stretch, "arm": arm, "limit": limit, "window_index": window, "goodput": value})
        return pd.DataFrame(rows)

    def test_t_interval_by_hand_and_against_scipy(self):
        mean, low, high = analysis.t_interval([1.0, 2.0, 3.0])
        self.assertEqual(mean, 2.0)
        self.assertAlmostEqual(high - mean, 4.303 / np.sqrt(3), places=6)  # t(2) times s / sqrt(n) with s = 1
        self.assertAlmostEqual(mean - low, high - mean)
        self.assertTrue(np.isnan(analysis.t_interval([1.0])[1]))

    @unittest.skipIf(stats is None, "scipy is not installed")
    def test_table_matches_scipy(self):
        for df, value in analysis.T_CRITICAL_95.items():
            self.assertAlmostEqual(value, stats.t.ppf(0.975, df), places=3)

    def test_differences_summary_and_interaction(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0), ("train", 1, "original"): (1.0, 3.0), ("train", 0, "uniform"): (2.0, 2.5),
                              ("train", 1, "uniform"): (2.0, 2.0), ("test", 0, "original"): (1.0, 1.5)})
        differences = analysis.stretch_differences(windows)
        self.assertEqual(len(differences), 5)
        summary = analysis.arm_summary(differences)
        self.assertEqual(summary["original"]["n_stretches"], 3)
        self.assertAlmostEqual(summary["original"]["mean_difference"], (1.0 + 2.0 + 0.5) / 3)
        self.assertAlmostEqual(summary["uniform"]["mean_difference"], 0.25)
        both = analysis.interaction(differences)
        self.assertEqual(both["n_stretches"], 2)  # the test stretch ran in the original arm only
        self.assertAlmostEqual(both["mean"], ((0.5 - 1.0) + (0.0 - 2.0)) / 2)

    def test_arm_summary_adds_the_spread_and_the_gap_against_it(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0), ("train", 1, "original"): (1.0, 3.0), ("train", 2, "original"): (1.0, 1.5)})
        original = analysis.arm_summary(analysis.stretch_differences(windows))["original"]
        self.assertEqual((original["small"]["mean"], original["small"]["std"]), (1.0, 0.0))
        self.assertAlmostEqual(original["large"]["mean"], 6.5 / 3)
        self.assertAlmostEqual(original["large"]["std"], np.sqrt(0.58333333333333))  # goodput 2, 3, 1.5
        self.assertAlmostEqual(original["mean_difference"], 3.5 / 3)  # gaps 1, 2, 0.5
        self.assertAlmostEqual(original["std_difference"], np.sqrt(0.58333333333333))  # the small limit is constant, so the gaps spread like the large limit
        self.assertAlmostEqual(original["gap_over_within_std"], (3.5 / 3) / (np.sqrt(0.58333333333333) / 2))
        self.assertEqual(original["stretches_large_better"], 3)
        self.assertEqual((original["low"] < original["mean_difference"] < original["high"]), True)  # the t interval is still there

    def test_interaction_reports_its_spread(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0), ("train", 1, "original"): (1.0, 3.0), ("train", 0, "uniform"): (2.0, 2.5),
                              ("train", 1, "uniform"): (2.0, 2.0)})
        both = analysis.interaction(analysis.stretch_differences(windows))  # uniform minus original: 0.5 - 1.0 and 0.0 - 2.0
        self.assertAlmostEqual(both["std"], np.std([-0.5, -2.0], ddof=1))

    def test_flip_is_reported_when_the_better_limit_changes(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0), ("train", 1, "original"): (1.0, 2.0),
                              ("train", 0, "uniform"): (2.0, 1.0), ("train", 1, "uniform"): (2.0, 1.5)})
        lines = analysis.flips(analysis.stretch_differences(windows))
        self.assertIn("flips between arms on average: large under original timing, small under even spacing", lines[0])
        self.assertEqual(len(lines), 3)  # the average and both stretches

    def test_no_flip_message_when_arms_agree(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0), ("train", 0, "uniform"): (1.0, 3.0)})
        self.assertEqual(analysis.flips(analysis.stretch_differences(windows)), [])

    def test_a_stretch_missing_one_limit_is_dropped(self):
        windows = self.frame({("train", 0, "original"): (1.0, 2.0)})
        windows = windows[~((windows["limit"] == "large") & (windows["split"] == "train"))]
        self.assertEqual(len(analysis.stretch_differences(windows)), 0)


if __name__ == "__main__":
    unittest.main()
