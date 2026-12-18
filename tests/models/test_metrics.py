"""Tests for the metrics: MAE, the baseline, the per-run method, the block bootstrap and the decision scores."""
import unittest

import numpy as np
from sklearn.metrics import mean_absolute_error as sklearn_mae  # reference implementation, used only in this test
import pandas as pd

from goodput.models import metrics


class MaeTests(unittest.TestCase):
    def test_hand_computed(self):
        self.assertEqual(metrics.mean_absolute_error([1.0, 2.0, 3.0], [2.0, 2.0, 5.0]), 1.0)  # (1 + 0 + 2) / 3

    def test_matches_sklearn(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=500), rng.normal(size=500)
        self.assertAlmostEqual(metrics.mean_absolute_error(a, b), sklearn_mae(a, b), places=12)

    def test_perfect_prediction_is_zero(self):
        self.assertEqual(metrics.mean_absolute_error([0.1, 0.2], [0.1, 0.2]), 0.0)

    def test_shape_mismatch_and_empty_raise(self):
        with self.assertRaises(ValueError):
            metrics.mean_absolute_error([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            metrics.mean_absolute_error([], [])


class BaselineTests(unittest.TestCase):
    def test_predicts_training_mean_everywhere(self):
        baseline = metrics.mean_baseline(np.array([0.0, 1.0, 2.0, 5.0]), 3)
        self.assertEqual(baseline.tolist(), [2.0, 2.0, 2.0])

    def test_baseline_mae_is_mean_absolute_deviation(self):
        train = np.array([1.0, 2.0, 3.0, 4.0])
        test = np.array([2.0, 4.0])
        self.assertEqual(metrics.mean_absolute_error(test, metrics.mean_baseline(train, 2)), 0.5 * (0.5 + 1.5))  # mean is 2.5


class RunSignificanceTests(unittest.TestCase):
    """the per-run method: scores per run, their mean and spread, and the gap against the spread"""

    def test_run_summary_by_hand(self):
        summary = metrics.run_summary([1.0, 2.0, 3.0])
        self.assertEqual((summary["n_runs"], summary["mean"], summary["std"]), (3, 2.0, 1.0))  # std with n - 1
        self.assertTrue(np.isnan(metrics.run_summary([4.0])["std"]))  # one run has no spread

    def test_paired_gap_by_hand(self):
        a, b = [1.0, 2.0, 3.0], [0.5, 1.5, 3.5]  # gaps 0.5, 0.5, -0.5
        gap = metrics.paired_gap(a, b)
        self.assertEqual(gap["n_runs"], 3)
        self.assertAlmostEqual(gap["mean_gap"], 1.0 / 6.0)
        self.assertAlmostEqual(gap["std_gap"], np.sqrt(1.0 / 3.0))  # deviations 1/3, 1/3, -2/3
        within = (1.0 + np.sqrt(7.0 / 3.0)) / 2.0  # std of a is 1, std of b is sqrt(7/3)
        self.assertAlmostEqual(gap["gap_over_within_std"], (1.0 / 6.0) / within)
        self.assertEqual(gap["runs_a_above_b"], 2)

    def test_the_gap_changes_sign_when_the_models_swap(self):
        gap, swapped = metrics.paired_gap([1.0, 2.0, 4.0], [2.0, 2.5, 3.0]), metrics.paired_gap([2.0, 2.5, 3.0], [1.0, 2.0, 4.0])
        self.assertAlmostEqual(gap["mean_gap"], -swapped["mean_gap"])
        self.assertAlmostEqual(gap["std_gap"], swapped["std_gap"])

    def test_undefined_cases_are_nan_and_bad_input_raises(self):
        one = metrics.paired_gap([1.0], [2.0])
        self.assertEqual(one["mean_gap"], -1.0)
        self.assertTrue(np.isnan(one["gap_over_within_std"]) and np.isnan(one["std_gap"]))
        self.assertTrue(np.isnan(metrics.paired_gap([1.0, 1.0], [2.0, 2.0])["gap_over_within_std"]))  # no spread inside either model
        with self.assertRaises(ValueError):
            metrics.paired_gap([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            metrics.paired_gap([], [])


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


if __name__ == "__main__":
    unittest.main()
