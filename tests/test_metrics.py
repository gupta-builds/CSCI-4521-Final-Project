"""Tests for goodput.metrics: MAE against a reference, the baseline, and the bootstrap defaults."""
import unittest

import numpy as np
from sklearn.metrics import mean_absolute_error as sklearn_mae  # reference implementation, used only in this test

import config
from goodput import metrics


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
    """the course method (homework 3 question 4): per-run scores, their mean and spread, and the gap against the spread"""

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


class ExtensionLabelTests(unittest.TestCase):
    def test_the_block_bootstrap_is_labelled_as_beyond_the_course(self):
        for function in (metrics.block_bootstrap, metrics.block_mae_interval, metrics.block_gain_interval):
            self.assertIn("extension, not in the course", function.__doc__)
        self.assertIn("isl 3.3.3", metrics.block_bootstrap.__doc__)


class BootstrapDefaultsTests(unittest.TestCase):
    def test_defaults_come_from_config(self):
        self.assertEqual(config.BOOTSTRAP_RESAMPLES, 2000)
        self.assertEqual(config.CONFIDENCE_LEVEL, 0.95)


if __name__ == "__main__":
    unittest.main()
