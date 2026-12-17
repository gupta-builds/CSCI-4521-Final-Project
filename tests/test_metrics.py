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


class BootstrapDefaultsTests(unittest.TestCase):
    def test_defaults_come_from_config(self):
        self.assertEqual(config.BOOTSTRAP_RESAMPLES, 2000)
        self.assertEqual(config.CONFIDENCE_LEVEL, 0.95)


if __name__ == "__main__":
    unittest.main()
