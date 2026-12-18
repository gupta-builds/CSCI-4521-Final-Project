"""Tests for the analysis of the limit effect under each arm."""
import unittest

import numpy as np
import pandas as pd

from goodput.reporting import analysis

try:
    from scipy import stats  # outside the course; reference t values, used only in this test
except ImportError:  # pragma: no cover
    stats = None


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
