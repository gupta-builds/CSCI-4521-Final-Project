"""Tests for the window-length check and its script."""
import subprocess
import sys
import unittest

import numpy as np

import config
from goodput.schedule import window_choice
from goodput.schedule.replay import ScheduledRequest
from support.helpers import random_sessions


def request(send_time):
    return ScheduledRequest("s", "claude", 0, True, send_time, 0, 10, 10, 5)


class CountTests(unittest.TestCase):
    def test_counts_by_hand_and_drain_windows_left_out(self):
        schedule = [request(t) for t in (0.0, 5.0, 29.9, 30.0, 95.0, 125.0, 400.0)]
        counts = window_choice.requests_per_window(schedule, 30.0, span=120.0)  # four windows: 0-30, 30-60, 60-90, 90-120
        self.assertEqual(counts.tolist(), [3, 1, 0, 1])  # the sends at 125 s and 400 s fall after the span

    def test_summary_by_hand(self):
        summary = window_choice.summarize_counts(np.array([0, 2, 4, 6, 8, 10]), 30.0, span=180.0)
        self.assertEqual((summary["mean"], summary["median"]), (5.0, 5.0))
        self.assertAlmostEqual(summary["share_sparse"], 2 / 6)  # fewer than 3: the 0 and the 2
        self.assertAlmostEqual(summary["share_empty"], 1 / 6)
        self.assertAlmostEqual(summary["label_step"], 1 / 30)
        self.assertEqual(summary["windows_per_run"], 10)  # (180 s span + 120 s drain) // 30 s

    def test_expected_windows_for_the_real_span(self):
        self.assertEqual(window_choice.summarize_counts(np.ones(40), 30.0)["windows_per_run"], 44)
        self.assertEqual(window_choice.summarize_counts(np.ones(20), 60.0)["windows_per_run"], 22)


class RuleTests(unittest.TestCase):
    def rows(self, median, sparse):
        return [{"rung": config.WINDOW_RULE_RUNG, "window_seconds": 30.0, "arm": "original", "median": median, "share_sparse": sparse},
                {"rung": config.WINDOW_RULE_RUNG, "window_seconds": 30.0, "arm": "uniform", "median": 0, "share_sparse": 1.0}]  # ignored

    def test_keeps_thirty_seconds_only_when_both_conditions_hold(self):
        self.assertTrue(window_choice.keeps_thirty_seconds(self.rows(8, 0.24)))
        self.assertFalse(window_choice.keeps_thirty_seconds(self.rows(7.9, 0.0)))
        self.assertFalse(window_choice.keeps_thirty_seconds(self.rows(20, 0.25)))  # the share must be below 25 percent, not equal

    def test_a_missing_reference_row_is_an_error_with_a_message(self):
        with self.assertRaisesRegex(ValueError, "no 30-second row"):
            window_choice.keeps_thirty_seconds([])
        rows = self.rows(10, 0.0)
        rows[0]["window_seconds"] = 30.0 + 1e-12  # a computed length is not compared with ==
        self.assertTrue(window_choice.keeps_thirty_seconds(rows))


class CheckWindowsTests(unittest.TestCase):
    def test_one_row_per_rung_length_and_arm(self):
        sessions = random_sessions(400, seed=3)
        rows = window_choice.check_windows(sessions, rungs=(5, 10), lengths=(30.0, 60.0))
        self.assertEqual(len(rows), 2 * 2 * 2)
        self.assertEqual({r["n_sessions"] for r in rows}, {10, 20})  # rung x 1200 / 600
        for row in rows:
            self.assertGreater(row["mean"], 0)
        by_length = {(r["window_seconds"], r["arm"]): r["mean"] for r in rows if r["rung"] == 10}
        self.assertAlmostEqual(by_length[(60.0, "original")], 2 * by_length[(30.0, "original")], places=6)  # same requests, windows twice as long


class ScriptTests(unittest.TestCase):
    def test_script_needs_a_trace_and_says_which_way_the_rule_went(self):
        if not config.RAW_TRACE_PATH.exists():
            self.skipTest("the real trace is not in data/raw")
        done = subprocess.run([sys.executable, str(config.PROJECT_DIR / "scripts" / "window_check.py")], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("result:", done.stdout)


if __name__ == "__main__":
    unittest.main()
