"""Tests for goodput.windows: hand-computed windows, a brute-force cross-check, targets and scaling."""
import dataclasses
import unittest

import numpy as np
from sklearn.preprocessing import StandardScaler  # reference implementation for the scaler check only

import config
from goodput import windows
from goodput.replay import RequestLog

NAN = float("nan")
FEATURE = {name: i for i, name in enumerate(windows.FEATURE_NAMES)}


def log(session, send, finish, ttft=0.1, itl=0.01, n_in=100, n_out=10, ok=True, new=None):
    """A RequestLog; new prompt tokens default to half the prompt."""
    return RequestLog(session, send, n_in, n_in // 2 if new is None else new, n_out, send, ttft if ok else NAN, itl if ok else NAN, finish, ok)


def hand_logs():
    """Six requests whose windows (10 s) were worked out by hand; targets are 0.5 s and 0.05 s."""
    return [
        log("X", 1.0, 3.0, n_in=100, n_out=10),  # good, finishes in window 0
        log("X", 4.0, 7.0, ttft=2.0, n_in=200, n_out=20),  # misses the first-token target
        log("Y", 6.0, 12.0, ttft=0.2, itl=0.02, n_in=300, n_out=30),  # good, finishes in window 1
        log("Y", 8.0, 9.0, n_in=400, n_out=40, ok=False),  # failed
        log("Z", 15.0, 25.0, n_in=400, n_out=40),  # finishes in the dropped partial window
        log("Z", 15.5, 18.0, ttft=0.3, itl=0.04, n_in=500, n_out=50),  # good; itl is inside the target
    ]


TARGETS = windows.Targets(first_token=0.5, inter_token=0.05)


class HandComputedWindowTests(unittest.TestCase):
    def setUp(self):
        self.table = windows.make_windows(hand_logs(), token_limit=2048, targets=TARGETS, replay_run=7, window_seconds=10.0)

    def test_only_full_windows_are_kept(self):
        self.assertEqual(self.table.n_windows, 2)  # run lasts 25 s: two full windows, the last 5 s are dropped
        self.assertEqual(self.table.features.shape, (2, len(windows.FEATURE_NAMES)))

    def test_there_are_fourteen_named_features(self):
        self.assertEqual(len(windows.FEATURE_NAMES), 14)
        self.assertEqual(len(set(windows.FEATURE_NAMES)), 14)

    def test_goodput_labels(self):
        np.testing.assert_allclose(self.table.goodput, [0.1, 0.2])  # window 0: one good finish; window 1: two

    def test_window_zero_features(self):
        f = self.table.features[0]  # sends at 1, 4, 6, 8 with new tokens 50, 100, 150, 200
        self.assertEqual(f[FEATURE["request_count"]], 4)
        self.assertAlmostEqual(f[FEATURE["mean_arrival_gap"]], 7 / 3)
        self.assertEqual(f[FEATURE["max_arrival_gap"]], 3.0)
        self.assertEqual(f[FEATURE["peak_rate"]], 1.0)  # never two sends in one second
        self.assertEqual(f[FEATURE["mean_new_tokens"]], 125.0)
        self.assertEqual(f[FEATURE["max_new_tokens"]], 200.0)
        self.assertEqual(f[FEATURE["total_new_tokens"]], 500.0)
        self.assertEqual(f[FEATURE["mean_input_tokens"]], 250.0)
        self.assertEqual(f[FEATURE["mean_output_tokens"]], 25.0)
        self.assertEqual(f[FEATURE["max_output_tokens"]], 40.0)
        self.assertEqual(f[FEATURE["active_sessions"]], 2)  # X and Y
        self.assertEqual(f[FEATURE["prev_total_new_tokens"]], 0.0)  # first window
        self.assertEqual(f[FEATURE["token_limit"]], 2048)
        self.assertAlmostEqual(f[FEATURE["total_new_tokens_over_limit"]], 500 / 2048)

    def test_window_one_features(self):
        f = self.table.features[1]  # sends at 15.0 and 15.5
        self.assertEqual(f[FEATURE["request_count"]], 2)
        self.assertEqual(f[FEATURE["mean_arrival_gap"]], 0.5)
        self.assertEqual(f[FEATURE["peak_rate"]], 2.0)  # both sends share a one-second bin
        self.assertEqual(f[FEATURE["mean_new_tokens"]], 225.0)
        self.assertEqual(f[FEATURE["total_new_tokens"]], 450.0)
        self.assertEqual(f[FEATURE["mean_input_tokens"]], 450.0)
        self.assertEqual(f[FEATURE["active_sessions"]], 1)  # only Z; Y finished sending at 8, so it does not surround the window start
        self.assertEqual(f[FEATURE["prev_total_new_tokens"]], 500.0)
        self.assertAlmostEqual(f[FEATURE["total_new_tokens_over_limit"]], 450 / 2048)

    def test_replay_run_and_window_index_are_recorded(self):
        self.assertEqual(self.table.replay_run.tolist(), [7, 7])
        self.assertEqual(self.table.window_index.tolist(), [0, 1])

    def test_total_goodput_matches_brute_force_count(self):
        logs = hand_logs()
        brute = sum(1 for l in logs if l.ok and l.first_token_latency <= 0.5 and l.mean_inter_token_latency <= 0.05 and l.finish_time < 20.0)
        self.assertEqual(brute, 3)
        self.assertAlmostEqual(self.table.goodput.sum() * 10.0, brute)

    def test_goodput_function_over_any_interval(self):
        logs = hand_logs()
        self.assertAlmostEqual(windows.goodput(logs, TARGETS, 0.0, 10.0), 0.1)
        self.assertAlmostEqual(windows.goodput(logs, TARGETS, 0.0, 30.0), 4 / 30.0)  # the finish at 25 counts here


class LeakageTests(unittest.TestCase):
    """Features may use the schedule and the limit only: shuffling anything measured must not change them."""

    def test_permuting_finish_times_leaves_every_feature_unchanged(self):
        logs = hand_logs()
        order = [0, 1, 2, 4, 3, 5]  # swaps the finish times of the failed request and the one that finishes last
        shuffled = [dataclasses.replace(l, finish_time=logs[j].finish_time) for l, j in zip(logs, order)]
        before = windows.make_windows(logs, 2048, TARGETS, window_seconds=10.0)
        after = windows.make_windows(shuffled, 2048, TARGETS, window_seconds=10.0)
        self.assertEqual(before.n_windows, after.n_windows)  # the longest finish is still there
        np.testing.assert_array_equal(before.features, after.features)
        self.assertFalse(np.array_equal(before.goodput, after.goodput))  # the labels do move, so the shuffle was real

    def test_changing_latencies_and_outcomes_leaves_every_feature_unchanged(self):
        logs = hand_logs()
        worse = [dataclasses.replace(l, first_token_latency=99.0, mean_inter_token_latency=9.0, ok=False, send_time=l.send_time + 3.0) for l in logs]
        np.testing.assert_array_equal(windows.make_windows(logs, 2048, TARGETS, window_seconds=10.0).features,
                                      windows.make_windows(worse, 2048, TARGETS, window_seconds=10.0).features)

    def test_only_schedule_fields_are_read_by_the_feature_code(self):
        import inspect
        source = inspect.getsource(windows.window_features)
        for measured in ("finish_time", "first_token_latency", "mean_inter_token_latency", ".ok", "send_time"):
            self.assertNotIn(measured, source)


class EdgeCaseTests(unittest.TestCase):
    def test_empty_window_inside_a_long_request(self):
        table = windows.make_windows([log("A", 0.5, 35.0)], token_limit=8192, targets=TARGETS, window_seconds=10.0)
        self.assertEqual(table.n_windows, 3)
        middle = table.features[1]
        self.assertEqual(middle[FEATURE["request_count"]], 0)
        self.assertEqual(middle[FEATURE["mean_arrival_gap"]], 10.0)  # no gap seen: the whole window
        self.assertEqual(middle[FEATURE["max_new_tokens"]], 0.0)
        self.assertEqual(middle[FEATURE["active_sessions"]], 0)  # one send at 0.5 only, so nothing surrounds the window start
        self.assertEqual(middle[FEATURE["peak_rate"]], 0.0)
        self.assertEqual(middle[FEATURE["prev_total_new_tokens"]], 50.0)  # the first window held the one request
        self.assertEqual(middle[FEATURE["token_limit"]], 8192)
        self.assertEqual(table.goodput.tolist(), [0.0, 0.0, 0.0])  # it finishes at 35, in the dropped part

    def test_run_shorter_than_one_window_gives_no_windows(self):
        table = windows.make_windows([log("A", 0.0, 5.0)], token_limit=2048, targets=TARGETS)
        self.assertEqual(table.n_windows, 0)
        self.assertEqual(table.features.shape, (0, len(windows.FEATURE_NAMES)))

    def test_no_logs(self):
        self.assertEqual(windows.make_windows([], 2048, TARGETS).n_windows, 0)

    def test_default_window_is_thirty_seconds(self):
        table = windows.make_windows([log("A", 0.0, 125.0)], token_limit=2048, targets=TARGETS)
        self.assertEqual(table.n_windows, 4)
        self.assertEqual(config.WINDOW_SECONDS, 30.0)

    def test_session_surrounding_the_window_start_is_active(self):
        logs = [log("A", 1.0, 2.0), log("A", 25.0, 26.0), log("B", 12.0, 13.0), log("C", 29.0, 40.0)]  # A sends at 1 and 25: active in window 1 (10 to 20) without a send there
        table = windows.make_windows(logs, 2048, TARGETS, window_seconds=10.0)
        self.assertEqual(table.features[1][FEATURE["active_sessions"]], 2)  # A surrounds the start, B sends

    def test_failed_requests_never_count_as_good(self):
        table = windows.make_windows([log("A", 0.0, 5.0, ok=False), log("A", 1.0, 11.0, ok=False)], 2048, TARGETS, window_seconds=10.0)
        self.assertEqual(table.goodput.tolist(), [0.0])

    def test_concatenate_keeps_run_ids(self):
        a = windows.make_windows(hand_logs(), 2048, TARGETS, replay_run=0, window_seconds=10.0)
        b = windows.make_windows(hand_logs(), 8192, TARGETS, replay_run=1, window_seconds=10.0)
        both = windows.concatenate_windows([a, b])
        self.assertEqual(both.n_windows, 4)
        self.assertEqual(both.replay_run.tolist(), [0, 0, 1, 1])
        self.assertEqual(both.features[:, FEATURE["token_limit"]].tolist(), [2048, 2048, 8192, 8192])
        self.assertEqual(both.window_index.tolist(), [0, 1, 0, 1])
        self.assertEqual(windows.concatenate_windows([]).n_windows, 0)


class LatencyTargetTests(unittest.TestCase):
    def test_percentile_of_completed_requests_only(self):
        values = [i / 10 for i in range(1, 11)]  # 0.1 ... 1.0
        logs = [log("A", float(i), float(i) + 1, ttft=v, itl=v / 10) for i, v in enumerate(values)] + [log("A", 20.0, 21.0, ok=False)]
        targets = windows.latency_targets(logs, percentile=90)
        self.assertAlmostEqual(targets.first_token, 0.91)  # by hand: 0.9 + 0.1 * (8.1 - 8)
        self.assertAlmostEqual(targets.inter_token, 0.091)
        self.assertAlmostEqual(targets.first_token, float(np.percentile(values, 90)))

    def test_default_rule_is_the_90th_percentile(self):
        self.assertEqual(config.TARGET_PERCENTILE, 90.0)
        logs = [log("A", float(i), float(i) + 1, ttft=float(i)) for i in range(11)]
        self.assertAlmostEqual(windows.latency_targets(logs).first_token, 9.0)

    def test_no_completed_requests_raises(self):
        with self.assertRaises(ValueError):
            windows.latency_targets([log("A", 0.0, 1.0, ok=False)])

    def test_targets_that_a_pilot_meets_at_ninety_percent(self):
        rng = np.random.default_rng(0)
        logs = [log("A", float(i), float(i) + 1, ttft=float(t), itl=float(t) / 5) for i, t in enumerate(rng.exponential(1.0, 1000))]
        targets = windows.latency_targets(logs)
        met = windows.good_requests(logs, targets).mean()
        self.assertGreaterEqual(met, 0.89)  # ttft and itl are perfectly correlated here, so about 90 percent pass both
        self.assertLessEqual(met, 0.91)


class StandardizerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.train = rng.normal(5.0, 3.0, size=(200, 4))
        self.test = rng.normal(9.0, 1.0, size=(50, 4))

    def test_matches_sklearn_reference(self):
        reference = StandardScaler().fit(self.train)
        scaler = windows.Standardizer().fit(self.train)
        np.testing.assert_allclose(scaler.transform(self.test), reference.transform(self.test), atol=1e-12)

    def test_training_data_has_zero_mean_and_unit_variance(self):
        scaled = windows.Standardizer().fit_transform(self.train)
        np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.std(axis=0), 1.0, atol=1e-12)

    def test_test_data_does_not_change_the_statistics(self):
        scaler = windows.Standardizer().fit(self.train)
        mean_before = scaler.mean.copy()
        scaler.transform(self.test)
        self.assertTrue(np.array_equal(scaler.mean, mean_before))
        self.assertFalse(np.allclose(windows.Standardizer().fit_transform(self.test).mean(axis=0), scaler.transform(self.test).mean(axis=0)))

    def test_constant_column_stays_finite(self):
        data = np.column_stack([self.train[:, 0], np.full(200, 2048.0)])
        scaled = windows.Standardizer().fit_transform(data)
        self.assertTrue(np.all(np.isfinite(scaled)))
        self.assertTrue(np.all(scaled[:, 1] == 0.0))

    def test_inverse_transform_undoes_transform(self):
        scaler = windows.Standardizer().fit(self.train)
        np.testing.assert_allclose(scaler.inverse_transform(scaler.transform(self.test)), self.test, atol=1e-10)

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            windows.Standardizer().transform(self.test)


if __name__ == "__main__":
    unittest.main()
