"""Tests for scripts/export_requests.py: columns, send times against a hand computation, windows, splits and the written files."""
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import config
from goodput import plan, replay, runs, windows
from goodput.replay import RequestLog
from helpers import make_session, random_sessions

sys.path.insert(0, str(config.PROJECT_DIR / "scripts"))
import export_requests  # noqa: E402  (importable because the script only runs main() under __main__)


HALF_MS = 0.0005 + 1e-9  # the most a time can move when it is rounded to whole milliseconds


def hand_times(block, span, arm):
    """send time of every call of a block in one arm, computed from the session fields without build_schedule"""
    arms = runs.make_arms(block, span)
    sessions = arms[arm]
    origin = min(s.start for s in sessions)
    return {(s.session_id, k): float(s.start - origin + s.offsets[k]) for s in sessions for k in range(s.n_calls)}


class RequestTableTests(unittest.TestCase):
    def setUp(self):
        self.block = random_sessions(30, seed=3)
        self.table = export_requests.request_table(self.block, config.SPAN_SECONDS, "train", "train-s0", True)

    def test_columns_and_order(self):
        self.assertEqual(list(self.table.columns), export_requests.COLUMNS)
        self.assertEqual(export_requests.COLUMNS[:6], ["session_id", "request_id", "real_s", "smooth_s", "input_tokens", "output_tokens"])

    def test_one_row_per_call_and_the_key_is_unique(self):
        self.assertEqual(len(self.table), sum(s.n_calls for s in self.block))
        self.assertFalse(self.table.duplicated(["session_id", "request_id"]).any())

    def test_send_times_match_a_hand_computation_in_both_arms(self):
        real = hand_times(self.block, config.SPAN_SECONDS, "original")
        smooth = hand_times(self.block, config.SPAN_SECONDS, "uniform")
        for row in self.table.itertuples():
            key = (row.session_id, row.request_id)
            self.assertAlmostEqual(row.real_s, real[key], delta=HALF_MS)  # the written time is the exact one rounded to the millisecond
            self.assertAlmostEqual(row.smooth_s, smooth[key], delta=HALF_MS)

    def test_rows_are_in_real_send_order(self):
        self.assertTrue((np.diff(self.table["real_s"].to_numpy()) >= 0).all())

    def test_input_is_prefix_plus_new_and_nothing_is_missing(self):
        self.assertTrue((self.table["input_tokens"] == self.table["prefix_tokens"] + self.table["new_tokens"]).all())
        self.assertFalse(self.table.isna().any().any())

    def test_windows_are_the_floor_of_time_over_window_length(self):
        for row in self.table.itertuples():
            self.assertEqual(row.window_real, math.floor(row.real_s / config.WINDOW_SECONDS))
            self.assertEqual(row.window_smooth, math.floor(row.smooth_s / config.WINDOW_SECONDS))

    def test_without_a_uniform_arm_smooth_columns_are_empty(self):
        table = export_requests.request_table(self.block, config.SPAN_SECONDS, "test", "test-s0", False)
        self.assertTrue(table["smooth_s"].isna().all())
        self.assertTrue(table["window_smooth"].isna().all())
        self.assertFalse(table.drop(columns=["smooth_s", "window_smooth"]).isna().any().any())

    def test_times_are_whole_milliseconds(self):
        for col in ("real_s", "smooth_s"):
            values = self.table[col].to_numpy()
            self.assertTrue((values == np.round(values, 3)).all())

    def test_window_ids_come_from_the_exact_time_not_the_rounded_one(self):
        block = [make_session("edge", 1.7e9, [0.0, 29.9996, 30.0004, 59.9994])]  # 29.9996 is written as 30.0 but is still in window 0
        table = export_requests.request_table(block, config.SPAN_SECONDS, "train", "train-s0", True)
        self.assertEqual(table["real_s"].tolist(), [0.0, 30.0, 30.0, 59.999])
        self.assertEqual(table["window_real"].tolist(), [0, 0, 1, 1])

    def test_window_ids_agree_with_the_windows_code_on_every_request(self):
        block = random_sessions(30, seed=3) + [make_session("edge", 1.7e9, [0.0, 29.9996, 30.0004, 59.9994])]
        table = export_requests.request_table(block, config.SPAN_SECONDS, "train", "train-s0", True)
        for arm, column, window_column in (("original", "real_s", "window_real"), ("uniform", "smooth_s", "window_smooth")):
            logs = [RequestLog(r.session_id, r.send_time, r.input_tokens, r.new_tokens, r.output_tokens, 0.0, 0.1, 0.01, 1.0, True)
                    for r in replay.build_schedule(runs.make_arms(block, config.SPAN_SECONDS)[arm])]
            n_windows = int(max(log.scheduled_time for log in logs) // config.WINDOW_SECONDS) + 1
            features = windows.window_features(logs, config.TOKEN_LIMITS["small"], n_windows)
            counts = table[window_column].value_counts()
            for k in range(n_windows):
                self.assertEqual(int(features[k, windows.FEATURE_NAMES.index("request_count")]), int(counts.get(k, 0)), (arm, k))

    def test_round_time_removes_epoch_subtraction_noise(self):
        self.assertEqual(export_requests.round_time(3.4679999351501465), 3.468)
        self.assertEqual(export_requests.round_time(19.630555152893066), 19.631)

    def test_window_boundaries(self):
        self.assertEqual(export_requests.window_id(0.0), 0)
        self.assertEqual(export_requests.window_id(29.999), 0)
        self.assertEqual(export_requests.window_id(30.0), 1)
        self.assertEqual(export_requests.window_id(1319.9), 43)
        self.assertEqual(export_requests.window_id(1320.0), 44)


class CountLateTests(unittest.TestCase):
    def test_counts_rows_at_or_past_the_end_of_window_43(self):
        table = pd.DataFrame({"real_s": [0.0, 1319.9, 1320.0, 1500.0], "smooth_s": [np.nan, 1320.0, 10.0, 2000.0]})
        self.assertEqual(export_requests.count_late(table), (2, 2))


class SplitTableTests(unittest.TestCase):
    def setUp(self):
        self.sessions = random_sessions(1000, seed=1)
        self.table = export_requests.split_table(self.sessions)

    def test_every_session_appears_once(self):
        self.assertEqual(len(self.table), 1000)
        self.assertEqual(set(self.table["session_id"]), {s.session_id for s in self.sessions})
        self.assertFalse(self.table["session_id"].duplicated().any())

    def test_split_sizes_and_the_pilot_block_comes_from_train(self):
        counts = self.table["split"].value_counts().to_dict()
        self.assertEqual(counts, {"train": 700 - max(config.PILOT_RUNGS), "pilot": max(config.PILOT_RUNGS), "validation": 150, "test": 150})

    def test_n_requests_is_the_number_of_calls(self):
        calls = {s.session_id: s.n_calls for s in self.sessions}
        self.assertTrue(all(calls[row.session_id] == row.n_requests for row in self.table.itertuples()))


class PilotTableTests(unittest.TestCase):
    def test_one_block_per_rung_with_its_run_id(self):
        block = random_sessions(40, seed=5)
        table = export_requests.pilot_table(block, (10, 20))
        self.assertEqual(sorted(table["run_id"].unique()), ["pilot-r10", "pilot-r20"])
        for rung in (10, 20):
            part = table[table["rung"] == rung]
            self.assertEqual(part["session_id"].nunique(), rung)
            self.assertEqual(len(part), sum(s.n_calls for s in block[:rung]))
            self.assertFalse(part.duplicated(["session_id", "request_id"]).any())
        self.assertTrue(table["smooth_s"].isna().all())
        self.assertEqual(set(table["split"]), {"pilot"})


class BenchmarkTableTests(unittest.TestCase):
    def setUp(self):
        self.sessions = random_sessions(1000, seed=1)
        self.stretches = plan.plan_stretches(self.sessions, 40)
        self.table = export_requests.benchmark_table(self.stretches, 40, config.SPAN_SECONDS)

    def test_run_ids_cover_every_stretch(self):
        expected = {"{}-s{}".format(name, k) for name, (n, _, _) in plan.SPLIT_PLAN.items() for k in range(n)}
        self.assertEqual(set(self.table["run_id"]), expected)
        self.assertEqual(set(self.table["n_sessions"]), {40})

    def test_key_is_unique_within_a_run_and_every_stretch_has_40_sessions(self):
        self.assertFalse(self.table.duplicated(["run_id", "session_id", "request_id"]).any())
        self.assertTrue((self.table.groupby("run_id")["session_id"].nunique() == 40).all())

    def test_test_split_has_no_uniform_arm_and_the_others_do(self):
        has_smooth = self.table.groupby("split")["smooth_s"].apply(lambda s: s.notna().all()).to_dict()
        self.assertEqual(has_smooth, {"train": True, "validation": True, "test": False})
        self.assertTrue(self.table[self.table["split"] == "test"]["window_smooth"].isna().all())

    def test_no_session_is_in_two_splits(self):
        owner = self.table.groupby("session_id")["split"].nunique()
        self.assertTrue((owner == 1).all())

    def test_send_times_match_the_plan_helper_for_one_stretch(self):
        spec = plan.RunSpec("train-s1-original-small", 0, "A", "benchmark", "train", 1, "original", "small", 40, config.SPAN_SECONDS, 22.0)
        sessions = plan.spec_sessions(spec, self.stretches)
        want = {(s.session_id, k): float(s.start - min(t.start for t in sessions) + s.offsets[k]) for s in sessions for k in range(s.n_calls)}
        part = self.table[self.table["run_id"] == "train-s1"]
        self.assertEqual(len(part), len(want))
        for row in part.itertuples():
            self.assertAlmostEqual(row.real_s, want[(row.session_id, row.request_id)], delta=HALF_MS)

    def test_uniform_session_starts_are_evenly_spaced(self):
        part = self.table[(self.table["run_id"] == "validation-s0") & (self.table["request_id"] == 0)].sort_values("smooth_s")
        gaps = np.diff(part["smooth_s"].to_numpy())
        self.assertTrue(np.allclose(gaps, config.SPAN_SECONDS / 39, rtol=0, atol=2 * HALF_MS))  # each start moved by at most half a millisecond


class ExportAllTests(unittest.TestCase):
    def test_files_written_with_the_asked_columns_and_nothing_else(self):
        sessions = random_sessions(1000, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            made = export_requests.export_all(sessions, Path(tmp), rungs=(10, 20), sample_rows=50)
            names = sorted(p.name for p in Path(tmp).iterdir())
            self.assertEqual(names, ["benchmark_requests_n20.csv", "benchmark_requests_n40.csv", "pilot_requests.csv",
                                     "sample_requests.csv", "session_splits.csv"])
            self.assertEqual([name for name, _ in made], ["session_splits.csv", "pilot_requests.csv", "benchmark_requests_n20.csv",
                                                          "benchmark_requests_n40.csv", "sample_requests.csv"])
            sample = pd.read_csv(Path(tmp) / "sample_requests.csv")
            self.assertEqual(list(sample.columns), export_requests.COLUMNS + ["n_sessions"])
            self.assertLessEqual(len(sample), 50)
            self.assertGreater(len(sample), 30)  # about the asked number of rows
            self.assertEqual(set(sample["run_id"]), {"train-s0"})
            whole = pd.read_csv(Path(tmp) / "benchmark_requests_n20.csv")
            whole = whole[whole["run_id"] == "train-s0"].groupby("session_id").size()
            self.assertTrue((sample.groupby("session_id").size() == whole[sample["session_id"].unique()]).all())  # no session is cut
            pilot = pd.read_csv(Path(tmp) / "pilot_requests.csv")
            self.assertEqual(list(pilot.columns), export_requests.COLUMNS + ["rung"])
            splits = pd.read_csv(Path(tmp) / "session_splits.csv")
            self.assertEqual(list(splits.columns), ["session_id", "split", "n_requests"])

    def test_csv_round_trip_keeps_times_and_leaves_smooth_empty_for_test(self):
        sessions = random_sessions(1000, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            export_requests.export_all(sessions, Path(tmp), rungs=(10, 20))
            back = pd.read_csv(Path(tmp) / "benchmark_requests_n20.csv")
            self.assertTrue(back[back["split"] == "test"]["smooth_s"].isna().all())
            self.assertTrue(back[back["split"] == "train"]["smooth_s"].notna().all())
            self.assertFalse(back.drop(columns=["smooth_s", "window_smooth"]).isna().any().any())
            raw = (Path(tmp) / "benchmark_requests_n20.csv").read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertIsNone(re.search(rb"\.\d{4,}", raw))  # no time (or anything else) carries more than 3 decimals

    def test_sizes_that_do_not_fit_are_skipped(self):
        sessions = random_sessions(1000, seed=1)  # largest N is 50 (150 test sessions / 3 stretches)
        with tempfile.TemporaryDirectory() as tmp:
            export_requests.export_all(sessions, Path(tmp), rungs=(10, 20, 30))
            self.assertFalse((Path(tmp) / "benchmark_requests_n60.csv").exists())
            self.assertTrue((Path(tmp) / "benchmark_requests_n40.csv").exists())


class OneSessionTests(unittest.TestCase):
    def test_a_single_session_block_has_zero_start_and_equal_arms(self):
        block = [make_session("only", 1.7e9, [0.0, 5.0, 12.0])]
        table = export_requests.request_table(block, config.SPAN_SECONDS, "train", "train-s0", True)
        self.assertEqual(table["real_s"].tolist(), [0.0, 5.0, 12.0])
        self.assertEqual(table["smooth_s"].tolist(), [0.0, 5.0, 12.0])


if __name__ == "__main__":
    unittest.main()
