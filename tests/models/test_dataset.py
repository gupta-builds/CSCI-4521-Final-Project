"""Tests for the window tables on disk."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import config
from goodput.models import dataset
from goodput.schedule import plan, results
from goodput.schedule.replay import RequestLog
from goodput.schedule.windows import FEATURE_NAMES, Targets


NAN = float("nan")


def log(session, send, finish, ttft=0.1, itl=0.01, n_in=100, n_out=10, ok=True):
    """A RequestLog with schedule fields equal to the send time."""
    return RequestLog(session, send, n_in, n_in // 2, n_out, send, ttft if ok else NAN, itl if ok else NAN, finish, ok)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.targets = Targets(0.5, 0.05)
        self.logs = [log("A", 1.0, 3.0), log("A", 4.0, 12.0), log("B", 15.0, 25.0)]
        self.specs = [s for s in plan.build_manifest(10, span=10.0, rungs=(5,)) if s.kind == "benchmark"]

    def test_run_frame_columns_and_values(self):
        spec = self.specs[0]
        frame = dataset.run_frame(spec, self.logs, self.targets, window_seconds=10.0)
        self.assertEqual(list(frame.columns), dataset.LABEL_COLUMNS + list(FEATURE_NAMES) + ["goodput"])
        self.assertEqual(len(frame), 2)  # 25 s run, 10 s windows
        self.assertEqual(frame["window_index"].tolist(), [0, 1])
        self.assertTrue((frame["split"] == spec.split).all() and (frame["limit"] == spec.limit).all())
        self.assertEqual(frame["token_limit"].iloc[0], config.TOKEN_LIMITS[spec.limit])
        self.assertEqual(frame["goodput"].tolist(), [0.1, 0.1])  # finishes at 3 and 12 are good, 25 is in the dropped window

    def test_split_tables_hold_only_finished_runs_of_that_split(self):
        for spec in self.specs[:3]:
            results.save_logs(results.run_log_path(self.dir, spec.run_id), self.logs)
            results.write_json(results.run_meta_path(self.dir, spec.run_id), {"run_id": spec.run_id, "requests": 1, "failed": 0})
        unfinished = self.specs[3]
        results.save_logs(results.run_log_path(self.dir, unfinished.run_id), self.logs)  # logs but no meta: not finished
        counts = dataset.write_split_tables(self.dir, self.specs, self.targets, window_seconds=10.0)
        self.assertEqual(sum(counts.values()), 6)
        for split in counts:
            table = dataset.read_split(self.dir, split)
            self.assertTrue((table["split"] == split).all())
            self.assertNotIn(unfinished.run_id, set(table["run_id"]))
            self.assertEqual(dataset.features_of(table).shape[1], len(FEATURE_NAMES))
            self.assertEqual(len(dataset.goodput_of(table)), len(table))

    def test_run_state_separates_unfinished_runs_from_runs_with_too_many_failed_requests(self):
        for name, meta, expected in (("a", None, dataset.UNFINISHED), ("b", {"requests": 100, "failed": 2}, dataset.FINISHED),
                                     ("c", {"requests": 100, "failed": 3}, dataset.TOO_MANY_FAILED)):
            with self.subTest(run=name):
                if meta is not None:
                    results.write_json(results.run_meta_path(self.dir, name), meta)
                self.assertEqual(dataset.run_state(self.dir, name), expected)

    def test_a_meta_file_without_its_counts_cannot_be_trusted(self):
        for name, meta in (("no_counts", {"run_id": "x"}), ("no_failed", {"requests": 100}), ("no_requests", {"failed": 0})):
            with self.subTest(meta=name):
                results.write_json(results.run_meta_path(self.dir, name), meta)
                with self.assertRaisesRegex(ValueError, "requests and failed counts"):
                    dataset.run_state(self.dir, name)

    def test_a_run_shorter_than_one_window_leaves_its_split_without_a_table(self):
        spec = self.specs[0]
        results.save_logs(results.run_log_path(self.dir, spec.run_id), [log("A", 1.0, 3.0)])
        results.write_json(results.run_meta_path(self.dir, spec.run_id), {"requests": 1, "failed": 0})
        stale = dataset.windows_path(self.dir, spec.split)
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("from an earlier build\n")
        self.assertEqual(dataset.write_split_tables(self.dir, [spec], self.targets, window_seconds=10.0), {})
        self.assertFalse(stale.exists())

    def test_log_round_trip_keeps_nan_and_flags(self):
        logs = [log("A", 1.0, 3.0), log("B", 2.0, 4.0, ok=False)]
        results.save_logs(self.dir / "x.csv", logs)
        back = results.load_logs(self.dir / "x.csv")
        self.assertEqual([entry.ok for entry in back], [True, False])
        self.assertTrue(np.isnan(back[1].first_token_latency))
        self.assertEqual((back[0].session_id, back[0].input_tokens, back[0].finish_time), ("A", 100, 3.0))

    def test_json_is_written_whole_or_not_at_all(self):
        results.write_json(self.dir / "a" / "b.json", {"x": 1})
        self.assertEqual(results.read_json(self.dir / "a" / "b.json"), {"x": 1})
        self.assertEqual([p.name for p in (self.dir / "a").iterdir()], ["b.json"])  # no temporary file left behind

    def test_run_is_finished_follows_the_meta_file(self):
        self.assertFalse(results.run_is_finished(self.dir, "r1"))
        results.write_json(results.run_meta_path(self.dir, "r1"), {})
        self.assertTrue(results.run_is_finished(self.dir, "r1"))


if __name__ == "__main__":
    unittest.main()
