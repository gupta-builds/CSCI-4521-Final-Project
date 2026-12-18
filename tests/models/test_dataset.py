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


def row(limit, rung, failed=0.0, p90=10.0, hit=None, kv=None):
    """A pilot summary row with the fields the rule reads."""
    return {"limit": limit, "rung": rung, "requests": 100, "failed_fraction": failed, "first_token_p50": 1.0, "first_token_p90": p90,
            "inter_token_p50": 0.01, "inter_token_p90": 0.02, "throughput": 1.0, "prefix_hit_rate": hit, "kv_usage_max": kv}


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
            results.write_json(results.run_meta_path(self.dir, spec.run_id), {"run_id": spec.run_id})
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

    def test_log_round_trip_keeps_nan_and_flags(self):
        logs = [log("A", 1.0, 3.0), log("B", 2.0, 4.0, ok=False)]
        results.save_logs(self.dir / "x.csv", logs)
        back = results.load_logs(self.dir / "x.csv")
        self.assertEqual([l.ok for l in back], [True, False])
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
