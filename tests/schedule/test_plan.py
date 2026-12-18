"""Tests for the manifest of runs and the planned stretches."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import config
from goodput.schedule import plan
from goodput.schedule.replay import RequestLog
from support.helpers import random_sessions


NAN = float("nan")


def log(session, send, finish, ttft=0.1, itl=0.01, n_in=100, n_out=10, ok=True):
    """A RequestLog with schedule fields equal to the send time."""
    return RequestLog(session, send, n_in, n_in // 2, n_out, send, ttft if ok else NAN, itl if ok else NAN, finish, ok)


def row(limit, rung, failed=0.0, p90=10.0, hit=None, kv=None):
    """A pilot summary row with the fields the rule reads."""
    return {"limit": limit, "rung": rung, "requests": 100, "failed_fraction": failed, "first_token_p50": 1.0, "first_token_p90": p90,
            "inter_token_p50": 0.01, "inter_token_p90": 0.02, "throughput": 1.0, "prefix_hit_rate": hit, "kv_usage_max": kv}


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = plan.build_manifest(240)

    def test_counts_by_tier_and_kind(self):
        self.assertEqual(len(self.manifest), 30)
        tier = lambda t, kind=None: [s for s in self.manifest if s.tier == t and (kind is None or s.kind == kind)]
        self.assertEqual((len(tier("A")), len(tier("A", "pilot")), len(tier("B"))), (24, 8, 6))
        self.assertEqual(len([s for s in self.manifest if s.split == "train" and s.kind == "benchmark"]), 12)  # 3 stretches x 2 arms x 2 limits
        self.assertEqual(len([s for s in self.manifest if s.split == "validation"]), 4)
        self.assertEqual(len([s for s in self.manifest if s.split == "test"]), 6)  # 3 stretches x original arm x 2 limits

    def test_tier_b_is_the_third_train_and_third_test_stretch(self):
        self.assertEqual({(s.split, s.stretch) for s in self.manifest if s.tier == "B"}, {("train", 2), ("test", 2)})

    def test_test_split_uses_the_original_arm_only(self):
        self.assertEqual({s.arm for s in self.manifest if s.split == "test"}, {"original"})

    def test_stretch_counts_match_the_experiment_description(self):
        original = {(s.split, s.stretch) for s in self.manifest if s.kind == "benchmark" and s.arm == "original"}
        uniform = {(s.split, s.stretch) for s in self.manifest if s.kind == "benchmark" and s.arm == "uniform"}
        self.assertEqual((len(original), len(uniform)), (7, 4))  # up to 7 original stretches, 4 uniform

    def test_grouped_by_tier_then_limit(self):
        keys = [(s.tier, plan.LIMITS.index(s.limit)) for s in self.manifest]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len({s.replay_run for s in self.manifest}), 30)  # every run has its own id
        self.assertEqual(len({s.run_id for s in self.manifest}), 30)

    def test_estimates(self):
        benchmark = [s for s in self.manifest if s.kind == "benchmark"]
        self.assertTrue(all(s.minutes == 22.0 for s in benchmark))
        self.assertTrue(all(s.minutes == 10.0 for s in self.manifest if s.kind == "pilot"))
        hours = plan.tier_hours(self.manifest)
        self.assertAlmostEqual(hours["A"], (8 * 10 + 16 * 22 + 2 * 3) / 60)  # 7.3 hours
        self.assertAlmostEqual(hours["B"], (6 * 22 + 2 * 3) / 60)  # 2.3 hours
        self.assertEqual(plan.expected_windows(1200.0), 44)

    def test_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan.save_manifest(Path(tmp) / "manifest.csv", self.manifest)
            self.assertEqual(plan.load_manifest(Path(tmp) / "manifest.csv"), self.manifest)


class StretchPlanTests(unittest.TestCase):
    def setUp(self):
        self.sessions = random_sessions(600, seed=12)
        self.stretches = plan.plan_stretches(self.sessions, 30, pilot_size=40)

    def test_no_session_is_used_twice_and_splits_stay_apart(self):
        ids = [s.session_id for s in self.stretches["pilot"]]
        for split in config.SPLIT_NAMES:
            for block in self.stretches[split]:
                self.assertEqual(len(block), 30)
                ids += [s.session_id for s in block]
        self.assertEqual(len(ids), len(set(ids)))

    def test_arms_of_a_run_share_sessions_and_offsets(self):
        spec = next(s for s in plan.build_manifest(30, span=100.0) if s.run_id == "train-s0-original-small")
        uniform = next(s for s in plan.build_manifest(30, span=100.0) if s.run_id == "train-s0-uniform-small")
        original_arm, uniform_arm = plan.spec_sessions(spec, self.stretches), plan.spec_sessions(uniform, self.stretches)
        self.assertEqual([s.session_id for s in original_arm], [s.session_id for s in uniform_arm])
        for a, b in zip(original_arm, uniform_arm):
            self.assertTrue(np.array_equal(a.offsets, b.offsets))

    def test_a_pilot_run_uses_the_first_sessions_of_the_pilot_block(self):
        pilot_spec = next(s for s in plan.build_manifest(30, rungs=(10, 20)) if s.run_id == "pilot-small-n10")
        used = plan.spec_sessions(pilot_spec, self.stretches)
        self.assertEqual({s.session_id for s in used}, {s.session_id for s in self.stretches["pilot"][:10]})

    def test_too_large_n_names_the_largest_that_fits(self):
        available = plan.split_available(self.sessions, pilot_size=40)
        largest = plan.largest_n(available)
        with self.assertRaises(ValueError) as caught:
            plan.plan_stretches(self.sessions, largest + 1, pilot_size=40)
        self.assertIn("largest N that fits", str(caught.exception))
        plan.plan_stretches(self.sessions, largest, pilot_size=40)  # exactly the largest N does fit


if __name__ == "__main__":
    unittest.main()
