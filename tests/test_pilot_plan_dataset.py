"""Tests for the pilot, the run plan and the files the runs leave behind.
Covers goodput/pilot.py, goodput/plan.py, goodput/dataset.py and goodput/results.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import config
from goodput import dataset, pilot, plan, results
from goodput.replay import RequestLog
from goodput.windows import FEATURE_NAMES, Targets
from helpers import make_session, random_sessions
from stub_vllm import StubVLLM

NAN = float("nan")


def log(session, send, finish, ttft=0.1, itl=0.01, n_in=100, n_out=10, ok=True):
    """A RequestLog with schedule fields equal to the send time."""
    return RequestLog(session, send, n_in, n_in // 2, n_out, send, ttft if ok else NAN, itl if ok else NAN, finish, ok)


def row(limit, rung, failed=0.0, p90=10.0, hit=None, kv=None):
    """A pilot summary row with the fields the rule reads."""
    return {"limit": limit, "rung": rung, "requests": 100, "failed_fraction": failed, "first_token_p50": 1.0, "first_token_p90": p90,
            "inter_token_p50": 0.01, "inter_token_p90": 0.02, "throughput": 1.0, "prefix_hit_rate": hit, "kv_usage_max": kv}


class SummarizeTests(unittest.TestCase):
    def test_summary_by_hand(self):
        logs = [log("a", 0.0, 10.0, ttft=1.0, itl=0.1), log("a", 1.0, 20.0, ttft=3.0, itl=0.3), log("b", 2.0, 20.0, ok=False)]
        summary = pilot.summarize_rung(logs, "small", 60, {"prefix_hit_rate": 0.7, "kv_usage_max": 0.4})
        self.assertAlmostEqual(summary["failed_fraction"], 1 / 3)
        self.assertEqual(summary["first_token_p50"], 2.0)  # median of 1 and 3, the failed request ignored
        self.assertAlmostEqual(summary["first_token_p90"], 2.8)
        self.assertAlmostEqual(summary["inter_token_p90"], 0.28)
        self.assertEqual(summary["throughput"], 2 / 20.0)  # two completed requests, run lasted 20 s
        self.assertEqual((summary["limit"], summary["rung"], summary["requests"], summary["prefix_hit_rate"]), ("small", 60, 3, 0.7))

    def test_all_failed_gives_nan_latencies(self):
        summary = pilot.summarize_rung([log("a", 0.0, 1.0, ok=False)], "large", 60, {})
        self.assertEqual(summary["failed_fraction"], 1.0)
        self.assertTrue(np.isnan(summary["first_token_p90"]))


class RuleTests(unittest.TestCase):
    def test_highest_rung_under_the_ceiling_with_few_failures(self):
        rows = [row("small", 30, p90=2), row("small", 60, p90=8), row("small", 120, p90=25), row("small", 240, p90=90),
                row("large", 30), row("large", 60), row("large", 120), row("large", 240)]
        self.assertEqual(pilot.choose_rung(rows), 120)

    def test_rungs_with_too_many_failures_are_skipped(self):
        rows = [row("small", 60, p90=2), row("small", 120, p90=8, failed=0.05), row("small", 240, p90=25, failed=0.021)]
        self.assertEqual(pilot.choose_rung(rows), 60)

    def test_a_failing_large_limit_also_rules_out_the_rung(self):
        rows = [row("small", 60), row("small", 120), row("large", 60), row("large", 120, failed=0.10)]
        self.assertEqual(pilot.choose_rung(rows), 60)

    def test_ceiling_is_strict_and_none_when_nothing_qualifies(self):
        self.assertIsNone(pilot.choose_rung([row("small", 60, p90=30.0)]))
        self.assertIsNone(pilot.choose_rung([]))

    def test_exactly_two_percent_failed_is_allowed(self):
        self.assertEqual(pilot.choose_rung([row("small", 60, failed=0.02)]), 60)

    def test_saturation_footer_needs_every_rung(self):
        saturated = [row("small", 60, hit=0.2, kv=0.99), row("small", 120, hit=0.1, kv=0.97)]
        self.assertTrue(pilot.saturated_everywhere(saturated))
        self.assertIn("FOOTER", "\n".join(pilot.format_table(saturated)))
        mixed = saturated + [row("small", 240, hit=0.8, kv=0.99)]
        self.assertFalse(pilot.saturated_everywhere(mixed))
        self.assertFalse(pilot.saturated_everywhere([row("small", 60)]))  # no measurements: nothing to say

    def test_table_has_one_line_per_row_plus_header(self):
        rows = [row("small", 60, hit=0.5, kv=0.3), row("large", 60)]
        lines = pilot.format_table(rows)
        self.assertEqual(len(lines), 3)
        self.assertIn("-", lines[2].split()[-1])  # missing kv usage prints as a dash


class RunRungTests(unittest.TestCase):
    def test_run_rung_saves_logs_and_summary_against_the_stub(self):
        block = [make_session(f"s{i}", 1000.0 * i, [0.0, 0.2, 0.5], input_tokens=[80, 120, 160], prefix_tokens=[0, 80, 120], output_tokens=[3, 3, 3]) for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp, StubVLLM(first_token_delay=0.01, inter_token_delay=0.001) as stub:
            summary = pilot.run_pilot_rung(block, 4, "small", stub.url, Path(tmp), model="m", span=2.0)
            self.assertTrue(results.pilot_summary_path(Path(tmp), "small", 4).exists())
            logs = results.load_logs(results.pilot_log_path(Path(tmp), "small", 4))
            self.assertEqual(len(logs), summary["requests"])
            self.assertEqual(summary["failed_fraction"], 0.0)
            self.assertEqual([r["rung"] for r in pilot.load_rows(Path(tmp))], [4])
            self.assertEqual(summary["kv_usage_max"], 0.25)  # the stub's metrics page was read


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

    def test_stretch_counts_per_split(self):
        self.assertEqual([len(self.stretches[s]) for s in config.SPLIT_NAMES], [3, 1, 3])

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

    def test_dispersions_are_one_per_train_and_validation_stretch(self):
        original, uniform = plan.stretch_dispersions(self.stretches, 600.0, bin_seconds=30.0)
        self.assertEqual((len(original), len(uniform)), (4, 4))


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
