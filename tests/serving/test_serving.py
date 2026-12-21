"""Tests for the server-facing helpers (capacity arithmetic, the smoke test, the metrics reader), the last two against the stub server."""
import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path

import config
from goodput.schedule import results
from goodput.serving import capacity, serving
from goodput.schedule.replay import build_schedule
from support.helpers import make_session
from support.stub_vllm import StubVLLM


class CapacityTests(unittest.TestCase):

    def test_capacity_by_hand(self):
        free = 24 * 1024 ** 3 * 0.90 - 1.5e9  # 24 GB card
        self.assertEqual(capacity.kv_capacity_tokens(24), int(free // 114688))
        self.assertAlmostEqual(capacity.kv_capacity_tokens(24) / 1e6, 0.19, places=2)  # a 24 GB card holds about 190,000 tokens of KV cache

    def test_capacity_grows_with_vram_and_never_goes_negative(self):
        sizes = [capacity.kv_capacity_tokens(v) for v in (8, 16, 24, 48, 80)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(capacity.kv_capacity_tokens(1.0), 0)  # 0.9 GiB cannot even hold the 1.5 GB of weights

    def test_median_session_context_uses_the_last_call(self):
        sessions = [make_session("a", 0, [0.0, 1.0], input_tokens=[10, 100], output_tokens=[5, 20]),
                    make_session("b", 0, [0.0], input_tokens=[300], output_tokens=[50]),
                    make_session("c", 0, [0.0], input_tokens=[500], output_tokens=[80])]
        self.assertEqual(capacity.median_session_context(sessions), 350.0)  # 120, 350, 580

    def test_sessions_that_fit_and_concurrency(self):
        self.assertEqual(capacity.sessions_that_fit(1_000_000, 20_000), 50)
        self.assertEqual(capacity.concurrent_sessions(240, 600.0, 100.0), 40.0)  # 0.4 sessions per second for 100 s each

    def test_suggested_rungs_follow_the_fractions_and_are_rounded_and_capped(self):
        # 100 s sessions of 20,000 tokens: each rung adds 100 / 600 x 20,000 = 3,333 tokens of demand
        self.assertEqual(capacity.suggested_rungs(200_000, 20_000, 100.0), [30, 60, 120, 240])  # 50, 100, 200, 400 percent
        self.assertEqual(capacity.suggested_rungs(220_000, 20_000, 100.0), [30, 70, 130, 240])  # 33, 66, 132 rounded to 10; 264 capped
        self.assertEqual(capacity.suggested_rungs(1_000_000, 20_000, 100.0), [150, 240])  # 300 and above are capped, so the list has repeats removed
        self.assertEqual(capacity.suggested_rungs(0, 20_000, 100.0), [10])  # no room at all: the smallest rung

    def test_rungs_that_collapse_into_one_are_reported(self):
        with self.assertWarnsRegex(UserWarning, "only 1 distinct rungs"):
            self.assertEqual(capacity.suggested_rungs(1e6, 1e6, 600.0), [10])

    def test_mean_capped_duration(self):
        sessions = [make_session("a", 0, [0.0, 10.0, 500.0]), make_session("b", 0, [0.0, 100.0])]
        self.assertEqual(capacity.mean_capped_duration(sessions, max_gap=60.0), (70.0 + 60.0) / 2)


class SmokeTests(unittest.TestCase):
    def run_smoke(self, **stub_options):
        with StubVLLM(first_token_delay=0.02, inter_token_delay=0.002, track_cache=True, **stub_options) as stub:
            return asyncio.run(serving.run_smoke(stub.url, "m", prompt_tokens=240, output_tokens=5, seed=1))

    def test_all_checks_pass_with_cached_token_counts(self):
        checks = self.run_smoke(prompt_details=True)
        self.assertEqual(len(checks), 4)
        self.assertTrue(all(c.passed for c in checks), checks)
        self.assertIn("cached_tokens = 240", checks[3].detail)  # the second prompt reuses the whole first prompt (a multiple of 16)

    def test_prefix_reuse_falls_back_to_first_token_latency(self):
        checks = self.run_smoke(prompt_details=False, prefill_delay_per_token=0.002)
        self.assertTrue(all(c.passed for c in checks), checks)
        self.assertIn("no cached_tokens", checks[3].detail)

    def test_wrong_prompt_length_in_usage_is_caught(self):
        with StubVLLM(send_usage=False) as stub:
            checks = asyncio.run(serving.run_smoke(stub.url, "m", prompt_tokens=100, output_tokens=3, seed=2))
        names = {c.name: c.passed for c in checks}
        self.assertFalse(names["usage.prompt_tokens equals the sent length"])
        self.assertFalse(names["usage.completion_tokens equals the requested length"])
        self.assertTrue(names["first-token chunk arrives"])


class MetricsParsingTests(unittest.TestCase):
    TEXT = ('# HELP vllm:prefix_cache_hits_total Prefix cache hits.\n'
            'vllm:prefix_cache_queries_total{engine="0"} 1000.0\n'
            'vllm:prefix_cache_hits_total{engine="0"} 400.0\n'
            'vllm:prefix_cache_hits_total{engine="1"} 100.0\n'
            'vllm:prefix_cache_hits_created{engine="0"} 1.7e9\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.42\n')

    def test_counters_are_summed_over_labels_and_created_series_ignored(self):
        parsed = serving.parse_metrics(self.TEXT)
        self.assertEqual((parsed["prefix_hits"], parsed["prefix_queries"], parsed["kv_usage"]), (500.0, 1000.0, 0.42))

    def test_name_without_total_suffix_is_accepted(self):
        self.assertEqual(serving.metric_total("vllm:prefix_cache_hits 7\n", "vllm:prefix_cache_hits"), 7.0)

    def test_missing_metric_is_none(self):
        self.assertEqual(serving.parse_metrics("nothing here\n"), {"prefix_hits": None, "prefix_queries": None, "kv_usage": None})

    def test_summary_hit_rate_and_kv(self):
        before = {"prefix_hits": 100.0, "prefix_queries": 400.0, "kv_usage": 0.1}
        after = {"prefix_hits": 400.0, "prefix_queries": 1000.0, "kv_usage": 0.2}
        summary = serving.summarize_metrics(before, after, [0.1, 0.5, 0.3])
        self.assertEqual(summary["prefix_hit_rate"], 0.5)  # 300 of 600 new queried tokens hit
        self.assertEqual((summary["kv_usage_max"], round(summary["kv_usage_mean"], 6)), (0.5, 0.3))

    def test_summary_without_metrics_is_all_none(self):
        self.assertEqual(serving.summarize_metrics(None, None, []), {"prefix_hit_rate": None, "kv_usage_max": None, "kv_usage_mean": None})


class ReplayWithMetricsTests(unittest.TestCase):
    def schedule(self):
        return build_schedule([make_session("a", 0.0, [0.0, 0.3], input_tokens=[60, 90], prefix_tokens=[0, 60], output_tokens=[3, 3])])

    def test_reads_cache_and_kv_metrics_during_a_run(self):
        with StubVLLM(first_token_delay=0.2, inter_token_delay=0.0, kv_usage=0.6) as stub:
            logs, metrics = asyncio.run(serving.replay_with_metrics(self.schedule(), stub.url, "m", poll_seconds=0.05))
        self.assertTrue(all(log.ok for log in logs))
        self.assertEqual(metrics["kv_usage_max"], 0.6)
        self.assertEqual(metrics["prefix_hit_rate"], 0.0)  # track_cache is off in this stub, so the hits counter stays at 0
        self.assertEqual(stub.prefix_queries, 150)

    def test_a_server_without_metrics_does_not_stop_the_run(self):
        with StubVLLM(metrics=False) as stub:
            logs, metrics = asyncio.run(serving.replay_with_metrics(self.schedule(), stub.url, "m", poll_seconds=0.05))
        self.assertTrue(all(log.ok for log in logs))
        self.assertEqual(metrics, {"prefix_hit_rate": None, "kv_usage_max": None, "kv_usage_mean": None})


class ServerRecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write_record(self, limit, mtime=None):
        path = self.dir / f"server_{limit}.json"
        results.write_json(path, {"limit": limit, "max_num_batched_tokens": config.TOKEN_LIMITS[limit]})
        if mtime:
            os.utime(path, (mtime, mtime))

    def test_no_record_raises(self):
        with self.assertRaises(RuntimeError):
            serving.check_server_matches(self.dir, "small")

    def test_matching_limit_passes(self):
        self.write_record("small")
        self.assertIsNone(serving.check_server_matches(self.dir, "small"))  # no error and nothing returned

    def test_other_limit_is_refused(self):
        self.write_record("large")
        with self.assertRaises(RuntimeError) as caught:
            serving.check_server_matches(self.dir, "small")
        self.assertIn("restart with scripts/serve_vllm.sh small", str(caught.exception))

    def test_the_latest_record_wins(self):
        now = time.time()
        self.write_record("small", now - 100)
        self.write_record("large", now)
        self.assertEqual(serving.latest_server_record(self.dir)["limit"], "large")
        with self.assertRaises(RuntimeError):
            serving.check_server_matches(self.dir, "small")  # the small record is older: the large server was started last

    def test_record_with_wrong_token_count_is_refused(self):
        results.write_json(self.dir / "server_small.json", {"limit": "small", "max_num_batched_tokens": 9999})
        with self.assertRaises(RuntimeError):
            serving.check_server_matches(self.dir, "small")


if __name__ == "__main__":
    unittest.main()
