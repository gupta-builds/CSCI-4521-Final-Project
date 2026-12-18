"""Tests for the pilot: summaries, the rule for the operating point, the table and one rung against the stub server."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from goodput.schedule import results
from goodput.serving import pilot
from goodput.schedule.replay import RequestLog
from support.helpers import make_session
from support.stub_vllm import StubVLLM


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


if __name__ == "__main__":
    unittest.main()
