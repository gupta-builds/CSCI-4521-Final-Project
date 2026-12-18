"""Tests for the trace loader: synthetic trace files with the TraceLab schema, plus a structure-only smoke test on the real file."""
import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import config
from goodput import traces


def make_record(session_id, round_index, first_input_time, input_tokens=100, output_tokens=20, kind="user_message",
                extra_events=(), prefix_tokens=60, provider="claude", user="u1"):
    """Build one TraceLab-shaped line from a few fields (all other fields are left out on purpose)."""
    events = [{"event_type": kind, "timestamp": first_input_time, "source": "x", "content_chars": 1}] if kind else []
    events += [{"event_type": t, "timestamp": ts, "source": "x", "content_chars": 1} for t, ts in extra_events]
    return {
        "session_id": session_id, "provider": provider, "user": user, "round_index": round_index, "timing_events": events,
        "first_input_event_type": kind, "input_tokens_total": input_tokens, "prefix_tokens": prefix_tokens,
        "newly_append_tokens": input_tokens - prefix_tokens, "output_tokens": output_tokens,
    }


def write_trace(directory: Path, records) -> Path:
    """Write records as a gzipped JSONL file and return its path."""
    path = directory / "trace.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


class SubmitTimeTests(unittest.TestCase):
    def test_uses_earliest_event_not_later_tool_result(self):
        record = make_record("s", 0, "2026-01-01T00:00:10.500Z", kind="tool_result",
                             extra_events=[("text", "2026-01-01T00:00:12.000Z"), ("tool_result", "2026-01-01T00:00:15.000Z")])
        self.assertEqual(traces.submit_time(record), traces._epoch("2026-01-01T00:00:10.500Z"))

    def test_codex_tool_result_stamped_after_model_event_uses_model_event(self):
        record = make_record("s", 0, "2026-01-01T00:00:20.000Z", kind="tool_result", extra_events=[("reasoning", "2026-01-01T00:00:14.000Z")])
        self.assertEqual(traces.submit_time(record), traces._epoch("2026-01-01T00:00:14.000Z"))

    def test_codex_round_without_input_event_uses_earliest_event(self):
        record = make_record("s", 0, None, kind=None, extra_events=[("text", "2026-01-01T00:00:12.000Z"), ("reasoning", "2026-01-01T00:00:11.000Z")])
        self.assertEqual(traces.submit_time(record), traces._epoch("2026-01-01T00:00:11.000Z"))

    def test_no_events_is_nan(self):
        self.assertTrue(math.isnan(traces.submit_time(make_record("s", 0, None, kind=None))))

    def test_epoch_parses_z_suffix_as_utc(self):
        self.assertEqual(traces._epoch("1970-01-01T00:01:00.000Z"), 60.0)


class LoadSessionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def load(self, records, context_window=1000, truncate=True):
        return traces.load_sessions(write_trace(self.dir, records), context_window, truncate=truncate)

    def test_complete_session_is_kept_with_offsets_and_token_fields(self):
        sessions = self.load([
            make_record("a", 0, "2026-01-01T00:00:00.000Z", provider="codex", user="u9"),
            make_record("a", 1, "2026-01-01T00:00:05.000Z", input_tokens=200, output_tokens=30, prefix_tokens=150),
        ])
        s = sessions[0]
        self.assertEqual((s.session_id, s.provider, s.user), ("a", "codex", "u9"))
        self.assertEqual(s.offsets.tolist(), [0.0, 5.0])
        self.assertEqual(s.input_tokens.tolist(), [100, 200])
        self.assertEqual(s.prefix_tokens.tolist(), [60, 150])
        self.assertEqual(s.new_tokens.tolist(), [40, 50])
        self.assertEqual(s.output_tokens.tolist(), [20, 30])
        self.assertEqual((s.n_calls, s.duration), (2, 5.0))
        np.testing.assert_allclose(s.call_times - s.start, s.offsets)

    def test_session_cut_at_first_call_that_does_not_fit(self):
        records = [make_record("t", 0, "2026-01-01T00:00:00.000Z"), make_record("t", 1, "2026-01-01T00:00:05.000Z"),
                   make_record("t", 2, "2026-01-01T00:00:09.000Z", input_tokens=990, prefix_tokens=900),  # 990 + 20 > 1000
                   make_record("t", 3, "2026-01-01T00:00:12.000Z")]  # fits again, but follows a call that did not
        (kept,) = self.load(records)
        self.assertEqual(kept.n_calls, 2)  # the early part only
        self.assertEqual(self.load(records, truncate=False), [])  # the old rule drops the whole session

    def test_first_call_bad_drops_the_session_even_when_truncating(self):
        self.assertEqual(self.load([make_record("b", 0, "2026-01-01T00:00:00.000Z", output_tokens=0), make_record("b", 1, "2026-01-01T00:00:01.000Z")]), [])

    def test_call_without_timing_cuts_the_session(self):
        records = [make_record("n", 0, "2026-01-01T00:00:00.000Z"), make_record("n", 1, None, kind=None)]
        self.assertEqual(self.load(records)[0].n_calls, 1)

    def test_inconsistent_prefix_and_new_tokens_cut_the_session(self):
        bad = make_record("i", 1, "2026-01-01T00:00:03.000Z")
        bad["newly_append_tokens"] = 7  # 60 + 7 != 100
        self.assertEqual(self.load([make_record("i", 0, "2026-01-01T00:00:00.000Z"), bad])[0].n_calls, 1)

    def test_session_with_missing_round_is_dropped_whatever_the_rule(self):
        records = [make_record("gap", 0, "2026-01-01T00:00:00.000Z"), make_record("gap", 2, "2026-01-01T00:00:05.000Z")]
        self.assertEqual(self.load(records), [])
        self.assertEqual(self.load(records, truncate=False), [])

    def test_session_not_starting_at_round_zero_is_dropped(self):
        self.assertEqual(self.load([make_record("late", 1, "2026-01-01T00:00:00.000Z")]), [])

    def test_duplicate_round_is_dropped(self):
        self.assertEqual(self.load([make_record("d", 0, "2026-01-01T00:00:00.000Z"), make_record("d", 0, "2026-01-01T00:00:01.000Z")]), [])

    def test_context_window_boundary(self):
        fits = make_record("fits", 0, "2026-01-01T00:00:00.000Z", input_tokens=980, output_tokens=20, prefix_tokens=900)  # 1000 exactly
        over = make_record("over", 0, "2026-01-01T00:00:00.000Z", input_tokens=981, output_tokens=20, prefix_tokens=900)  # 1001
        self.assertEqual([s.session_id for s in self.load([fits, over])], ["fits"])

    def test_calls_stay_in_round_order_and_times_never_go_backwards(self):
        sessions = self.load([
            make_record("o", 0, "2026-01-01T00:00:09.000Z", input_tokens=111, prefix_tokens=11),
            make_record("o", 1, "2026-01-01T00:00:03.000Z", input_tokens=222, prefix_tokens=22),  # logged before round 0
            make_record("o", 2, "2026-01-01T00:00:15.000Z", input_tokens=333, prefix_tokens=33),
        ])
        self.assertEqual(sessions[0].input_tokens.tolist(), [111, 222, 333])  # round order, so prefix reuse follows the real chain
        self.assertEqual(sessions[0].offsets.tolist(), [0.0, 0.0, 6.0])

    def test_sessions_sorted_by_start_then_id(self):
        sessions = self.load([
            make_record("b", 0, "2026-01-01T00:00:10.000Z"),
            make_record("a", 0, "2026-01-01T00:00:10.000Z"),
            make_record("c", 0, "2026-01-01T00:00:01.000Z"),
        ])
        self.assertEqual([s.session_id for s in sessions], ["c", "a", "b"])

    def test_max_rows_limits_reading(self):
        path = write_trace(self.dir, [make_record("m", i, f"2026-01-01T00:00:{i:02d}.000Z") for i in range(5)])
        self.assertEqual(len(list(traces.read_rounds(path, max_rows=3))), 3)

    def test_default_rule_is_truncation(self):
        self.assertTrue(config.TRUNCATE_SESSIONS)


@unittest.skipUnless(config.RAW_TRACE_PATH.exists(), "TraceLab file not present")
class RealFileSmokeTest(unittest.TestCase):
    """Reads only the first rows of the real file and checks structure; it never prints or stores values."""

    def test_first_rows_parse(self):
        rounds = list(traces.read_rounds(config.RAW_TRACE_PATH, max_rows=2000))
        self.assertEqual(len(rounds), 2000)
        self.assertTrue(all(r.input_tokens == r.prefix_tokens + r.new_tokens for r in rounds))
        self.assertTrue(all(r.provider in ("claude", "codex") for r in rounds))
        self.assertGreater(sum(1 for r in rounds if not math.isnan(r.submit_time)), 1900)

    def test_loaded_sessions_are_well_formed(self):
        sessions = traces.load_sessions(config.RAW_TRACE_PATH, max_rows=20000)
        for s in sessions:
            self.assertEqual(s.offsets[0], 0.0)
            self.assertTrue(np.all(np.diff(s.offsets) >= 0))
            self.assertTrue(np.all(s.input_tokens > 0) and np.all(s.output_tokens > 0))
            self.assertTrue(np.array_equal(s.input_tokens, s.prefix_tokens + s.new_tokens))
            self.assertLessEqual(int((s.input_tokens + s.output_tokens).max()), config.CONTEXT_WINDOW)


if __name__ == "__main__":
    unittest.main()
