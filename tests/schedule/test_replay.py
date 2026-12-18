"""Tests for the replay client against a local stub that streams like vLLM's /v1/completions. No vLLM is started."""
import math
import unittest

import numpy as np

import config
from goodput.data import prompts, traces
from goodput.schedule import replay, runs
from support.helpers import make_session, random_sessions
from support.stub_vllm import StubVLLM


def request(session_id="a", send_time=0.0, n_in=50, n_out=5):
    """A ScheduledRequest with small defaults: a single call with no reused prefix."""
    return replay.ScheduledRequest(session_id, "claude", 0, True, send_time, 0, n_in, n_in, n_out)


class ScheduleTests(unittest.TestCase):
    def test_times_are_relative_to_earliest_start_and_sorted(self):
        sessions = [make_session("late", 1000.0, [0.0, 2.0]), make_session("early", 990.0, [0.0, 4.0, 30.0])]
        schedule = replay.build_schedule(sessions)
        self.assertEqual([(r.session_id, r.send_time) for r in schedule],
                         [("early", 0.0), ("early", 4.0), ("late", 10.0), ("late", 12.0), ("early", 30.0)])

    def test_one_request_per_call_with_recorded_lengths(self):
        s = make_session("a", 0.0, [0.0, 1.0], input_tokens=[10, 20], output_tokens=[3, 4])
        schedule = replay.build_schedule([s])
        self.assertEqual([(r.input_tokens, r.output_tokens) for r in schedule], [(10, 3), (20, 4)])

    def test_total_requests_equal_total_calls(self):
        sessions = random_sessions(50, seed=2)
        self.assertEqual(len(replay.build_schedule(sessions)), sum(s.n_calls for s in sessions))

    def test_no_sessions_give_an_empty_schedule(self):
        self.assertEqual(replay.build_schedule([]), [])

    def test_uniform_timing_changes_only_session_overlap(self):
        sessions = random_sessions(40, seed=5)
        original = replay.build_schedule(sessions)
        spread = replay.build_schedule(runs.uniform_sessions(sessions))
        self.assertEqual(len(original), len(spread))
        self.assertEqual(sorted((r.input_tokens, r.output_tokens) for r in original), sorted((r.input_tokens, r.output_tokens) for r in spread))


class PayloadTests(unittest.TestCase):
    def test_payload_fixes_output_length_and_streams(self):
        r = request(n_out=7)
        payload = replay.completion_payload(r, [5, 6, 7], "m")
        self.assertEqual(payload["prompt"], [5, 6, 7])
        self.assertEqual((payload["max_tokens"], payload["min_tokens"]), (7, 7))
        self.assertTrue(payload["ignore_eos"] and payload["stream"])
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertEqual(payload["model"], "m")

    def test_schedule_carries_prompt_fields(self):
        s = make_session("a", 0.0, [0.0, 1.0], input_tokens=[100, 300], prefix_tokens=[40, 250], provider="codex")
        first, second = replay.build_schedule([s])
        self.assertEqual((first.round_index, first.is_last_call, first.provider), (0, False, "codex"))
        self.assertEqual((second.round_index, second.is_last_call, second.prefix_tokens, second.new_tokens, second.input_tokens), (1, True, 250, 50, 300))


class ParseTests(unittest.TestCase):
    def test_stream_lines_are_classified_as_skip_done_or_chunk(self):
        self.assertEqual(replay.parse_stream_line(""), ("skip", None))
        self.assertEqual(replay.parse_stream_line(": keep-alive"), ("skip", None))
        self.assertEqual(replay.parse_stream_line("data: [DONE]"), ("done", None))
        self.assertEqual(replay.parse_stream_line('data: {"a": 1}'), ("chunk", {"a": 1}))


class ReplayAgainstStubTests(unittest.TestCase):
    def test_latencies_match_the_stub_delays(self):
        with StubVLLM(first_token_delay=0.10, inter_token_delay=0.10) as stub:
            logs = replay.replay([request(n_out=6)], stub.url, "m")
        (log,) = logs
        self.assertTrue(log.ok)
        self.assertGreaterEqual(log.first_token_latency, 0.10)  # at least the stub's delay: the clock starts at the send
        self.assertLess(log.first_token_latency, 0.6)  # and not the whole reply (about 0.6 s), with half a second of slack for a loaded machine
        self.assertGreaterEqual(log.mean_inter_token_latency, 0.10 * 0.9)  # sleep() never returns early by much
        self.assertLess(log.mean_inter_token_latency, 0.3)  # the mean gap (0.1 s), not the sum of the five gaps (0.5 s)
        self.assertGreater(log.finish_time, log.send_time + log.first_token_latency)

    def test_server_receives_recorded_lengths(self):
        with StubVLLM() as stub:
            replay.replay([request(n_in=123, n_out=4)], stub.url, "my-model")
        (_, payload), = stub.received
        self.assertEqual(len(payload["prompt"]), 123)
        self.assertEqual((payload["max_tokens"], payload["min_tokens"]), (4, 4))
        self.assertEqual(payload["model"], "my-model")

    def test_requests_are_sent_at_recorded_times(self):
        schedule = [request("a", 0.0), request("b", 0.3), request("c", 0.6)]
        with StubVLLM(first_token_delay=1.5, inter_token_delay=0.0) as stub:  # every reply takes longer than all the gaps put together
            logs = replay.replay(schedule, stub.url, "m")
        self.assertEqual([entry.session_id for entry in logs], ["a", "b", "c"])
        for log, wanted in zip(logs, (0.0, 0.3, 0.6)):
            self.assertGreaterEqual(log.send_time, wanted - 0.05)  # never sent early
            self.assertLess(log.send_time, wanted + 0.5)  # and at most half a second late on a loaded machine
            self.assertAlmostEqual(log.scheduled_time, wanted, places=9)
        self.assertLess(logs[1].send_time, logs[0].finish_time)  # a waiting client would send b only after a's reply, which comes 1.5 s in
        self.assertLess(logs[2].send_time, logs[0].finish_time)

    def test_time_scale_compresses_the_schedule(self):
        with StubVLLM(first_token_delay=0.0, inter_token_delay=0.0) as stub:
            logs = replay.replay([request("a", 0.0), request("b", 1.0)], stub.url, "m", time_scale=4.0)
        self.assertAlmostEqual(logs[1].scheduled_time, 0.25, places=9)
        self.assertGreaterEqual(logs[1].send_time, 0.25 - 0.05)
        self.assertLess(logs[1].send_time, 0.25 + 0.5)  # well before the 1.0 s of an uncompressed clock, even half a second late

    def test_failed_request_is_logged_and_does_not_stop_the_others(self):
        schedule = [request("good", 0.0), request("bad", 0.05, n_in=77), request("good2", 0.1)]
        with StubVLLM(fail_if=lambda p: len(p["prompt"]) == 77) as stub:
            logs = replay.replay(schedule, stub.url, "m")
        self.assertEqual([log.ok for log in logs], [True, False, True])
        self.assertTrue(math.isnan(logs[1].first_token_latency) and math.isnan(logs[1].mean_inter_token_latency))

    def test_unreachable_server_logs_failures(self):
        with StubVLLM() as stub:
            dead_url = stub.url
        logs = replay.replay([request()], dead_url, "m", request_timeout=2.0)  # the stub is shut down: connection refused
        self.assertFalse(logs[0].ok)

    def test_single_token_has_zero_inter_token_latency(self):
        with StubVLLM() as stub:
            (log,) = replay.replay([request(n_out=1)], stub.url, "m")
        self.assertTrue(log.ok)
        self.assertEqual(log.mean_inter_token_latency, 0.0)

    def test_chunks_carrying_several_tokens_still_give_per_token_latency(self):
        with StubVLLM(first_token_delay=0.0, inter_token_delay=0.02, tokens_per_chunk=4) as stub:
            (log,) = replay.replay([request(n_out=13)], stub.url, "m")
        self.assertTrue(log.ok)
        self.assertGreaterEqual(log.mean_inter_token_latency, 0.02 * 0.9)  # divided by tokens reported in usage, not by chunk count
        self.assertLess(log.mean_inter_token_latency, 0.06)

    def test_works_without_usage_chunk(self):
        with StubVLLM(send_usage=False, first_token_delay=0.0, inter_token_delay=0.02) as stub:
            (log,) = replay.replay([request(n_out=6)], stub.url, "m")
        self.assertTrue(log.ok)
        self.assertGreaterEqual(log.mean_inter_token_latency, 0.02 * 0.9)

    def test_many_concurrent_requests(self):
        schedule = [request(f"s{i}", 0.0, n_out=3) for i in range(40)]
        with StubVLLM(first_token_delay=0.05, inter_token_delay=0.01) as stub:
            logs = replay.replay(schedule, stub.url, "m")
        self.assertTrue(all(log.ok for log in logs))
        self.assertEqual(len(stub.received), 40)

    def test_prompts_sent_reproduce_the_recorded_prefix_reuse(self):
        session = make_session("a", 0.0, [0.0, 0.05], input_tokens=[200, 260], prefix_tokens=[120, 200], provider="claude")
        with StubVLLM(first_token_delay=0.0, inter_token_delay=0.0) as stub:
            logs = replay.replay(replay.build_schedule([session]), stub.url, "m")
        self.assertTrue(all(log.ok for log in logs))
        first, second = [payload["prompt"] for _, payload in sorted(stub.received, key=lambda item: item[0])]
        self.assertEqual((len(first), len(second)), (200, 260))
        self.assertEqual(first[:200], second[:200])  # the second call reuses the whole first prompt
        self.assertEqual(first[:120], prompts.provider_sequence("claude")[:120].tolist())

    def test_logs_carry_the_schedule_fields(self):
        with StubVLLM() as stub:
            (log,) = replay.replay([request(n_in=77, n_out=3)], stub.url, "m")
        self.assertEqual((log.input_tokens, log.new_tokens, log.output_tokens, log.session_id), (77, 77, 3, "a"))

    def test_trailing_slash_in_base_url(self):
        with StubVLLM() as stub:
            (log,) = replay.replay([request()], stub.url + "/", "m")
        self.assertTrue(log.ok)

    def test_end_to_end_with_sessions(self):
        sessions = [make_session("a", 100.0, [0.0, 0.2], [30, 40], [3, 3]), make_session("b", 100.1, [0.0], [20], [2])]
        with StubVLLM(first_token_delay=0.02, inter_token_delay=0.005) as stub:
            logs = replay.replay(replay.build_schedule(sessions), stub.url, "m")
        self.assertEqual(len(logs), 3)
        self.assertTrue(all(log.ok for log in logs))
        self.assertTrue(np.all(np.diff([log.scheduled_time for log in logs]) >= 0))


@unittest.skipUnless(config.RAW_TRACE_PATH.exists(), "TraceLab file not present")
class RealTracePrefixTests(unittest.TestCase):
    """The prompts sent for real sessions reuse exactly the prefix the trace recorded, which is what the prefix cache metric depends on."""

    def test_each_prompt_shares_the_recorded_prefix_with_the_one_before(self):
        sessions = traces.load_sessions(config.RAW_TRACE_PATH, max_rows=20000)[:150]
        builder = prompts.PromptBuilder()
        previous, checked = {}, 0
        for item in replay.build_schedule(sessions):
            prompt = builder.build(item.session_id, item.provider, item.round_index, item.prefix_tokens, item.new_tokens, item.is_last_call)
            self.assertEqual(len(prompt), item.input_tokens)
            if item.session_id in previous:
                before = previous[item.session_id]
                common = int(np.argmin(np.append(prompt[:len(before)] == before[:len(prompt)], False)))
                self.assertEqual(common, min(item.prefix_tokens, len(before), len(prompt)), (item.session_id, item.round_index))
                checked += 1
            previous[item.session_id] = prompt
        self.assertGreater(checked, 100)


if __name__ == "__main__":
    unittest.main()
