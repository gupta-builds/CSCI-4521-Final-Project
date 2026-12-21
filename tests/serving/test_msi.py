"""Test replay ordering and incomplete streams without a GPU."""

import asyncio
import unittest

import pandas as pd

from goodput.serving import msi
from goodput.schedule.replay import ScheduledRequest
from support.stub_vllm import StubVLLM


class MsiTests(unittest.TestCase):
    def test_schedule(self):
        frame = pd.DataFrame({
            "run_id": ["train-s0"] * 3, "session_id": ["b", "a", "a"],
            "provider": ["p"] * 3, "request_id": [0, 1, 0],
            "real_s": [1, 2, 0], "smooth_s": [0, 3, 1],
            "prefix_tokens": [0, 4, 0], "new_tokens": [4] * 3,
            "input_tokens": [4, 8, 4], "output_tokens": [2] * 3,
        })
        original = msi.schedule(frame, "original")
        uniform = msi.schedule(frame, "uniform")
        self.assertEqual([r.session_id for r in original], ["a", "b", "a"])
        self.assertEqual([r.session_id for r in uniform], ["b", "a", "a"])
        self.assertEqual([r.is_last_call for r in uniform], [True, False, True])

    def test_validate_accepts_a_consistent_export_and_names_what_is_wrong_otherwise(self):
        frame = pd.DataFrame({
            "run_id": ["train-s0"] * 2, "session_id": ["a", "a"], "split": ["train"] * 2, "request_id": [0, 1],
            "prefix_tokens": [0, 4], "new_tokens": [4, 4], "input_tokens": [4, 8], "output_tokens": [2, 2],
            "real_s": [0.0, 1.0], "window_real": [0, 0], "smooth_s": [0.0, 1.0], "window_smooth": [0, 0],
        })
        splits = pd.DataFrame({"session_id": ["a"], "split": ["train"], "n_requests": [2]})
        msi.validate(frame, splits)
        for name, change, message in (("input", {"input_tokens": [5, 8]}, "prefix_tokens plus new_tokens"),
                                      ("ids", {"request_id": [0, 2]}, "consecutive"),
                                      ("window", {"window_real": [0, 1]}, "window_real")):
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    msi.validate(frame.assign(**change), splits)

    def test_completion_check(self):
        request = ScheduledRequest("s", "p", 0, True, 0, 0, 8, 8, 3)
        for usage in (True, False):
            with self.subTest(usage=usage), StubVLLM(send_usage=usage) as server:
                logs, _, failures = asyncio.run(msi.replay([request], server.url, seed=9))
                self.assertEqual(logs[0].ok, usage)
                self.assertEqual(sum(failures.values()), int(not usage))
