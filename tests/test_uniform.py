"""Tests for goodput.uniform: even starts, same order and span, every within-session gap kept exactly."""
import unittest

import numpy as np

from goodput import uniform
from helpers import make_session, random_sessions


class UniformStartTimesTests(unittest.TestCase):
    def test_matches_linspace_reference(self):
        np.testing.assert_allclose(uniform.uniform_start_times(10.0, 110.0, 5), np.linspace(10.0, 110.0, 5), rtol=0, atol=1e-12)

    def test_single_session_is_unchanged(self):
        self.assertEqual(uniform.uniform_start_times(7.0, 7.0, 1).tolist(), [7.0])

    def test_two_sessions_keep_both_ends(self):
        self.assertEqual(uniform.uniform_start_times(3.0, 9.0, 2).tolist(), [3.0, 9.0])


class UniformSessionsTests(unittest.TestCase):
    def setUp(self):
        self.original = random_sessions(200, seed=3)
        self.result = uniform.uniform_sessions(self.original)
        self.by_id = {s.session_id: s for s in self.original}

    def test_same_sessions(self):
        self.assertEqual(sorted(s.session_id for s in self.result), sorted(s.session_id for s in self.original))

    def test_every_within_session_offset_is_kept_exactly(self):
        for new in self.result:
            old = self.by_id[new.session_id]
            self.assertTrue(np.array_equal(new.offsets, old.offsets))  # bit-for-bit, so every gap is identical
            self.assertTrue(np.array_equal(np.diff(new.offsets), np.diff(old.offsets)))

    def test_within_session_gaps_in_absolute_time_match_to_float_precision(self):
        for new in self.result:
            old = self.by_id[new.session_id]
            np.testing.assert_allclose(np.diff(new.call_times), np.diff(old.call_times), rtol=0, atol=1e-5)  # epoch floats lose about 2e-7 s

    def test_tokens_are_kept(self):
        for new in self.result:
            old = self.by_id[new.session_id]
            self.assertTrue(np.array_equal(new.input_tokens, old.input_tokens))
            self.assertTrue(np.array_equal(new.output_tokens, old.output_tokens))

    def test_session_order_is_kept(self):
        old_order = [s.session_id for s in sorted(self.original, key=lambda s: (s.start, s.session_id))]
        self.assertEqual([s.session_id for s in self.result], old_order)

    def test_span_is_kept(self):
        old = sorted(s.start for s in self.original)
        new = [s.start for s in self.result]
        self.assertEqual(new[0], old[0])
        self.assertAlmostEqual(new[-1], old[-1], places=6)

    def test_starts_are_evenly_spaced(self):
        gaps = np.diff([s.start for s in self.result])
        np.testing.assert_allclose(gaps, gaps[0], rtol=0, atol=1e-6)
        self.assertGreater(gaps[0], 0)

    def test_clustered_input_becomes_spread_out(self):
        clustered = [make_session(f"c{i}", 1000.0 + i * 0.001, [0.0, 5.0]) for i in range(9)] + [make_session("far", 2000.0, [0.0])]
        result = uniform.uniform_sessions(clustered)
        self.assertEqual([round(s.start, 6) for s in result], [round(1000.0 + k * (1000.0 / 9) , 6) for k in range(10)])

    def test_input_is_not_modified(self):
        before = [s.start for s in self.original]
        uniform.uniform_sessions(self.original)
        self.assertEqual([s.start for s in self.original], before)

    def test_empty_and_single(self):
        self.assertEqual(uniform.uniform_sessions([]), [])
        one = make_session("a", 5.0, [0.0, 1.0])
        self.assertEqual(uniform.uniform_sessions([one])[0].start, 5.0)


if __name__ == "__main__":
    unittest.main()
