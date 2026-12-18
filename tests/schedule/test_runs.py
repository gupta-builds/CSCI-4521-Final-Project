"""Tests for runs: gap caps, session starts, the original and uniform arms, dispersion and stretches."""
import unittest

import numpy as np

import config
from goodput.schedule import runs
from support.helpers import make_session, random_sessions


class CapGapsTests(unittest.TestCase):
    def test_long_gaps_are_cut_to_the_cap(self):
        capped = runs.cap_gaps(make_session("a", 100.0, [0.0, 10.0, 200.0, 205.0, 1000.0]), max_gap=60.0)
        self.assertEqual(capped.offsets.tolist(), [0.0, 10.0, 70.0, 75.0, 135.0])  # gaps 10, 190->60, 5, 795->60

    def test_short_gaps_are_kept_exactly(self):
        offsets = [0.0, 1.5, 4.25, 30.0]
        self.assertEqual(runs.cap_gaps(make_session("a", 0.0, offsets)).offsets.tolist(), offsets)

    def test_no_gap_exceeds_the_cap_and_the_session_is_otherwise_unchanged(self):
        original = random_sessions(20, seed=1)[7]
        stretched = make_session(original.session_id, original.start, original.offsets * 40)  # make some gaps long
        capped = runs.cap_gaps(stretched)
        self.assertLessEqual(float(np.diff(capped.offsets).max(initial=0.0)), config.MAX_WITHIN_SESSION_GAP + 1e-9)
        self.assertEqual((capped.session_id, capped.start, capped.n_calls), (stretched.session_id, stretched.start, stretched.n_calls))
        self.assertTrue(np.array_equal(capped.input_tokens, stretched.input_tokens))
        self.assertEqual(capped.offsets[0], 0.0)

    def test_single_call_session(self):
        self.assertEqual(runs.cap_gaps(make_session("a", 0.0, [0.0])).offsets.tolist(), [0.0])


class RescaleStartsTests(unittest.TestCase):
    def sessions(self, starts):
        return [make_session(f"s{i}", t, [0.0, 1.0]) for i, t in enumerate(starts)]

    def test_idle_gaps_are_capped_then_the_span_is_exact(self):
        out = runs.rescale_starts(self.sessions([1000.0, 1010.0, 6000.0, 6010.0, 20000.0]), span=1200.0, idle_cap=3600.0)
        starts = np.array([s.start for s in out])
        self.assertEqual(starts[0], 1000.0)  # the first start does not move
        self.assertAlmostEqual(starts[-1] - starts[0], 1200.0, places=9)
        gaps = np.diff(starts)  # capped gaps were 10, 3600, 10, 3600 (total 7220)
        np.testing.assert_allclose(gaps, np.array([10.0, 3600.0, 10.0, 3600.0]) * 1200.0 / 7220.0)

    def test_order_and_ids_are_kept(self):
        out = runs.rescale_starts(self.sessions([5.0, 1.0, 3.0]), span=100.0)
        self.assertEqual([s.session_id for s in out], ["s1", "s2", "s0"])

    def test_clumping_survives(self):
        starts = [0.0] * 1 + [10.0 * k for k in range(1, 15)] + [50000.0 + 10.0 * k for k in range(15)]  # two dense clusters, one idle day
        out = runs.rescale_starts(self.sessions(starts), span=1200.0)
        self.assertGreater(runs.start_dispersion(out, 60.0), 2.0)

    def test_all_sessions_starting_together_stay_together(self):
        out = runs.rescale_starts(self.sessions([7.0, 7.0, 7.0]), span=1200.0)
        self.assertEqual([s.start for s in out], [7.0, 7.0, 7.0])

    def test_no_sessions_give_no_starts(self):
        self.assertEqual(runs.rescale_starts([]), [])


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.block = random_sessions(60, seed=4)
        self.arms = runs.make_arms(self.block, span=1200.0)

    def test_same_sessions_in_the_same_order(self):
        self.assertEqual([s.session_id for s in self.arms["original"]], [s.session_id for s in self.arms["uniform"]])
        self.assertEqual(sorted(s.session_id for s in self.arms["original"]), sorted(s.session_id for s in self.block))

    def test_within_session_offsets_are_identical_in_both_arms(self):
        for o, u in zip(self.arms["original"], self.arms["uniform"]):
            self.assertTrue(np.array_equal(o.offsets, u.offsets))
            self.assertLessEqual(float(np.diff(o.offsets).max(initial=0.0)), config.MAX_WITHIN_SESSION_GAP + 1e-9)  # capped for both; the slack is float rounding

    def test_both_arms_span_the_same_time(self):
        for arm in self.arms.values():
            starts = [s.start for s in arm]
            self.assertAlmostEqual(max(starts) - min(starts), 1200.0, places=6)
        self.assertEqual(min(s.start for s in self.arms["original"]), min(s.start for s in self.arms["uniform"]))

    def test_uniform_arm_has_equal_spacing(self):
        gaps = np.diff([s.start for s in self.arms["uniform"]])
        np.testing.assert_allclose(gaps, gaps[0], atol=1e-6)

    def test_original_arm_is_more_clumped_than_the_uniform_arm(self):
        self.assertGreater(runs.start_dispersion(self.arms["original"]), 2 * runs.start_dispersion(self.arms["uniform"]))

    def test_tokens_are_untouched(self):
        by_id = {s.session_id: s for s in self.block}
        for arm in self.arms.values():
            for s in arm:
                self.assertTrue(np.array_equal(s.input_tokens, by_id[s.session_id].input_tokens))


class DispersionTests(unittest.TestCase):
    def test_even_starts_have_near_zero_dispersion(self):
        sessions = [make_session(f"s{i}", 100.0 + i * 30.0, [0.0]) for i in range(41)]  # 41 starts over 1200 s
        self.assertLess(runs.start_dispersion(sessions, 60.0), 0.2)

    def test_clustered_starts_have_high_dispersion(self):
        sessions = [make_session(f"s{i}", 0.0 + i * 0.1, [0.0]) for i in range(39)] + [make_session("last", 1200.0, [0.0])]
        self.assertGreater(runs.start_dispersion(sessions, 60.0), 10.0)

    def test_matches_a_hand_count(self):
        sessions = [make_session(f"s{i}", t, [0.0]) for i, t in enumerate([0.0, 10.0, 20.0, 130.0, 180.0])]  # bins of 60 s: 3, 0, 2 (the 180 s start is clipped in)
        counts = np.array([3, 0, 2])
        self.assertAlmostEqual(runs.start_dispersion(sessions, 60.0), counts.var() / counts.mean())

    def test_clumping_check(self):
        share, ok = runs.clumping_check([5.0, 4.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual((share, ok), (0.5, True))  # 5 and 4 are at least twice 1; the others are not
        self.assertEqual(runs.clumping_check([1.0, 1.1], [1.0, 1.0])[1], False)
        self.assertEqual(runs.clumping_check([3.0], [0.0])[1], True)
        self.assertEqual(runs.clumping_check([0.0], [0.0])[1], False)  # no clumping at all is not a pass


class StretchTests(unittest.TestCase):
    def test_evenly_spaced_and_not_overlapping(self):
        self.assertEqual(runs.stretch_starts(100, 20, 3), [0, 40, 80])
        self.assertEqual(runs.stretch_starts(100, 20, 5), [0, 20, 40, 60, 80])
        self.assertEqual(runs.stretch_starts(100, 20, 1), [0])

    def test_never_overlaps_for_many_sizes(self):
        for m in range(10, 120, 7):
            for k in range(1, 6):
                for n in range(1, m // k + 1):
                    starts = runs.stretch_starts(m, n, k)
                    self.assertTrue(all(b - a >= n for a, b in zip(starts, starts[1:])), (m, n, k, starts))
                    self.assertTrue(starts[0] == 0 and starts[-1] + n <= m)

    def test_too_many_sessions_reports_the_largest_n_that_fits(self):
        with self.assertRaises(ValueError) as caught:
            runs.stretch_starts(100, 20, 6)
        self.assertIn("largest N that fits is 16", str(caught.exception))
        self.assertEqual(runs.largest_n_that_fits(100, 6), 16)

    def test_stretches_are_consecutive_sessions_in_start_order(self):
        sessions = random_sessions(100, seed=9)
        shuffled = list(reversed(sessions))
        stretches = runs.choose_stretches(shuffled, 20, 3)
        ordered = runs.sort_by_start(sessions)
        self.assertEqual([[s.session_id for s in st] for st in stretches],
                         [[s.session_id for s in ordered[i:i + 20]] for i in (0, 40, 80)])

    def test_pilot_block_is_the_first_sessions_and_leaves_the_rest(self):
        sessions = random_sessions(100, seed=3)
        pilot, rest = runs.reserve_pilot_block(sessions, size=30)
        self.assertEqual(len(pilot), 30)
        self.assertEqual({s.session_id for s in pilot} | {s.session_id for s in rest}, {s.session_id for s in sessions})
        self.assertEqual({s.session_id for s in pilot} & {s.session_id for s in rest}, set())
        self.assertLessEqual(max(s.start for s in pilot), min(s.start for s in rest))
        with self.assertRaises(ValueError):
            runs.reserve_pilot_block(sessions, size=100)


class UniformStartTimesTests(unittest.TestCase):
    def test_matches_linspace_reference(self):
        np.testing.assert_allclose(runs.uniform_start_times(10.0, 110.0, 5), np.linspace(10.0, 110.0, 5), rtol=0, atol=1e-12)

    def test_single_session_is_unchanged(self):
        self.assertEqual(runs.uniform_start_times(7.0, 7.0, 1).tolist(), [7.0])

    def test_two_sessions_keep_both_ends(self):
        self.assertEqual(runs.uniform_start_times(3.0, 9.0, 2).tolist(), [3.0, 9.0])


class UniformSessionsTests(unittest.TestCase):
    def setUp(self):
        self.original = random_sessions(200, seed=3)
        self.result = runs.uniform_sessions(self.original)
        self.by_id = {s.session_id: s for s in self.original}

    def test_every_within_session_offset_is_kept_exactly(self):
        for new in self.result:
            old = self.by_id[new.session_id]
            self.assertTrue(np.array_equal(new.offsets, old.offsets))  # bit-for-bit, so every gap is identical
            self.assertTrue(np.array_equal(np.diff(new.offsets), np.diff(old.offsets)))

    def test_within_session_gaps_in_absolute_time_match_to_float_precision(self):
        for new in self.result:
            old = self.by_id[new.session_id]
            np.testing.assert_allclose(np.diff(new.start + new.offsets), np.diff(old.start + old.offsets), rtol=0, atol=1e-5)  # epoch floats lose about 2e-7 s

    def test_order_tokens_and_span_are_kept(self):
        old_order = [s.session_id for s in sorted(self.original, key=lambda s: (s.start, s.session_id))]
        self.assertEqual([s.session_id for s in self.result], old_order)  # same sessions, same order
        for new in self.result:
            old = self.by_id[new.session_id]
            self.assertTrue(np.array_equal(new.input_tokens, old.input_tokens))
            self.assertTrue(np.array_equal(new.output_tokens, old.output_tokens))
        old_starts = sorted(s.start for s in self.original)
        self.assertEqual(self.result[0].start, old_starts[0])
        self.assertAlmostEqual(self.result[-1].start, old_starts[-1], places=6)

    def test_starts_are_evenly_spaced(self):
        gaps = np.diff([s.start for s in self.result])
        np.testing.assert_allclose(gaps, gaps[0], rtol=0, atol=1e-6)
        self.assertGreater(gaps[0], 0)

    def test_clustered_input_becomes_spread_out(self):
        clustered = [make_session(f"c{i}", 1000.0 + i * 0.001, [0.0, 5.0]) for i in range(9)] + [make_session("far", 2000.0, [0.0])]
        result = runs.uniform_sessions(clustered)
        self.assertEqual([round(s.start, 6) for s in result], [round(1000.0 + k * (1000.0 / 9) , 6) for k in range(10)])

    def test_input_is_not_modified(self):
        before = [s.start for s in self.original]
        runs.uniform_sessions(self.original)
        self.assertEqual([s.start for s in self.original], before)

    def test_no_sessions_give_none_and_one_session_keeps_its_start(self):
        self.assertEqual(runs.uniform_sessions([]), [])
        one = make_session("a", 5.0, [0.0, 1.0])
        self.assertEqual(runs.uniform_sessions([one])[0].start, 5.0)


if __name__ == "__main__":
    unittest.main()
