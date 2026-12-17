"""Tests for goodput.splits: stated sizes, no overlap, seeded and order-independent."""
import unittest

import config
from goodput import splits
from helpers import random_sessions


class SplitSizeTests(unittest.TestCase):
    def test_sizes_match_stated_fractions_for_1000(self):
        self.assertEqual(splits.split_sizes(1000), (700, 150, 150))  # reference: 70/15/15 of 1000 by hand

    def test_sizes_for_the_real_pool_size(self):
        n_train, n_validation, n_test = splits.split_sizes(1555)  # sessions that fit a 32768 context window
        self.assertEqual((n_train, n_validation, n_test), (1088, 233, 234))
        self.assertEqual(n_train + n_validation + n_test, 1555)

    def test_sizes_always_sum_and_stay_within_one_of_exact(self):
        for n in (1, 2, 3, 7, 10, 99, 100, 101, 1555):
            sizes = splits.split_sizes(n)
            self.assertEqual(sum(sizes), n)
            for size, fraction in zip(sizes, config.SPLIT_FRACTIONS):
                self.assertLessEqual(abs(size - fraction * n), 1.0)


class SplitSessionsTests(unittest.TestCase):
    def setUp(self):
        self.sessions = random_sessions(1000, seed=1)

    def ids(self, result):
        return {name: {s.session_id for s in group} for name, group in result.items()}

    def test_split_matches_stated_sizes(self):
        result = splits.split_sessions(self.sessions)
        self.assertEqual([len(result[name]) for name in config.SPLIT_NAMES], [700, 150, 150])

    def test_no_session_appears_in_two_splits_and_none_is_lost(self):
        ids = self.ids(splits.split_sessions(self.sessions))
        train, validation, test = (ids[name] for name in config.SPLIT_NAMES)
        self.assertEqual(train & validation, set())
        self.assertEqual(train & test, set())
        self.assertEqual(validation & test, set())
        self.assertEqual(train | validation | test, {s.session_id for s in self.sessions})

    def test_same_seed_same_split(self):
        self.assertEqual(self.ids(splits.split_sessions(self.sessions)), self.ids(splits.split_sessions(self.sessions)))

    def test_input_order_does_not_change_split(self):
        reversed_input = list(reversed(self.sessions))
        self.assertEqual(self.ids(splits.split_sessions(self.sessions)), self.ids(splits.split_sessions(reversed_input)))

    def test_different_seed_changes_split(self):
        self.assertNotEqual(self.ids(splits.split_sessions(self.sessions, seed=1)), self.ids(splits.split_sessions(self.sessions, seed=2)))

    def test_default_seed_is_4521(self):
        self.assertEqual(self.ids(splits.split_sessions(self.sessions)), self.ids(splits.split_sessions(self.sessions, seed=4521)))

    def test_duplicate_session_ids_rejected(self):
        with self.assertRaises(ValueError):
            splits.split_sessions(self.sessions + self.sessions[:1])

    def test_split_is_not_sorted_by_time(self):
        train = splits.split_sessions(self.sessions)["train"]
        starts = [s.start for s in train]
        self.assertNotEqual(starts, sorted(starts))  # a random split, not the first 70 percent in time

    def test_sessions_are_returned_unchanged(self):
        by_id = {s.session_id: s for s in self.sessions}
        for group in splits.split_sessions(self.sessions).values():
            for s in group:
                self.assertIs(s, by_id[s.session_id])


if __name__ == "__main__":
    unittest.main()
