"""Tests for the prompt builder: exact lengths, reproducibility, and the recorded prefix reuse."""
import subprocess
import sys
import unittest

import numpy as np

import config
from goodput import prompts
from helpers import make_session


def shared_leading_tokens(a: np.ndarray, b: np.ndarray) -> int:
    """How many ids at the start of both prompts are equal."""
    n = min(len(a), len(b))
    differs = np.flatnonzero(a[:n] != b[:n])
    return int(differs[0]) if len(differs) else n


def build_session_prompts(session, builder=None):
    """All prompts of a session, built in call order."""
    builder = builder or prompts.PromptBuilder()
    return [builder.build(session.session_id, session.provider, k, int(session.prefix_tokens[k]), int(session.new_tokens[k]), k == session.n_calls - 1)
            for k in range(session.n_calls)]


class SequenceTests(unittest.TestCase):
    def test_provider_sequence_shape_range_and_repeatability(self):
        seq = prompts.provider_sequence("claude")
        self.assertEqual(len(seq), 32768)
        self.assertTrue(seq.min() >= 0 and seq.max() < 150000)
        self.assertTrue(np.array_equal(seq, prompts.provider_sequence("claude")))

    def test_providers_and_seeds_differ(self):
        self.assertEqual(shared_leading_tokens(prompts.provider_sequence("claude"), prompts.provider_sequence("codex")), 0)
        self.assertEqual(shared_leading_tokens(prompts.provider_sequence("claude", seed=1), prompts.provider_sequence("claude", seed=2)), 0)

    def test_fresh_tokens_depend_on_session_and_round_only(self):
        a = prompts.fresh_tokens("s1", 3, 50)
        self.assertTrue(np.array_equal(a, prompts.fresh_tokens("s1", 3, 50)))
        self.assertFalse(np.array_equal(a, prompts.fresh_tokens("s2", 3, 50)))
        self.assertFalse(np.array_equal(a, prompts.fresh_tokens("s1", 4, 50)))
        self.assertTrue(np.array_equal(a[:20], prompts.fresh_tokens("s1", 3, 20)))  # asking for fewer gives a prefix

    def test_stable_hash_is_the_same_in_another_process(self):
        other = subprocess.run([sys.executable, "-I", "-c", "import zlib; print(zlib.crc32(b'session-abc'))"], capture_output=True, text=True, check=True)
        self.assertEqual(prompts.stable_hash("session-abc"), int(other.stdout))  # Python's hash() would differ between processes

    def test_prompt_id_limit_is_below_the_first_special_token(self):
        self.assertEqual(config.PROMPT_ID_LIMIT, 150000)
        self.assertLess(config.PROMPT_ID_LIMIT, 151643)


class BuilderTests(unittest.TestCase):
    def setUp(self):
        # round 0 reuses 300 shared tokens; round 1 reuses 250 (less than the 400 before); round 2 reuses 900 (more than the 600 before)
        self.session = make_session("a", 0.0, [0.0, 1.0, 2.0, 3.0], input_tokens=[400, 600, 1000, 1200],
                                    prefix_tokens=[300, 250, 900, 1000], provider="claude")
        self.built = build_session_prompts(self.session)

    def test_length_equals_recorded_input_tokens(self):
        self.assertEqual([len(p) for p in self.built], [400, 600, 1000, 1200])

    def test_ids_are_in_range(self):
        for p in self.built:
            self.assertTrue(p.min() >= 0 and p.max() < config.PROMPT_ID_LIMIT)

    def test_same_seed_same_ids(self):
        again = build_session_prompts(self.session)
        for a, b in zip(self.built, again):
            self.assertTrue(np.array_equal(a, b))

    def test_other_seed_other_ids(self):
        other = build_session_prompts(self.session, prompts.PromptBuilder(seed=1))
        self.assertEqual(shared_leading_tokens(self.built[1], other[1]), 0)

    def test_successive_prompts_share_exactly_the_recorded_prefix(self):
        for k in range(1, 4):
            wanted = min(int(self.session.prefix_tokens[k]), len(self.built[k - 1]))
            self.assertEqual(shared_leading_tokens(self.built[k - 1], self.built[k]), wanted)

    def test_round_zero_starts_with_the_provider_sequence(self):
        shared = prompts.provider_sequence("claude")
        self.assertTrue(np.array_equal(self.built[0][:300], shared[:300]))
        self.assertEqual(shared_leading_tokens(self.built[0], shared), 300)  # the new part differs from the shared sequence

    def test_two_sessions_of_one_provider_share_their_round_zero_prefix(self):
        other = make_session("b", 5.0, [0.0], input_tokens=[800], prefix_tokens=[500], provider="claude")
        first_a, first_b = self.built[0], build_session_prompts(other)[0]
        self.assertEqual(shared_leading_tokens(first_a, first_b), 300)  # min(300, 500), then the sessions diverge

    def test_different_providers_do_not_share(self):
        other = make_session("c", 5.0, [0.0], input_tokens=[800], prefix_tokens=[500], provider="codex")
        self.assertEqual(shared_leading_tokens(self.built[0], build_session_prompts(other)[0]), 0)

    def test_builder_forgets_a_finished_session(self):
        builder = prompts.PromptBuilder()
        build_session_prompts(self.session, builder)
        self.assertEqual(builder.previous, {})

    def test_prefix_longer_than_shared_sequence_raises(self):
        with self.assertRaises(ValueError):
            prompts.first_prompt(np.zeros(10, dtype=np.int32), "s", 11, 1)

    def test_zero_prefix_and_zero_new_tokens(self):
        session = make_session("z", 0.0, [0.0, 1.0], input_tokens=[50, 50], prefix_tokens=[0, 50], provider="codex")
        built = build_session_prompts(session)
        self.assertEqual([len(p) for p in built], [50, 50])
        self.assertTrue(np.array_equal(built[0], built[1]))  # the second call reuses all of the first prompt


if __name__ == "__main__":
    unittest.main()
