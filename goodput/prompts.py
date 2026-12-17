"""Prompt token ids that reproduce the recorded prefix reuse: one shared sequence per provider, fresh tokens for the rest."""
from __future__ import annotations

import zlib

import numpy as np

import config

PURPOSE_PROVIDER = 0  # first number in a SeedSequence: which kind of random draw
PURPOSE_FRESH = 1


def stable_hash(text: str) -> int:
    """CRC32 of the text; unlike Python's hash() it is the same in every process."""
    return zlib.crc32(text.encode("utf-8"))


def provider_sequence(provider: str, seed: int = config.SEED, length: int = config.CONTEXT_WINDOW) -> np.ndarray:
    """The one fixed random sequence of a provider, shared by all its sessions (the shared system prompt)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, PURPOSE_PROVIDER, stable_hash(provider)]))
    return rng.integers(0, config.PROMPT_ID_LIMIT, size=length, dtype=np.int32)


def fresh_tokens(session_id: str, round_index: int, count: int, seed: int = config.SEED) -> np.ndarray:
    """Random ids that belong to one round of one session; the same call always gives the same ids."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, PURPOSE_FRESH, stable_hash(session_id), round_index]))
    return rng.integers(0, config.PROMPT_ID_LIMIT, size=count, dtype=np.int32)


def first_prompt(shared_ids: np.ndarray, session_id: str, prefix_tokens: int, new_tokens: int, seed: int = config.SEED) -> np.ndarray:
    """Round 0: the provider's shared sequence cut to prefix_tokens, then new_tokens fresh ids."""
    if prefix_tokens > len(shared_ids):
        raise ValueError("the recorded prefix is longer than the shared sequence")
    return np.concatenate([shared_ids[:prefix_tokens], fresh_tokens(session_id, 0, new_tokens, seed)])


def next_prompt(previous: np.ndarray, session_id: str, round_index: int, prefix_tokens: int, new_tokens: int, seed: int = config.SEED) -> np.ndarray:
    """Later round: keep the first prefix_tokens ids of the previous prompt, then add the new ids."""
    if prefix_tokens <= len(previous):
        kept = previous[:prefix_tokens]
        fresh = fresh_tokens(session_id, round_index, new_tokens, seed)
    else:  # the call reuses more than the last prompt held: the extra ids stand for the previous output
        kept = previous
        fresh = fresh_tokens(session_id, round_index, (prefix_tokens - len(previous)) + new_tokens, seed)
    return np.concatenate([kept, fresh])


class PromptBuilder:
    """Builds the prompt of each request in the order a session sends them; remembers only the last prompt of each session."""

    def __init__(self, seed: int = config.SEED) -> None:
        self.seed = seed
        self.shared: dict[str, np.ndarray] = {}  # provider -> shared sequence
        self.previous: dict[str, np.ndarray] = {}  # session id -> its last prompt

    def build(self, session_id: str, provider: str, round_index: int, prefix_tokens: int, new_tokens: int, is_last_call: bool) -> np.ndarray:
        """Prompt ids for one request; its length is prefix_tokens + new_tokens."""
        if session_id not in self.previous:
            if provider not in self.shared:
                self.shared[provider] = provider_sequence(provider, self.seed)
            prompt = first_prompt(self.shared[provider], session_id, prefix_tokens, new_tokens, self.seed)
        else:
            prompt = next_prompt(self.previous[session_id], session_id, round_index, prefix_tokens, new_tokens, self.seed)
        if is_last_call:
            self.previous.pop(session_id, None)  # frees memory once a session is finished
        else:
            self.previous[session_id] = prompt
        return prompt
