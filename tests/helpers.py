"""Synthetic sessions shared by the tests."""
import numpy as np

from goodput.traces import Session


def make_session(session_id: str, start: float, offsets, input_tokens=None, output_tokens=None,
                 prefix_tokens=None, provider="claude", user="u1") -> Session:
    """Build a Session from its start time and call offsets; token counts default to small constants."""
    offsets = np.asarray(offsets, dtype=np.float64)
    n = len(offsets)
    input_tokens = np.full(n, 100, dtype=np.int64) if input_tokens is None else np.asarray(input_tokens, dtype=np.int64)
    prefix = np.zeros(n, dtype=np.int64) if prefix_tokens is None else np.asarray(prefix_tokens, dtype=np.int64)
    return Session(
        session_id=session_id, provider=provider, user=user, start=float(start), offsets=offsets,
        input_tokens=input_tokens, prefix_tokens=prefix, new_tokens=input_tokens - prefix,
        output_tokens=np.full(n, 10, dtype=np.int64) if output_tokens is None else np.asarray(output_tokens, dtype=np.int64),
    )


def random_sessions(n: int, seed: int = 0, epoch: float = 1.7e9, max_input: int = 5000) -> list[Session]:
    """n sessions with clustered random starts and random within-session gaps; later calls reuse part of the earlier prompt."""
    rng = np.random.default_rng(seed)
    starts = epoch + np.sort(rng.exponential(scale=500.0, size=n).cumsum() * (rng.random(n) < 0.7) + rng.random(n) * 100)
    sessions = []
    for i in range(n):
        n_calls = int(rng.integers(1, 8))
        gaps = rng.exponential(scale=20.0, size=n_calls - 1)
        offsets = np.concatenate([[0.0], gaps.cumsum()])
        inputs = rng.integers(max(100, max_input // 50), max_input, n_calls)
        prefix = (inputs * rng.random(n_calls) * 0.9).astype(np.int64)
        prefix[0] = 0 if i % 2 else prefix[0] // 2
        sessions.append(make_session(f"s{i:04d}", starts[i], offsets, input_tokens=inputs, output_tokens=rng.integers(1, 300, n_calls),
                                     prefix_tokens=prefix, provider="claude" if i % 3 else "codex", user=f"u{i % 5}"))
    return sessions
