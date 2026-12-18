"""Synthetic sessions, trace records and window tables shared by the tests."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from goodput.schedule.windows import FEATURE_NAMES

from goodput.data.traces import Session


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
    """Return n sessions with clustered random starts and random within-session gaps; later calls reuse part of the earlier prompt."""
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


def synthetic_table(split, seed, n_runs=4, n_windows=14, noise=0.05):
    """A window table whose goodput is a clear function of two features, with the large limit better in the busy windows."""
    rng = np.random.default_rng(seed)
    rows = []
    run_id = 0
    for stretch in range(n_runs // 4 + 1):
        for arm in ("original", "uniform"):
            for limit in ("small", "large"):
                if run_id >= n_runs:
                    break
                for window in range(n_windows):
                    features = rng.random(len(FEATURE_NAMES)) * 10
                    features[FEATURE_NAMES.index("token_limit")] = config.TOKEN_LIMITS[limit]
                    busy = features[0]
                    goodput = 0.3 * busy + (0.5 if limit == "large" and busy > 5 else 0.0) + rng.normal(0, noise)
                    rows.append({"run_id": f"{split}-{run_id}", "replay_run": run_id, "split": split, "stretch": stretch, "arm": arm,
                                 "limit": limit, "window_index": window, **dict(zip(FEATURE_NAMES, features)), "goodput": goodput})
                run_id += 1
    return pd.DataFrame(rows)
