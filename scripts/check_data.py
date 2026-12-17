"""Reproduce the measured facts about the TraceLab file: aggregates only, never a value from the trace."""
import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput import traces

# Counts measured earlier by the team, as (name, value, decimals to compare).
EXPECTED = [
    ("sessions", 8058, 0),
    ("rounds", 665453, 0),
    ("claude sessions", 5319, 0),
    ("codex sessions", 2739, 0),
    ("sessions with round indices 0..n-1", 7981, 0),
    ("rows where input != prefix + new", None, 0),  # no expected value: the count is printed
    ("prefix share of all input tokens", 0.956, 3),
    ("old pool sessions (drop long sessions)", 1555, 0),
    ("old pool calls", 8244, 0),
    ("old pool median calls per session", 4, 0),
    ("old pool 99th percentile calls per session", 28, 0),
    ("all sessions median calls per session", 16, 0),
    ("all sessions 99th percentile calls per session", 1130, 0),
    ("pool sessions (truncate)", 6810, 0),
    ("pool calls", 36296, 0),
    ("pool users", 51, 0),
    ("pool median calls per session", 3, 0),
    ("pool input tokens median", 21628, 0),
    ("pool new tokens median", 1732, 0),
    ("pool new tokens 90th percentile", 12162, 0),
    ("pool new tokens mean", 4137, 0),
    ("claude sessions with round 0 prefix > 0", 0.59, 2),
    ("codex sessions with round 0 prefix > 0", 0.98, 2),
    ("round 0 prefix median (all sessions, zeros included)", 7600, -2),  # about 7.6k: compare to the nearest hundred
    ("old pool gap median (s)", 7, 0),
    ("old pool gap 90th percentile (s)", 55, 0),
    ("old pool gap 99th percentile (s)", 732, 0),
    ("old pool gap max (s)", 333045, 0),
    ("old pool share of gaps over 60 s", 0.093, 3),
    ("old pool active days (UTC+2)", 223, 0),  # the earlier day counts reproduce on the old pool at UTC+2, not on the new pool
    ("old pool most sessions started in one day (UTC+2)", 170, 0),
    ("pool top user share of sessions", 0.248, 3),
]


def build_pool(by_session: dict, truncate: bool) -> list:
    """Sessions of the pool under one rule (truncate or drop)."""
    pool = []
    for session_id, rounds in by_session.items():
        kept = traces.keep_replayable_calls(rounds, config.CONTEXT_WINDOW, truncate)
        if kept:
            pool.append(traces.build_session(session_id, kept))
    return pool


def round_zero_prefix_share(by_session: dict, provider: str) -> float:
    """Share of a provider's sessions whose round 0 has prefix_tokens > 0."""
    firsts = [min(rs, key=lambda r: r.round_index) for rs in by_session.values() if rs[0].provider == provider]
    return float(np.mean([r.prefix_tokens > 0 for r in firsts]))


def measure(path: Path) -> dict:
    """Every fact in EXPECTED, measured on the file at path."""
    rounds = list(traces.read_rounds(path))
    by_session = traces.group_by_session(iter(rounds))
    calls_per_session = np.array([len(rs) for rs in by_session.values()])
    old_pool, pool = build_pool(by_session, truncate=False), build_pool(by_session, truncate=True)
    provider_counts = Counter(rs[0].provider for rs in by_session.values())
    gaps = np.concatenate([np.diff(s.offsets) for s in old_pool]) if old_pool else np.zeros(0)
    pool_calls = np.array([s.n_calls for s in pool])
    old_calls = np.array([s.n_calls for s in old_pool])
    pool_new = np.concatenate([s.new_tokens for s in pool])
    days = Counter(int(s.start // 86400) for s in pool)  # UTC calendar days
    users = Counter(s.user for s in pool)
    firsts = [min(rs, key=lambda r: r.round_index) for rs in by_session.values()]
    old_days = Counter(int((s.start + 2 * 3600) // 86400) for s in old_pool)  # days counted in UTC+2
    return {
        "sessions": len(by_session),
        "rounds": len(rounds),
        "claude sessions": provider_counts["claude"],
        "codex sessions": provider_counts["codex"],
        "sessions with round indices 0..n-1": sum(traces.has_complete_indices(rs) for rs in by_session.values()),
        "rows where input != prefix + new": sum(r.input_tokens != r.prefix_tokens + r.new_tokens for r in rounds),
        "prefix share of all input tokens": sum(r.prefix_tokens for r in rounds) / sum(r.input_tokens for r in rounds),
        "old pool sessions (drop long sessions)": len(old_pool),
        "old pool calls": int(old_calls.sum()),
        "old pool median calls per session": float(np.median(old_calls)),
        "old pool 99th percentile calls per session": float(np.percentile(old_calls, 99)),
        "all sessions median calls per session": float(np.median(calls_per_session)),
        "all sessions 99th percentile calls per session": float(np.percentile(calls_per_session, 99)),
        "pool sessions (truncate)": len(pool),
        "pool calls": int(pool_calls.sum()),
        "pool users": len(users),
        "pool median calls per session": float(np.median(pool_calls)),
        "pool input tokens median": float(np.median(np.concatenate([s.input_tokens for s in pool]))),
        "pool new tokens median": float(np.median(pool_new)),
        "pool new tokens 90th percentile": float(np.percentile(pool_new, 90)),
        "pool new tokens mean": float(pool_new.mean()),
        "claude sessions with round 0 prefix > 0": round_zero_prefix_share(by_session, "claude"),
        "codex sessions with round 0 prefix > 0": round_zero_prefix_share(by_session, "codex"),
        "round 0 prefix median (all sessions, zeros included)": float(np.median([r.prefix_tokens for r in firsts])),
        "old pool gap median (s)": float(np.median(gaps)),
        "old pool gap 90th percentile (s)": float(np.percentile(gaps, 90)),
        "old pool gap 99th percentile (s)": float(np.percentile(gaps, 99)),
        "old pool gap max (s)": float(gaps.max()),
        "old pool share of gaps over 60 s": float((gaps > 60).mean()),
        "old pool active days (UTC+2)": len(old_days),
        "old pool most sessions started in one day (UTC+2)": max(old_days.values()),
        "pool top user share of sessions": users.most_common(1)[0][1] / len(pool),
        # extra facts that the README quotes
        "pool active days (UTC)": len(days),
        "pool most sessions started in one day (UTC)": max(days.values()),
        "pool codex share of sessions": sum(s.provider == "codex" for s in pool) / len(pool),
        "pool codex share of calls": sum(s.n_calls for s in pool if s.provider == "codex") / int(pool_calls.sum()),
        "pool sessions cut by truncation": sum(1 for s in pool if s.session_id in by_session and s.n_calls < len(by_session[s.session_id])),
    }


def matches(measured: float, expected: float, decimals: int) -> bool:
    """True when the measured number is within half a unit of the expected number's last decimal place."""
    return abs(measured - expected) <= 0.5 * 10.0 ** (-decimals) + 1e-9


EXPECTED_SHA256 = "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"  # hash of the TraceLab v0.0.2 file the counts above come from


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB pieces so a large file does not fill memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def hash_matches(path: Path, expected: str = EXPECTED_SHA256) -> bool:
    """True when the file's SHA-256 equals the expected hash."""
    return sha256_of(path) == expected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--hash", action="store_true", help="only compare the file's SHA-256 with the expected one and print match or mismatch")
    args = parser.parse_args()
    path = args.path
    if args.hash:
        print("match" if hash_matches(path) else "mismatch")
        return
    measured = measure(path)
    print(f"{'fact':55s} {'expected':>12s} {'mine':>12s}  match")
    mismatches = 0
    for name, expected, decimals in EXPECTED:
        value = measured[name]
        if expected is None:
            print(f"{name:55s} {'-':>12s} {value:>12,}")
            continue
        ok = matches(value, expected, decimals)
        mismatches += not ok
        print(f"{name:55s} {expected:>12,} {value:>12,.3f}  {'yes' if ok else 'NO'}")
    print("\nextra facts for the README and report")
    for name in ("pool codex share of sessions", "pool codex share of calls", "pool sessions cut by truncation",
                 "pool active days (UTC)", "pool most sessions started in one day (UTC)"):
        print(f"{name:55s} {measured[name]:>12,.3f}")
    print(f"\n{mismatches} fact(s) differ from the expected numbers.")


if __name__ == "__main__":
    main()
