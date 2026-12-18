"""Replay runs: cap long gaps, pick stretches of consecutive sessions, build the original and uniform arms (evenly spaced starts), check clumping."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Sequence

import numpy as np

import config
from goodput.data.traces import Session


def sort_by_start(sessions: Sequence[Session]) -> list[Session]:
    """Sessions in real start order (ties broken by id)."""
    return sorted(sessions, key=lambda s: (s.start, s.session_id))


def cap_gaps(session: Session, max_gap: float = config.MAX_WITHIN_SESSION_GAP) -> Session:
    """Shorten every gap between a session's calls to at most max_gap seconds."""
    # a long human pause would only leave the server idle, so the replay does not wait through it
    gaps = np.minimum(np.diff(session.offsets), max_gap)
    offsets = np.concatenate([[0.0], np.cumsum(gaps)])
    return replace(session, offsets=offsets)


def rescale_starts(sessions: Sequence[Session], span: float = config.SPAN_SECONDS, idle_cap: float = config.MAX_START_GAP) -> list[Session]:
    """Cap each gap between consecutive session starts at idle_cap, then stretch or shrink so first-to-last start is span."""
    ordered = sort_by_start(sessions)
    if not ordered:
        return []
    gaps = np.minimum(np.diff([s.start for s in ordered]), idle_cap)
    positions = np.concatenate([[0.0], np.cumsum(gaps)])
    scaled = positions * (span / positions[-1]) if positions[-1] > 0 else positions  # one shared factor keeps the real clumping
    return [replace(s, start=ordered[0].start + float(p)) for s, p in zip(ordered, scaled)]


def make_arms(block: Sequence[Session], span: float = config.SPAN_SECONDS) -> dict[str, list[Session]]:
    """Original and uniform arm for one stretch: same sessions, same order, same span, same within-session offsets."""
    capped = [cap_gaps(s) for s in block]
    original = rescale_starts(capped, span)
    return {"original": original, "uniform": uniform_sessions(original)}


def start_dispersion(sessions: Sequence[Session], bin_seconds: float = config.DISPERSION_BIN_SECONDS) -> float:
    """Index of dispersion (variance divided by mean) of the number of session starts per bin; 1 is Poisson, 0 is perfectly even."""
    starts = np.array(sorted(s.start for s in sessions))
    span = starts[-1] - starts[0]
    n_bins = max(1, math.ceil(span / bin_seconds))
    index = np.minimum(((starts - starts[0]) // bin_seconds).astype(int), n_bins - 1)  # the last start sits on the edge of the last bin
    counts = np.bincount(index, minlength=n_bins)
    return float(counts.var() / counts.mean())


def clumping_check(original: Sequence[float], uniform: Sequence[float], min_ratio: float = config.MIN_DISPERSION_RATIO) -> tuple[float, bool]:
    """Share of stretches where the original arm is at least min_ratio times as clumped as the uniform arm, and whether that is half or more."""
    clumpier = [o > 0 and o >= min_ratio * u for o, u in zip(original, uniform)]
    share = float(np.mean(clumpier))
    return share, share >= 0.5


def largest_n_that_fits(n_sessions: int, n_stretches: int) -> int:
    """Most sessions per stretch such that n_stretches non-overlapping stretches fit in n_sessions."""
    return n_sessions // n_stretches


def stretch_starts(n_sessions: int, n_per_stretch: int, n_stretches: int) -> list[int]:
    """Indices where each stretch begins: evenly spaced over the split, never overlapping."""
    if n_per_stretch * n_stretches > n_sessions:
        raise ValueError(f"{n_stretches} stretches of {n_per_stretch} sessions do not fit in {n_sessions} sessions; "
                         f"the largest N that fits is {largest_n_that_fits(n_sessions, n_stretches)}")
    if n_stretches == 1:
        return [0]
    return [(j * (n_sessions - n_per_stretch)) // (n_stretches - 1) for j in range(n_stretches)]  # first at 0, last ends at the end


def choose_stretches(sessions: Sequence[Session], n_per_stretch: int, n_stretches: int) -> list[list[Session]]:
    """Each stretch is n_per_stretch consecutive sessions in real start order, spread evenly over the split."""
    ordered = sort_by_start(sessions)
    return [ordered[i:i + n_per_stretch] for i in stretch_starts(len(ordered), n_per_stretch, n_stretches)]


def reserve_pilot_block(train_sessions: Sequence[Session], size: int = max(config.PILOT_RUNGS)) -> tuple[list[Session], list[Session]]:
    """Set aside the first `size` train sessions (in start order) for the pilot; the rest stay for the benchmark."""
    ordered = sort_by_start(train_sessions)  # the pilot sets the latency targets, so the benchmark must never replay these sessions
    if len(ordered) <= size:
        raise ValueError(f"the train split has {len(ordered)} sessions, not enough to reserve {size} for the pilot")
    return ordered[:size], ordered[size:]


def uniform_start_times(first_start: float, last_start: float, n_sessions: int) -> np.ndarray:
    """Start times of n_sessions sessions evenly spaced from first_start to last_start, both included."""
    if n_sessions == 1:
        return np.array([first_start])  # one session has no span to spread
    return first_start + np.arange(n_sessions) * ((last_start - first_start) / (n_sessions - 1))


def uniform_sessions(sessions: Sequence[Session]) -> list[Session]:
    """Respace session starts evenly over the original span; keep session order and every offset."""
    ordered = sorted(sessions, key=lambda s: (s.start, s.session_id))  # original order of starts
    if not ordered:
        return []
    starts = uniform_start_times(ordered[0].start, ordered[-1].start, len(ordered))
    return [replace(s, start=float(t)) for s, t in zip(ordered, starts)]  # offsets are shared, so gaps cannot change
