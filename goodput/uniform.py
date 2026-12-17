"""Uniform session start times: same sessions and order, same total span, starts evenly spaced, within-session gaps unchanged."""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from goodput.traces import Session


def uniform_start_times(first_start: float, last_start: float, n_sessions: int) -> np.ndarray:
    """n_sessions start times evenly spaced from first_start to last_start, both included."""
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
