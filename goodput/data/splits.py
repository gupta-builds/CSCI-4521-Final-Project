"""Split sessions into train, validation and test sets, 70/15/15 by session, seeded."""
from __future__ import annotations

from typing import Sequence

import numpy as np

import config
from goodput.data.traces import Session


def split_sizes(n_sessions: int, fractions: Sequence[float] = config.SPLIT_FRACTIONS) -> tuple[int, int, int]:
    """Sizes of the three splits: the first two are rounded, the test split takes the rest."""
    n_train = round(fractions[0] * n_sessions)
    n_validation = round(fractions[1] * n_sessions)
    return n_train, n_validation, n_sessions - n_train - n_validation  # sizes always add up to n_sessions


def split_sessions(
    sessions: Sequence[Session],
    seed: int = config.SEED,
    fractions: Sequence[float] = config.SPLIT_FRACTIONS,
) -> dict[str, list[Session]]:
    """Random split by session, so no session appears in two splits."""
    ids = [s.session_id for s in sessions]
    if len(set(ids)) != len(ids):
        raise ValueError("session ids must be unique")
    ordered = sorted(sessions, key=lambda s: s.session_id)  # input order must not change the split
    order = np.random.default_rng(seed).permutation(len(ordered))  # a fixed seed gives the same split on every machine
    n_train, n_validation, _ = split_sizes(len(ordered), fractions)
    bounds = (0, n_train, n_train + n_validation, len(ordered))
    return {
        name: [ordered[i] for i in order[bounds[k]:bounds[k + 1]]]
        for k, name in enumerate(config.SPLIT_NAMES)
    }
