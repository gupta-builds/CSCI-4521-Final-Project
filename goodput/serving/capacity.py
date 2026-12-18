"""How much KV cache a GPU holds and how many sessions are in flight at each pilot rung."""
from __future__ import annotations

from typing import Sequence

import numpy as np

import config
from goodput.schedule.runs import cap_gaps
from goodput.data.traces import Session

BYTES_PER_GIB = 1024 ** 3  # GPU memory is quoted in GB but is sold as GiB
BYTES_PER_GB = 10 ** 9  # the weights are quoted in decimal GB


def kv_capacity_tokens(
    vram_gb: float,
    weights_gb: float = config.WEIGHTS_GB,
    utilization: float = config.GPU_MEMORY_UTILIZATION,
    bytes_per_token: int = config.KV_BYTES_PER_TOKEN,
) -> int:
    """Tokens of KV cache that fit: (VRAM x utilization - weights) divided by bytes per token. An upper bound: activations take some too."""
    free_bytes = vram_gb * BYTES_PER_GIB * utilization - weights_gb * BYTES_PER_GB
    return max(0, int(free_bytes // bytes_per_token))


def median_session_context(sessions: Sequence[Session]) -> float:
    """Median tokens a session holds in the KV cache at its end (last prompt plus last output)."""
    return float(np.median([s.input_tokens[-1] + s.output_tokens[-1] for s in sessions]))


def sessions_that_fit(capacity_tokens: int, tokens_per_session: float) -> int:
    """How many sessions of the given size fit in the KV cache at once."""
    return int(capacity_tokens // tokens_per_session)


def mean_capped_duration(sessions: Sequence[Session], max_gap: float = config.MAX_WITHIN_SESSION_GAP) -> float:
    """Mean seconds from a session's first to last call after gaps are capped (generation time not included)."""
    return float(np.mean([cap_gaps(s, max_gap).duration for s in sessions]))


def suggested_rungs(
    capacity_tokens: int,
    tokens_per_session: float,
    mean_duration: float,
    pilot_span: float = config.PILOT_SPAN_SECONDS,
    fractions: Sequence[float] = config.SUGGESTED_KV_FRACTIONS,
) -> list[int]:
    """Rungs whose KV demand (sessions in flight x tokens per session) is closest to each fraction of capacity, rounded to 10, at most 240."""
    demand_per_rung = mean_duration / pilot_span * tokens_per_session  # tokens of demand that each rung adds
    rungs = set()
    for fraction in fractions:
        exact = fraction * capacity_tokens / demand_per_rung
        rounded = int(round(exact / config.RUNG_ROUNDING)) * config.RUNG_ROUNDING
        rungs.add(min(max(rounded, config.RUNG_ROUNDING), config.MAX_SUGGESTED_RUNG))
    return sorted(rungs)


def concurrent_sessions(n_sessions: int, span_seconds: float, mean_duration: float) -> float:
    """Sessions in flight on average: the start rate times how long a session lasts (Little's law)."""
    return n_sessions / span_seconds * mean_duration
