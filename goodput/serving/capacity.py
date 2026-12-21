"""How much KV cache a GPU holds and how many sessions are in flight at each pilot rung."""

import warnings

import numpy as np

import config
from goodput.schedule.runs import cap_gaps

BYTES_PER_GIB = 1024 ** 3  # GPU memory is quoted in GB but is sold as GiB
BYTES_PER_GB = 10 ** 9  # the weights are quoted in decimal GB


def kv_capacity_tokens(
    vram_gb,
    weights_gb=config.WEIGHTS_GB,
    utilization=config.GPU_MEMORY_UTILIZATION,
    bytes_per_token=config.KV_BYTES_PER_TOKEN,
):
    """Tokens of KV cache that fit: (VRAM x utilization - weights) divided by bytes per token. An upper bound: activations take some too."""
    free_bytes = vram_gb * BYTES_PER_GIB * utilization - weights_gb * BYTES_PER_GB
    return max(0, int(free_bytes // bytes_per_token))


def median_session_context(sessions):
    """Median tokens a session holds in the KV cache at its end (last prompt plus last output)."""
    return float(np.median([s.input_tokens[-1] + s.output_tokens[-1] for s in sessions]))


def sessions_that_fit(capacity_tokens, tokens_per_session):
    """How many sessions of the given size fit in the KV cache at once."""
    return int(capacity_tokens // tokens_per_session)


def mean_capped_duration(sessions, max_gap=config.MAX_WITHIN_SESSION_GAP):
    """Mean seconds from a session's first to last call after gaps are capped (generation time not included)."""
    return float(np.mean([cap_gaps(s, max_gap).duration for s in sessions]))


def suggested_rungs(
    capacity_tokens,
    tokens_per_session,
    mean_duration,
    pilot_span=config.PILOT_SPAN_SECONDS,
    fractions=config.SUGGESTED_KV_FRACTIONS,
):
    """Rungs whose KV demand (sessions in flight x tokens per session) is closest to each fraction of capacity, rounded to 10, at most 240."""
    demand_per_rung = mean_duration / pilot_span * tokens_per_session  # tokens of demand that each rung adds
    rungs = set()
    for fraction in fractions:
        exact = fraction * capacity_tokens / demand_per_rung
        rounded = int(round(exact / config.RUNG_ROUNDING)) * config.RUNG_ROUNDING
        rungs.add(min(max(rounded, config.RUNG_ROUNDING), config.MAX_SUGGESTED_RUNG))
    if len(rungs) < len(fractions):
        warnings.warn(f"{len(fractions)} KV fractions gave only {len(rungs)} distinct rungs: {sorted(rungs)}", UserWarning, stacklevel=2)
    return sorted(rungs)


def concurrent_sessions(n_sessions, span_seconds, mean_duration):
    """Sessions in flight on average: the start rate times how long a session lasts (Little's law)."""
    return n_sessions / span_seconds * mean_duration
