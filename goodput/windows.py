"""Windows over a replay run: features known from the schedule, goodput labels measured, latency targets and feature scaling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

import config
from goodput.replay import RequestLog

# every feature comes from the schedule and the token limit, never from a measured latency, finish time or outcome
FEATURE_NAMES = (
    "request_count",  # requests scheduled in the window
    "mean_arrival_gap",  # mean seconds between consecutive scheduled sends; the window length when fewer than two
    "max_arrival_gap",
    "peak_rate",  # most requests scheduled in any one-second bin of the window
    "mean_new_tokens",  # new prompt tokens (newly_append) per request
    "max_new_tokens",
    "total_new_tokens",
    "mean_input_tokens",
    "mean_output_tokens",
    "max_output_tokens",
    "active_sessions",  # sessions with a send in the window, or whose first and last sends surround its start
    "prev_total_new_tokens",  # total_new_tokens of the previous window, 0 for the first
    "token_limit",  # max_num_batched_tokens of the run
    "total_new_tokens_over_limit",  # total_new_tokens divided by token_limit
)
PEAK_BIN_SECONDS = 1.0  # peak rate is the busiest one-second bin


@dataclass(frozen=True)
class Targets:
    """Latency targets in seconds: a request is good when it meets both."""
    first_token: float
    inter_token: float


@dataclass(frozen=True, eq=False)
class Windows:
    """Window table: one row per window, with its replay run for grouping and its index inside the run for pairing."""
    features: np.ndarray  # shape (n_windows, len(FEATURE_NAMES))
    goodput: np.ndarray  # good requests per second that finished in the window
    replay_run: np.ndarray  # run id of each window
    window_index: np.ndarray  # position of the window inside its run

    @property
    def n_windows(self) -> int:
        """Number of windows in the table."""
        return len(self.goodput)


def latency_targets(pilot_logs: Sequence[RequestLog], percentile: float = config.TARGET_PERCENTILE) -> Targets:
    """Targets at a percentile of the pilot's completed requests (rule fixed in config, then frozen)."""
    done = [log for log in pilot_logs if log.ok]  # failed requests have no latency
    if not done:
        raise ValueError("the pilot has no completed requests")
    return Targets(
        first_token=float(np.percentile([log.first_token_latency for log in done], percentile)),
        inter_token=float(np.percentile([log.mean_inter_token_latency for log in done], percentile)),
    )


def good_requests(logs: Sequence[RequestLog], targets: Targets) -> np.ndarray:
    """Boolean per request: completed and met both latency targets."""
    return np.array([
        log.ok and log.first_token_latency <= targets.first_token and log.mean_inter_token_latency <= targets.inter_token
        for log in logs
    ], dtype=bool)


def run_duration(logs: Sequence[RequestLog]) -> float:
    """Seconds from the start of the run to the last finish."""
    return max((log.finish_time for log in logs), default=0.0)


def goodput(logs: Sequence[RequestLog], targets: Targets, start: float, end: float) -> float:
    """Good requests that finish in [start, end), per second."""
    # a request counts in the window where it finishes, because that is when the server delivered it
    finish = np.array([log.finish_time for log in logs])
    count = np.count_nonzero(good_requests(logs, targets) & (finish >= start) & (finish < end))
    return float(count) / (end - start)


def count_windows(logs: Sequence[RequestLog], window_seconds: float = config.WINDOW_SECONDS) -> int:
    """Full windows inside the run; a partial window at the end is dropped."""
    # the run lasts until the last request finishes, so sends after the nominal 1,320 s fall in windows 44 and up and are kept
    return int(run_duration(logs) // window_seconds)


def window_features(logs: Sequence[RequestLog], token_limit: int, n_windows: int, window_seconds: float = config.WINDOW_SECONDS) -> np.ndarray:
    """One row of features per window, from the schedule and the token limit only (no latency, finish time or outcome)."""
    features = np.zeros((n_windows, len(FEATURE_NAMES)))
    planned = np.array([log.scheduled_time for log in logs])
    new = np.array([log.new_tokens for log in logs], dtype=np.float64)
    n_in = np.array([log.input_tokens for log in logs], dtype=np.float64)
    n_out = np.array([log.output_tokens for log in logs], dtype=np.float64)
    _, code = np.unique([log.session_id for log in logs], return_inverse=True)
    first_send = np.full(code.max(initial=-1) + 1, np.inf)  # earliest scheduled send of each session
    last_send = np.full(len(first_send), -np.inf)
    np.minimum.at(first_send, code, planned)
    np.maximum.at(last_send, code, planned)
    previous_total = 0.0
    for k in range(n_windows):
        start, end = k * window_seconds, (k + 1) * window_seconds
        arrived = (planned >= start) & (planned < end)  # start is in the window, end is in the next one
        times = np.sort(planned[arrived])
        gaps = np.diff(times)
        peak = np.bincount(((times - start) // PEAK_BIN_SECONDS).astype(int)).max() / PEAK_BIN_SECONDS if arrived.any() else 0.0
        surrounding = np.flatnonzero((first_send < start) & (last_send >= start))  # sessions that began earlier and send again later
        active = np.union1d(np.unique(code[arrived]), surrounding).size
        total = float(new[arrived].sum())
        features[k] = (
            arrived.sum(),
            gaps.mean() if len(gaps) else window_seconds,  # fewer than two sends: no gap seen, so the whole window
            gaps.max() if len(gaps) else window_seconds,
            peak,
            new[arrived].mean() if arrived.any() else 0.0,
            new[arrived].max() if arrived.any() else 0.0,
            total,
            n_in[arrived].mean() if arrived.any() else 0.0,
            n_out[arrived].mean() if arrived.any() else 0.0,
            n_out[arrived].max() if arrived.any() else 0.0,
            active,
            previous_total,
            token_limit,
            total / token_limit,
        )
        previous_total = total
    return features


def window_goodput(logs: Sequence[RequestLog], targets: Targets, n_windows: int, window_seconds: float = config.WINDOW_SECONDS) -> np.ndarray:
    """Label of each window: good requests that finished inside it, divided by the window length."""
    return np.array([goodput(logs, targets, k * window_seconds, (k + 1) * window_seconds) for k in range(n_windows)])


def make_windows(
    logs: Sequence[RequestLog],
    token_limit: int,
    targets: Targets,
    replay_run: int = 0,
    window_seconds: float = config.WINDOW_SECONDS,
) -> Windows:
    """Features and goodput label for each full, non-overlapping window inside one replay run."""
    n_windows = count_windows(logs, window_seconds)
    return Windows(
        features=window_features(logs, token_limit, n_windows, window_seconds),
        goodput=window_goodput(logs, targets, n_windows, window_seconds),
        replay_run=np.full(n_windows, replay_run, dtype=np.int64),
        window_index=np.arange(n_windows, dtype=np.int64),
    )


def concatenate_windows(parts: Sequence[Windows]) -> Windows:
    """Stack window tables from several replay runs (each keeps its own run ids and window indices)."""
    if not parts:
        return Windows(np.zeros((0, len(FEATURE_NAMES))), np.zeros(0), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    return Windows(
        np.concatenate([p.features for p in parts]),
        np.concatenate([p.goodput for p in parts]),
        np.concatenate([p.replay_run for p in parts]),
        np.concatenate([p.window_index for p in parts]),
    )


class Standardizer:
    """Scale each column by its training mean and standard deviation, so no validation or test information reaches the model."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, features: np.ndarray) -> "Standardizer":
        """Learn mean and standard deviation from training values."""
        self.mean = features.mean(axis=0)
        std = features.std(axis=0)
        self.std = np.where(std == 0.0, 1.0, std)  # a constant column (for example the token limit within one run) stays at 0
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Apply the training statistics to any split."""
        if self.mean is None or self.std is None:
            raise RuntimeError("fit the Standardizer on training features first")
        return (features - self.mean) / self.std

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        """Undo transform, for example to turn standardized predictions back into requests per second."""
        if self.mean is None or self.std is None:
            raise RuntimeError("fit the Standardizer on training features first")
        return scaled * self.std + self.mean

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        """Fit on training values and return them scaled."""
        return self.fit(features).transform(features)
