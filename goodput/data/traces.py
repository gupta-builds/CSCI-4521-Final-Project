"""Load TraceLab v0.0.2 rounds and keep the part of each session that fits the served model's context window."""
from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np

import config


class Round(NamedTuple):
    """One LLM call from the trace, reduced to the fields the project uses."""
    session_id: str
    provider: str  # claude or codex
    user: str  # pseudonymous user id
    round_index: int
    submit_time: float  # epoch seconds; nan when the round has no timing events
    input_tokens: int  # prompt length
    prefix_tokens: int  # part of the prompt reused from earlier calls
    new_tokens: int  # part of the prompt that is new (newly_append_tokens in the trace)
    output_tokens: int


@dataclass(frozen=True, eq=False)
class Session:
    """One coding-agent session: a start time and its calls as offsets from that start."""
    session_id: str
    provider: str
    user: str
    start: float  # epoch seconds of the first call
    offsets: np.ndarray  # seconds after start for each call, non-decreasing, offsets[0] == 0
    input_tokens: np.ndarray  # prompt length of each call
    prefix_tokens: np.ndarray  # reused part of each prompt
    new_tokens: np.ndarray  # new part of each prompt
    output_tokens: np.ndarray  # generated length of each call

    @property
    def n_calls(self) -> int:
        """Number of calls in the session."""
        return len(self.offsets)

    @property
    def call_times(self) -> np.ndarray:
        """Epoch seconds of each call."""
        return self.start + self.offsets

    @property
    def duration(self) -> float:
        """Seconds from the first call to the last call."""
        return float(self.offsets[-1])


def _epoch(timestamp: str) -> float:
    """Parse an ISO-8601 timestamp such as 2026-01-02T03:04:05.678Z into epoch seconds."""
    return datetime.fromisoformat(timestamp).timestamp()  # Python 3.12 accepts the trailing Z


def submit_time(record: dict) -> float:
    """Epoch seconds a round's request was sent: its earliest timing event, or nan when it has none."""
    events = record.get("timing_events") or []
    if not events:
        return float("nan")
    # Claude rounds: the earliest event is the input event. Codex rounds log no usable input time
    # (many tool_result stamps fall after the first model event), so the first model event is the proxy.
    return min(_epoch(e["timestamp"]) for e in events)


def read_rounds(path: Path = config.RAW_TRACE_PATH, max_rows: int | None = None) -> Iterator[Round]:
    """Stream the gzipped JSONL trace one round at a time (one line is one round)."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for row_number, line in enumerate(handle):
            if max_rows is not None and row_number >= max_rows:
                break
            record = json.loads(line)
            yield Round(
                session_id=record["session_id"],
                provider=record["provider"],
                user=record["user"],
                round_index=int(record["round_index"]),
                submit_time=submit_time(record),
                input_tokens=int(record["input_tokens_total"]),
                prefix_tokens=int(record["prefix_tokens"]),
                new_tokens=int(record["newly_append_tokens"]),
                output_tokens=int(record["output_tokens"]),
            )


def has_complete_indices(rounds: list[Round]) -> bool:
    """True when round indices run 0..n-1 once each, so no call of the session is missing."""
    return sorted(r.round_index for r in rounds) == list(range(len(rounds)))


def is_bad_call(call: Round, context_window: int) -> bool:
    """True when a call cannot be replayed: no time, a zero token count, inconsistent lengths, or too long for the model."""
    if np.isnan(call.submit_time):
        return True
    if call.input_tokens <= 0 or call.output_tokens <= 0:
        return True
    if call.input_tokens != call.prefix_tokens + call.new_tokens:  # the prompt builder needs prefix + new = input
        return True
    return call.input_tokens + call.output_tokens > context_window


def keep_replayable_calls(rounds: list[Round], context_window: int, truncate: bool = True) -> list[Round]:
    """Calls of an index-complete session to keep: cut it at its first bad call, or drop the whole session if truncate is False."""
    if not has_complete_indices(rounds):
        return []
    ordered = sorted(rounds, key=lambda r: r.round_index)
    for position, call in enumerate(ordered):
        if is_bad_call(call, context_window):
            return ordered[:position] if truncate else []  # truncating keeps the early calls of long sessions instead of dropping those sessions
    return ordered


def build_session(session_id: str, rounds: list[Round]) -> Session:
    """Store a session's calls in round order as offsets from the first call."""
    times = np.array([r.submit_time for r in rounds], dtype=np.float64)
    times = np.maximum.accumulate(times)  # a few sessions log a round earlier than the one before it; a call never starts before its predecessor
    return Session(
        session_id=session_id,
        provider=rounds[0].provider,
        user=rounds[0].user,
        start=float(times[0]),
        offsets=times - times[0],
        input_tokens=np.array([r.input_tokens for r in rounds], dtype=np.int64),
        prefix_tokens=np.array([r.prefix_tokens for r in rounds], dtype=np.int64),
        new_tokens=np.array([r.new_tokens for r in rounds], dtype=np.int64),
        output_tokens=np.array([r.output_tokens for r in rounds], dtype=np.int64),
    )


def group_by_session(rounds: Iterator[Round]) -> dict[str, list[Round]]:
    """Rounds collected under their session id."""
    by_session: dict[str, list[Round]] = defaultdict(list)
    for item in rounds:
        by_session[item.session_id].append(item)
    return by_session


def load_sessions(
    path: Path = config.RAW_TRACE_PATH,
    context_window: int = config.CONTEXT_WINDOW,
    max_rows: int | None = None,
    truncate: bool = config.TRUNCATE_SESSIONS,
) -> list[Session]:
    """Sessions that fit the context window, sorted by start time then id (see keep_replayable_calls for truncate)."""
    sessions = []
    for session_id, rounds in group_by_session(read_rounds(path, max_rows)).items():
        kept = keep_replayable_calls(rounds, context_window, truncate)
        if kept:
            sessions.append(build_session(session_id, kept))
    sessions.sort(key=lambda s: (s.start, s.session_id))  # a fixed order keeps later seeded steps reproducible
    return sessions
