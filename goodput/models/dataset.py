"""Window tables on disk: one CSV per split, with the run labels needed for pairing and for the bootstrap."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import config
from goodput.schedule import results
from goodput.schedule.plan import RunSpec
from goodput.schedule.replay import RequestLog
from goodput.schedule.windows import FEATURE_NAMES, Targets, make_windows

LABEL_COLUMNS = ["run_id", "replay_run", "split", "stretch", "arm", "limit", "window_index"]
TARGET_COLUMN = "goodput"
FINISHED, UNFINISHED, TOO_MANY_FAILED = "finished", "not finished", "too many failed requests"


def windows_path(results_dir: Path, split: str) -> Path:
    """CSV with the windows of one split."""
    return results_dir / "windows" / f"{split}.csv"


def missing_splits(results_dir: Path) -> list[str]:
    """Splits that have no window table yet."""
    return [name for name in config.SPLIT_NAMES if not windows_path(results_dir, name).exists()]


def read_available(results_dir: Path) -> pd.DataFrame:
    """Window rows of every split that has a table; an empty frame when none has."""
    tables = [read_split(results_dir, name) for name in config.SPLIT_NAMES if windows_path(results_dir, name).exists()]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def load_targets(results_dir: Path) -> Targets:
    """The frozen latency targets."""
    record = results.read_json(results_dir / results.TARGETS_NAME)
    return Targets(first_token=record["first_token"], inter_token=record["inter_token"])


def run_state(results_dir: Path, run_id: str) -> str:
    """UNFINISHED without a meta file, TOO_MANY_FAILED when the run's failed share is above the pilot limit, otherwise FINISHED."""
    if not results.run_is_finished(results_dir, run_id):
        return UNFINISHED
    meta = results.read_json(results.run_meta_path(results_dir, run_id))
    if meta.get("requests") and meta.get("failed", 0) / meta["requests"] > config.PILOT_MAX_FAILED:  # a run from before the benchmark script checked this
        return TOO_MANY_FAILED
    return FINISHED


def run_frame(spec: RunSpec, logs: Sequence[RequestLog], targets: Targets, window_seconds: float = config.WINDOW_SECONDS) -> pd.DataFrame:
    """Window rows of one finished run: its labels, the features, and the goodput."""
    table = make_windows(logs, config.TOKEN_LIMITS[spec.limit], targets, spec.replay_run, window_seconds)
    frame = pd.DataFrame(table.features, columns=list(FEATURE_NAMES))
    frame.insert(0, "window_index", table.window_index)
    for column, value in (("limit", spec.limit), ("arm", spec.arm), ("stretch", spec.stretch), ("split", spec.split),
                          ("replay_run", spec.replay_run), ("run_id", spec.run_id)):
        frame.insert(0, column, value)
    frame[TARGET_COLUMN] = table.goodput
    return frame[LABEL_COLUMNS + list(FEATURE_NAMES) + [TARGET_COLUMN]]


def write_split_tables(results_dir: Path, specs: Sequence[RunSpec], targets: Targets, window_seconds: float = config.WINDOW_SECONDS) -> dict[str, int]:
    """Build the window CSV of every split from the usable runs; returns the number of windows written per split (a split with none gets no file)."""
    frames: dict[str, list[pd.DataFrame]] = {name: [] for name in config.SPLIT_NAMES}
    for spec in specs:
        if spec.kind == "benchmark" and run_state(results_dir, spec.run_id) == FINISHED:
            logs = results.load_logs(results.run_log_path(results_dir, spec.run_id))
            frame = run_frame(spec, logs, targets, window_seconds)
            if len(frame):  # a run shorter than one window has no rows
                frames[spec.split].append(frame)
    counts = {}
    for split, parts in frames.items():
        path = windows_path(results_dir, split)
        if parts:
            table = pd.concat(parts, ignore_index=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
            counts[split] = len(table)
        elif path.exists():
            path.unlink()  # a table from an earlier build that this build can no longer reproduce
    return counts


def read_split(results_dir: Path, split: str) -> pd.DataFrame:
    """The window table of one split."""
    return pd.read_csv(windows_path(results_dir, split))


def features_of(frame: pd.DataFrame) -> np.ndarray:
    """Feature matrix of a window table."""
    return frame[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)


def goodput_of(frame: pd.DataFrame) -> np.ndarray:
    """Measured goodput of each window."""
    return frame[TARGET_COLUMN].to_numpy(dtype=np.float64)
