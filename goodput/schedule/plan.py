"""The experiment plan: which sessions go in which stretch, and the manifest of every run with its time estimate."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

import config
from goodput.schedule import runs
from goodput.data.splits import split_sessions
from goodput.data.traces import Session

ARMS = ("original", "uniform")
LIMITS = ("small", "large")
# split -> (stretches in total, stretches in tier A, arms used)
SPLIT_PLAN = {
    "train": (config.TRAIN_STRETCHES, config.TIER_A_TRAIN, ARMS),
    "validation": (config.VALIDATION_STRETCHES, config.TIER_A_VALIDATION, ARMS),
    "test": (config.TEST_STRETCHES, config.TIER_A_TEST, ("original",)),  # the test split is judged at original timing only
}


@dataclass(frozen=True)
class RunSpec:
    """One replay run in the manifest."""
    run_id: str
    replay_run: int  # number used in the window tables
    tier: str  # A or B
    kind: str  # pilot or benchmark
    split: str  # train, validation or test
    stretch: int  # which stretch of the split (the pilot uses -1)
    arm: str  # original or uniform
    limit: str  # small or large
    n_sessions: int
    span: float  # seconds from first to last session start
    minutes: float  # estimated length


def estimate_minutes(span: float, drain_minutes: float = config.RUN_MINUTES - config.SPAN_SECONDS / 60.0) -> float:
    """A run lasts its start span plus the time for the last sessions to finish."""
    return span / 60.0 + drain_minutes


def split_available(sessions: Sequence[Session], pilot_size: int = max(config.PILOT_RUNGS)) -> dict[str, int]:
    """Sessions in each split that stretches can use: the train split loses the pilot block."""
    parts = split_sessions(sessions)
    sizes = {name: len(parts[name]) for name in config.SPLIT_NAMES}
    sizes["train"] -= pilot_size
    return sizes


def largest_n(available: dict[str, int]) -> int:
    """Largest sessions-per-stretch N that fits every split."""
    return min(runs.largest_n_that_fits(available[name], SPLIT_PLAN[name][0]) for name in config.SPLIT_NAMES)


def plan_stretches(sessions: Sequence[Session], n_sessions: int, pilot_size: int = max(config.PILOT_RUNGS)) -> dict:
    """The pilot block and the stretches of each split. Raises ValueError, naming the largest N that fits, when they do not fit."""
    parts = split_sessions(sessions)
    pilot_block, train_rest = runs.reserve_pilot_block(parts["train"], pilot_size)
    pool = {"train": train_rest, "validation": parts["validation"], "test": parts["test"]}
    plan = {"pilot": pilot_block}
    for name in config.SPLIT_NAMES:
        plan[name] = runs.choose_stretches(pool[name], n_sessions, SPLIT_PLAN[name][0])
    return plan


def build_manifest(
    n_sessions: int,
    span: float = config.SPAN_SECONDS,
    rungs: Sequence[int] = config.PILOT_RUNGS,
    pilot_span: float = config.PILOT_SPAN_SECONDS,
    drain_minutes: float = config.RUN_MINUTES - config.SPAN_SECONDS / 60.0,
) -> list[RunSpec]:
    """Every run, grouped by tier and then by limit so a server restart serves as many runs as possible."""
    canonical: list[RunSpec] = []
    for limit in LIMITS:
        for rung in rungs:
            canonical.append(RunSpec(f"pilot-{limit}-n{rung}", 0, "A", "pilot", "train", -1, "original", limit, rung, pilot_span, pilot_span / 60.0))
    for split, (n_stretches, n_tier_a, arms) in SPLIT_PLAN.items():
        for stretch in range(n_stretches):
            for arm in arms:
                for limit in LIMITS:
                    canonical.append(RunSpec(f"{split}-s{stretch}-{arm}-{limit}", 0, "A" if stretch < n_tier_a else "B", "benchmark",
                                             split, stretch, arm, limit, n_sessions, span, estimate_minutes(span, drain_minutes)))
    numbered = [dataclasses.replace(spec, replay_run=number) for number, spec in enumerate(canonical)]  # a stable id for each run
    return sorted(numbered, key=lambda s: (s.tier, LIMITS.index(s.limit), s.kind != "pilot", s.replay_run))


def tier_hours(manifest: Sequence[RunSpec], restart_minutes: float = config.SERVER_RESTART_MINUTES) -> dict[str, float]:
    """Estimated hours per tier: the runs plus one server start per limit."""
    hours = {}
    for tier in ("A", "B"):
        specs = [s for s in manifest if s.tier == tier]
        limits_used = {s.limit for s in specs}
        hours[tier] = (sum(s.minutes for s in specs) + restart_minutes * len(limits_used)) / 60.0
    return hours


def expected_windows(span: float, window_seconds: float = config.WINDOW_SECONDS, drain_minutes: float = config.RUN_MINUTES - config.SPAN_SECONDS / 60.0) -> int:
    """Windows in a run: its length divided by the window length, dropping the partial window."""
    return int((span + drain_minutes * 60.0) // window_seconds)


def spec_sessions(spec: RunSpec, plan: dict) -> list[Session]:
    """The sessions of one run, arranged for its arm (stretch sessions for a benchmark run, the first N pilot sessions for a pilot)."""
    block = plan["pilot"][:spec.n_sessions] if spec.kind == "pilot" else plan[spec.split][spec.stretch]
    return runs.make_arms(block, spec.span)[spec.arm]


def save_manifest(path: Path, manifest: Sequence[RunSpec]) -> None:
    """Write the manifest as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dataclasses.asdict(spec) for spec in manifest]).to_csv(path, index=False)


def load_manifest(path: Path) -> list[RunSpec]:
    """Read a manifest written by save_manifest."""
    return [RunSpec(**row) for row in pd.read_csv(path).to_dict("records")]


def stretch_dispersions(plan: dict, span: float, bin_seconds: float = config.DISPERSION_BIN_SECONDS) -> tuple[list[float], list[float]]:
    """Index of dispersion of session starts in the original and the uniform arm, for every train and validation stretch."""
    original, uniform = [], []
    for split in ("train", "validation"):  # the two splits that are replayed in both arms
        for block in plan[split]:
            arms = runs.make_arms(block, span)
            original.append(runs.start_dispersion(arms["original"], bin_seconds))
            uniform.append(runs.start_dispersion(arms["uniform"], bin_seconds))
    return original, uniform
