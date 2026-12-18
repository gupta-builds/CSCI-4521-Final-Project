"""Where results live on disk, and how request logs and small records are saved and loaded."""

import dataclasses
import json
import os

import pandas as pd

from goodput.schedule.replay import RequestLog

LOG_COLUMNS = [field.name for field in dataclasses.fields(RequestLog)]


def save_logs(path, logs):
    """Write request logs as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dataclasses.asdict(log) for log in logs], columns=LOG_COLUMNS).to_csv(path, index=False)


def load_logs(path):
    """Read request logs written by save_logs."""
    table = pd.read_csv(path)
    return [RequestLog(**row) for row in table.to_dict("records")]


def write_json(path, record):
    """Write a JSON file; the file appears only when complete, so a finished file means a finished step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pilot_log_path(results_dir, limit, rung):
    """CSV of the request logs of one pilot run."""
    return results_dir / "pilot" / f"{limit}_rung{rung}.csv"


def pilot_summary_path(results_dir, limit, rung):
    """JSON summary of one pilot run; its existence marks the run as finished."""
    return results_dir / "pilot" / f"{limit}_rung{rung}.json"


def run_log_path(results_dir, run_id):
    """CSV of the request logs of one benchmark run."""
    return results_dir / "runs" / run_id / "logs.csv"


def run_meta_path(results_dir, run_id):
    """JSON description of one benchmark run; written last, so its existence marks the run as finished."""
    return results_dir / "runs" / run_id / "meta.json"


def run_is_finished(results_dir, run_id):
    """True when the run's meta file exists."""
    return run_meta_path(results_dir, run_id).exists()


TARGETS_NAME = "targets.json"
OPERATING_POINT_NAME = "operating_point.json"
MANIFEST_NAME = "manifest.csv"
