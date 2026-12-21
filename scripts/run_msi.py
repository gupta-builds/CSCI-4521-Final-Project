"""Run the A100 pilots or Tier A using the team's exported CSV schedules."""

import argparse
import asyncio
import os
import sys
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from goodput.data.prompts import stable_hash
from goodput.schedule import plan, results, windows
from goodput.serving import msi, pilot

OUT = config.RESULTS_DIR / "msi"
HANDOFF = config.PROJECT_DIR / "handoff"
RUNGS = [30, 60, 120]


def check_gpu():
    import torch

    if torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Request one A100.")
    gpu = torch.cuda.get_device_properties(0)
    env = dict(gpu=gpu.name, memory_bytes=gpu.total_memory, torch=torch.__version__,
               cuda=torch.version.cuda, vllm=version("vllm"), model=config.MODEL_NAME,
               limits=config.TOKEN_LIMITS, context=config.CONTEXT_WINDOW, dtype="float16")
    path = OUT / "environment.json"
    if path.exists() and results.read_json(path) != env:
        raise RuntimeError("The GPU or software changed between jobs.")
    results.write_json(path, env)


def freeze():
    rows = [results.read_json(results.pilot_summary_path(OUT, limit, n))
            for n in RUNGS for limit in config.TOKEN_LIMITS]
    pd.DataFrame(rows).to_csv(OUT / "pilot_summary.csv", index=False)
    rung = pilot.choose_rung(rows)
    if rung != 60 or pilot.saturated_everywhere(rows):
        raise ValueError("Review the pilot before using the 120-session schedule.")

    logs = results.load_logs(results.pilot_log_path(OUT, "small", rung))
    targets = asdict(windows.latency_targets(logs))
    targets.update(percentile=config.TARGET_PERCENTILE, limit="small", arm="original",
                   rung=rung, completed_requests=sum(r.ok for r in logs))
    path = OUT / "targets.json"
    if path.exists() and results.read_json(path) != targets:
        raise ValueError("The frozen targets differ from the pilot.")
    results.write_json(OUT / "operating_point.json", dict(rung=rung, chosen_by="default rule"))
    results.write_json(path, targets)
    print("Frozen targets", targets)


async def run(stage):
    is_pilot = stage == "pilot"
    manifest = plan.build_manifest(120, rungs=RUNGS)
    specs = [r for r in manifest if r.kind == stage and r.tier == "A"]
    name = "pilot_requests.csv" if is_pilot else "benchmark_requests_n120.csv"
    df = pd.read_csv(HANDOFF / name)
    msi.validate(df, pd.read_csv(HANDOFF / "session_splits.csv"))
    if not is_pilot:
        if not (OUT / "targets.json").is_file():
            raise ValueError("Run the pilot first.")
        freeze()
        plan.save_manifest(OUT / "manifest.csv", manifest)
        results.write_json(OUT / "plan.json", dict(n_sessions=120, pilot_size=240, span=1200, rung=60))

    # The first pilot used a fresh server at each limit before testing higher loads.
    batches = [("small", [30]), ("large", [30]), ("small", [60, 120]), ("large", [60, 120])]
    if not is_pilot:
        batches = [("large", [120]), ("small", [120])]
    for limit, sizes in batches:
        todo = []
        for spec in specs:
            if spec.limit != limit or spec.n_sessions not in sizes:
                continue
            if is_pilot:
                log = results.pilot_log_path(OUT, limit, spec.n_sessions)
                meta = results.pilot_summary_path(OUT, limit, spec.n_sessions)
            else:
                log = results.run_log_path(OUT, spec.run_id)
                meta = results.run_meta_path(OUT, spec.run_id)
            if not (log.exists() and meta.exists()):
                todo.append((spec, log, meta))
        if not todo:
            continue
        async with msi.server(limit, OUT) as url:
            for spec, log, meta in todo:
                n = spec.n_sessions
                key = f"pilot-r{n}" if is_pilot else f"{spec.split}-s{spec.stretch}"
                data = df[df.run_id == key]
                if data.session_id.nunique() != n:
                    raise ValueError(f"Unexpected session count for {key}")
                queue = msi.schedule(data, spec.arm)
                seed = config.SEED + stable_hash(key)
                print("Starting", spec.run_id, len(queue), "requests")
                start = time.perf_counter()
                logs, metrics, errors = await msi.replay(queue, url, seed)
                seconds = time.perf_counter() - start
                results.save_logs(log, logs)
                failed = sum(not r.ok for r in logs)
                if len(logs) != len(queue) or failed == len(queue):
                    raise RuntimeError(f"Check the server log for {spec.run_id}")
                if not is_pilot and failed / len(logs) > config.PILOT_MAX_FAILED:
                    # Without a meta file the run is repeated by the next job.
                    print(spec.run_id, failed, "of", len(logs), "requests failed, not marked finished")
                    continue
                if is_pilot:
                    row = pilot.summarize_rung(logs, limit, n, metrics)
                else:
                    row = dict(asdict(spec), requests=len(logs), failed=failed, seconds=seconds,
                               metrics=metrics, time_scale=1.0)
                lag = [r.send_time - r.scheduled_time for r in logs]
                row.update(prompt_seed=seed, p95_dispatch_lag=float(np.percentile(lag, 95)),
                           job_id=os.environ["SLURM_JOB_ID"], failures=errors)
                results.write_json(meta, row)
                print("Finished", spec.run_id, failed, "failed")
    if is_pilot:
        freeze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "benchmark"])
    args = parser.parse_args()
    import fcntl  # Unix only, so it is imported here and the tests can load this file on Windows

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_gpu()
        asyncio.run(run(args.stage))
