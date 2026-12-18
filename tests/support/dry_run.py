"""End-to-end dry run of every script against the stub server and a synthetic trace; it needs no GPU and no vLLM."""
# Usage: python tests/support/dry_run.py [--results-dir results/dry_run]
# The stub answers the same way for both token limits, so the numbers only show that the plumbing works.
# Times are compressed by --time-scale (a 60 s span replays in 60 / time-scale real seconds), and the window is shortened to match.
import argparse
import gzip
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the project root, for config and goodput
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the tests folder, for the support package

import config
from goodput.schedule import results
from support.stub_vllm import StubVLLM

SCRIPTS = config.PROJECT_DIR / "scripts"


def iso(epoch: float) -> str:
    """TraceLab-style timestamp."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def write_synthetic_trace(path: Path, n_sessions: int, seed: int = 0) -> None:
    """A small gzipped JSONL trace in the TraceLab shape: bursty session starts, a few calls each, prefixes that grow."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(20.0, n_sessions) * (rng.random(n_sessions) < 0.3) + rng.exponential(2000.0, n_sessions) * (rng.random(n_sessions) < 0.1)
    starts = 1.7e9 + np.cumsum(gaps + 1.0)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for i in range(n_sessions):
            provider, user = ("claude" if i % 3 else "codex"), f"user{i % 6}"
            n_calls, tokens, send = int(rng.integers(2, 7)), int(rng.integers(300, 900)), starts[i]
            previous_input = 0 if i % 2 else int(rng.integers(100, 300))
            for k in range(n_calls):
                prefix = min(previous_input, tokens - 1) if k or previous_input else previous_input
                output = int(rng.integers(5, 20))
                record = {"session_id": f"s{i:04d}", "provider": provider, "user": user, "round_index": k, "first_input_event_type": "user_message",
                          "timing_events": [{"event_type": "user_message", "timestamp": iso(send), "source": "x", "content_chars": 1}],
                          "input_tokens_total": tokens, "prefix_tokens": prefix, "newly_append_tokens": tokens - prefix, "output_tokens": output}
                handle.write(json.dumps(record) + "\n")
                previous_input, tokens, send = tokens, tokens + int(rng.integers(50, 400)), send + float(rng.uniform(0.5, 8.0))


def write_server_record(results_dir: Path, limit: str) -> None:
    """The record the server launcher would write when it starts the server for this limit."""
    results.write_json(results_dir / f"server_{limit}.json", {"limit": limit, "max_num_batched_tokens": config.TOKEN_LIMITS[limit], "dry_run": True})


def run(label: str, script: str, *args: str) -> None:
    """Run one script, show its output, and stop the dry run if it fails."""
    print(f"\n=== {label}\n$ python scripts/{script} {' '.join(args)}", flush=True)
    done = subprocess.run([sys.executable, str(SCRIPTS / script), *args], text=True, cwd=config.PROJECT_DIR)
    if done.returncode != 0:
        sys.exit(f"dry run failed at: {label} (exit code {done.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR / "dry_run")
    parser.add_argument("--sessions", type=int, default=700)
    parser.add_argument("--n-sessions", type=int, default=20, help="sessions per stretch")
    parser.add_argument("--span", type=float, default=60.0, help="seconds from first to last session start, in schedule time")
    parser.add_argument("--window", type=float, default=5.0, help="window length in schedule time")
    parser.add_argument("--time-scale", type=float, default=10.0)
    parser.add_argument("--pilot-size", type=int, default=20)
    args = parser.parse_args()
    out = args.results_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "synthetic_trace.jsonl.gz"
    write_synthetic_trace(trace, args.sessions)
    common = ["--results-dir", str(out)]
    rungs = [args.n_sessions // 2, args.n_sessions]
    with StubVLLM(first_token_delay=0.02, inter_token_delay=0.002, prefill_delay_per_token=2e-5, prompt_details=True) as stub:
        scale = ["--time-scale", str(args.time_scale), "--url", stub.url, "--trace", str(trace)]
        for limit in ("small", "large"):
            write_server_record(out, limit)  # starting a server for this limit
            run(f"pilot, {limit} limit", "run_pilot.py", "--limit", limit, "--rungs", *map(str, rungs), "--span", str(args.span),
                "--pilot-size", str(args.pilot_size), *scale, *common)
        run("pick the operating point", "pick_operating_point.py", *common)
        run("freeze the targets", "freeze_targets.py", *common)
        run("make the manifest", "make_manifest.py", "--trace", str(trace), "--n-sessions", str(args.n_sessions), "--span", str(args.span),
            "--pilot-size", str(args.pilot_size), "--rungs", *map(str, rungs), *common)
        for limit in ("small", "large"):
            write_server_record(out, limit)
            run(f"benchmark runs, {limit} limit", "run_benchmark.py", "--limit", limit, "--tier", "A", *scale, *common)
    window = args.window / args.time_scale
    run("build the window tables", "build_windows.py", "--window-seconds", str(window), *common)
    run("train and score the models", "train_models.py", "--no-grid", *common)
    run("analyze the experiment", "analyze_experiment.py", *common)
    run("draw the figures", "make_figures.py", *common)
    print("\n=== files produced")
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".png", ".gz") and "runs" not in p.parts and "pilot" not in p.parts):
        print(f"  {path.relative_to(out)}  ({path.stat().st_size:,} bytes)")
    print(f"  runs/  {len(list((out / 'runs').glob('*/meta.json')))} finished runs;  pilot/  {len(list((out / 'pilot').glob('*.json')))} rung summaries")
    print("\nDry run finished. The stub treats both limits alike, so ignore which limit looks better.")


if __name__ == "__main__":
    main()
