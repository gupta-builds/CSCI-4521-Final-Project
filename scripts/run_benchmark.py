"""Run the manifest's benchmark runs for one token limit against a running server; finished runs are skipped."""
import argparse
import asyncio
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.schedule import plan, results
from goodput.serving import serving
from goodput.schedule.replay import build_schedule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", choices=sorted(config.TOKEN_LIMITS), required=True)
    parser.add_argument("--tier", choices=["A", "B", "all"], default="A")
    parser.add_argument("--url", default=f"http://localhost:{config.SERVER_PORT}")
    parser.add_argument("--time-scale", type=float, default=1.0, help="above 1 compresses the clock (dry runs only)")
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    serving.check_server_matches(args.results_dir, args.limit)
    manifest = plan.load_manifest(args.results_dir / results.MANIFEST_NAME)
    settings = results.read_json(args.results_dir / "plan.json")
    for_this_limit = [s for s in manifest if s.kind == "benchmark" and s.limit == args.limit and args.tier in ("all", s.tier)]
    waiting = [s for s in for_this_limit if not results.run_is_finished(args.results_dir, s.run_id)]
    print(f"{len(for_this_limit)} runs for the {args.limit} limit; {len(for_this_limit) - len(waiting)} already finished")
    if not waiting:
        return
    stretches = plan.plan_stretches(traces.load_sessions(args.trace), settings["n_sessions"], settings["pilot_size"])
    finished_now = 0
    for spec in waiting:
        serving.check_server_matches(args.results_dir, args.limit)  # again, in case the server was restarted between runs
        schedule = build_schedule(plan.spec_sessions(spec, stretches))
        print(f"{spec.run_id}: {len(schedule)} requests, about {spec.minutes:.0f} minutes ...", flush=True)
        started = time.time()
        logs, metrics = asyncio.run(serving.replay_with_metrics(schedule, args.url, time_scale=args.time_scale))
        results.save_logs(results.run_log_path(args.results_dir, spec.run_id), logs)
        failed = sum(not log.ok for log in logs)
        if failed / max(1, len(logs)) > config.PILOT_MAX_FAILED:  # a run the server mostly refused must be run again, not used
            print(f"  WARNING: {failed} of {len(logs)} requests failed, more than the allowed share, so this run is not marked finished and will run again next time")
            continue
        finished_now += 1
        results.write_json(results.run_meta_path(args.results_dir, spec.run_id), {  # written last: it marks the run finished
            **dataclasses.asdict(spec), "requests": len(logs), "failed": failed,
            "time_scale": args.time_scale, "seconds": time.time() - started, "metrics": metrics,
        })
        print(f"  done: {failed} of {len(logs)} requests failed")
    print(f"{finished_now} of {len(waiting)} runs finished")


if __name__ == "__main__":
    main()
