"""Run the pilot rungs for one token limit against a running server, at original timing on the reserved train block."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.schedule import results, runs
from goodput.serving import pilot, serving
from goodput.data.splits import split_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", choices=sorted(config.TOKEN_LIMITS), required=True)
    parser.add_argument("--url", default=f"http://localhost:{config.SERVER_PORT}")
    parser.add_argument("--rungs", type=int, nargs="+", default=list(config.PILOT_RUNGS))
    parser.add_argument("--pilot-size", type=int, default=max(config.PILOT_RUNGS))
    parser.add_argument("--span", type=float, default=config.PILOT_SPAN_SECONDS)
    parser.add_argument("--time-scale", type=float, default=1.0, help="above 1 compresses the clock (dry runs only)")
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    if max(args.rungs) > args.pilot_size:
        sys.exit(f"rung {max(args.rungs)} needs {max(args.rungs)} pilot sessions but --pilot-size is {args.pilot_size}")
    serving.check_server_matches(args.results_dir, args.limit)
    pilot_block, _ = runs.reserve_pilot_block(split_sessions(traces.load_sessions(args.trace))["train"], args.pilot_size)
    for rung in args.rungs:
        if results.pilot_summary_path(args.results_dir, args.limit, rung).exists():
            print(f"{args.limit} rung {rung}: already finished, skipped")
            continue
        print(f"{args.limit} rung {rung}: replaying {rung} sessions over {args.span:.0f} s ...", flush=True)
        summary = pilot.run_pilot_rung(pilot_block, rung, args.limit, args.url, args.results_dir, span=args.span, time_scale=args.time_scale)
        print(f"  {summary['requests']} requests, {100 * summary['failed_fraction']:.1f} percent failed, first-token P90 {summary['first_token_p90']:.2f} s")


if __name__ == "__main__":
    main()
