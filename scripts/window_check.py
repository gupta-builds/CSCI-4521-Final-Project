"""Compare 30 s and 60 s windows using the request schedule only (no GPU): how many requests each window holds."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.schedule import runs, window_choice
from goodput.data.splits import split_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--pilot-size", type=int, default=max(config.PILOT_RUNGS))
    args = parser.parse_args()
    train = split_sessions(traces.load_sessions(args.trace))["train"]
    _, train = runs.reserve_pilot_block(train, args.pilot_size)
    rows = window_choice.check_windows(train, config.WINDOW_CHECK_RUNGS, config.WINDOW_CHECK_LENGTHS)
    print(f"scheduled requests per window inside the {config.SPAN_SECONDS:.0f} s start span, {config.TRAIN_STRETCHES} train stretches pooled")
    print(f"{'rung':>5s} {'sessions':>8s} {'window':>7s} {'arm':9s} {'mean':>7s} {'median':>7s} {'p10':>6s} {'under ' + str(config.SPARSE_WINDOW_REQUESTS):>8s} "
          f"{'empty':>7s} {'label step':>11s} {'windows/run':>12s}")
    for r in rows:
        print(f"{r['rung']:>5d} {r['n_sessions']:>8d} {r['window_seconds']:>6.0f}s {r['arm']:9s} {r['mean']:>7.1f} {r['median']:>7.1f} {r['p10']:>6.1f} "
              f"{r['share_sparse']:>8.0%} {r['share_empty']:>7.0%} {r['label_step']:>11.4f} {r['windows_per_run']:>12d}")
    keep = window_choice.keeps_thirty_seconds(rows)
    print(f"\nrule: keep 30 s if at rung {config.WINDOW_RULE_RUNG} in the original arm the median is at least {config.WINDOW_RULE_MIN_MEDIAN} requests "
          f"and fewer than {config.WINDOW_RULE_MAX_SPARSE_SHARE:.0%} of windows have fewer than {config.SPARSE_WINDOW_REQUESTS}.")
    print(f"result: {'keep 30 s windows (44 per run)' if keep else 'use 60 s windows (22 per run): set WINDOW_SECONDS = 60 and TARGET_WINDOWS_PER_RUN = 22 in config.py'}")
    print("Clumped starts leave some windows nearly empty by design. That is what the original arm is meant to show.")


if __name__ == "__main__":
    main()
