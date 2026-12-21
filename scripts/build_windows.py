"""Turn the finished runs and the frozen targets into one window CSV per split."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.models import dataset
from goodput.schedule import plan, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-seconds", type=float, default=config.WINDOW_SECONDS)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    if not (args.results_dir / results.TARGETS_NAME).is_file():
        sys.exit(f"no {results.TARGETS_NAME} in {args.results_dir}; run freeze_targets.py first")
    targets = dataset.load_targets(args.results_dir)
    manifest = plan.load_manifest(args.results_dir / results.MANIFEST_NAME)
    benchmark = [s for s in manifest if s.kind == "benchmark"]
    state = {s.run_id: dataset.run_state(args.results_dir, s.run_id) for s in benchmark}
    finished = [s for s in benchmark if state[s.run_id] == dataset.FINISHED]
    print(f"{len(finished)} of {len(benchmark)} benchmark runs are finished")
    for tier in sorted({s.tier for s in benchmark}):
        print(f"  tier {tier}: {sum(s.tier == tier for s in finished)} of {sum(s.tier == tier for s in benchmark)}")
    for label in (dataset.UNFINISHED, dataset.TOO_MANY_FAILED):
        listed = [run_id for run_id, value in state.items() if value == label]
        if listed:
            print(f"  {label}{' (not used)' if label == dataset.TOO_MANY_FAILED else ''}: " + ", ".join(listed[:12]) + (f", and {len(listed) - 12} more" if len(listed) > 12 else ""))
    print(f"targets: first token {targets.first_token:.3f} s, inter-token {targets.inter_token:.4f} s; window {args.window_seconds:g} s")
    counts = dataset.write_split_tables(args.results_dir, manifest, targets, args.window_seconds)
    for split in config.SPLIT_NAMES:
        if split in counts:
            print(f"{split:12s} {counts[split]:>5d} windows -> {dataset.windows_path(args.results_dir, split)}")
        else:
            print(f"{split:12s}     no windows: no usable run in this split has a full window, no file written")


if __name__ == "__main__":
    main()
