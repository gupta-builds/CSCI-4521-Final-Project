"""Turn the finished runs and the frozen targets into one window CSV per split."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.models import dataset
from goodput.schedule import plan, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-seconds", type=float, default=config.WINDOW_SECONDS)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    targets = dataset.load_targets(args.results_dir)
    manifest = plan.load_manifest(args.results_dir / results.MANIFEST_NAME)
    benchmark = [s for s in manifest if s.kind == "benchmark"]
    finished = [s for s in benchmark if results.run_is_finished(args.results_dir, s.run_id)]
    print(f"{len(finished)} of {len(benchmark)} benchmark runs are finished")
    for tier in sorted({s.tier for s in benchmark}):
        print(f"  tier {tier}: {sum(s.tier == tier for s in finished)} of {sum(s.tier == tier for s in benchmark)}")
    unfinished = [s.run_id for s in benchmark if s not in finished]
    if unfinished:
        print("  not finished: " + ", ".join(unfinished[:12]) + (f", and {len(unfinished) - 12} more" if len(unfinished) > 12 else ""))
    print(f"targets: first token {targets.first_token:.3f} s, inter-token {targets.inter_token:.4f} s; window {args.window_seconds:g} s")
    counts = dataset.write_split_tables(args.results_dir, manifest, targets, args.window_seconds)
    for split in config.SPLIT_NAMES:
        if split in counts:
            print(f"{split:12s} {counts[split]:>5d} windows -> {dataset.windows_path(args.results_dir, split)}")
        else:
            print(f"{split:12s}     0 windows: no finished run in this split, no file written")


if __name__ == "__main__":
    main()
