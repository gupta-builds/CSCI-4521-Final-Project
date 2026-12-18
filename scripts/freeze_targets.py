"""Freeze the latency targets: the 90th percentile of the small-limit, original-timing pilot run at the chosen rung."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.schedule import results
from goodput.schedule.windows import latency_targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", type=int, help="default: the rung in operating_point.json")
    parser.add_argument("--force", action="store_true", help="overwrite existing targets (this changes every label; rebuild the windows)")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    target_path = args.results_dir / results.TARGETS_NAME
    if target_path.exists() and not args.force:
        sys.exit(f"{target_path} exists; the targets are frozen. Use --force only if you accept relabelling every window.")
    rung = args.rung if args.rung is not None else results.read_json(args.results_dir / results.OPERATING_POINT_NAME)["rung"]
    logs = results.load_logs(results.pilot_log_path(args.results_dir, config.TARGET_PILOT_LIMIT, rung))
    targets = latency_targets(logs, config.TARGET_PERCENTILE)
    results.write_json(target_path, {
        "first_token": targets.first_token, "inter_token": targets.inter_token, "percentile": config.TARGET_PERCENTILE,
        "rung": rung, "limit": config.TARGET_PILOT_LIMIT, "arm": config.TARGET_PILOT_ARM, "completed_requests": sum(log.ok for log in logs),
    })
    print(f"first-token target {targets.first_token:.3f} s, inter-token target {targets.inter_token:.4f} s "
          f"(P{config.TARGET_PERCENTILE:.0f} of the {config.TARGET_PILOT_LIMIT}-limit, {config.TARGET_PILOT_ARM}-arm pilot at rung {rung}); written to {target_path}")


if __name__ == "__main__":
    main()
