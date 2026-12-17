"""Per stretch, goodput of the large limit minus the small limit under each arm, with intervals across stretches and the interaction."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput import analysis, dataset, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    windows = pd.concat([dataset.read_split(args.results_dir, name) for name in config.SPLIT_NAMES
                         if dataset.windows_path(args.results_dir, name).exists()], ignore_index=True)
    differences = analysis.stretch_differences(windows)
    print(f"{'split':11s} {'stretch':>7s} {'arm':9s} {'small':>8s} {'large':>8s} {'large - small':>14s}   (requests per second, mean over windows)")
    for row in differences.itertuples():
        print(f"{row.split:11s} {row.stretch:>7d} {row.arm:9s} {row.small:>8.4f} {row.large:>8.4f} {row.difference:>+14.4f}")
    summary = analysis.arm_summary(differences)
    print(f"\n{'arm':9s} {'stretches':>9s} {'mean large - small':>19s} {'95% interval':>22s} {'better limit':>13s}")
    for arm, s in summary.items():
        print(f"{arm:9s} {s['n_stretches']:>9d} {s['mean_difference']:>+19.4f} {f'[{s['low']:+.4f}, {s['high']:+.4f}]':>22s} {s['best_limit']:>13s}")
    both = analysis.interaction(differences)
    if both:
        print(f"\ninteraction (uniform difference minus original difference, {both['n_stretches']} shared stretches): "
              f"{both['mean']:+.4f} [{both['low']:+.4f}, {both['high']:+.4f}]")
    for line in analysis.flips(differences) or ["The better limit is the same under both arms."]:
        print(line)
    results.write_json(args.results_dir / "analysis.json", {"stretches": differences.to_dict("records"), "arms": summary, "interaction": both})
    print(f"\nwritten to {args.results_dir / 'analysis.json'}")


if __name__ == "__main__":
    main()
