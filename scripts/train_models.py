"""Train the baseline, ridge and network on the train and validation windows and score them on the test windows."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput import dataset, results, training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-grid", action="store_true", help="train one network with the default settings (dry runs only)")
    parser.add_argument("--tabpfn", action="store_true", help="also score the zero-shot TabPFN extra-credit model (needs requirements-extra.txt)")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    train, validation, test = (dataset.read_split(args.results_dir, name) for name in config.SPLIT_NAMES)
    extra = {}
    if args.tabpfn:
        from extra_credit.tabpfn_model import predict_tabpfn  # imported only when asked for, so the course code never depends on it
        extra["tabpfn"] = predict_tabpfn
    report, table = training.train_and_score(train, validation, test, use_grid=not args.no_grid, extra_models=extra)

    out = args.results_dir / "models"
    results.write_json(out / "metrics.json", report)
    table.to_csv(out / "test_predictions.csv", index=False)
    print(f"windows: train {len(train)}, validation {len(validation)}, test {len(test)} ({report['n_runs']} test runs)")
    print(f"ridge penalty {report['ridge']['penalty']:g}; network {report['network']['winner']['hidden_sizes']} "
          f"lr {report['network']['winner']['learning_rate']:g} batch {report['network']['winner']['batch_size']}")
    print(f"\n{'model':10s} {'test MAE':>9s} {'95% interval':>20s} {'gain over baseline':>34s} {'pick accuracy':>14s} {'mean regret':>12s}")
    for name, entry in report["models"].items():
        low, high = entry["mae_interval"]
        gain = f"{entry['gain_over_baseline']:+.4f} [{entry['gain_interval'][0]:+.4f}, {entry['gain_interval'][1]:+.4f}]" if "gain_over_baseline" in entry else "-"
        decision = report["decisions"][name]
        print(f"{name:10s} {entry['mae']:>9.4f} {f'[{low:.4f}, {high:.4f}]':>20s} {gain:>34s} {decision['accuracy']:>9.2f} {decision['mean_regret']:>12.4f}")
    seeds = report["network"]["test_mae_over_seeds"]
    print(f"\nnetwork test MAE over seeds {report['network']['seeds']}: mean {seeds['mean']:.4f}, std {seeds['std']:.4f}")
    print("per-run test MAE (run id: baseline, ridge, network):")
    for run, base in report["models"]["baseline"]["per_run_mae"].items():
        print(f"  {run}: {base:.4f}, {report['models']['ridge']['per_run_mae'][run]:.4f}, {report['models']['network']['per_run_mae'][run]:.4f}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
