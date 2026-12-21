"""Train the baseline, ridge and network on the train and validation windows and score them on the test windows."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.models import dataset, metrics, training
from goodput.schedule import results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-grid", action="store_true", help="train one network with the default settings (dry runs only)")
    parser.add_argument("--tabpfn", action="store_true", help="also score the zero-shot TabPFN extra-credit model (needs the tabpfn line of requirements.txt)")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    missing = dataset.missing_splits(args.results_dir)
    if missing:
        sys.exit(f"no window table for the {', '.join(missing)} split; run build_windows.py once at least one run of every split has finished")
    train, validation, test = (dataset.read_split(args.results_dir, name) for name in config.SPLIT_NAMES)
    empty = [name for name, table in zip(config.SPLIT_NAMES, (train, validation, test)) if table.empty]
    if empty:
        sys.exit(f"no windows in the {', '.join(empty)} split; run build_windows.py again once a run of every split has finished with at least one full window")
    if metrics.pair_windows(test).empty:  # the decision scores compare the two limits on the same window
        sys.exit("no test window was replayed at both token limits; finish both limits of at least one test stretch, then run build_windows.py again")
    extra = {}
    if args.tabpfn:
        from goodput.models.tabpfn_model import predict_tabpfn  # outside the course; imported only when asked for, so the course code never depends on it
        extra["tabpfn"] = predict_tabpfn
    report, table = training.train_and_score(train, validation, test, use_grid=not args.no_grid, extra_models=extra,
                                            checkpoint_dir=args.results_dir / "checkpoints")

    out = args.results_dir / "models"
    results.write_json(out / "metrics.json", report)
    table.to_csv(out / "test_predictions.csv", index=False)
    print(f"windows: train {len(train)}, validation {len(validation)}, test {len(test)} ({report['n_runs']} test runs)")
    print(f"ridge penalty {report['ridge']['penalty']:g}; network {report['network']['winner']['hidden_sizes']} "
          f"lr {report['network']['winner']['learning_rate']:g} batch {report['network']['winner']['batch_size']}")
    print("\nper-run test MAE (the course method: mean and spread over the {} test runs, then the gap against the spread)".format(report["n_runs"]))
    for name, entry in report["models"].items():
        s = entry["run_mae_summary"]
        print("  {:10s} mean {:.4f}  std {:.4f}".format(name, s["mean"], s["std"]))
    for pair, g in report["run_gaps"].items():
        print("  {:22s} mean gap {:+.4f}  std of gap {:.4f}  gap / within-model std {:+.2f}  second better in {} of {} runs".format(
            pair, g["mean_gap"], g["std_gap"], g["gap_over_within_std"], g["runs_a_above_b"], g["n_runs"]))  # a positive gap is a run where the second model has the lower error
    print(f"\n{'model':10s} {'test MAE':>9s} {'95% interval (extension)':>26s} {'gain over baseline (extension interval)':>40s} {'pick accuracy':>14s} {'mean regret':>12s}")
    for name, entry in report["models"].items():
        low, high = entry["mae_interval_ext_block_bootstrap"]
        gain_interval = entry.get("gain_interval_ext_block_bootstrap")
        gain = f"{entry['gain_over_baseline']:+.4f} [{gain_interval[0]:+.4f}, {gain_interval[1]:+.4f}]" if "gain_over_baseline" in entry else "-"
        decision = report["decisions"][name]
        print(f"{name:10s} {entry['mae']:>9.4f} {f'[{low:.4f}, {high:.4f}]':>26s} {gain:>40s} {decision['accuracy']:>9.2f} {decision['mean_regret']:>12.4f}")
    seeds = report["network"]["test_mae_over_seeds"]
    print(f"\nnetwork test MAE over seeds {report['network']['seeds']}: mean {seeds['mean']:.4f}, std {seeds['std']:.4f}")
    print("per-run test MAE (run id: baseline, ridge, network):")
    for run, base in report["models"]["baseline"]["per_run_mae"].items():
        print(f"  {run}: {base:.4f}, {report['models']['ridge']['per_run_mae'][run]:.4f}, {report['models']['network']['per_run_mae'][run]:.4f}")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
