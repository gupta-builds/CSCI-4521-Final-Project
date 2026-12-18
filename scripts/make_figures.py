"""Draw the seven figures from the saved results as PNG and PDF files in the figures folder of the results folder."""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.models import dataset
from goodput.reporting import analysis, figures
from goodput.schedule import plan, results, runs, window_choice
from goodput.serving import pilot
from goodput.schedule.replay import build_schedule

SCHEDULE_BIN_SECONDS = 60.0  # bin width of figure 7


def schedule_figure(trace: Path, results_dir: Path):
    """Figure 7 for the first train stretch of the saved plan, or None with a reason if there is no plan or no trace."""
    plan_path = results_dir / "plan.json"
    if not plan_path.exists() or not trace.exists():
        print(f"figure 7 skipped: needs {plan_path} (run make_manifest.py) and the trace {trace}")
        return None
    settings = results.read_json(plan_path)
    stretches = plan.plan_stretches(traces.load_sessions(trace), settings["n_sessions"], settings["pilot_size"])
    arms = runs.make_arms(stretches["train"][0], settings["span"])
    counts = {}
    for arm, sessions in arms.items():
        schedule = build_schedule(sessions)
        end = math.ceil(max(r.send_time for r in schedule) / SCHEDULE_BIN_SECONDS) * SCHEDULE_BIN_SECONDS  # include the drain after the last start
        counts[arm] = window_choice.requests_per_window(schedule, SCHEDULE_BIN_SECONDS, end)
    return figures.schedule_by_arm(counts, SCHEDULE_BIN_SECONDS, settings["span"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    out = args.results_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    drawn = {}
    windows = dataset.read_available(args.results_dir)
    if windows.empty:
        print("figure 1 skipped: no window tables (run build_windows.py)")
    else:
        drawn["1_goodput_by_limit_and_arm"] = figures.goodput_by_limit_and_arm(analysis.stretch_differences(windows))
    metrics_path, predictions_path = args.results_dir / "models" / "metrics.json", args.results_dir / "models" / "test_predictions.csv"
    if metrics_path.exists() and predictions_path.exists():
        report, predictions = results.read_json(metrics_path), pd.read_csv(predictions_path)
        network = report["network"]
        drawn["2_test_mae"] = figures.mae_bars(report)
        drawn["3_predicted_vs_measured"] = figures.predicted_vs_measured(predictions)
        drawn["4_network"] = figures.network_diagram(network["layer_sizes"], input_names=report.get("feature_names"))
        drawn["5_loss_by_epoch"] = figures.loss_by_epoch(network["train_loss"], network["validation_loss"], network["best_epoch"])
    else:
        print("figures 2 to 5 skipped: no trained models (run train_models.py)")
    pilot_rows = pilot.load_rows(args.results_dir)
    if pilot_rows:
        drawn["6_pilot_latency"] = figures.pilot_latency(pilot_rows)
    else:
        print("figure 6 skipped: no pilot summaries")
    drawn["7_schedule_by_arm"] = schedule_figure(args.trace, args.results_dir)
    stub = figures.stub_run(args.results_dir)
    if stub:
        print("the server record says this was a dry run: every figure carries a note that it is not a result")
    for name, figure in drawn.items():
        if figure is None:
            continue
        if stub:
            figures.mark_stub(figure)
        for path in figures.save_figure(figure, out, name):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
