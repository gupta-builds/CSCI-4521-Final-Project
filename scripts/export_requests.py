"""Write the replay schedules as small CSV files for the benchmark partner: one row per request, original and uniform send times."""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import splits, traces
from goodput.schedule import plan, replay, runs

ASKED = ["session_id", "request_id", "real_s", "smooth_s", "input_tokens", "output_tokens"]  # the columns the partner asked for, in order
COLUMNS = ASKED + ["prefix_tokens", "new_tokens", "provider", "split", "run_id", "window_real", "window_smooth"]
SPLIT_LABELS = ("pilot",) + config.SPLIT_NAMES  # the pilot block is carved out of train
SAMPLE_ROWS = 300  # about this many rows go to the small sample table
OUT_DIR = config.PROJECT_DIR / "handoff"
RUN_END = config.TARGET_WINDOWS_PER_RUN * config.WINDOW_SECONDS  # a send at or past this time lands in window 44 or later
TIME_DECIMALS = 3  # send times are written in whole milliseconds


def window_id(seconds):
    """Window number of a send time, counted from the start of the run."""
    return math.floor(seconds / config.WINDOW_SECONDS)


def round_time(seconds):
    """A send time rounded to whole milliseconds, which drops the noise of subtracting epoch seconds."""
    return round(seconds, TIME_DECIMALS)


def request_table(block, span, split, run_id, has_uniform):
    """One row per request of a block, with the original and (when the split uses it) the uniform send time."""
    arms = runs.make_arms(block, span)
    smooth = {}  # (session, round) -> send time in the uniform arm
    if has_uniform:
        smooth = {(r.session_id, r.round_index): r.send_time for r in replay.build_schedule(arms["uniform"])}  # exact time, rounded when the row is written
    rows = []
    for r in replay.build_schedule(arms["original"]):  # already in real send order
        exact = smooth.get((r.session_id, r.round_index))  # None when the split has no uniform arm
        t = None if exact is None else round_time(exact)
        real = round_time(r.send_time)
        rows.append({
            "session_id": r.session_id, "request_id": r.round_index, "real_s": real, "smooth_s": t,
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "prefix_tokens": r.prefix_tokens,
            "new_tokens": r.new_tokens, "provider": r.provider, "split": split, "run_id": run_id,
            "window_real": window_id(r.send_time), "window_smooth": None if exact is None else window_id(exact),  # exact time: the window rule of the analysis code
        })
    table = pd.DataFrame(rows, columns=COLUMNS)
    table["smooth_s"] = table["smooth_s"].astype("float64")  # an empty column stays numeric, written as empty cells
    table["window_smooth"] = table["window_smooth"].astype("Int64")
    return table


def pilot_table(pilot_block, rungs):
    """The pilot requests: the first rung sessions of the pilot block over the pilot span, original arm only."""
    parts = []
    for rung in rungs:
        part = request_table(pilot_block[:rung], config.PILOT_SPAN_SECONDS, "pilot", "pilot-r{}".format(rung), False)
        part["rung"] = rung
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def benchmark_table(stretches, n_sessions, span):
    """The requests of every stretch of every split at one stretch size."""
    parts = []
    for name in config.SPLIT_NAMES:
        has_uniform = "uniform" in plan.SPLIT_PLAN[name][2]  # the test split is replayed at original timing only
        for k, block in enumerate(stretches[name]):
            parts.append(request_table(block, span, name, "{}-s{}".format(name, k), has_uniform))
    table = pd.concat(parts, ignore_index=True)
    table["n_sessions"] = n_sessions
    return table


def split_table(sessions):
    """Every session of the pool once, with its split (pilot or train, validation, test) and its number of requests."""
    parts = splits.split_sessions(sessions)
    pilot, rest = runs.reserve_pilot_block(parts["train"])
    groups = {"pilot": pilot, "train": rest, "validation": parts["validation"], "test": parts["test"]}
    rows = []
    for name in SPLIT_LABELS:
        for s in sorted(groups[name], key=lambda s: s.session_id):
            rows.append({"session_id": s.session_id, "split": name, "n_requests": s.n_calls})
    return pd.DataFrame(rows, columns=["session_id", "split", "n_requests"])


def count_late(table):
    """Rows whose real or uniform send time is at or past the end of window 43, as (real, uniform)."""
    return int((table["real_s"] >= RUN_END).sum()), int((table["smooth_s"] >= RUN_END).sum())


def sample_table(table, rows):
    """Whole sessions of the first train stretch, in start order, while the total stays at or under rows requests."""
    part = table[table["run_id"] == "train-s0"]
    counts = part.groupby("session_id").size()  # outside the course: pandas groupby counts each session's requests
    keep, total = [], 0
    for sid in part[part["request_id"] == 0].sort_values("real_s")["session_id"]:
        if keep and total + counts[sid] > rows:
            break
        keep.append(sid)
        total += counts[sid]
    return part[part["session_id"].isin(keep)]


def write_csv(table, path):
    """Write a table with unix line endings and no index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")


def export_all(sessions, out_dir, rungs=config.PILOT_RUNGS, sample_rows=SAMPLE_ROWS):
    """Write every handoff file; return the (file name, table) pairs in the order written."""
    available = plan.split_available(sessions)
    largest = plan.largest_n(available)
    sizes = [round(r * config.SPAN_SECONDS / config.PILOT_SPAN_SECONDS) for r in rungs]  # same start rate as the pilot rung
    fits = [n for n in sizes if n <= largest]
    for n in sizes:
        if n > largest:
            print("skip N={}: the largest N that fits the splits is {}".format(n, largest))
    out = [("session_splits.csv", split_table(sessions))]
    stretches = plan.plan_stretches(sessions, min(fits))  # the pilot block does not depend on N
    out.append(("pilot_requests.csv", pilot_table(stretches["pilot"], rungs)))
    first = None
    for n in fits:
        table = benchmark_table(plan.plan_stretches(sessions, n), n, config.SPAN_SECONDS)
        out.append(("benchmark_requests_n{}.csv".format(n), table))
        first = table if first is None else first  # the smallest N comes first
    out.append(("sample_requests.csv", sample_table(first, sample_rows)))  # whole sessions, both timings, from one stretch
    for name, table in out:
        write_csv(table, out_dir / name)
    return out


def main():
    """Load the trace, write the handoff files and print counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sample-rows", type=int, default=SAMPLE_ROWS)
    args = parser.parse_args()
    sessions = traces.load_sessions(args.trace)
    print("pool: {} sessions, {} requests".format(len(sessions), sum(s.n_calls for s in sessions)))
    for name, table in export_all(sessions, args.out_dir, sample_rows=args.sample_rows):
        size = (args.out_dir / name).stat().st_size
        note = ""
        if "real_s" in table:
            note = ", late rows (>= {:.0f} s): real {}, uniform {}".format(RUN_END, *count_late(table))
        print("{:30s} {:>8d} rows {:>9d} bytes{}".format(name, len(table), size, note))


if __name__ == "__main__":
    main()
