"""List every replay run with its split, stretch, arm, limit, tier and estimated minutes; check that the stretches fit."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.schedule import plan, results, runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", type=int, help="pilot rung to run at; default: the rung in operating_point.json")
    parser.add_argument("--n-sessions", type=int, help="sessions per stretch; default keeps the pilot's start rate (rung x span / pilot span)")
    parser.add_argument("--span", type=float, default=config.SPAN_SECONDS)
    parser.add_argument("--pilot-size", type=int, default=max(config.PILOT_RUNGS))
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    parser.add_argument("--rungs", type=int, nargs="+", default=list(config.PILOT_RUNGS), help="pilot rungs listed in the manifest")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    if max(args.rungs) > args.pilot_size:
        sys.exit(f"rung {max(args.rungs)} needs {max(args.rungs)} pilot sessions but --pilot-size is {args.pilot_size}")

    sessions = traces.load_sessions(args.trace)
    available = plan.split_available(sessions, args.pilot_size)
    largest = plan.largest_n(available)
    print(f"{'split':12s} {'sessions':>9s} {'stretches':>10s} {'largest N':>10s}")
    for name in config.SPLIT_NAMES:
        needed = plan.SPLIT_PLAN[name][0]
        print(f"{name:12s} {available[name]:>9d} {needed:>10d} {runs.largest_n_that_fits(available[name], needed):>10d}")
    print(f"(the train split gave {args.pilot_size} sessions to the pilot)\n")

    if args.n_sessions is not None:
        n_sessions, rung = args.n_sessions, None
    else:
        rung = args.rung if args.rung is not None else results.read_json(args.results_dir / results.OPERATING_POINT_NAME)["rung"]
        n_sessions = round(rung * args.span / config.PILOT_SPAN_SECONDS)  # same start rate as the pilot rung
    rate_note = f" (rung {rung}: {rung / config.PILOT_SPAN_SECONDS:.3f} sessions per second over {args.span:.0f} s)" if rung else ""
    print(f"sessions per stretch N = {n_sessions}{rate_note}")
    if n_sessions > largest:
        sys.exit(f"N = {n_sessions} does not fit. The largest N that fits is {largest}; pass --n-sessions {largest} or a lower --rung.")

    stretches = plan.plan_stretches(sessions, n_sessions, args.pilot_size)
    bin_seconds = min(config.DISPERSION_BIN_SECONDS, args.span / 20.0)
    original, uniform = plan.stretch_dispersions(stretches, args.span, bin_seconds)
    share, ok = runs.clumping_check(original, uniform)
    print(f"index of dispersion of session starts per {bin_seconds:.0f} s bin: "
          f"original arm mean {sum(original) / len(original):.2f}, uniform arm mean {sum(uniform) / len(uniform):.2f}")
    print(f"original arm at least {config.MIN_DISPERSION_RATIO:.0f}x the uniform arm in {share:.0%} of stretches")
    if not ok:
        print("WARNING: the original arm is not clearly more clumped than the uniform arm for half of the stretches, "
              "so the two arms may not differ.")

    manifest = plan.build_manifest(n_sessions, args.span, rungs=args.rungs, pilot_span=config.PILOT_SPAN_SECONDS)
    plan.save_manifest(args.results_dir / results.MANIFEST_NAME, manifest)
    results.write_json(args.results_dir / "plan.json", {"n_sessions": n_sessions, "span": args.span, "pilot_size": args.pilot_size, "rung": rung})
    hours = plan.tier_hours(manifest)
    print(f"\n{'run id':34s} {'tier':>4s} {'limit':>6s} {'minutes':>8s}")
    for spec in manifest:
        print(f"{spec.run_id:34s} {spec.tier:>4s} {spec.limit:>6s} {spec.minutes:>8.1f}")
    for tier in ("A", "B"):
        count = sum(s.tier == tier for s in manifest)
        print(f"tier {tier}: {count} runs, about {hours[tier]:.1f} hours including {config.SERVER_RESTART_MINUTES:.0f} minutes to start each server")
    print(f"expected windows per run: about {plan.expected_windows(args.span)}")
    print(f"manifest written to {args.results_dir / results.MANIFEST_NAME}")


if __name__ == "__main__":
    main()
