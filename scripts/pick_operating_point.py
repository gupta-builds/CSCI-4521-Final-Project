"""Print the pilot table for both limits and pick the operating point (the rung) by the default rule or by --rung."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.schedule import results
from goodput.serving import pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", type=int, help="override the default rule")
    parser.add_argument("--rungs", type=int, nargs="+", help="only consider these pilot rungs (default: every rung that was run)")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args()
    rows = [row for row in pilot.load_rows(args.results_dir) if args.rungs is None or row["rung"] in args.rungs]
    if not rows:
        sys.exit("no pilot summaries found for these rungs; run scripts/run_pilot.py first")
    lines = pilot.format_table(rows)
    print("\n".join(lines))
    if pilot.saturated_everywhere(rows):
        return  # the footer already said so; nothing else is done
    rung = args.rung if args.rung is not None else pilot.choose_rung(rows)
    if rung is None:
        sys.exit(f"\nno rung has at most {config.PILOT_MAX_FAILED:.0%} failed requests and a small-limit first-token P90 below "
                 f"{config.PILOT_FIRST_TOKEN_CEILING:.0f} s; choose one with --rung")
    how = "override" if args.rung is not None else "default rule"
    results.write_json(args.results_dir / results.OPERATING_POINT_NAME, {"rung": rung, "chosen_by": how})
    print(f"\noperating point: rung {rung} ({how}); written to {args.results_dir / results.OPERATING_POINT_NAME}")


if __name__ == "__main__":
    main()
