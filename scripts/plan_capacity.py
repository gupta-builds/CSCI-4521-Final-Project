"""Print how many tokens of KV cache a GPU holds and how many sessions are in flight at each pilot rung."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.data import traces
from goodput.serving import capacity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vram-gb", type=float, required=True, help="GPU memory in GiB (nvidia-smi prints MiB, so divide by 1024)")
    parser.add_argument("--trace", type=Path, default=config.RAW_TRACE_PATH)
    args = parser.parse_args()
    tokens = capacity.kv_capacity_tokens(args.vram_gb)
    print(f"VRAM {args.vram_gb} GiB, utilization {config.GPU_MEMORY_UTILIZATION}, weights {config.WEIGHTS_GB} GB, "
          f"{config.KV_BYTES_PER_TOKEN:,} bytes of KV cache per token")
    print(f"KV cache capacity: {tokens:,} tokens (an upper bound: activations and CUDA graphs take some memory too)")
    sessions = traces.load_sessions(args.trace)
    context = capacity.median_session_context(sessions)
    print(f"median session holds {context:,.0f} tokens at its end, so {capacity.sessions_that_fit(tokens, context):,} median sessions fit at once")
    duration = capacity.mean_capped_duration(sessions)
    print(f"mean session length with gaps capped at {config.MAX_WITHIN_SESSION_GAP:.0f} s: {duration:.0f} s (generation time not included)")
    print(f"\n{'rung N':>7s} {'sessions/s':>11s} {'concurrent':>11s} {'KV demand':>11s} {'of capacity':>12s}")
    for rung in config.PILOT_RUNGS:
        concurrent = capacity.concurrent_sessions(rung, config.PILOT_SPAN_SECONDS, duration)
        demand = concurrent * context
        print(f"{rung:>7d} {rung / config.PILOT_SPAN_SECONDS:>11.3f} {concurrent:>11.1f} {demand:>11,.0f} {demand / tokens if tokens else float('inf'):>11.0%}")

    suggestion = capacity.suggested_rungs(tokens, context, duration)
    print(f"\nsuggested rungs: {' '.join(map(str, suggestion))}  (KV demand near {', '.join(f'{f:.0%}' for f in config.SUGGESTED_KV_FRACTIONS)} of capacity, at most {config.MAX_SUGGESTED_RUNG})")
    print("pass them as --rungs to run_pilot.py, make_manifest.py and pick_operating_point.py")


if __name__ == "__main__":
    main()
