"""Pilot runs: summarize each rung, apply the default rule for the operating point, and print the table."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence

import numpy as np

import config
from goodput.schedule import results
from goodput.schedule.replay import RequestLog, build_schedule
from goodput.schedule.runs import make_arms
from goodput.serving.serving import replay_with_metrics
from goodput.data.traces import Session
from goodput.schedule.windows import run_duration


def percentile_of_completed(values: Sequence[float], q: float) -> float:
    """Percentile of the values, ignoring failed requests (nan); nan when none completed."""
    clean = [v for v in values if not np.isnan(v)]
    return float(np.percentile(clean, q)) if clean else float("nan")


def summarize_rung(logs: Sequence[RequestLog], limit: str, rung: int, metrics: dict) -> dict:
    """One row of the pilot table: failures, first-token and inter-token latency (P50, P90), throughput, cache measurements."""
    first_token = [log.first_token_latency for log in logs]
    inter_token = [log.mean_inter_token_latency for log in logs]
    completed = sum(log.ok for log in logs)
    duration = run_duration(logs)
    return {
        "limit": limit, "rung": rung, "requests": len(logs),
        "failed_fraction": 1.0 - completed / len(logs) if logs else 1.0,
        "first_token_p50": percentile_of_completed(first_token, 50), "first_token_p90": percentile_of_completed(first_token, 90),
        "inter_token_p50": percentile_of_completed(inter_token, 50), "inter_token_p90": percentile_of_completed(inter_token, 90),
        "throughput": completed / duration if duration > 0 else 0.0,
        "prefix_hit_rate": metrics.get("prefix_hit_rate"), "kv_usage_max": metrics.get("kv_usage_max"),
    }


def run_pilot_rung(
    pilot_block: Sequence[Session],
    rung: int,
    limit: str,
    base_url: str,
    results_dir: Path,
    model: str = config.MODEL_NAME,
    span: float = config.PILOT_SPAN_SECONDS,
    time_scale: float = 1.0,
) -> dict:
    """Replay the first `rung` sessions of the reserved block at original timing; save logs and summary, and return the summary."""
    schedule = build_schedule(make_arms(pilot_block[:rung], span)["original"])
    logs, metrics = asyncio.run(replay_with_metrics(schedule, base_url, model, time_scale=time_scale))
    results.save_logs(results.pilot_log_path(results_dir, limit, rung), logs)
    summary = summarize_rung(logs, limit, rung, metrics)
    results.write_json(results.pilot_summary_path(results_dir, limit, rung), summary)  # written last: a finished rung has a summary
    return summary


def load_rows(results_dir: Path) -> list[dict]:
    """All pilot summaries on disk, sorted by limit then rung."""
    rows = [results.read_json(path) for path in (results_dir / "pilot").glob("*.json")]
    return sorted(rows, key=lambda r: (r["limit"], r["rung"]))


def choose_rung(rows: Sequence[dict]) -> int | None:
    """The highest rung that passes the default rule, or None when no rung does."""
    # rule: at most PILOT_MAX_FAILED failed requests at every limit that was run, and a small-limit P90 first-token latency below the ceiling
    rungs = sorted({r["rung"] for r in rows})
    qualifying = []
    for rung in rungs:
        at_rung = [r for r in rows if r["rung"] == rung]
        small = [r for r in at_rung if r["limit"] == config.TARGET_PILOT_LIMIT]
        if not small or any(r["failed_fraction"] > config.PILOT_MAX_FAILED for r in at_rung):
            continue
        if small[0]["first_token_p90"] < config.PILOT_FIRST_TOKEN_CEILING:
            qualifying.append(rung)
    return max(qualifying) if qualifying else None


def saturated_everywhere(rows: Sequence[dict]) -> bool:
    """True when at every rung the KV cache reached 95 percent and the prefix hit rate was under 50 percent."""
    measured = [r for r in rows if r["kv_usage_max"] is not None and r["prefix_hit_rate"] is not None]
    return bool(measured) and all(r["kv_usage_max"] >= config.KV_USAGE_SATURATED and r["prefix_hit_rate"] < config.PREFIX_HIT_LOW for r in measured)


def format_value(value, fmt: str) -> str:
    """A number in the given format, or a dash when it is missing."""
    return "-" if value is None or (isinstance(value, float) and np.isnan(value)) else format(value, fmt)


def format_table(rows: Sequence[dict]) -> list[str]:
    """The pilot table as lines of text, plus a footer when the cache is saturated everywhere."""
    lines = [f"{'limit':6s} {'rung':>5s} {'requests':>9s} {'failed %':>9s} {'ttft p50':>9s} {'ttft p90':>9s} {'itl p50':>9s} {'itl p90':>9s} {'req/s':>7s} {'prefix hit':>10s} {'kv max':>7s}"]
    for r in rows:
        lines.append(f"{r['limit']:6s} {r['rung']:>5d} {r['requests']:>9d} {100 * r['failed_fraction']:>9.1f} "
                     f"{format_value(r['first_token_p50'], '9.2f'):>9s} {format_value(r['first_token_p90'], '9.2f'):>9s} "
                     f"{format_value(r['inter_token_p50'], '9.4f'):>9s} {format_value(r['inter_token_p90'], '9.4f'):>9s} "
                     f"{r['throughput']:>7.2f} {format_value(r['prefix_hit_rate'], '10.2f'):>10s} {format_value(r['kv_usage_max'], '7.2f'):>7s}")
    if saturated_everywhere(rows):
        lines.append("FOOTER: the KV cache reached 95 percent and the prefix hit rate stayed under 50 percent at every rung. "
                     "The server is memory bound, so the rule's answer is not trustworthy. Nothing was written.")
    return lines
