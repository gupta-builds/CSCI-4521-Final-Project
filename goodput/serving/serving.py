"""Talking to a running vLLM server: its start-up record, its /metrics page (best effort), a replay with metrics, and the smoke test."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import NamedTuple, Sequence

import httpx
import numpy as np

import config
from goodput.data import prompts
from goodput.schedule.replay import RequestLog, ScheduledRequest, completion_payload, parse_stream_line, replay_async
from goodput.schedule.results import read_json


def latest_server_record(results_dir: Path) -> dict | None:
    """The most recently written server record in the results folder, or None when no server was started."""
    files = sorted(results_dir.glob("server_*.json"), key=lambda p: p.stat().st_mtime)
    return read_json(files[-1]) if files else None


def check_server_matches(results_dir: Path, limit: str) -> None:
    """Raise when the latest server record is not for the requested limit (so runs are never labelled with the wrong limit)."""
    record = latest_server_record(results_dir)
    if record is None:
        raise RuntimeError(f"no server_<limit>.json in {results_dir}; start the server with scripts/serve_vllm.sh {limit}")
    if record["limit"] != limit or record["max_num_batched_tokens"] != config.TOKEN_LIMITS[limit]:
        raise RuntimeError(f"the latest server was started for '{record['limit']}' ({record['max_num_batched_tokens']} tokens), "
                           f"but this run is for '{limit}' ({config.TOKEN_LIMITS[limit]} tokens); restart with scripts/serve_vllm.sh {limit}")


def metric_total(text: str, name: str) -> float | None:
    """Sum of one Prometheus counter or gauge over all its labels; accepts the name with or without the _total suffix."""
    values = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        metric = line.split("{")[0].split(" ")[0]
        if metric in (name, name + "_total"):  # names ending in _created are other series and are not matched
            values.append(float(line.rsplit(" ", 1)[1]))
    return sum(values) if values else None


def parse_metrics(text: str) -> dict:
    """Prefix-cache hits and queries (counted in tokens) and KV-cache usage (0 to 1) from a /metrics page."""
    return {
        "prefix_hits": metric_total(text, "vllm:prefix_cache_hits"),
        "prefix_queries": metric_total(text, "vllm:prefix_cache_queries"),
        "kv_usage": metric_total(text, "vllm:kv_cache_usage_perc"),
    }


async def scrape_metrics(client: httpx.AsyncClient, base_url: str) -> dict | None:
    """One reading of /metrics; None on any failure, because metrics are best effort and never stop a run."""
    try:
        response = await client.get(base_url.rstrip("/") + "/metrics", timeout=5.0)
        return parse_metrics(response.text) if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError, IndexError):
        return None


def summarize_metrics(before: dict | None, after: dict | None, kv_samples: Sequence[float]) -> dict:
    """Prefix hit rate over the run (change in hits divided by change in queries) and KV-cache usage; None when unavailable."""
    hit_rate = None
    if before and after and None not in (before["prefix_hits"], before["prefix_queries"], after["prefix_hits"], after["prefix_queries"]):
        queried = after["prefix_queries"] - before["prefix_queries"]
        hit_rate = (after["prefix_hits"] - before["prefix_hits"]) / queried if queried > 0 else None
    return {
        "prefix_hit_rate": hit_rate,
        "kv_usage_max": max(kv_samples) if kv_samples else None,
        "kv_usage_mean": sum(kv_samples) / len(kv_samples) if kv_samples else None,
    }


async def replay_with_metrics(
    schedule: Sequence[ScheduledRequest],
    base_url: str,
    model: str = config.MODEL_NAME,
    seed: int = config.SEED,
    time_scale: float = 1.0,
    poll_seconds: float = 5.0,
) -> tuple[list[RequestLog], dict]:
    """Replay a run while reading /metrics before, during and after; the metrics part is best effort."""
    kv_samples: list[float] = []
    stop = asyncio.Event()

    async def poll(client: httpx.AsyncClient) -> None:
        while not stop.is_set():
            reading = await scrape_metrics(client, base_url)
            if reading and reading["kv_usage"] is not None:
                kv_samples.append(reading["kv_usage"])
            try:
                await asyncio.wait_for(stop.wait(), timeout=poll_seconds)
            except asyncio.TimeoutError:
                pass

    async with httpx.AsyncClient() as client:
        before = await scrape_metrics(client, base_url)
        poller = asyncio.create_task(poll(client))
        try:
            logs = await replay_async(schedule, base_url, model, seed, time_scale)
        finally:
            stop.set()
            await poller
        after = await scrape_metrics(client, base_url)
    return logs, summarize_metrics(before, after, kv_samples)


class Check(NamedTuple):
    """One line of the smoke report."""
    name: str
    passed: bool
    detail: str


async def stream_once(client: httpx.AsyncClient, url: str, payload: dict) -> dict:
    """Send one streamed request; return the first-token latency, the usage block and the number of token chunks."""
    sent = time.perf_counter()
    first = None
    usage: dict = {}
    chunks = 0
    async with client.stream("POST", url, json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            kind, chunk = parse_stream_line(line)
            if kind == "done":
                break
            if kind == "chunk" and chunk.get("choices"):
                chunks += 1
                first = time.perf_counter() - sent if first is None else first
            if kind == "chunk" and chunk.get("usage"):
                usage = chunk["usage"]
    return {"first_token_latency": first, "usage": usage, "chunks": chunks}


def smoke_request(session_id: str, prompt_tokens: int, output_tokens: int) -> ScheduledRequest:
    """A request description with no reused prefix, only used to build the payload."""
    return ScheduledRequest(session_id, "smoke", 0, True, 0.0, 0, prompt_tokens, prompt_tokens, output_tokens)


async def run_smoke(
    base_url: str,
    model: str = config.MODEL_NAME,
    prompt_tokens: int = 1200,
    output_tokens: int = 8,
    seed: int | None = None,
) -> list[Check]:
    """Four checks: first-token chunk, prompt length, completion length, and prefix reuse on the second request."""
    seed = int(time.time()) if seed is None else seed  # a new prefix each run, so an earlier run cannot have cached it
    url = base_url.rstrip("/") + "/v1/completions"
    first_prompt = prompts.fresh_tokens("smoke-prefix", 0, prompt_tokens, seed)
    tail = prompts.fresh_tokens("smoke-tail", 1, prompt_tokens // 4, seed)
    second_prompt = np.concatenate([first_prompt, tail])  # the second call extends the first, like a coding-agent round
    results = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        for prompt in (first_prompt, second_prompt):
            payload = completion_payload(smoke_request("smoke", len(prompt), output_tokens), prompt.tolist(), model)
            results.append(await stream_once(client, url, payload))
    one, two = results
    cached = (two["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None:
        reuse = Check("second request reuses the prefix", cached > 0, f"cached_tokens = {cached}")
    else:
        faster = two["first_token_latency"] < one["first_token_latency"]
        reuse = Check("second request reuses the prefix", faster,
                      f"no cached_tokens in usage (start the server with --enable-prompt-tokens-details); first-token latency {one['first_token_latency']:.3f} s then {two['first_token_latency']:.3f} s")
    return [
        Check("first-token chunk arrives", one["first_token_latency"] is not None and one["chunks"] > 0,
              f"first-token latency {one['first_token_latency']} s, {one['chunks']} token chunks"),
        Check("usage.prompt_tokens equals the sent length", one["usage"].get("prompt_tokens") == len(first_prompt) and two["usage"].get("prompt_tokens") == len(second_prompt),
              f"sent {len(first_prompt)} and {len(second_prompt)}, server reports {one['usage'].get('prompt_tokens')} and {two['usage'].get('prompt_tokens')}"),
        Check("usage.completion_tokens equals the requested length", one["usage"].get("completion_tokens") == output_tokens and two["usage"].get("completion_tokens") == output_tokens,
              f"requested {output_tokens}, server reports {one['usage'].get('completion_tokens')} and {two['usage'].get('completion_tokens')}"),
        reuse,
    ]
