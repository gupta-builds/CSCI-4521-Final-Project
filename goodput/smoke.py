"""Smoke test for a running server: one token-id prompt, then a second prompt that extends the first."""
from __future__ import annotations

import time
from typing import NamedTuple

import httpx
import numpy as np

import config
from goodput import prompts
from goodput.replay import ScheduledRequest, completion_payload, parse_stream_line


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
