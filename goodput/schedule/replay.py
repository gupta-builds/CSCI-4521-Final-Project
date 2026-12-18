"""Replay client: send each request at its recorded time to a vLLM-style /v1/completions endpoint and log latencies."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Sequence

import httpx

import config
from goodput.data.prompts import PromptBuilder
from goodput.data.traces import Session


@dataclass(frozen=True)
class ScheduledRequest:
    """One request to send: which call of which session, when (seconds after the run starts), and how long."""
    session_id: str
    provider: str
    round_index: int  # position of the call in its session
    is_last_call: bool
    send_time: float
    prefix_tokens: int  # reused part of the prompt
    new_tokens: int  # new part of the prompt
    input_tokens: int  # prompt length, prefix_tokens + new_tokens
    output_tokens: int


@dataclass(frozen=True)
class RequestLog:
    """One request. The first block is known from the schedule; the second block is measured. Times are seconds after the run started."""
    session_id: str
    scheduled_time: float  # schedule: when the request should have been sent (after time_scale)
    input_tokens: int  # schedule
    new_tokens: int  # schedule
    output_tokens: int  # schedule
    send_time: float  # measured: when it was actually sent
    first_token_latency: float  # measured: seconds from send to the first token; nan if the request failed
    mean_inter_token_latency: float  # measured: mean seconds between tokens after the first; nan if the request failed
    finish_time: float  # measured: when the last token arrived (or the failure happened)
    ok: bool  # measured: the request completed


def build_schedule(sessions: Sequence[Session]) -> list[ScheduledRequest]:
    """Every call of every session at its recorded time, measured from the earliest session start."""
    if not sessions:
        return []
    origin = min(s.start for s in sessions)  # the replay run starts when the first session starts
    requests = []
    for s in sessions:
        for k in range(s.n_calls):
            requests.append(ScheduledRequest(
                session_id=s.session_id, provider=s.provider, round_index=k, is_last_call=(k == s.n_calls - 1),
                send_time=float(s.start - origin + s.offsets[k]), prefix_tokens=int(s.prefix_tokens[k]),
                new_tokens=int(s.new_tokens[k]), input_tokens=int(s.input_tokens[k]), output_tokens=int(s.output_tokens[k]),
            ))
    requests.sort(key=lambda r: (r.send_time, r.session_id, r.round_index))  # a session's own calls stay in order
    return requests


def completion_payload(request: ScheduledRequest, prompt: list[int], model: str) -> dict:
    """JSON body for POST /v1/completions with fixed output length, streamed."""
    return {
        "model": model,
        "prompt": prompt,  # a list of token ids: no chat template
        "max_tokens": request.output_tokens,
        "min_tokens": request.output_tokens,  # vLLM extra parameter: no early stop
        "ignore_eos": True,  # vLLM extra parameter: random prompts must not end generation early
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},  # last chunk reports completion_tokens
    }


def parse_stream_line(line: str) -> tuple[str, dict | None]:
    """Classify one server-sent-events line as ('chunk', json), ('done', None) or ('skip', None)."""
    if not line.startswith("data:"):
        return "skip", None  # blank separators and comments
    body = line[5:].strip()
    if body == "[DONE]":
        return "done", None
    return "chunk", json.loads(body)


async def send_request(
    client: httpx.AsyncClient,
    url: str,
    request: ScheduledRequest,
    payload: dict,
    run_start: float,
    scheduled_time: float,
) -> RequestLog:
    """Send one streamed request and measure first-token and mean inter-token latency."""
    sent = time.perf_counter()  # perf_counter: the finest clock Windows offers
    first = last = None
    completion_tokens = None
    ok = False
    try:
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code == 200:
                async for line in response.aiter_lines():
                    kind, chunk = parse_stream_line(line)
                    if kind == "done":
                        break
                    if kind != "chunk":
                        continue
                    now = time.perf_counter()
                    if chunk.get("choices"):  # a token chunk; the usage chunk has no choices
                        first = now if first is None else first
                        last = now
                    if chunk.get("usage"):
                        completion_tokens = chunk["usage"].get("completion_tokens")
                ok = first is not None
    except (httpx.HTTPError, ValueError):  # connection errors, timeouts and bad JSON all count as failed requests
        ok = False
    finished = time.perf_counter()
    if ok:
        n_tokens = completion_tokens or request.output_tokens  # the server's count survives chunks that carry several tokens
        first_token_latency = first - sent
        inter_token = (last - first) / (n_tokens - 1) if n_tokens > 1 else 0.0  # one token has no gaps
    else:
        first_token_latency = inter_token = float("nan")
    return RequestLog(
        session_id=request.session_id,
        scheduled_time=scheduled_time,
        input_tokens=request.input_tokens,
        new_tokens=request.new_tokens,
        output_tokens=request.output_tokens,
        send_time=sent - run_start,
        first_token_latency=first_token_latency,
        mean_inter_token_latency=inter_token,
        finish_time=finished - run_start,
        ok=ok,
    )


async def replay_async(
    schedule: Sequence[ScheduledRequest],
    base_url: str,
    model: str = config.MODEL_NAME,
    seed: int = config.SEED,
    time_scale: float = 1.0,
    request_timeout: float = 600.0,
) -> list[RequestLog]:
    """Run one replay: wait until each request's time, send it without blocking the next, return logs in schedule order."""
    url = base_url.rstrip("/") + "/v1/completions"
    timeout = httpx.Timeout(request_timeout, connect=30.0)  # read timeout applies to each wait for a chunk
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)  # no client-side queue that would delay sends
    builder = PromptBuilder(seed)
    run_start = time.perf_counter()
    tasks = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for request in schedule:
            scheduled = request.send_time / time_scale
            await asyncio.sleep(max(0.0, run_start + scheduled - time.perf_counter()))  # sleep(0) still lets earlier tasks run
            prompt = builder.build(request.session_id, request.provider, request.round_index,
                                   request.prefix_tokens, request.new_tokens, request.is_last_call)
            payload = completion_payload(request, prompt.tolist(), model)
            tasks.append(asyncio.create_task(send_request(client, url, request, payload, run_start, scheduled)))
        return list(await asyncio.gather(*tasks))


def replay(
    schedule: Sequence[ScheduledRequest],
    base_url: str,
    model: str = config.MODEL_NAME,
    seed: int = config.SEED,
    time_scale: float = 1.0,
    request_timeout: float = 600.0,
) -> list[RequestLog]:
    """Blocking wrapper around replay_async for scripts."""
    return asyncio.run(replay_async(schedule, base_url, model, seed, time_scale, request_timeout))
