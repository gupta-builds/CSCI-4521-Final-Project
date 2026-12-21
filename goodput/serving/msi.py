"""Replay the exported schedules with strict completion checks on MSI."""

import asyncio
import os
import signal
import socket
import subprocess
import time
from collections import Counter
from contextlib import asynccontextmanager

import httpx

from config import CONTEXT_WINDOW, GPU_MEMORY_UTILIZATION, MODEL_NAME, SEED, TOKEN_LIMITS, WINDOW_SECONDS
from goodput.data.prompts import PromptBuilder
from goodput.schedule.replay import RequestLog, ScheduledRequest, completion_payload, parse_stream_line
from goodput.schedule.results import write_json
from goodput.serving.serving import run_smoke, scrape_metrics, summarize_metrics


def require(condition, message):
    """Raise ValueError with the message when a check on the exported schedule fails, which also holds under python -O."""
    if not condition:
        raise ValueError(message)


def validate(frame, splits):
    keys = ["run_id", "session_id"]
    require(len(frame) > 0, "the exported schedule has no rows")
    require(not frame.duplicated(keys + ["request_id"]).any(), "a request id repeats inside a session")
    require(frame.session_id.map(splits.set_index("session_id").split).eq(frame.split).all(), "a row's split differs from its session's split in the split table")
    require(frame.input_tokens.eq(frame.prefix_tokens + frame.new_tokens).all(), "input_tokens is not prefix_tokens plus new_tokens")
    require((frame.input_tokens + frame.output_tokens <= CONTEXT_WINDOW).all(), "a request does not fit the context window")
    require(frame.output_tokens.gt(0).all() and frame.input_tokens.gt(0).all(), "a request has no input or no output tokens")
    require(frame.real_s.ge(0).all() and (frame.real_s // WINDOW_SECONDS).eq(frame.window_real).all(), "real_s is negative or does not match window_real")
    paired = frame.split.isin(["train", "validation"])
    require(frame.smooth_s.notna().equals(paired) and frame.window_smooth.notna().equals(paired), "smooth_s and window_smooth must be set for exactly the train and validation rows")
    subset = frame[paired]
    if len(subset):
        require((subset.smooth_s // WINDOW_SECONDS).eq(subset.window_smooth).all(), "smooth_s does not match window_smooth")
        shifts = (subset.smooth_s - subset.real_s).groupby([subset.run_id, subset.session_id])
        require((shifts.max() - shifts.min() < 0.0011).all(), "Within-session gaps differ.")
    # outside the course: pandas groupby checks the request ids of each session
    lengths = frame.groupby(keys).size()
    require(lengths.eq(lengths.index.get_level_values("session_id").map(splits.set_index("session_id").n_requests)).all(), "a session's request count differs from the split table")
    require(frame.groupby(keys).request_id.min().eq(0).all(), "request ids must start at 0 in every session")
    require(frame.groupby(keys).request_id.max().eq(lengths - 1).all(), "request ids must be consecutive in every session")


def schedule(frame, arm):
    column = {"original": "real_s", "uniform": "smooth_s"}[arm]
    require(frame.run_id.nunique() == 1, "schedule needs the rows of exactly one run")
    require(frame[column].notna().all(), f"{column} has missing values")
    ordered = frame.sort_values([column, "session_id", "request_id"])
    # outside the course: pandas cumcount numbers each session's requests in time order
    require(ordered.groupby("session_id").cumcount().eq(ordered.request_id).all(), "a session's request ids are not in time order")
    last = ordered.groupby("session_id").request_id.max()
    return [ScheduledRequest(r.session_id, r.provider, r.request_id,
                             bool(r.request_id == last[r.session_id]), getattr(r, column),
                             r.prefix_tokens, r.new_tokens, r.input_tokens, r.output_tokens)
            for r in ordered.itertuples()]


@asynccontextmanager
async def server(limit, destination):
    # Use a free loopback port and stop only the server started by this job.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = ["vllm", "serve", MODEL_NAME, "--host", "127.0.0.1", "--port", str(port),
               "--dtype", "half", "--max-model-len", str(CONTEXT_WINDOW),
               "--max-num-batched-tokens", str(TOKEN_LIMITS[limit]),
               "--enable-prefix-caching", "--enable-chunked-prefill", "--enable-prompt-tokens-details",
               "--max-num-seqs", "64", "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
               "--seed", str(SEED), "--generation-config", "vllm", "--enforce-eager"]
    log = destination / f"server_{limit}.log"
    print("Starting", limit, TOKEN_LIMITS[limit], "tokens per step")
    with log.open("w") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 900
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    response = await client.get(url + "/v1/models")
                    if response.is_success and MODEL_NAME in [m["id"] for m in response.json()["data"]]:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(2)
            else:
                raise RuntimeError("Server did not start. Check " + str(log) + "\n" + log.read_text(errors='replace')[-8000:])
        checks = await run_smoke(url)
        for check in checks:
            print("Pass" if check.passed else "Fail", check.name, check.detail)
        if not all(c.passed for c in checks):
            raise RuntimeError("Server check failed. No schedule started.")
        write_json(destination / f"server_{limit}.json",
                   dict(limit=limit, max_num_batched_tokens=TOKEN_LIMITS[limit],
                        model=MODEL_NAME, max_model_len=CONTEXT_WINDOW, seed=SEED,
                        enable_prefix_caching=True, command=" ".join(command)))
        yield url
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.to_thread(proc.wait, timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


async def send(client, url, request, payload, start, failures):
    sent = time.perf_counter()
    first = last = count = kind = None
    ok = False
    try:
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code != 200:
                failures[f"HTTP {response.status_code}"] += 1
            else:
                async for line in response.aiter_lines():
                    kind, chunk = parse_stream_line(line)
                    if kind == "done":
                        break
                    if kind != "chunk":
                        continue
                    if chunk.get("choices"):
                        last = time.perf_counter()
                        if first is None:
                            first = last
                    if chunk.get("usage"):
                        count = chunk["usage"].get("completion_tokens")
                # Partial streams would make truncated replies look artificially fast.
                ok = first is not None and kind == "done" and count == request.output_tokens
                if not ok:
                    failures["Incomplete stream or token count mismatch"] += 1
    except (httpx.HTTPError, ValueError) as error:
        failures[type(error).__name__] += 1

    finished = time.perf_counter()
    latency = gap = float("nan")
    if ok:
        latency = first - sent
        gap = (last - first) / (count - 1) if count > 1 else 0.0
    return RequestLog(request.session_id, request.send_time, request.input_tokens, request.new_tokens,
                      request.output_tokens, sent - start, latency, gap, finished - start, ok)


async def replay(queue, url, seed):
    failures = Counter()
    samples = []

    async def poll(client):
        while True:
            reading = await scrape_metrics(client, url)
            if reading and reading["kv_usage"] is not None:
                samples.append(reading["kv_usage"])
            await asyncio.sleep(5)

    timeout = httpx.Timeout(600, connect=30)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    builder = PromptBuilder(seed)
    tasks = []
    async with httpx.AsyncClient(trust_env=False) as monitor:
        before = await scrape_metrics(monitor, url)
        poller = asyncio.create_task(poll(monitor))
        try:
            start = time.perf_counter()
            async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False) as client:
                for r in queue:
                    # Send on the original clock even if earlier requests are still running.
                    await asyncio.sleep(max(0, start + r.send_time - time.perf_counter()))
                    prompt = builder.build(r.session_id, r.provider, r.round_index, r.prefix_tokens,
                                           r.new_tokens, r.is_last_call)
                    payload = completion_payload(r, prompt.tolist(), MODEL_NAME)
                    tasks.append(asyncio.create_task(send(client, url + "/v1/completions",
                                                          r, payload, start, failures)))
                logs = await asyncio.gather(*tasks)
        finally:
            poller.cancel()
            await asyncio.gather(poller, return_exceptions=True)
        after = await scrape_metrics(monitor, url)
    return logs, summarize_metrics(before, after, samples), dict(failures)
