"""A small stub that answers POST /v1/completions the way vLLM's OpenAI-compatible server streams: server-sent events."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BLOCK = 16  # the stub caches whole blocks of 16 tokens, like vLLM's prefix cache


class StubVLLM:
    """Context manager running the stub on 127.0.0.1 at a free port; records every request it receives."""

    def __init__(self, first_token_delay=0.05, inter_token_delay=0.01, send_usage=True, fail_if=None, tokens_per_chunk=1,
                 prompt_details=False, prefill_delay_per_token=0.0, kv_usage=0.25, metrics=True, track_cache=False):
        self.first_token_delay = first_token_delay
        self.inter_token_delay = inter_token_delay
        self.send_usage = send_usage
        self.fail_if = fail_if  # callable(payload) -> bool; True answers HTTP 500
        self.tokens_per_chunk = tokens_per_chunk
        self.prompt_details = prompt_details  # report usage.prompt_tokens_details.cached_tokens
        self.prefill_delay_per_token = prefill_delay_per_token  # extra first-token delay per prompt token that was not cached
        self.kv_usage = kv_usage
        self.track_cache = track_cache  # comparing long prompts token by token is slow, so only small tests switch it on
        self.metrics = metrics
        self.received = []  # (arrival time from perf_counter, payload)
        self.seen_prompts = []
        self.prefix_queries = 0  # prompt tokens asked about, like vllm:prefix_cache_queries
        self.prefix_hits = 0  # prompt tokens served from the cache
        self.lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                if self.path != "/metrics" or not stub.metrics:
                    self.send_error(404)
                    return
                with stub.lock:
                    body = (f'# HELP vllm:prefix_cache_queries_total Prefix cache queries.\n'
                            f'vllm:prefix_cache_queries_total{{engine="0",model_name="m"}} {stub.prefix_queries}\n'
                            f'vllm:prefix_cache_hits_total{{engine="0",model_name="m"}} {stub.prefix_hits}\n'
                            f'vllm:prefix_cache_hits_created{{engine="0",model_name="m"}} 1.7e9\n'
                            f'vllm:kv_cache_usage_perc{{engine="0",model_name="m"}} {stub.kv_usage}\n').encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def cached_tokens(self, prompt):
                best = 0
                for old in stub.seen_prompts:
                    common = 0
                    for a, b in zip(old, prompt):
                        if a != b:
                            break
                        common += 1
                    best = max(best, common)
                return (best // BLOCK) * BLOCK

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length))
                with stub.lock:
                    stub.received.append((time.perf_counter(), payload))
                if self.path != "/v1/completions" or not payload.get("stream"):
                    self.send_error(404)
                    return
                if stub.fail_if and stub.fail_if(payload):
                    self.send_error(500)
                    return
                prompt = payload["prompt"]
                with stub.lock:
                    cached = self.cached_tokens(prompt) if stub.track_cache else 0
                    if stub.track_cache:
                        stub.seen_prompts.append(prompt)
                    stub.prefix_queries += len(prompt)
                    stub.prefix_hits += cached
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")  # no Content-Length: the body ends when the connection closes
                self.end_headers()
                n = payload["max_tokens"]
                time.sleep(stub.first_token_delay + stub.prefill_delay_per_token * (len(prompt) - cached))
                sent = 0
                while sent < n:
                    step = min(stub.tokens_per_chunk, n - sent)
                    sent += step
                    finish = "length" if sent == n else None
                    chunk = {"id": "cmpl-stub", "object": "text_completion", "model": payload["model"],
                             "choices": [{"index": 0, "text": "x" * step, "finish_reason": finish}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    if sent < n:
                        time.sleep(stub.inter_token_delay * step)
                if stub.send_usage:
                    usage = {"prompt_tokens": len(prompt), "completion_tokens": n, "total_tokens": len(prompt) + n}
                    if stub.prompt_details:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached}
                    self.wfile.write(f"data: {json.dumps({'id': 'cmpl-stub', 'choices': [], 'usage': usage})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True

    @property
    def url(self) -> str:
        """Base URL of the running stub."""
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)  # default 0.5 s makes shutdown slow
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
