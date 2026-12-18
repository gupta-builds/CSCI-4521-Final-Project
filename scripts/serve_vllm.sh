#!/usr/bin/env bash
# Start the vLLM server for one token limit and record how it was started.
# Takes one argument, small or large. With DRY_RUN=1 it prints the command and writes the record without starting vLLM.
# vLLM runs on Linux; on Windows use WSL 2 (vLLM docs: "vLLM does not support Windows natively").
set -euo pipefail

name="${1:-}"
if [[ "$name" != "small" && "$name" != "large" ]]; then
    echo "usage: scripts/serve_vllm.sh small|large" >&2
    exit 2
fi

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
setting() { python -c "import config; print($1)"; }  # every number lives in the project settings module

model="$(setting 'config.MODEL_NAME')"
context="$(setting 'config.CONTEXT_WINDOW')"
limit="$(setting "config.TOKEN_LIMITS['$name']")"
seed="$(setting 'config.SEED')"
port="$(setting 'config.SERVER_PORT')"
utilization="$(setting 'config.GPU_MEMORY_UTILIZATION')"
results="${RESULTS_DIR:-$project/results}"
mkdir -p "$results"

# --enable-prefix-caching is set explicitly and never left to the default.
# --enable-prompt-tokens-details makes usage report cached_tokens, which the smoke test reads.
# No chat template and no reasoning parser: the replay client sends token-id prompts to /v1/completions.
command=(vllm serve "$model"
    --max-model-len "$context"
    --enable-prefix-caching
    --max-num-batched-tokens "$limit"
    --seed "$seed"
    --port "$port"
    --gpu-memory-utilization "$utilization"
    --dtype bfloat16
    --enable-prompt-tokens-details)

cat > "$results/server_${name}.json" <<EOF
{
  "limit": "$name",
  "max_num_batched_tokens": $limit,
  "model": "$model",
  "max_model_len": $context,
  "enable_prefix_caching": true,
  "seed": $seed,
  "port": $port,
  "gpu_memory_utilization": $utilization,
  "started_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "command": "${command[*]}"
}
EOF

echo "${command[*]}"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi
exec "${command[@]}"
