#!/usr/bin/env bash
# Host Qwen-AgentWorld for LWM rollout_test (vllm_client default: localhost:8000).
# Weights: $CODE/Qwen-AgentWorld-35B-A3B. Env: $CODE/miniconda3/envs/lwm.
set -euo pipefail

HERE=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
CODE=$(cd "$HERE/../../.." && pwd)
MODEL="${LWM_MODEL_PATH:-$CODE/Qwen-AgentWorld-35B-A3B}"
if [[ -z "${LWM_VLLM_BIN:-}" && -x "$CODE/miniconda3/envs/lwm/bin/vllm" ]]; then
  LWM_VLLM_BIN="$CODE/miniconda3/envs/lwm/bin/vllm"
fi
VLLM=$(command -v "${LWM_VLLM_BIN:-vllm}" || true)
PORT="${LWM_VLLM_PORT:-8000}"
TP="${LWM_TP_SIZE:-4}"

if [[ ! -d "$MODEL" ]]; then
  echo "model dir missing: $MODEL" >&2
  exit 1
fi
if [[ ! -x "$VLLM" ]]; then
  echo "vllm binary missing: $VLLM" >&2
  exit 1
fi

# FlashInfer's GDN JIT kernel needs GLIBCXX_3.4.32 but the host libstdc++ stops
# at 3.4.30: preload the runtime from the env that owns $VLLM, or refuse to start.
vllm_lib="$(cd "$(dirname -- "$VLLM")/.." && pwd -P)/lib"
# shellcheck source=./vllm_runtime_env.sh
if [[ -n "${LWM_VLLM_LIBDIR:-}" || -r "$vllm_lib/libstdc++.so.6" ]]; then
  export LWM_VLLM_LIBDIR="${LWM_VLLM_LIBDIR:-$vllm_lib}"
  source "$HERE/vllm_runtime_env.sh"
fi

# Prefix caching. SimRL replays a shared system prompt, tool contract and initial state on
# every simulated tool call, and all rollouts of a task share that prefix, so caching it is
# worth a large share of prefill. vLLM leaves prefix caching OFF for this model unless the
# hybrid Gated-DeltaNet layers are given a cacheable block layout, which is what
# --mamba-cache-mode selects ('none' disables caching; 'align' and 'all' permit it).
# Set LWM_MAMBA_CACHE_MODE=none to restore the pre-2026-12-01 behaviour.
MAMBA_CACHE_MODE="${LWM_MAMBA_CACHE_MODE:-align}"
CACHE_ARGS=(--mamba-cache-mode "$MAMBA_CACHE_MODE")
if [[ "$MAMBA_CACHE_MODE" != "none" && "${LWM_PREFIX_CACHING:-1}" == "1" ]]; then
  CACHE_ARGS+=(--enable-prefix-caching)
fi

# Held at the historical value deliberately: lowering it would shrink the Mamba state page and
# free KV blocks, but it must not be changed in the same step as the caching flags or the two
# effects cannot be told apart. Tune it as a separate, separately-measured change.
MAX_MODEL_LEN="${LWM_MAX_MODEL_LEN:-262144}"

# vLLM 0.19.1 requires reasoning boundaries for requests with thinking_token_budget.
reasoning_args=(--reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}')
for arg in "$@"; do
  case "${arg//_/-}" in
    --reasoning-config|--reasoning-config=*|--reasoning-config.*) reasoning_args=(); break ;;
  esac
done

exec "$VLLM" serve "$MODEL" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "${LWM_GPU_MEM:-0.80}" \
  --reasoning-parser qwen3 \
  "${reasoning_args[@]}" \
  --language-model-only \
  --trust-remote-code \
  --served-model-name Qwen/Qwen-AgentWorld-35B-A3B \
  "${CACHE_ARGS[@]}" \
  "$@"
