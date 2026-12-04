#!/usr/bin/env bash
# Host Qwen-AgentWorld for LWM rollout_test (vllm_client default: localhost:8000).
# Usage: bash vllm_host_qwenAgentWorld.sh [MODEL_DIRECTORY] [vllm serve options...]
set -euo pipefail

HERE=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
CODE=$(cd "$HERE/../../.." && pwd)
MODEL="${LWM_MODEL_PATH:-$CODE/Qwen-AgentWorld-35B-A3B}"
if [[ $# -gt 0 && $1 != -* ]]; then
  MODEL=$1
  shift
fi
if [[ -z "${LWM_VLLM_BIN:-}" ]]; then
  if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/vllm" ]]; then
    LWM_VLLM_BIN="$CONDA_PREFIX/bin/vllm"
  elif [[ -x "$CODE/miniconda3/envs/lwm/bin/vllm" ]]; then
    LWM_VLLM_BIN="$CODE/miniconda3/envs/lwm/bin/vllm"
  fi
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

vllm_prefix=$(cd "$(dirname -- "$VLLM")/.." && pwd -P)
if [[ -z "${CUDA_HOME:-}" && -x "$vllm_prefix/bin/nvcc" ]]; then
  export CUDA_HOME="$vllm_prefix"
fi
# FlashInfer links with -lcuda. Conda and system toolkits use different stub directories.
if [[ -n "${CUDA_HOME:-}" ]]; then
  for stubs in "$CUDA_HOME/lib/stubs" "$CUDA_HOME/targets/$(uname -m)-linux/lib/stubs" "$CUDA_HOME/lib64/stubs"; do
    if [[ -f "$stubs/libcuda.so" ]]; then
      export LIBRARY_PATH="$stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
      break
    fi
  done
fi

# FlashInfer's GDN JIT kernel needs GLIBCXX_3.4.32 but the host libstdc++ stops
# at 3.4.30: preload the runtime from the env that owns $VLLM, or refuse to start.
vllm_lib="$vllm_prefix/lib"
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
