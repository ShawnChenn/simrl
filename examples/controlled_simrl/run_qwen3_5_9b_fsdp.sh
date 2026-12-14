#!/usr/bin/env bash
# DAPO training against a frozen, controlled AppWorld simulator.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
verl_root=$(cd "$here/../.." && pwd)
code=$(dirname "$verl_root")

export PYBIN=${PYBIN:-python}
export POOL_SIZE=${POOL_SIZE:-16}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-32768}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

runtime="$code/appworld-42b5bcf"
if [[ -z "${APPWORLD_RUNTIME:-}" && -x "$runtime/.venv/bin/python" \
      && -s "$runtime/upstream/data/base_dbs/supervisor.db" ]]; then
    export APPWORLD_RUNTIME="$runtime"
fi

export MODEL_PATH=${MODEL_PATH:-$code/Qwen3.5-9B}
export SIMRL_REWARD_SOURCE=${SIMRL_REWARD_SOURCE:-sim_state}
# Set a distinct `EXPERIMENT_NAME` when changing profiles.
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen35_9b_appworld_controlled_mix5_${SIMRL_REWARD_SOURCE}_${MAX_RESPONSE_LENGTH}_dapo}
export AGENT_CONFIG="$here/agent_loop.yaml"
export CONTROLLED_WORKER="$here/worker.sh"
export CONTROLLED_APPWORLD_ROOT=${CONTROLLED_APPWORLD_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl}
export CONTROL_PROFILE
CONTROL_PROFILE=$(realpath -e "${CONTROL_PROFILE:-$here/controls.json}")
# Chunk vocabulary logits during actor updates and log-probability computation.
# FSDP2 with CPU offload keeps the fp32 parameter shards, their gradients and the AdamW state in
# host memory. With the FSDP1 default they stay resident on the GPU for the whole update (38.6 GB
# per GPU for 9.65B parameters) and, on top of a 36864-token micro-batch, overflow an 80 GB GPU
# during backward.
exec bash "$verl_root/run_dapo_appworld_simrl.sh" \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=True \
    trainer.resume_mode=disable \
    "$@"
