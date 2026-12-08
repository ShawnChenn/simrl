#!/usr/bin/env bash
# DAPO training against a frozen, controlled AppWorld simulator.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
verl_root=$(cd "$here/../.." && pwd)
code=$(dirname "$verl_root")

export PYBIN=${PYBIN:-python}
export POOL_SIZE=${POOL_SIZE:-16}

runtime="$code/appworld-42b5bcf"
if [[ -z "${APPWORLD_RUNTIME:-}" && -x "$runtime/.venv/bin/python" \
      && -s "$runtime/upstream/data/base_dbs/supervisor.db" ]]; then
    export APPWORLD_RUNTIME="$runtime"
fi

export MODEL_PATH=${MODEL_PATH:-$code/Qwen3.5-9B}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen35_9b_appworld_controlled_simrl_dapo}
export SIMRL_REWARD_SOURCE=replay
export AGENT_CONFIG="$here/agent_loop.yaml"
export CONTROLLED_WORKER="$here/worker.sh"
export CONTROLLED_APPWORLD_ROOT=${CONTROLLED_APPWORLD_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl}
export CONTROL_PROFILE
CONTROL_PROFILE=$(realpath -e "${CONTROL_PROFILE:-$here/controls.json}")

# Compute actor log-probs in token chunks to bound vocabulary activation memory.
exec bash "$verl_root/run_dapo_appworld_simrl.sh" \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.fused_kernel_options.impl_backend=torch \
    "$@"
