#!/usr/bin/env bash
# DAPO training against a frozen, controlled AppWorld simulator.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
verl_root=$(cd "$here/../.." && pwd)
code=$(dirname "$verl_root")
export MODEL_PATH=${MODEL_PATH:-$code/Qwen3.5-9B}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen35_9b_appworld_controlled_simrl_dapo}
export SIMRL_REWARD_SOURCE=replay
export AGENT_CONFIG="$here/agent_loop.yaml"
export CONTROLLED_WORKER="$here/worker.sh"
export CONTROLLED_APPWORLD_ROOT=${CONTROLLED_APPWORLD_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl}
export CONTROL_PROFILE
CONTROL_PROFILE=$(realpath -e "${CONTROL_PROFILE:-$here/controls.json}")
# Ray workers import controlled_manager from this directory.
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$verl_root/run_dapo_appworld_simrl.sh" \
    '+actor_rollout_ref.rollout.agent.agent_loop_manager_class=controlled_manager.ControlledAgentLoopManager' "$@"
