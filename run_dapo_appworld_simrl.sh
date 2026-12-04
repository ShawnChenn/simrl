#!/usr/bin/env bash
# DAPO | SimRL AppWorld | frozen LWM observations | official terminal-state reward | Qwen3.5-9B | 4x H20
#
# SimRL half of the AppWorld experiment: the policy
# sees observations predicted by the frozen Qwen-AgentWorld-35B-A3B. AppWorld scores the
# LWM terminal state by default. SIMRL_REWARD_SOURCE=replay runs the native replay baseline.
#
# Every DAPO hyperparameter is inherited by exec'ing run_dapo_appworld.sh rather than copied,
# so "training settings identical to RealRL" is guaranteed structurally and cannot drift. This
# wrapper sets ONLY what SimRL must differ in:
#
#   1. GPU split      LWM owns 0-3, the policy trains on 4-7.
#   2. Agent config   simrl/appworld_agent_loop.yaml, which adds the `simulation:` block that
#                     routes observations through the LWM.
#   3. LWM knobs      endpoint, model and decode budget (see LATENCY below).
#   4. Debug output   skip sampler-side logprobs; actor old_log_probs still drive PPO.
#   5. Preflight      fail fast on the misconfigurations that have each cost a run.
#
# LATENCY. The LWM is the binding constraint on step time, not the policy. Baseline measurements
# against the live server at 32 concurrent simulator requests (the old AGENT_WORKERS=4,
# POOL_SIZE=8 layout):
#
#   thinking budget   prompt tokens   requests/sec
#   1024              12587           1.04
#   1024              1155            1.86
#   256               12587           1.38
#   256               1155            2.48
#
# Decode budget and prompt size are independent multipliers. LWM_THINKING_BUDGET defaults to 512
# here (half the simulator's own default) as the documented midpoint; raise it to 1024 to match
# the fidelity run exactly, or lower it once a fidelity comparison justifies that.
# LWM_HISTORY_CHARS exposes the prompt-size lever; its default leaves the prompt unchanged.
# Stable-first prompts measured 3.42 req/s at 32 concurrent requests and 5.22 req/s at 64, so
# provide 4 * 16 = 64 slots for the 8 * rollout.n=8 = 64 trajectories in a full batch. This
# removes environment queueing while the server continues continuous batching. ~180MB/slot.
export POOL_SIZE=${POOL_SIZE:-16}

set -xeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

########################### user-adjustable ###########################
# GPUs. The LWM holds 0-3; training must not land on them or both OOM.
LWM_GPUS=${LWM_GPUS:-0,1,2,3}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-4}

# The simulator endpoint. Keep 127.0.0.1 unless the LWM runs on another host, in which case
# that host MUST also be in no_proxy (checked below).
export LWM_URL=${LWM_URL:-http://127.0.0.1:8000/v1}
export LWM_MODEL=${LWM_MODEL:-Qwen/Qwen-AgentWorld-35B-A3B}

# Reasoning tokens the LWM may spend per simulated tool call. The dominant latency term.
export LWM_THINKING_BUDGET=${LWM_THINKING_BUDGET:-512}
# Characters of prior simulated calls replayed into each LWM prompt. Unset leaves the
# simulator's own default (32000) in place; lowering it trades fidelity for throughput.
if [ -n "${LWM_HISTORY_CHARS:-}" ]; then export LWM_HISTORY_CHARS; fi

export APPWORLD_ENV_ROOT=${APPWORLD_ENV_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_simrl_env}
export SIMRL_REWARD_SOURCE=${SIMRL_REWARD_SOURCE:-sim_state}
case "$SIMRL_REWARD_SOURCE" in
    sim_state) default_experiment=qwen35_9b_appworld_simstate_dapo ;;
    replay) default_experiment=qwen35_9b_appworld_simrl_dapo ;;
    *) echo "Unknown SIMRL_REWARD_SOURCE: $SIMRL_REWARD_SOURCE (expected sim_state or replay)" >&2; exit 1 ;;
esac
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-$default_experiment}
export PROJECT_NAME=${PROJECT_NAME:-verl_dapo_appworld}
export AGENT_CONFIG=${AGENT_CONFIG:-$HERE/examples/simrl/simrl/appworld_agent_loop.yaml}
########################### end user-adjustable ###########################

# --- Preflight 1: the policy must not share GPUs with the LWM.
# Both are memory-hungry; the failure mode is a CUDA OOM minutes into the first rollout, after
# the dataset build and engine init have already run.
IFS=',' read -ra _train_gpus <<< "$CUDA_VISIBLE_DEVICES"
IFS=',' read -ra _lwm_gpus <<< "$LWM_GPUS"
for _t in "${_train_gpus[@]}"; do
    for _l in "${_lwm_gpus[@]}"; do
        if [ "$_t" = "$_l" ]; then
            echo "ERROR: GPU $_t is in both CUDA_VISIBLE_DEVICES ($CUDA_VISIBLE_DEVICES) and" >&2
            echo "       LWM_GPUS ($LWM_GPUS). The policy would train on the GPUs serving the" >&2
            echo "       LWM and both would OOM. Set CUDA_VISIBLE_DEVICES to the free GPUs." >&2
            exit 1
        fi
    done
done
if [ "${#_train_gpus[@]}" -ne "$NDEVICES_PER_NODE" ]; then
    echo "ERROR: NDEVICES_PER_NODE=$NDEVICES_PER_NODE but CUDA_VISIBLE_DEVICES lists" >&2
    echo "       ${#_train_gpus[@]} GPUs ($CUDA_VISIBLE_DEVICES). verl would build a placement" >&2
    echo "       group it cannot fill and Ray would wait forever without erroring." >&2
    exit 1
fi

# --- Preflight 2: route simulator requests directly when the caller uses a proxy.
_lwm_host="${LWM_URL#*://}"; _lwm_host="${_lwm_host%%[:/]*}"
no_proxy=${no_proxy:-${NO_PROXY:-}}
case ",${no_proxy}," in
    *",${_lwm_host},"*) ;;
    *) export no_proxy="${_lwm_host},${no_proxy:-}"; export NO_PROXY="${no_proxy}" ;;
esac

# --- Preflight 3: the LWM must already be serving the expected model.
# Starting a multi-hour DAPO run against a dead endpoint wastes the dataset build, the engine
# init and the first rollout before anything reports the real problem.
_models_url="${LWM_URL%/}/models"
if ! _served=$(curl -sf --noproxy '*' -m 10 "$_models_url"); then
    echo "ERROR: no LWM at $_models_url." >&2
    echo "       Start it first:  bash $HERE/examples/simrl/vllm_host_qwenAgentWorld.sh" >&2
    echo "       It takes several minutes to load before it answers." >&2
    exit 1
fi
if ! grep -q "\"$LWM_MODEL\"" <<< "$_served"; then
    echo "ERROR: the LWM at $_models_url does not serve LWM_MODEL=$LWM_MODEL." >&2
    echo "       It reports: $(grep -o '"id":"[^"]*"' <<< "$_served" | head -3 | tr '\n' ' ')" >&2
    echo "       The simulator would get HTTP 404 on every tool call." >&2
    exit 1
fi

if [ ! -f "$AGENT_CONFIG" ]; then
    echo "ERROR: agent config not found: $AGENT_CONFIG" >&2
    exit 1
fi
if ! grep -q "simulation:" "$AGENT_CONFIG"; then
    echo "ERROR: $AGENT_CONFIG has no 'simulation:' block, so the agent loop would roll out" >&2
    echo "       against REAL AppWorld and silently produce a RealRL run under a SimRL name." >&2
    exit 1
fi

# Rollout-side per-token logprobs only feed rollout/actor consistency debug metrics. Training
# recomputes old_log_probs with the actor for the PPO ratio, so skip the extra sampler output by
# default (the GSPO AppWorld launcher already does this). Callers can override with
# ROLLOUT_CALCULATE_LOG_PROBS=True or an explicit Hydra argument after this default.
ROLLOUT_CALCULATE_LOG_PROBS=${ROLLOUT_CALCULATE_LOG_PROBS:-False}

# Invoked through bash rather than exec'd directly: run_dapo_appworld.sh is mode 644, so
# exec'ing it fails with "Permission denied" (exit 126) after every preflight has passed.
exec bash "$HERE/run_dapo_appworld.sh" \
    actor_rollout_ref.rollout.calculate_log_probs=${ROLLOUT_CALCULATE_LOG_PROBS} \
    "$@"
