#!/usr/bin/env bash
# DAPO | real AppWorld | vLLM rollout | FSDP training | Qwen2.5-3B-Instruct | 8x H20
#
# The four DAPO components (arXiv:2503.14476), configured against current verl main rather
# than recipe/dapo: that recipe pins a verl ~890 commits behind this checkout and imports
# verl.trainer.ppo.ray_trainer / main_ppo.TaskRunner, both of which the v1 trainer rewrite
# removed. Every DAPO piece it needs is upstream now, so this is configuration only and
# verl source stays untouched.
#
#   1. Clip-Higher            clip_ratio_low=0.2 / clip_ratio_high=0.28
#   2. Dynamic Sampling       algorithm.filter_groups.* (drops zero-variance groups, regenerates)
#   3. Token-level Loss       loss_agg_mode=token-mean
#   4. Overlong Reward Shaping  OVERLONG_* below, applied inside the agent loop
#
# Episode rewards come from AppWorld's official evaluator inside the agent loop, so the reward
# manager stays "naive": the "dapo" manager would re-score from decoded text and overwrite it.

set -xeuo pipefail

VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(dirname "$VERL_ROOT")
TRAIN="$VERL_ROOT/examples/simrl"

########################### user-adjustable ###########################
if [[ -z "${PYBIN:-}" && -x "$CODE/miniconda3/envs/lwm/bin/python" ]]; then
    PYBIN="$CODE/miniconda3/envs/lwm/bin/python"
fi
PYBIN=$(command -v "${PYBIN:-python}")
export APPWORLD_RUNTIME=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
export APPWORLD_PYTHON=${APPWORLD_PYTHON:-$APPWORLD_RUNTIME/.venv/bin/python}
export APPWORLD_DATA=${APPWORLD_DATA:-$APPWORLD_RUNTIME/upstream/data}
export APPWORLD_ENV_ROOT=${APPWORLD_ENV_ROOT:-${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_env}
# Qwen3.5-9B is the target base model; Qwen2.5-3B-Instruct remains available for quick
# iteration via MODEL_PATH. Qwen3.5 is a VL-family checkpoint (Qwen3_5ForConditionalGeneration):
# verl registers qwen3_5 in its continuous-token builder and monkey patch, and the text-only
# agent loop never feeds images, so the vision branch just sits unused.
MODEL_PATH=${MODEL_PATH:-$CODE/Qwen3.5-9B}
if [[ -z "${DATA_DIR:-}" && -d "$CODE/verl-data/appworld_all" ]]; then
    DATA_DIR="$CODE/verl-data/appworld_all"
fi
DATA_DIR=${DATA_DIR:-$APPWORLD_RUNTIME/parquet}
AGENT_CONFIG=${AGENT_CONFIG:-$TRAIN/realenv_verl/agent_loop_config.yaml}

NNODES=${NNODES:-1}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-8}
# Select an existing cluster explicitly with APPWORLD_RAY_ADDRESS=auto or its address.
APPWORLD_RAY_ADDRESS=${APPWORLD_RAY_ADDRESS:-local}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-32768}
# With use_dynamic_bsz=True, verl packs whole sequences into micro-batches and asserts
#   max_token_len_per_gpu * sp_size >= max_seq_len   (seqlen_balancing.py:384)
# The budget also directly sets the peak logits tensor: [packed_tokens, vocab_size]. With the
# 9B vocab (248320) and no flash-attn CE kernel, bf16 logits + log_softmax + grad triples it,
# so every extra 1024 tokens costs ~1.5GB/GPU. Keep the margin small (2048).
MAX_SEQ_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_SEQ_LEN + 2048))}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-512}   # per-turn cap, applied inside the agent loop

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
ROLLOUT_N=${ROLLOUT_N:-8}

AGENT_WORKERS=${AGENT_WORKERS:-4}
# Concurrent AppWorld sandboxes = AGENT_WORKERS * POOL_SIZE = 4 * 8 = 32 slots. Each sandbox
# runs one episode at a time, so this is the real rollout parallelism; peak demand is 64
# trajectories (8 prompt groups * rollout.n=8), i.e. ~2 queued per slot. Measured ~180MB per
# sandbox. Raise POOL_SIZE to 16 for 64 slots (no queueing) if you want to trade RAM for speed.
POOL_SIZE=${POOL_SIZE:-8}
MAX_TURNS=${MAX_TURNS:-50}

ACTOR_LR=${ACTOR_LR:-1e-6}

# --- DAPO 1: Clip-Higher. The upstream recipe's values; the asymmetry is the point, it gives
# low-probability tokens room to grow without letting high-probability ones collapse.
CLIP_RATIO_LOW=${CLIP_RATIO_LOW:-0.2}
CLIP_RATIO_HIGH=${CLIP_RATIO_HIGH:-0.28}

# --- DAPO 2: Dynamic Sampling. Groups whose rollouts all scored the same carry no gradient
# (advantage is identically zero), so they are dropped and regenerated until the batch is full.
# "reward" reads the canonical rm_scores, i.e. the shaped episode reward the AppWorld loop
# returns (success + shaping * goal_fraction, minus any overlong penalty). The upstream recipe
# filters on "acc" instead, but AppWorld success is 0 for most groups at this scale, so binary
# acc would have near-zero variance almost everywhere and burn the regeneration budget on
# groups that goal_fraction can still separate.
ENABLE_FILTER_GROUPS=${ENABLE_FILTER_GROUPS:-True}
FILTER_GROUPS_METRIC=${FILTER_GROUPS_METRIC:-reward}
# Keep at 1. Real concurrency is bounded by live AppWorld processes
# (AGENT_WORKERS * pool_size = 8 slots); one prompt group already fills all 8 with
# rollout.n=8. Raising it queues far more trajectories than the slots can serve, which
# hits the pool acquire timeout and leaves the filter loop regenerating zero-reward groups.
# To scale up, raise AGENT_WORKERS and pool_size in agent_loop_config.yaml instead.
MAX_INFLIGHT_GEN_BATCHES=${MAX_INFLIGHT_GEN_BATCHES:-1}

# --- DAPO 3: Token-level Loss. Counter to GSPO's seq-mean-token-mean: long trajectories should
# contribute in proportion to their length rather than being averaged down to one sequence vote.
LOSS_AGG_MODE=${LOSS_AGG_MODE:-token-mean}

# --- DAPO 4: Overlong Reward Shaping. Applied in the agent loop (see OVERLONG_* exports below)
# because verl's "dapo" reward manager would replace the AppWorld evaluator score entirely.
OVERLONG_BUFFER_LEN=${OVERLONG_BUFFER_LEN:-4096}
OVERLONG_PENALTY_FACTOR=${OVERLONG_PENALTY_FACTOR:-1.0}

ROLLOUT_TP=${ROLLOUT_TP:-2}
# vLLM's reserved KV cache competes with the actor's logits during the hybrid-engine swap.
# 0.4 leaves ~10GB more headroom than 0.5 for 9B's 248k-vocab logits; enough for TP=2.
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.4}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-50}
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:-5}
PASS_AT_ONE_TEST_SPLIT=${PASS_AT_ONE_TEST_SPLIT:-test_normal}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}

PROJECT_NAME=${PROJECT_NAME:-verl_dapo_appworld}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen35_9b_appworld_dapo}
LOGGER=${LOGGER:-'["console","swanlab"]'}
########################### end user-adjustable ###########################

# Fail fast on Ray CPU starvation. verl's RayResourcePool reserves
#   n_gpus * max_colocate_count(3) = 24 CPUs
# in a STRICT_PACK placement group, and Ray blocks forever in pg.ready() when the pool is
# undersized (no error, no timeout). On top of that, TaskRunner / AgentLoopWorker /
# vLLMHttpServer / RewardLoopWorker / SimpleStorageUnit / load balancer each need ~1 CPU
# (~27 more). So num_cpus=24 leaves ZERO for those actors and the run hangs at
# "worker group kwargs: {'device_name': 'cuda'}" with a permanently PENDING placement group.
# Guard against any value below PG + actors + headroom, and keep the default generous.
RAY_PG_CPUS=$((NDEVICES_PER_NODE * 3))
RAY_EXTRA_CPUS=27
RAY_HEADROOM_CPUS=8
RAY_MIN_CPUS=$((RAY_PG_CPUS + RAY_EXTRA_CPUS + RAY_HEADROOM_CPUS))
# 64 is the value this stack has actually launched with; keep it as the default rather than
# the bare theoretical minimum, so there is slack for extra actors on longer runs.
RAY_NUM_CPUS=${RAY_NUM_CPUS:-64}
if [[ "$APPWORLD_RAY_ADDRESS" == local && "$RAY_NUM_CPUS" -lt "$RAY_MIN_CPUS" ]]; then
    echo "ERROR: RAY_NUM_CPUS=$RAY_NUM_CPUS is too small for ${NDEVICES_PER_NODE} GPUs." >&2
    echo "       Placement group alone reserves ${RAY_PG_CPUS} CPUs; the remaining actors need" >&2
    echo "       ~${RAY_EXTRA_CPUS} more. Minimum safe value is ${RAY_MIN_CPUS}." >&2
    echo "       Ray does not error on this -- pg.ready() waits forever, so the run just hangs." >&2
    echo "       Re-run with RAY_NUM_CPUS>=${RAY_MIN_CPUS} (or unset it to use the default)." >&2
    exit 1
fi

# Fail fast on the dynamic-bsz invariant. Without this, a too-small budget only surfaces after
# a full rollout (minutes), deep inside verl, as an opaque AssertionError from a Ray actor.
MAX_SEQ_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
if [ "$PPO_MAX_TOKEN_LEN_PER_GPU" -lt "$MAX_SEQ_LEN" ]; then
    echo "ERROR: PPO_MAX_TOKEN_LEN_PER_GPU=$PPO_MAX_TOKEN_LEN_PER_GPU is smaller than the" >&2
    echo "       longest possible sequence (prompt $MAX_PROMPT_LENGTH + response $MAX_RESPONSE_LENGTH" >&2
    echo "       = $MAX_SEQ_LEN). verl's dynamic-bsz micro-batch packer cannot split a sequence;" >&2
    echo "       set PPO_MAX_TOKEN_LEN_PER_GPU >= $MAX_SEQ_LEN or lower the length limits." >&2
    exit 1
fi

# Ray workers import realenv_verl (and through it realenv_rl) from the training tree.
export PYTHONPATH="$TRAIN:$VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# vLLM's flashinfer backend JIT-compiles Qwen3.5's Gated DeltaNet kernels and links them with
# -lcuda, looking under $CUDA_HOME/lib64/stubs. CUDA_HOME is the conda env, which keeps the
# stub at lib/stubs and has no lib64, so the link failed ("ld: cannot find -lcuda"), the vLLM
# engines died, and every rollout came back empty. This is link-time only; the stub's SONAME
# is libcuda.so.1, so at runtime the real driver is loaded. The conda env's activate.d hook
# sets the same thing, but this script calls PYBIN directly and never activates the env.
_LWM_ENV="$(dirname "$(dirname "$PYBIN")")"
if [[ -d "$_LWM_ENV/lib/stubs" ]]; then
    export LIBRARY_PATH="$_LWM_ENV/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

# Runtime half of the same fix: the JIT kernel is linked by conda's GCC 14 (needs
# GLIBCXX_3.4.32), but torch's DT_RPATH loads the system libstdc++ 6.0.30 first (only
# GLIBCXX_3.4.30), so dlopen of the freshly built .so failed with "GLIBCXX_3.4.32 not found".
# Preloading conda's newer libstdc++ (a superset, and ABI-compatible here) makes both torch and
# the flashinfer kernel resolve to it. Ray/vLLM EngineCore workers inherit this env, which is
# where the kernel is actually loaded. Verified AppWorld's separate venv works under it too.
if [[ -f "$_LWM_ENV/lib/libstdc++.so.6" ]]; then
    export LD_PRELOAD="$_LWM_ENV/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
fi
unset _LWM_ENV

# The agent loop reads these through ${oc.env:...} in agent_loop_config.yaml, so they must be
# exported for the Ray workers that instantiate the loop.
export MAX_TURNS
export POOL_SIZE
export OVERLONG_BUFFER_LEN
export OVERLONG_PENALTY_FACTOR

# Ray's gRPC honors http_proxy and addresses its own workers by the node IP, which is not in
# no_proxy, so worker->raylet registration would be routed into the proxy and hang.
NODE_IP=$(hostname -i 2>/dev/null | awk '{print $1}')
export no_proxy="${NODE_IP},localhost,127.0.0.1,${no_proxy:-${NO_PROXY:-}}"
export NO_PROXY="${no_proxy}"
export no_grpc_proxy="${NODE_IP},localhost,127.0.0.1"

# The evaluator groups binary success by data_source for separate SwanLab curves.
if [[ ! -x "$APPWORLD_PYTHON" || ! -d "$APPWORLD_DATA/base_dbs" ]]; then
    echo "Set APPWORLD_PYTHON and APPWORLD_DATA, or run bash $TRAIN/appworld/setup.sh first." >&2
    exit 1
fi
PASS_AT_ONE_DATA="$DATA_DIR/pass_at_one_${PASS_AT_ONE_TEST_SPLIT}.parquet"
if [[ ! -f "$DATA_DIR/train.parquet" || ! -f "$DATA_DIR/test.parquet" ]] || [[ ! -f "$PASS_AT_ONE_DATA" || "$DATA_DIR/train.parquet" -nt "$PASS_AT_ONE_DATA" || "$DATA_DIR/test.parquet" -nt "$PASS_AT_ONE_DATA" ]]; then
    mkdir -p "$DATA_DIR"
    (
        flock -x 9
        if [[ ! -e "$DATA_DIR/train.parquet" && ! -e "$DATA_DIR/test.parquet" ]]; then
            "$PYBIN" "$TRAIN/realenv_verl/build_dataset.py" --out "$DATA_DIR" --val-limit 0
        elif [[ ! -f "$DATA_DIR/train.parquet" || ! -f "$DATA_DIR/test.parquet" ]]; then
            echo "Incomplete dataset in $DATA_DIR. Supply both train.parquet and test.parquet or select an empty DATA_DIR." >&2
            exit 1
        fi
        if [[ ! -f "$PASS_AT_ONE_DATA" || "$DATA_DIR/train.parquet" -nt "$PASS_AT_ONE_DATA" || "$DATA_DIR/test.parquet" -nt "$PASS_AT_ONE_DATA" ]]; then
            "$PYBIN" "$TRAIN/realenv_verl/build_dataset.py" --out "$DATA_DIR" --pass-at-one "$PASS_AT_ONE_TEST_SPLIT"
        fi
    ) 9>"$DATA_DIR/.appworld-dataset.lock"
fi

DATA=(
    # DAPO builds on GRPO's group-normalized advantage; only the policy loss and sampling differ.
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="$DATA_DIR/train.parquet"
    data.val_files="$PASS_AT_ONE_DATA"
    data.val_batch_size=$((AGENT_WORKERS * POOL_SIZE))
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.truncation='error'
    data.return_raw_chat=True
)

# DAPO 2: dynamic sampling.
FILTER=(
    algorithm.filter_groups.enable=${ENABLE_FILTER_GROUPS}
    algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC}
    algorithm.filter_groups.max_inflight_gen_batches=${MAX_INFLIGHT_GEN_BATCHES}
)

MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    # flash_attention_2 is not installed (it only ships as a source build in the [gpu] extra).
    +actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPL:-sdpa}
)

ACTOR=(
    # No policy_loss.loss_mode here: DAPO is the default "vanilla" token-level PPO objective
    # plus Clip-Higher. Setting gspo would swap in the sequence-level ratio and undo DAPO 1+3.
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW}
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH}
    actor_rollout_ref.actor.clip_ratio_c=10.0
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE}
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    # DAPO drops the KL term entirely: the policy is expected to move far from its init.
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    # Offload ON for 9B. logits[packed_tokens, 248320] plus its log_softmax and grad already
    # costs ~60GB/GPU with a 38912 budget; the ~18GB/GPU of params+AdamW on top of that OOM'd
    # at update_actor ("Process has 89.27 GiB"). Moving training state to CPU is the single
    # biggest saving and does not change the gradient math. 3B ran with this ON.
    actor_rollout_ref.actor.fsdp_config.param_offload=${FSDP_OFFLOAD:-True}
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${FSDP_OFFLOAD:-True}
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=${MAX_TURNS}
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_CONFIG"
    actor_rollout_ref.rollout.agent.num_workers=${AGENT_WORKERS}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
)

REF=(
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

TRAINER=(
    trainer.balance_batch=True
    trainer.critic_warmup=0
    trainer.logger="${LOGGER}"
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NDEVICES_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS}
    trainer.val_before_train=${VAL_BEFORE_TRAIN}
)

# num_cpus caps the CPUs Ray sees. Keep it far below the host's 384 (Ray prestarts one idle
# worker per CPU and 384 imports off the network filesystem all miss the registration
# timeout), but never below RAY_MIN_CPUS computed above -- see the guard there.
RAY=(
    "++ray_kwargs.ray_init.address=${APPWORLD_RAY_ADDRESS}"
    ray_kwargs.ray_init.runtime_env.py_executable=null
)
if [[ "$APPWORLD_RAY_ADDRESS" == local ]]; then
    RAY+=("ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS}")
fi

"${PYBIN}" -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${FILTER[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${RAY[@]}" \
    "$@"
