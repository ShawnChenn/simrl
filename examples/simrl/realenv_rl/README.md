# Real AppWorld RL with Qwen3.5-9B

This trains the full language policy of the local Qwen3.5-9B model. The unused vision branch is frozen. A separate worker per rank uses the pinned AppWorld venv and real local API transitions. Each episode starts from the official task snapshot and earns a reward from AppWorld's evaluator after persisting the final state. The task agent receives only the task description, tool docs it requests, and API responses. It emits JSON calls to documented APIs and does not execute generated Python. Training is limited to the official train split. Dev and test splits are evaluation only.

## Run from verl/examples/simrl

Install the pinned worker and data with `bash appworld/setup.sh`, or set `APPWORLD_PYTHON` and `APPWORLD_DATA`. See the [migration guide](../README.md). The trainer needs a separate Python environment with PyTorch 2.10, CUDA/NCCL and native Qwen3.5 support in Transformers 5.x. No PEFT, vLLM or world model service is required. All run outputs, including worker logs, AppWorld episode states and checkpoints, go under `--output`.

Rank 0 mirrors every row of `metrics.jsonl` to SwanLab by default, under project `lwm-realenv-gspo` and an experiment named after the output directory. Pass `--no-swanlab` to keep a run local, or `--swanlab-mode offline` on a host without network and upload later with `swanlab sync`. A cloud outage degrades to offline rather than ending the run, and `metrics.jsonl` stays the source of truth. To push a past or still-running run, use `python -m realenv_rl.swanlab_sync --output runs/NAME [--follow]`.

```bash
# Test real AppWorld without loading model weights
python -m realenv_rl.smoke --output runs/appworld-env-smoke

# Test the GSPO objective in the training Python
python -m realenv_rl.smoke --objective

# Start an end-to-end training run on four visible BF16 CUDA GPUs
torchrun --standalone --nproc-per-node=4 -m realenv_rl.train \
  --output runs/appworld-gspo --group-size 8 --steps 4 --save-every 1 \
  --difficulty 1 --max-turns 24

# Continue from the latest completed checkpoint
torchrun --standalone --nproc-per-node=4 -m realenv_rl.train \
  --output runs/appworld-gspo --group-size 8 --steps 50 --save-every 5 \
  --difficulty 1 --max-turns 24 --resume runs/appworld-gspo/checkpoint-000004 --export

# Evaluate exported full weights on dev
python -m realenv_rl.train --evaluate --split dev --task-limit 5 \
  --policy runs/appworld-gspo/hf-final --output runs/appworld-gspo-dev
```

Use the same number of ranks and rollout configuration when resuming. The group size must be divisible by the number of ranks. `--steps` counts groups in total. `--policy`, `--appworld-python` and `--appworld-data` override the local paths. Check `updates`, reward dispersion and sequence ratio ranges in `metrics.jsonl` to confirm the run collected a learning signal. The run logs official success separately from shaping. `--shaping 0` uses binary official success only.

## Train AppWorld SimRL with verl DAPO

Start the frozen LWM with the reasoning-budget server settings used for the fidelity run. With the LWM on GPUs 0–3, run the policy on GPUs 4–7 from the verl checkout. Both runs inherit their training step count from the same DAPO launcher. For a RealRL baseline with a custom step count, export its `TOTAL_TRAINING_STEPS` value for both launches.

Use the dedicated launcher, which sets the GPU split and the LWM knobs and then `exec`s `run_dapo_appworld.sh`, so SimRL and RealRL cannot drift apart on any DAPO hyperparameter:

```bash
# From the verl repository root
SAVE_FREQ=5 bash run_dapo_appworld_simrl.sh
```

It refuses to start, rather than failing deep into a run, when the LWM is unreachable or serving a different model, when the policy GPUs overlap the LWM's, when `NDEVICES_PER_NODE` disagrees with `CUDA_VISIBLE_DEVICES`, or when the agent config has no `simulation:` block (which would silently produce a RealRL run under a SimRL name).

The recipe defaults to Qwen3.5-9B and eight rollouts per task. The LWM endpoint defaults to `http://127.0.0.1:8000/v1`; the launcher adds its host to `no_proxy` itself, since the proxy exports for SwanLab would otherwise swallow every simulated tool call.

Training rows receive frozen LWM responses and predicted state patches with constrained JSON, a total completion limit of 8,192 tokens, and zero presence penalty. The thinking budget defaults to **512** tokens (`LWM_THINKING_BUDGET`); use `1024` to reproduce the original fidelity run exactly. By default (`SIMRL_REWARD_SOURCE=sim_state`), the worker applies accepted LWM row patches to the episode’s private task snapshot and runs the official AppWorld evaluator on the saved terminal database. The reward is `success + 0.25 * goal_fraction + overlong_penalty`. The simulator currently projects actor-scoped tables in supervisor, file_system, phone, simple_note, Spotify and Venmo. Other app state stays at its task-start value. Invalid writes roll back the entire turn and increment `lwm_invalid_outputs`. verl applies the DAPO overlong penalty and filters groups on the shaped reward. The launcher's pass@1 validation runs use native AppWorld on the labeled train, validation, and test cohorts.

To reproduce the native action-replay baseline, run `SIMRL_REWARD_SOURCE=replay bash run_dapo_appworld_simrl.sh` from the verl checkout. It retains the original experiment name. The sim-state default uses `qwen35_9b_appworld_simstate_dapo` for a separate checkpoint history.

Run the reward integration tests on CPU from `verl/examples/simrl`. They use the pinned AppWorld evaluator and fixed LWM responses on two official tasks.

```bash
runtime=${APPWORLD_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/verl/appworld-42b5bcf}
PYTHONPATH=.:appworld "${APPWORLD_PYTHON:-$runtime/.venv/bin/python}" -m unittest -v realenv_rl.test_appworld_sim_reward
```

The SimRL launcher sets `actor_rollout_ref.rollout.calculate_log_probs=False` to avoid sampler-side per-token logprob output and rollout/actor consistency debug metrics. The actor still recomputes `old_log_probs` for the PPO ratio. Set `ROLLOUT_CALCULATE_LOG_PROBS=True` when those debug metrics are needed.

### Simulator latency

The LWM, not the policy, bounds SimRL step time. Measured on the live server at the concurrency a run generates (`AGENT_WORKERS * POOL_SIZE` = 32 slots), request throughput moves with two independent knobs:

| thinking budget | prompt tokens | req/s |
|---|---|---|
| 1024 | 12587 | 1.04 |
| 1024 | 1155 | 1.86 |
| 256 | 12587 | 1.38 |
| 256 | 1155 | 2.48 |

`LWM_THINKING_BUDGET` sets the decode term. `LWM_HISTORY_CHARS` sets the prompt term by bounding how much of `recent_simulated_calls` is replayed into each prompt (default 32000, which leaves the prompt unchanged); lowering it shortens the simulator's memory of the episode, so it needs a fidelity check before use in a paired experiment.

`vllm_host_qwenAgentWorld.sh` now serves with `--mamba-cache-mode align --enable-prefix-caching`. vLLM leaves prefix caching off for this hybrid Gated-DeltaNet model under the default `none` mode; `align` makes it available. Set `LWM_MAMBA_CACHE_MODE=none` to restore the previous behaviour.

`messages()` serializes episode/tool-stable payload fields first and appends `recent_simulated_calls` last. Prefix caching stops at the first changed token, so the previous history-first layout cached only about 14% of prefill in a matched-token benchmark, compared with about 90% for stable-first ordering. This is a dictionary-order change only: regression tests compare old and new messages with canonical serialization to prove that every key, scalar type, nested value, and list order is unchanged. It does not truncate history or alter the system prompt.

Four interleaved A/B repetitions at 32 concurrent requests measured **3.35 req/s stable-first versus 2.59 req/s history-first (1.29×)**, with 75.0% versus 15.6% cached prefill. A separate scaling measurement reached 3.42 req/s at 32 requests and **5.22 req/s at 64**. The launcher therefore defaults to `POOL_SIZE=16` with four agent workers, providing 64 slots for a full 64-trajectory batch; override `POOL_SIZE` if memory or environment capacity requires fewer. Cache-hit percentage and serving throughput are not guarantees of end-to-end step speed, so check verl's step timers under the target workload.

Two cautions found while measuring:

- Greedy decode is **not** batch-invariant here. Identical prompts return identical output when issued serially, but under concurrent load the same prompt produced three different completions. SimRL runs are therefore not bit-reproducible, and caching simulated observations would change the observation distribution rather than being free.
- `algorithm.filter_groups.max_num_gen_batches` is ignored by verl's V1 ReplayBuffer (it logs a warning); only `max_inflight_gen_batches` bounds Sync DAPO generation. Dynamic sampling regenerates zero-variance groups, and each regeneration costs a fresh wave of simulator calls, so watch the new `lwm_calls` metric when raising it.

## Collect AppWorld rollouts with the LWM

The same policy and rollout loop can replace AppWorld API responses with predictions from a frozen Qwen-AgentWorld service. Tool discovery and argument checks are shared with real AppWorld. The simulator starts each episode from an offline snapshot and receives that episode’s earlier API calls and simulated observations. The existing RealRL command still selects the real backend by default.

The first capture preset covers the official Simple Note training tasks. It exports the virtual supervisor profile and app credential, notes with original IDs, task clock, and API schemas. Gold solutions and evaluator rubrics stay outside the snapshot. Capture happens once in the AppWorld worker. The LWM rollout process uses the snapshot file. Keep the snapshot and trajectory logs with the local AppWorld data.

From `verl/examples/simrl`, run these in the corresponding environments:

```bash
# Terminal 1: frozen LWM inference service
bash vllm_host_qwenAgentWorld.sh

# Terminal 2: training Python; the exporter starts the existing AppWorld venv
python -m realenv_rl.capture_lwm --output data/simrl/appworld-simple-note
python -m realenv_rl.train --rollout-env lwm \
  --lwm-snapshots data/simrl/appworld-simple-note/snapshots.json \
  --lwm-url http://127.0.0.1:8000/v1 \
  --output runs/appworld-lwm-pilot --steps 1 --group-size 2 --max-turns 24
```

Both commands need a fresh output directory. Use `--appworld-python` and `--appworld-data` on capture if AppWorld is installed elsewhere. Use `--task-id` on capture to select specific Simple Note train tasks. Use the same seed for capture and rollout. Set `LWM_API_KEY` if the LWM endpoint requires authentication.

The rollout command writes ordered actions and observations to `trajectories-rank-*.jsonl` and group summaries to `metrics.jsonl`. This is an unscored collection mode. The verl DAPO command above supports simulated terminal-state and replay rewards. `python -m realenv_rl.smoke --lwm` checks the simulator/agent interaction with a mock endpoint.

## Evaluate AgentWorld next-state fidelity

`realenv_rl.eval_state` measures one-step database-state Exact Match in native AppWorld. It replays each task's official reference solution and checks it with AppWorld's evaluator. The default cohorts come from the existing verl `train.parquet` and `test.parquet`. The latter holds the development cohort and is reported as `dev`. The builder checks both against the official task lists. Use `--official-splits` for all 90 train and 57 dev tasks.

Each model request contains the real pre-action state, the current API call and its schema, the actor ID, the frozen task clock, integer row allocation counters, and reference data looked up from the action arguments before execution. The model returns JSON row replacements and deletions. The scorer applies them to the real pre-state and compares the resulting projected state with native AppWorld. Object key order is ignored. List order and JSON scalar types are preserved.

The projection covers the active account's business state in the app receiving the call. The tracked File System, Phone, Simple Note, Spotify, Venmo, and Supervisor tables are declared in `appworld_state.py`. Authentication setup calls and transitions that exceed the input-state budget or introduce unknowable UUIDs are excluded and counted in `coverage.json`. On validation, report the application state-changing Exact Match alongside overall Exact Match and the always-unchanged baseline. The application metric excludes the Supervisor completion action.

Run from `verl/examples/simrl/` with the existing verl Conda Python. It has `pyarrow` for the cohort files. The builder starts the pinned AppWorld worker separately. The existing `vllm_host_qwenAgentWorld.sh` serves the default model and endpoint.

```bash
LWM_PY=${PYBIN:-python}

# Small smoke build and model run
"$LWM_PY" -m realenv_rl.eval_state build \
  --output runs/results_appworld-state-smoke --limit-per-split 1
"$LWM_PY" -m realenv_rl.eval_state infer \
  --data runs/results_appworld-state-smoke --output runs/results_appworld-agentworld-smoke \
  --limit-per-split 10

# Full train and validation cohorts from the existing verl data
"$LWM_PY" -m realenv_rl.eval_state build --output runs/results_appworld-state-gold
"$LWM_PY" -m realenv_rl.eval_state infer \
  --data runs/results_appworld-state-gold --output runs/results_appworld-agentworld-state \
  --url http://127.0.0.1:8000/v1 --model Qwen/Qwen-AgentWorld-35B-A3B
```

Both commands resume in the same output directory with the same settings. The inference bar shows completed cases and running Exact Match overall, by split, and for dev application state changes. It includes previously saved predictions when resuming. The inference directory contains `summary.json` and per-call `predictions.jsonl` with the raw model message. Set `LWM_API_KEY` for an authenticated endpoint. Keep the dataset and predictions local because they contain AppWorld task data.

### Compare the AppWorld prompt

Use `--prompt appworld` to add rules derived from the AppWorld API implementation, an app description, row counts by table, and the exact task-start state. The snapshot progress bar names the current task and app. The runner copies each required base database once into temporary storage before restoring task snapshots. The prompt represents the initial state as a patch relative to the supplied current state to avoid repeating identical rows. The current pre-action state determines the transition. The built dataset can be reused directly.

```bash
"$LWM_PY" -m realenv_rl.eval_state infer \
  --data runs/results_appworld-state-gold \
  --output runs/results_appworld-agentworld-state-appworld \
  --prompt appworld
```

The original prompt is `--prompt baseline`, which is also the default. Use separate output directories and the same subset, model, and completion budget for both prompts. Compare `dev.application_state_changing.exact_match` and overall dev Exact Match.

Use `--prompt appworld-contract` to add the selected endpoint's native method, path, parameter defaults and constraints, and success and failure JSON schemas. Most calls receive the full current account state. Specified writes in Venmo, Spotify, phone and the file system get the addressed pre-call records or row keys, possible write tables in decoder order, and any ID allocator needed for the action. A move gets both file records and the destination directory chain. Venmo likes get the actor's roles on the current transaction, or the addressed transaction's task-start visibility when it is outside the actor's projection. For a Venmo card payment, a matching actor-owned card can supply its task-start expiry status and opening balance. Later spending can change that balance. Read-only queries retain their response inputs and carry `projected_writes: []`. The evaluator applies each predicted patch to the full current state.

The 512-token recovery cohort contains 591 calls selected for a prior state or audited response error. On those calls the v4 contract (`--prompt appworld-contract`) matched 568/591 next states, up from 428/591 with v3. V4 matched all 105 changed dev application states and 51/52 audited joint outcomes. The other 539 calls contribute only to state scores.

Select `--prompt appworld-contract-v5` to test more specific rules for card-funded transfers, likes on external transactions, balance-funded payment approvals, Spotify account deletion, and file moves and compression. The card evidence is scoped to task start. Compression supplies the file keys under the addressed source directory when paths can be resolved. AppWorld generates fresh archive content at runtime.

Run the candidate from `verl/examples/simrl` in a separate output directory and compare fixes and regressions by `case_id` against `runs/results_appworld-agentworld-prompt-v4-failed-budget512`. To check generalization beyond this recovery cohort, also run both prompt variants on `runs/results_appworld-gold-response-state` at the same budget and report the calls outside the 591 separately.

```bash
python -B -u -m realenv_rl.eval_state infer \
  --data runs/results_appworld-gold-response-state-failed-budget1024 \
  --output runs/results_appworld-agentworld-prompt-v5-failed-budget512 \
  --prompt appworld-contract-v5 --target both --response-messages --workers 4 \
  --constrained-json --thinking-budget 512 --presence-penalty 0 --max-tokens 8192
```

The contract prompt uses only static documentation, the current action, pre-action state and lookups, and the task-start snapshot. Response schemas describe types and keys. Response examples and literal outcome messages are omitted. Under `--target both`, every request uses the same joint output format regardless of scoring eligibility. Gold responses, state changes, HTTP outcomes, and later actions are used only outside the prompt.

```bash
"$LWM_PY" -B -u -m realenv_rl.eval_state infer \
  --data runs/results_appworld-gold-response-state-smoke \
  --output runs/results_appworld-agentworld-response-state-smoke-contract \
  --prompt appworld-contract --target both --workers 1
```

The primary state metric is `dev.application_state_changing.exact_match`, which the progress bar shows as `dev app changes`. Score overall state EM and the always-unchanged baseline alongside it. This is a one-step evaluation with the true pre-action state. Measuring error accumulation over multiple calls requires carrying predicted state forward.

To test exact response wording, add `--response-messages` to the joint contract run and use a separate output directory. This supplies static success and failure message candidates extracted from the corresponding AppWorld API sources. The contract includes both branches where their messages can be recovered. The model still selects the applicable branch from the supplied pre-action state. Dynamic messages and some helper errors are only partially covered. All endpoints retain the native JSON response schemas. Compare this run with the same schema-only run to measure the effect of supplying message text.

```bash
"$LWM_PY" -B -u -m realenv_rl.eval_state infer \
  --data runs/results_appworld-gold-response-state-smoke \
  --output runs/results_appworld-agentworld-response-state-smoke-messages \
  --prompt appworld-contract --target both --response-messages --workers 1
```

For an output reliability comparison, add `--constrained-json` to the same message-contract smoke test. The JSON Schema constrains `response`, `changes`, and the public patch structure. Exact Match still checks the predicted response body and the state produced by the patch.

For the budgeted run, start vLLM with the Qwen reasoning boundaries on the inference host. Run the evaluation from a second terminal with the same dataset, prompt, model, and 8,192-token completion limit as the earlier smoke test. The 1,024-token thinking budget counts toward that limit. `--presence-penalty 0` makes the neutral vLLM setting explicit.

```bash
bash vllm_host_qwenAgentWorld.sh \
  --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
```

```bash
"$LWM_PY" -B -u -m realenv_rl.eval_state infer \
  --data runs/results_appworld-gold-response-state-smoke \
  --output runs/results_appworld-agentworld-response-state-smoke-messages-json-budget1024 \
  --prompt appworld-contract --target both --response-messages --workers 1 \
  --constrained-json --thinking-budget 1024 --presence-penalty 0 --max-tokens 8192
```

Qwen-AgentWorld also supports `--no-thinking` through its chat template. This run works with an existing vLLM server that has the Qwen reasoning parser and uses its own output directory.

```bash
"$LWM_PY" -B -u -m realenv_rl.eval_state infer \
  --data runs/results_appworld-gold-response-state-smoke \
  --output runs/results_appworld-agentworld-response-state-smoke-messages-json-no-thinking \
  --prompt appworld-contract --target both --response-messages --workers 1 \
  --constrained-json --no-thinking --presence-penalty 0 --max-tokens 8192
```

Compare `invalid_outputs`, response Exact Match, state Exact Match, and joint Exact Match with the message-contract smoke run. In `predictions.jsonl`, `finish_reason: "length"` identifies completions that exhausted the total token limit. Check the same case IDs across runs to see whether a recovered answer also matches the native response and state.

### Score responses and state deltas together

Use native replay with `--with-responses` to record the API outcome and store the JSON body AppWorld returns to the caller on response-eligible calls. Strict response EM covers calls with audited pre-action inputs. This includes selected write APIs, out-of-range Spotify library reads, file reads with input metadata, and missing Venmo profiles with an input existence check. Each response-eligible request asks for `response` and `changes` together. The remaining requests use the state-only prompt.

```bash
"$LWM_PY" -B -u -m realenv_rl.eval_state build --official-splits --with-responses \
  --output runs/results_appworld-gold-response-state
"$LWM_PY" -B -u -m realenv_rl.eval_state infer --target both --prompt appworld \
  --data runs/results_appworld-gold-response-state \
  --output runs/results_appworld-agentworld-response-state
```

In `summary.json`, `response_and_state` reports response EM, state EM on the paired cases, and joint EM on the same denominator. Joint EM requires both predictions to match. It breaks scores out by successful reads, successful writes, and native API failures. Overall state EM still covers the entire selected dataset. Coverage includes the number of planned response cases and the results include response exclusions. HTTP status classifies native outcomes. Response EM scores the JSON body.

For a pilot without a live AppWorld worker, pass the local verifier archive to the builder. The included archive recorded one variant per scenario, totaling 30 train and 19 dev tasks. One dev trace fails the boundary-hash check, which leaves 30 train and 18 dev tasks available. Use the native build above for complete cohort coverage. The output's `coverage.json` records both the cohort size and the number of tasks included.

```bash
"$LWM_PY" -m realenv_rl.eval_state build \
  --recorded-gold "${E4_ARCHIVE:?Set E4_ARCHIVE to the recorded pilot directory}/results/gold_transitions_sample.jsonl" \
  --output runs/appworld-state-recorded --limit-per-split 4
```

## Objective and resource use

The GSPO adaptation treats all model outputs in one episode as a sequence. The ratio is `exp(mean(logp_new - logp_old))` over generated policy tokens across turns. Observations and prompts condition the model without contributing to the ratio or loss. Rewards are normalized within each same-task group, and the clipped objective is applied once per episode. Old policy scores are fixed across update epochs. Gradients are recomputed one turn at a time using the derivative of the episode objective, so the training loop doesn't keep all turn graphs alive. Groups with identical rewards skip the optimizer. The default reward is official success plus 0.25 times the fraction of AppWorld goal checks labeled `no_op_fail` that now pass.

FSDP2 shards the language layers, embedding and output head across the GPUs. It uses BF16 forwards, FP32 master weights and AdamW state, and checkpoints the model and optimizer through PyTorch Distributed Checkpoint. One rank loads each full model on CPU before sharding, so host RAM and checkpoint disk space must fit the chosen rank count. A full optimizer checkpoint is much larger than a BF16 model export. Keep fewer checkpoints by increasing `--save-every`. The synchronous Transformers rollout path prioritizes correctness for the first run. Different ranks may wait for the longest rollout, and generation does not use a separate serving engine.

[GSPO paper](https://arxiv.org/abs/2507.18071) · [AppWorld](https://github.com/StonyBrookNLP/appworld)
