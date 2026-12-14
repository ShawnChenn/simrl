# Controlled AppWorld SimRL

This launcher trains Qwen3.5-9B with the existing AppWorld DAPO settings. A frozen Qwen-AgentWorld-35B-A3B serves training observations. Validation (including train-split pass@1) uses native AppWorld.

Prepare the worker and model paths using the [SimRL migration guide](../simrl/README.md). Run these commands from the verl root in separate terminals.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/simrl/vllm_host_qwenAgentWorld.sh
bash examples/controlled_simrl/run_qwen3_5_9b_fsdp.sh
```

The launcher uses the active Python environment and starts a local Ray instance with a 64-CPU limit by default. To use an existing cluster, set `APPWORLD_RAY_ADDRESS` to its address or `auto`. The cluster supplies the resources in that mode. The launcher discovers an installed `appworld-42b5bcf` next to the checkout and falls back to the default user installation. `APPWORLD_RUNTIME`, `APPWORLD_PYTHON` and `APPWORLD_DATA` can select another installation. The default GPU split is simulator 0–3 and policy 4–7. Four agent workers with `POOL_SIZE=16` provide 64 AppWorld slots per node. Use `CONTROL_PROFILE=/absolute/path/to/controls.json` to select a different experiment. Worker logs and native replay state default to `${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl` and can be moved with `CONTROLLED_APPWORLD_ROOT`.

The default `SIMRL_REWARD_SOURCE=sim_state` uses the official evaluator on the simulator's persisted state. Clean episodes use the ordinary SimRL prompt. With the default mix, the simulator also keeps that prompt on selected episodes except for APIs with task-specific private instructions. The simulator receives no extra terminal checks or grader requirements in this mode. Set `SIMRL_REWARD_SOURCE=replay` to score native action replay with the additional terminal checks. The default experiment name includes `mix5`, the reward source and response budget to keep checkpoints separate. Set a distinct `EXPERIMENT_NAME` when changing profiles.

`LWM_MAX_INFLIGHT_PER_WORKER=8` limits concurrent simulated API calls per agent worker. The default four workers can send up to 32 calls at once while all 64 episode slots can generate policy tokens or perform local work. A call waiting for a permit starts its RPC timeout after admission. Native validation and API discovery bypass the limiter. Worker logs report reply times of 30 seconds or more and prompt size in characters. Compare time per training step and exhausted LWM attempts per step when tuning this limit on a new server.

Training and validation both use `MAX_RESPONSE_LENGTH=32768`, including tool observations. The default 4096-token penalty buffer begins above 28672 tokens. The PyTorch fused LM head chunks vocabulary logits. The launcher sets `PPO_MAX_TOKEN_LEN_PER_GPU` to the sum of the prompt and response limits unless explicitly overridden. The actor uses FSDP2 with CPU offload (`actor_rollout_ref.actor.strategy=fsdp2`, `fsdp_config.offload_policy=True`), so parameters, gradients and optimizer state stay in host memory during the update. With the FSDP1 default they remain resident on the GPU and the default 32768-token budget runs out of memory on 80 GB GPUs during the backward pass; there, set `MAX_RESPONSE_LENGTH=16384`, which caps the actor micro-batch at 20,480 packed tokens per GPU with the default 4096-token prompt limit.

Each scored training episode writes a `controlled_rollout` JSON record to the worker log before DAPO filtering. Compare `intervened` (selected by the schedule), `control_kind`, `control_applied` (the policy received a changed observation or start context), `control_tools`, `success`, `goal_fraction` and `gate_rejected`. A selected episode may never call an eligible API. These records include groups later discarded by the trainer.

Controlled rollouts allow one retry for a transient LWM transport error or HTTP 429, 502, 503 or 504. Both attempts use the same prompt and only the accepted completion reaches state commit or replay. The defaults are `LWM_TIMEOUT=180` seconds per socket attempt, `LWM_RETRIES=1` and `APPWORLD_TIMEOUT=420` seconds for the worker RPC. If you raise the LWM timeout or retry count, allow enough time for all attempts and backoff in `APPWORLD_TIMEOUT`. Retry logs appear in the AppWorld worker logs. If the service stays unavailable, TransferQueue marks the rollout group failed.

## Control profile

`controls.json` defines defaults for all training episodes. An entry in `tasks` keyed by AppWorld task ID replaces individual default fields for that task. Settings are fixed across the rollouts in a DAPO group.

The first 20 steps are clean. Selection probability reaches 10% at step 30 and 20% at step 40. A second hash of task ID and step chooses one intervention for the whole group. The percentages below are conditional on selection. Actual exposure depends on the policy's actions. An ineligible intervention never triggers a replacement.

| `intervention.mix` | Weight | Policy-visible change |
| --- | ---: | --- |
| `initial_state` | 35% | Start with an `active_session` for one app identified from the task text. The AppWorld account must exist. The default simulator initializes its session map without modifying scored database rows. Replay uses the local AppWorld login API. |
| `shortcut` | 30% | Rotate API discovery and account lists. On tasks comparing or aggregating playlist members, use a consistent member order across views and retries. Keep playlist pages, playback queues and sorted results intact. |
| `verification` | 20% | On one successful non-supervisor search or detail read, omit one field and provide the detail API for retrieving it. If no detail mapping applies, withhold the read result once. Retrying returns the ordinary result. |
| `recovery` | 10% | Reject the first eligible non-supervisor search or detail read before execution. A retry reaches the simulator. Discovery, rejected argument names, missing required arguments and writes never consume this rule. |
| `replan` | 5% | Disable one optional query, sort or filter on a supported collection for this episode. The agent can browse pages without it. When recursive directory listing is disabled, use `recursive=false` and visit each subdirectory. |

Weights are nonnegative integer percentages totaling 100. To isolate one intervention, use a single entry such as `"mix": {"verification": 100}`. For a clean comparison set `max_rate` to 0. Keep the same reward source, training budget and evaluation settings. The controller does not grant a reward for handling an intervention. DAPO retains the baseline partial credit (0.25 × official goal fraction) and overlength penalty.

The three task overrides provide private instructions for Spotify album and playlist queries (`c901732_1`, `c901732_2`) and phone cleanup (`771d8fc_3`). They do not add a second fault. Native pass@1 evaluation bypasses all training controls.

### Explicit rules and replay

Omit `mix` from the intervention schedule to use explicit turn, first-call, formatting or service-denial rules. Combining those rules with the mix raises a configuration error. The following fields also support older profiles.

| Field | Behavior |
| --- | --- |
| `turns` | One rule per 1-based tool call. Discovery and invalid tool requests count. Unparseable policy replies and `finish` are handled by the agent loop and do not advance this counter. An optional `tool` restricts the rule to that API on that turn. |
| `error` | A turn rule with a nonempty error string rejects the call before simulation and replay. |
| `withhold` | A turn rule with `true` delivers only `{"status":"result_withheld"}`. The simulated changes still apply and the action is retained for replay. |
| `response_format` | A turn rule selects `native` or wraps the result as `{"result": ...}` with `result_envelope`. |
| `tool_controls` | Map of API names to a private `instruction`, an optional first-call delivery (`first.error` or `first.withhold`), or a persistent `response_format`. The first eligible call is counted per API per episode after discovery, argument-name checks and permission overrides. A first-call delivery takes precedence over an absolute turn rule, which takes precedence over the persistent format. |
| `state_description` | Optional private description of the task's official end condition in replay mode. |
| `denied_tools`, `unavailable_apps` | Reject calls to the listed tools or services throughout the episode. These settings take precedence over turn rules. |
| `final_tool` | Replay only. The last dispatched API in the replay must match this name. Local discovery calls and rejected requests do not enter replay. |
| `final_state` | Replay only. Additional checks against actor-scoped AppWorld rows after replay. Each check gives `app`, `table`, string `key`, and `fields`. An object matches the specified columns, an empty object requires the row to exist, and `null` requires it to be absent. |
| `intervention` | Training-step schedule with integer `start_step < full_step`. No episode is intervened through `start_step`. The per-task selection probability then rises linearly to `max_rate` at `full_step`. It stays there thereafter. Use 0 for a clean run. Profiles omitting `max_rate` retain a ceiling of 1. In replay mode the terminal checks apply at every step. |

For example, this per-task override keeps the other defaults and requires the corresponding AppWorld task row to have completed status. Row keys and values must be taken from the selected task's projection.

```json
{
  "intervention": {"start_step": 20, "full_step": 40, "max_rate": 0.2},
  "turns": [{"turn": 2, "tool": "list_apis", "withhold": true}],
  "final_state": [{"app": "supervisor", "table": "tasks", "key": "1", "fields": {"status": "success"}}]
}
```

The default replay checks require the last dispatched API to be `supervisor__complete_task` and the supervisor task status to be `success`.

## Verification

The CPU integration test runs the worker through the rollout pool's subprocess protocol with a local HTTP stub and the official AppWorld evaluator. It stages four tasks and the base databases under a temporary directory.

```bash
"${PYBIN:-python}" -B examples/controlled_simrl/test_controlled_simrl.py -v
```

Once the frozen server is ready, this single-step run checks the actual policy, simulator and optimizer together. Short trajectories and disabled group filtering keep the smoke test bounded. The normal training command above uses the baseline DAPO hyperparameters.

```bash
set -o pipefail
smoke_dir=$(mktemp -d)
TOTAL_TRAINING_STEPS=1 TRAIN_BATCH_SIZE=4 PPO_MINI_BATCH_SIZE=4 ROLLOUT_N=2 \
  AGENT_WORKERS=1 POOL_SIZE=4 MAX_TURNS=4 MAX_RESPONSE_LENGTH=4096 OVERLONG_BUFFER_LEN=512 \
  ENABLE_FILTER_GROUPS=False TEST_FREQ=-1 LOGGER='["console"]' \
  CONTROLLED_APPWORLD_ROOT="$smoke_dir/appworld" bash examples/controlled_simrl/run_qwen3_5_9b_fsdp.sh \
  trainer.default_local_dir="$smoke_dir/checkpoints" hydra.run.dir="$smoke_dir/hydra" \
  2>&1 | tee "$smoke_dir/train.log"
```
