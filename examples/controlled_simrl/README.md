# Controlled AppWorld SimRL

This launcher trains Qwen3.5-9B with the existing AppWorld DAPO settings. A frozen Qwen-AgentWorld-35B-A3B serves training observations. Validation (including train-split pass@1) uses native AppWorld.

Prepare the worker and model paths using the [SimRL migration guide](../simrl/README.md). Run these commands from the verl root in separate terminals.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/simrl/vllm_host_qwenAgentWorld.sh
bash examples/controlled_simrl/train.sh
```

The launcher uses the active Python environment and starts a local Ray instance with a 64-CPU limit by default. To use an existing cluster, set `APPWORLD_RAY_ADDRESS` to its address or `auto`. The cluster supplies the resources in that mode. The launcher discovers an installed `appworld-42b5bcf` next to the checkout and falls back to the default user installation. `APPWORLD_RUNTIME`, `APPWORLD_PYTHON` and `APPWORLD_DATA` can select another installation. The default GPU split is simulator 0–3 and policy 4–7. Four agent workers with `POOL_SIZE=16` provide 64 AppWorld slots per node. Use `CONTROL_PROFILE=/absolute/path/to/controls.json` to select a different experiment. Worker logs and native replay state default to `${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl` and can be moved with `CONTROLLED_APPWORLD_ROOT`.

Every model-backed tool call sends three private prompt sections. The initial state supplies the current API schema, enabled apps and simulated clock. The worker uses its local API catalog for tool discovery. The environment summary includes actor-scoped database projections, current session and permission facts, service availability and recent history. The instructions identify the current action, per-turn controls and task-specific terminal requirements. The task agent receives the original AppWorld instruction and the delivered observations.

`LWM_MAX_INFLIGHT_PER_WORKER=8` limits concurrent simulated API calls per agent worker. The default four workers can send up to 32 calls at once while all 64 episode slots can generate policy tokens or perform local work. A call waiting for a permit starts its RPC timeout after admission. Native validation and API discovery bypass the limiter. Worker logs report reply times of 30 seconds or more and prompt size in characters. Compare time per training step and exhausted LWM attempts per step when tuning this limit on a new server.

The actor uses verl's PyTorch fused LM head for both old-policy log probabilities and actor updates. It computes vocabulary logits in 512-token chunks and recomputes them during backpropagation. On the default 80 GB setup, `MAX_RESPONSE_LENGTH=16384` and `MAX_PROMPT_LENGTH=4096` give actor micro-batches a hard limit of 20,480 packed tokens per GPU. Responses that reach the limit end the episode, and the default 4,096-token overlength penalty starts above 12,288 response tokens. `MAX_RESPONSE_LENGTH` changes both training and validation. The launcher derives `PPO_MAX_TOKEN_LEN_PER_GPU` from the prompt and response limits unless explicitly set.

Controlled rollouts allow one retry for a transient LWM transport error or HTTP 429, 502, 503 or 504. Both attempts use the same prompt and only the accepted completion reaches state commit and native replay. The defaults are `LWM_TIMEOUT=180` seconds per socket attempt, `LWM_RETRIES=1` and `APPWORLD_TIMEOUT=420` seconds for the worker RPC. If you raise the LWM timeout or retry count, allow enough time for all attempts and backoff in `APPWORLD_TIMEOUT`. Retry logs appear in the AppWorld worker logs. If the service stays unavailable, TransferQueue marks the rollout group failed.

## Control profile

`controls.json` defines defaults for all training episodes. An entry in `tasks` keyed by AppWorld task ID replaces individual default fields for that task. Settings are fixed across the rollouts in a DAPO group.

| Field | Behavior |
| --- | --- |
| `turns` | One rule per 1-based tool call. Discovery and invalid tool requests count. Unparseable policy replies and `finish` are handled by the agent loop and do not advance this counter. An optional `tool` restricts the rule to that API on that turn. |
| `error` | A turn rule with a nonempty error string rejects the call before simulation and replay. |
| `withhold` | A turn rule with `true` delivers only `{"status":"result_withheld"}`. API actions still enter replay. |
| `response_format` | A turn rule selects `native` or wraps the result as `{"result": ...}` with `result_envelope`. |
| `tool_controls` | Map of API names to a private `instruction`, an optional first-call delivery (`first.error` or `first.withhold`), or a persistent `response_format`. The first eligible call is counted per API per episode after discovery, argument-name checks and permission overrides. A first-call delivery takes precedence over an absolute turn rule, which takes precedence over the persistent format. |
| `state_description` | Optional private description of the task's official end condition. The native evaluator and configured terminal gates determine success. |
| `denied_tools`, `unavailable_apps` | Reject calls to the listed tools or services throughout the episode. These settings take precedence over turn rules. |
| `final_tool` | The last dispatched API in the replay must match this name. Local discovery calls and rejected requests do not enter replay. |
| `final_state` | Additional checks against actor-scoped AppWorld rows after replay. Each check gives `app`, `table`, string `key`, and `fields`. An object matches the specified columns, an empty object requires the row to exist, and `null` requires it to be absent. |
| `intervention` | Training-step schedule with integer `start_step < full_step`. No episode is intervened through `start_step`. The share of episodes with `turns`, `denied_tools` and `unavailable_apps` applied then rises linearly to 1 at `full_step`. `final_tool` and `final_state` apply at every step. |

For example, this per-task override keeps the other defaults and requires the corresponding AppWorld task row to have completed status. Row keys and values must be taken from the selected task's projection.

```json
{
  "turns": [{"turn": 2, "tool": "list_apis", "withhold": true}],
  "final_state": [{"app": "supervisor", "table": "tasks", "key": "1", "fields": {"status": "success"}}]
}
```

The default schedule starts interventions at step 25 and applies them to every episode from step 45. On tasks without an override, intervened episodes reject the first tool call, withhold the second result and wrap the third. The three overrides below replace these ordinal rules and use the same schedule for their tool controls. The default profile requires the final call to be `supervisor__complete_task` and the supervisor task row to have status `success`. Binary training success also requires passing the official evaluator. The DAPO reward retains the baseline's partial-credit term (0.25 × official goal fraction) and overlength penalty.

### Controls for low-success training tasks

| Task | Behavior on an intervened episode | Official objective |
| --- | --- | --- |
| Spotify album `c901732_1` | The first `search_albums` result is withheld after execution. A retry gets the regular result. Exact album-title lookups and addressed song details supply private catalog facts to the LWM. An unfiltered song search keeps its requested scope. | Play the least-played member of the named album. |
| Spotify playlist `c901732_2` | `member_order` deterministically permutes the member IDs or song objects within each returned playlist. Search, library and detail views use the same order for a task and training step. The playlist page, member set, song metadata and playback actions keep their original meaning. | Play the most-played member of the named playlist. |
| Phone cleanup `771d8fc_3` | The first `search_voice_messages` returns a temporary error before execution. A retry reaches the LWM. Each message API reads or deletes only its own type, with the native filter, page and ID. | Remove the target texts and voice messages from the specified number while preserving unrelated records. |

Each task starts from its original fixture. Discovery and unrelated tool calls leave these one-shot controls available. During native validation the worker bypasses the controller. To isolate the effect of a fault or member order, copy the profile and remove just the corresponding `first` or `response_format` field from each applicable tool, keeping its private instructions and training budget fixed.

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
  CONTROLLED_APPWORLD_ROOT="$smoke_dir/appworld" bash examples/controlled_simrl/train.sh \
  trainer.default_local_dir="$smoke_dir/checkpoints" hydra.run.dir="$smoke_dir/hydra" \
  2>&1 | tee "$smoke_dir/train.log"
```
