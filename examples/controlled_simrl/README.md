# Controlled AppWorld SimRL

This launcher trains Qwen3.5-9B with the existing AppWorld DAPO settings. A frozen Qwen-AgentWorld-35B-A3B serves training observations. Validation (including train-split pass@1) uses native AppWorld.

Prepare the worker and model paths using the [SimRL migration guide](../simrl/README.md). Run these commands from the verl root in separate terminals.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/simrl/vllm_host_qwenAgentWorld.sh
bash examples/controlled_simrl/train.sh
```

The existing launcher defaults to simulator GPUs 0–3 and policy GPUs 4–7. It accepts the same environment and Hydra overrides. Set `CONTROL_PROFILE=/absolute/path/to/controls.json` to select a different experiment. Worker logs and native replay state are under `${XDG_STATE_HOME:-$HOME/.local/state}/verl/appworld_controlled_simrl` by default. Override that with `CONTROLLED_APPWORLD_ROOT`. For slower network filesystems, `APPWORLD_DATA` can point to a node-local copy of the AppWorld data directory.

Every model-backed tool call sends three private prompt sections. The initial state supplies the task's API schemas, enabled apps and simulated clock. The environment summary includes actor-scoped database projections, current session and permission facts, service availability and recent history. The instructions identify the current action, per-turn controls and task-specific terminal requirements. The task agent receives the original AppWorld instruction and the delivered observations.

## Control profile

`controls.json` defines defaults for all training episodes. An entry in `tasks` keyed by AppWorld task ID replaces individual default fields for that task. Settings are fixed across the rollouts in a DAPO group.

| Field | Behavior |
| --- | --- |
| `turns` | One rule per 1-based tool call. Discovery and invalid tool requests count. Unparseable policy replies and `finish` are handled by the agent loop and do not advance this counter. An optional `tool` restricts the rule to that API on that turn. |
| `error` | A turn rule with a nonempty error string rejects the call before simulation and replay. |
| `withhold` | A turn rule with `true` delivers only `{"status":"result_withheld"}`. API actions still enter replay. |
| `response_format` | A turn rule selects `native` or wraps the result as `{"result": ...}` with `result_envelope`. |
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

The default schedule starts interventions at step 25 and applies them to every episode from step 45, so the first half of the default 50-step run trains on clean observations. Intervened episodes reject the first tool call, withhold the second result and wrap the third; later calls and every call in clean episodes have normal delivery. The default profile also requires the final call to be `supervisor__complete_task` and the task's row in the supervisor `tasks` table to have status `success`. Binary training success requires passing the official evaluator, the final API check and every additional row check. The DAPO reward retains the baseline's partial-credit term (0.25 × official goal fraction) and overlength penalty.

## Verification

The CPU integration test runs the worker through the rollout pool's subprocess protocol with a local HTTP stub and the official AppWorld evaluator. It stages one task and the base databases under a temporary directory.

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
