# SimRL

For AppWorld agent training with frozen LWM observations and official rewards on the simulated AppWorld terminal state (with an optional native replay baseline), see the [verl DAPO command](../realenv_rl/README.md#train-appworld-simrl-with-verl-dapo).

## Filesystem tasks

The trainable policy is the local `Qwen3.5-9B` checkpoint. The frozen simulator is `Qwen-AgentWorld-35B-A3B`, served by the existing `../vllm_host_qwenAgentWorld.sh`. The policy uses Qwen's native tool template. The simulator receives the initial filesystem, tool definitions, and ordered action/observation history using the AgentWorld MCP protocol.

Each task group samples multiple independent episodes from the current policy. The policy receives only simulated tool results. Every simulator call returns one joint JSON object: the tool `observation` the policy sees and a `changes` patch (path to complete new text, or null for a deletion) describing what the call does to the filesystem. The patches accumulate into a simulated state. By default (`--reward-source lwm`) an episode receives 1 when the policy finishes and the simulated state matches the expected state. A separate in-memory filesystem still applies the issued actions under deterministic rules, and its judgment is always logged as `rewards_shadow`; `reward_agreement` measures how often the simulator-state reward matches it, which is the only signal showing how far LWM rewards drift from the true rules. Pass `--reward-source deterministic` to score from the deterministic state instead (the earlier behaviour). Simulator errors abort the group before an update. The trainer logs how often simulated tool output exactly matched the deterministic tool result (`world_exact_matches`) and how often the claimed patch applied to the true prior state reproduced the deterministic post-state (`world_state_matches`), which helps assess simulation fidelity separately from reward.

The trainer applies one RLOO policy gradient update per group with mixed rewards. Prompt and observation tokens provide context. Only sampled policy tokens contribute to the loss. If all rewards in a group agree, the group contributes no update. Check `updates`, `rewards`, and `train_tokens` in `metrics.jsonl` during the first run to verify the policy received a training signal.

## Run from verl/examples/simrl

Use a training Python environment with PyTorch/CUDA, Transformers 5.x with native Qwen3.5 support, and a compatible PEFT version. The trainer uses one CUDA device with BF16 and gradient checkpointing. The world server can run in a separate environment and on different GPUs. The existing `lwm` environment can continue serving AgentWorld.

```bash
# Terminal 1, on the GPUs assigned to the world model
bash vllm_host_qwenAgentWorld.sh

# Terminal 2, in the training environment
python -m simrl.make_tasks /tmp/simrl-train.jsonl --count 128 --seed 42
python -m simrl.make_tasks /tmp/simrl-val.jsonl --count 32 --seed 43 --split validation

python -m simrl.train --data /tmp/simrl-train.jsonl \
  --output runs/simrl-fs-smoke --device cuda:0 --steps 4 --save-every 1

python -m simrl.train --data /tmp/simrl-train.jsonl \
  --output runs/simrl-fs-smoke --device cuda:0 --steps 50 --save-every 5 \
  --resume runs/simrl-fs-smoke/checkpoint-000004
```

`--device` is relative to the training process's visible GPUs. The default endpoint is `http://localhost:8000/v1` and the default served model is `Qwen/Qwen-AgentWorld-35B-A3B`. Override these with `--world-url` and `--world-model` if needed. Set `SIMRL_WORLD_API_KEY` when the endpoint requires authentication. `--policy` can override the default local 9B model path. `--thinking` enables policy thinking. Use a larger `--max-new-tokens` when needed and keep that configuration fixed on resume.

The output contains the run config, per-group metrics, and checkpoints with the PEFT adapter, tokenizer, optimizer, and random states. `--steps` on resume is the total number of groups, including previous steps. If a world call fails, resume from the latest checkpoint. Metrics beyond that checkpoint are regenerated.

```bash
python -m simrl.train --data /tmp/simrl-val.jsonl --evaluate \
  --output runs/simrl-fs-val-base --device cuda:0

python -m simrl.train --data /tmp/simrl-val.jsonl --evaluate \
  --output runs/simrl-fs-val-trained --device cuda:0 \
  --adapter runs/simrl-fs-smoke/checkpoint-000050/adapter
```

Validation above measures success on held-out synthetic tasks under simulation. Keep the original MCPMark filesystem suite for real-tool evaluation. The starter training data uses four filesystem tools and a flat workspace. Supply additional independent tasks with the same JSONL schema (`id`, `instruction`, `initial`, `expected`) to train on a broader range of behaviors. Task files contain absolute virtual paths mapped to exact text. The simulator sees the initial files but never the expected state.
