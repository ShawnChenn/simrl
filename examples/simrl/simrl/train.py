# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train Qwen3.5-9B with on-policy RLOO from simulated MCP episodes."""

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

from .rollout import Turn, collect, leave_one_out
from .world import TOOLS, AgentWorld, WorldError, dump, load_tasks

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = Path(os.environ.get("MODEL_PATH", ROOT.parents[2] / "Qwen3.5-9B"))


class Policy:
    def __init__(self, args, adapter, training):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

        self.torch = torch
        self.args = args
        self.device = torch.device(args.device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Qwen3.5-9B training requires an available CUDA device")
        torch.cuda.set_device(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.policy, local_files_only=True)
        base = AutoModelForImageTextToText.from_pretrained(
            args.policy,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        if adapter is not None:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=training)
        elif training:
            self.model = get_peft_model(
                base,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=args.lora_rank,
                    lora_alpha=2 * args.lora_rank,
                    target_modules=r".*\.language_model\..*\.(q_proj|v_proj)",
                ),
            )
        else:
            self.model = base
        self.model.to(self.device)
        if training:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if self.stop_id is None or self.tokenizer.convert_ids_to_tokens(self.stop_id) != "<|im_end|>":
            raise RuntimeError("Qwen tokenizer must provide the <|im_end|> stop token")
        self.generation = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=self.stop_id,
            pad_token_id=self.stop_id,
            use_cache=True,
        )

    def sample(self, messages):
        self.model.eval()
        ids = self.tokenizer.apply_chat_template(
            messages,
            tools=TOOLS,
            enable_thinking=self.args.thinking,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )["input_ids"]
        if ids.shape[-1] + self.args.max_new_tokens > self.args.max_context:
            return None
        with self.torch.inference_mode():
            sequence = self.model.generate(ids.to(self.device), generation_config=self.generation)
        output = sequence[0, ids.shape[-1] :].tolist()
        stopped = bool(output and output[-1] == self.stop_id)
        text = self.tokenizer.decode(output[:-1] if stopped else output, skip_special_tokens=False)
        return Turn(ids[0].tolist(), output), text, stopped

    def update(self, episodes, optimizer):
        import torch.nn.functional as F

        weights = leave_one_out([episode.reward for episode in episodes])
        if not any(weights):
            return None, 0
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, tokens = 0.0, 0
        scale = len(episodes) * self.args.max_new_tokens
        for episode, weight in zip(episodes, weights, strict=False):
            if weight == 0:
                continue
            for turn in episode.turns:
                if not turn.output_ids:
                    continue
                targets = self.torch.tensor(turn.output_ids, device=self.device)
                inputs = self.torch.tensor(
                    [turn.input_ids + turn.output_ids[:-1]],
                    device=self.device,
                )
                # Predict each sampled token from its original prefix. Prompts and tool
                # observations serve as context and contribute no target tokens.
                logits = (
                    self.model(
                        input_ids=inputs,
                        use_cache=False,
                        logits_to_keep=targets.numel(),
                    )
                    .logits[0]
                    .float()
                )
                if logits.shape[0] != targets.numel():
                    raise RuntimeError("Policy architecture did not honor logits_to_keep")
                loss = (weight / scale) * F.cross_entropy(logits, targets, reduction="sum")
                loss.backward()
                loss_total += loss.detach().item()
                tokens += targets.numel()
        if not tokens or not math.isfinite(loss_total):
            raise RuntimeError(f"Invalid policy update: {tokens=}, {loss_total=}")
        self.torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()
        return loss_total, tokens


def save_checkpoint(directory, step, updates, signature, policy, optimizer, rng):
    path = directory / f"checkpoint-{step:06d}"
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=directory) as scratch:
        temporary = Path(scratch) / "checkpoint"
        temporary.mkdir()
        policy.model.save_pretrained(temporary / "adapter")
        policy.tokenizer.save_pretrained(temporary / "adapter")
        policy.torch.save(
            {
                "step": step,
                "updates": updates,
                "signature": signature,
                "optimizer": optimizer.state_dict(),
                "task_rng": rng.getstate(),
                "torch_rng": policy.torch.get_rng_state(),
                "cuda_rng": policy.torch.cuda.get_rng_state(policy.device),
            },
            temporary / "train_state.pt",
        )
        temporary.rename(path)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--world-url", default="http://localhost:8000/v1")
    parser.add_argument("--world-model", default="Qwen/Qwen-AgentWorld-35B-A3B")
    parser.add_argument("--world-prompt", type=Path, default=ROOT / "prompts/mcp/system_prompt.txt")
    parser.add_argument("--world-timeout", type=float, default=180)
    parser.add_argument("--world-max-tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=20, help="Number of task groups to sample")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--resume", type=Path, help="Resume from a checkpoint in --output")
    parser.add_argument("--evaluate", action="store_true", help="Roll out each task once without updating")
    parser.add_argument("--adapter", type=Path, help="Load a trained adapter for --evaluate")
    parser.add_argument(
        "--reward-source",
        choices=("lwm", "deterministic"),
        default="lwm",
        help="State the reward reads: the simulator's claimed state (default) or the deterministic oracle",
    )
    return parser


def validate(parser, args):
    positive = (
        "steps",
        "max_turns",
        "max_new_tokens",
        "max_context",
        "world_max_tokens",
        "world_timeout",
        "save_every",
        "lora_rank",
        "lr",
    )
    for field in positive:
        value = getattr(args, field)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive and finite")
    if args.group_size < 2:
        parser.error("--group-size must be at least 2")
    if args.max_new_tokens >= args.max_context:
        parser.error("--max-new-tokens must be less than --max-context")
    if (args.evaluate and args.resume) or (not args.evaluate and args.adapter):
        parser.error("--adapter is for evaluation and --resume is for training")
    if args.resume and args.resume.resolve().parent != args.output.resolve():
        parser.error("--resume must be a checkpoint inside --output")
    if args.output.exists() and not args.resume:
        parser.error("--output already exists; use a fresh directory or --resume")


def config_signature(args, world_prompt):
    ignored = {"output", "resume", "steps", "save_every"}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ignored}
    config["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    config["world_prompt_sha256"] = hashlib.sha256(world_prompt.encode()).hexdigest()
    return config


def summarise(task, episodes):
    # The shadow reward always reads the deterministic state, so agreement with it is the
    # only signal that measures how far simulator-state rewards have drifted from the rules.
    matches = sum(int(episode.reward == episode.reward_shadow) for episode in episodes)
    return {
        "task": task.id,
        "rewards": [episode.reward for episode in episodes],
        "rewards_shadow": [episode.reward_shadow for episode in episodes],
        "reward_agreement": matches / len(episodes),
        "turns": [len(episode.turns) for episode in episodes],
        "end": [episode.end for episode in episodes],
        "world_observations": sum(episode.observations for episode in episodes),
        "world_exact_matches": sum(episode.observation_matches for episode in episodes),
        "world_state_matches": sum(episode.state_matches for episode in episodes),
    }


def main():
    parser = make_parser()
    args = parser.parse_args()
    validate(parser, args)
    tasks = load_tasks(args.data)
    template = args.world_prompt.read_text()
    signature = config_signature(args, template)
    world = AgentWorld(
        args.world_url,
        args.world_model,
        os.getenv("SIMRL_WORLD_API_KEY", "EMPTY"),
        template,
        args.world_timeout,
        args.world_max_tokens,
    )
    import torch

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    resume_step, updates, state = 0, 0, None
    if args.resume:
        state = torch.load(args.resume / "train_state.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            parser.error("Checkpoint was created with different training data or settings")
        resume_step, updates = state["step"], state["updates"]
        if resume_step >= args.steps:
            parser.error("--steps must exceed the checkpoint step")
        if any(int(path.name.split("-")[-1]) > resume_step for path in args.output.glob("checkpoint-*")):
            parser.error("Resume the latest checkpoint in --output")

    adapter = args.resume / "adapter" if args.resume else args.adapter
    policy = Policy(args, adapter, training=not args.evaluate)
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(dump({**signature, "steps": args.steps}) + "\n")

    metrics = args.output / "metrics.jsonl"
    if args.evaluate:
        total = shadow = 0
        with metrics.open("x", buffering=1) as log:
            for task in tasks:
                episode = collect(task, policy, world, args.max_turns, args.reward_source)
                total += episode.reward
                shadow += episode.reward_shadow
                row = dump(summarise(task, [episode]))
                print(row, file=log)
                print(row, flush=True)
        print(
            dump(
                {
                    "total": len(tasks),
                    "pass@1": total / len(tasks),
                    "pass@1_shadow": shadow / len(tasks),
                }
            )
        )
        return

    optimizer = torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad], lr=args.lr)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["task_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], policy.device)
        # Any metric records after the restored checkpoint correspond to discarded updates.
        prior = metrics.read_text().split("\n")[:-1] if metrics.exists() else []
        retained = [line for line in prior if json.loads(line)["step"] <= resume_step]
        temporary = args.output / ".metrics.resume"
        temporary.write_text("".join(line + "\n" for line in retained))
        temporary.replace(metrics)
    else:
        save_checkpoint(args.output, 0, updates, signature, policy, optimizer, rng)

    with metrics.open("a", buffering=1) as log:
        for step in range(resume_step + 1, args.steps + 1):
            task = rng.choice(tasks)
            try:
                episodes = [
                    collect(task, policy, world, args.max_turns, args.reward_source) for _ in range(args.group_size)
                ]
            except WorldError as exc:
                parser.exit(1, f"World model failed at step {step} (task {task.id}): {exc}\n")
            loss, tokens = policy.update(episodes, optimizer)
            updates += int(loss is not None)
            row = dump(
                {
                    **summarise(task, episodes),
                    "step": step,
                    "updates": updates,
                    "loss": loss,
                    "train_tokens": tokens,
                }
            )
            print(row, file=log)
            print(row, flush=True)
            if step == args.steps or step % args.save_every == 0:
                save_checkpoint(args.output, step, updates, signature, policy, optimizer, rng)


if __name__ == "__main__":
    main()
