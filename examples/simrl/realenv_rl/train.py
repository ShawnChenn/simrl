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

"""Qwen3.5-9B AppWorld rollouts and full-parameter RealRL with GSPO."""

import argparse
import json
import math
import random
import sys
import uuid
from pathlib import Path

from .lwm_env import DEFAULT_MODEL, DEFAULT_PROMPT, run_lwm
from .paths import APPWORLD_DATA, APPWORLD_PYTHON, MODEL
from .rollout import Worker, collect, prepare_root


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--policy", type=Path, default=MODEL)
    cli.add_argument("--appworld-python", type=Path, default=APPWORLD_PYTHON)
    cli.add_argument("--appworld-data", type=Path, default=APPWORLD_DATA)
    cli.add_argument("--appworld-timeout", type=float, default=300)
    cli.add_argument(
        "--rollout-env", choices=["real", "lwm"], default="real", help="Select real training or LWM rollout collection"
    )
    cli.add_argument("--lwm-snapshots", type=Path)
    cli.add_argument("--lwm-url", default="http://127.0.0.1:8000/v1")
    cli.add_argument("--lwm-model", default=DEFAULT_MODEL)
    cli.add_argument("--lwm-prompt", type=Path, default=DEFAULT_PROMPT)
    cli.add_argument("--lwm-timeout", type=float, default=180)
    cli.add_argument("--lwm-max-tokens", type=int, default=4096)
    cli.add_argument("--split", choices=["train", "dev", "test_normal", "test_challenge"])
    cli.add_argument("--difficulty", type=int, choices=[1, 2, 3])
    cli.add_argument("--task-limit", type=int)
    cli.add_argument("--evaluate", action="store_true")
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--group-size", type=int, default=8)
    cli.add_argument("--epochs", type=int, default=2, help="Optimizer updates per rollout group")
    cli.add_argument("--clip-low", type=float, default=0.0003)
    cli.add_argument("--clip-high", type=float, default=0.0004)
    cli.add_argument(
        "--shaping", type=float, default=0.25, help="Weight for official goal checks the no-op baseline fails"
    )
    cli.add_argument("--lr", type=float, default=5e-7)
    cli.add_argument("--max-grad-norm", type=float, default=1.0)
    cli.add_argument("--max-turns", type=int, default=32)
    cli.add_argument("--max-context", type=int, default=16384)
    cli.add_argument("--max-new-tokens", type=int, default=512)
    cli.add_argument("--observation-chars", type=int, default=4000)
    cli.add_argument("--thinking", action="store_true")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--save-every", type=int, default=5)
    cli.add_argument("--resume", type=Path, help="Resume from latest distributed checkpoint in output")
    cli.add_argument("--export", action="store_true", help="Write a full BF16 Hugging Face checkpoint at end")
    cli.add_argument(
        "--swanlab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror metrics.jsonl to SwanLab from rank 0; --no-swanlab keeps the run local",
    )
    cli.add_argument("--swanlab-project", default="lwm-realenv-gspo")
    cli.add_argument("--swanlab-name", help="Experiment name; defaults to the --output directory name")
    cli.add_argument("--swanlab-mode", default="online", choices=["online", "local", "offline", "disabled"])
    return cli


def validate(cli, args):
    args.split = args.split or ("dev" if args.evaluate else "train")
    if args.split != "train" and not args.evaluate:
        cli.error("Training only supports the official train split")
    if args.evaluate and (args.resume or args.export):
        cli.error("Use --policy with exported weights for evaluation")
    for key in (
        "steps",
        "epochs",
        "lr",
        "appworld_timeout",
        "max_grad_norm",
        "max_turns",
        "max_context",
        "max_new_tokens",
        "observation_chars",
        "save_every",
    ):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            cli.error(f"{key} must be positive and finite")
    for key in ("shaping", "clip_low", "clip_high"):
        if not 0 <= getattr(args, key) < 1:
            cli.error(f"{key} must be in [0, 1)")
    if args.task_limit is not None and args.task_limit < 1:
        cli.error("--task-limit must be positive")
    if args.group_size < 2 or args.max_context <= args.max_new_tokens:
        cli.error("Set group size >= 2 and max context > max new tokens")
    args.output = args.output.resolve()
    args.policy = args.policy.resolve()
    # Preserve the venv symlink; resolving it would select the base interpreter.
    args.appworld_python = args.appworld_python.absolute()
    args.appworld_data = args.appworld_data.resolve()
    if args.resume:
        args.resume = args.resume.resolve()
        if args.resume.parent != args.output or not args.resume.name.startswith("checkpoint-"):
            cli.error("Resume must point to a checkpoint inside --output")
    if not args.policy.is_dir():
        cli.error("Local policy checkpoint was not found")
    if args.rollout_env == "lwm":
        if args.evaluate or args.resume or args.export or args.difficulty is not None:
            cli.error("LWM is rollout collection only; select tasks when capturing snapshots")
        if not args.lwm_snapshots or not args.lwm_snapshots.is_file() or not args.lwm_prompt.is_file():
            cli.error("LWM needs an existing --lwm-snapshots file and --lwm-prompt")
        if not math.isfinite(args.lwm_timeout) or args.lwm_timeout <= 0 or args.lwm_max_tokens <= 0:
            cli.error("LWM timeout and token budget must be positive")
        args.lwm_snapshots = args.lwm_snapshots.resolve()
        args.lwm_prompt = args.lwm_prompt.resolve()
    elif not args.appworld_python.is_file():
        cli.error("AppWorld venv Python was not found")


def checkpoint(directory, step, updates, config, policy, optimizer, rng):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, get_state_dict

    runtime = policy.runtime
    target = directory / f"checkpoint-{step:06d}"
    tag = runtime.gather(uuid.uuid4().hex if runtime.rank == 0 else None)[0]
    stage = directory / f".{target.name}.{tag}.incomplete"
    if runtime.rank == 0:
        stage.mkdir()
        (stage / "state.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "updates": updates,
                    "config": config,
                }
            )
            + "\n"
        )
    runtime.barrier()
    if updates:
        model, optim = get_state_dict(policy.model, optimizer)
        state = {"model": model, "optimizer": optim}
    else:
        state = {"model": get_model_state_dict(policy.model)}
    dcp.save(state, checkpoint_id=stage / "distributed")
    torch.save(
        {
            "cuda_rng": torch.cuda.get_rng_state(runtime.device),
            "cpu_rng": torch.get_rng_state(),
            "task_rng": rng.getstate(),
        },
        stage / f"rank-{runtime.rank}.pt",
    )
    runtime.barrier()
    if runtime.rank == 0:
        stage.rename(target)
    runtime.barrier()


def restore(path, policy, optimizer, rng, updates):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_state_dict,
    )

    if updates:
        model, optim = get_state_dict(policy.model, optimizer)
        state = {"model": model, "optimizer": optim}
        dcp.load(state, checkpoint_id=path / "distributed")
        set_state_dict(policy.model, optimizer, model_state_dict=model, optim_state_dict=optim)
    else:
        model = get_model_state_dict(policy.model)
        dcp.load({"model": model}, checkpoint_id=path / "distributed")
        set_model_state_dict(policy.model, model)
    state = torch.load(path / f"rank-{policy.runtime.rank}.pt", weights_only=True, map_location="cpu")
    torch.cuda.set_rng_state(state["cuda_rng"], policy.runtime.device)
    torch.set_rng_state(state["cpu_rng"])
    rng.setstate(state["task_rng"])


def export(directory, policy):
    import torch
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    state = get_model_state_dict(policy.model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if policy.runtime.rank == 0:
        directory.mkdir()
        for name, value in state.items():
            if value.is_floating_point():
                state[name] = value.to(dtype=torch.bfloat16, device="cpu")
        policy.model.config.dtype = torch.bfloat16
        policy.model.save_pretrained(directory, state_dict=state, max_shard_size="4GB")
        policy.tokenizer.save_pretrained(directory)
    policy.runtime.barrier()


def run(args, runtime):
    import torch

    from .policy import Policy

    if args.rollout_env == "lwm":
        if args.group_size % runtime.size:
            raise ValueError("--group-size must be divisible by the number of rollout ranks")
        return run_lwm(args, runtime, Policy)

    from .gspo import group_advantages
    from .tracking import Tracker

    if args.evaluate and runtime.size != 1:
        raise ValueError("Evaluation uses one rank")
    if not args.evaluate and args.group_size % runtime.size:
        raise ValueError("--group-size must be divisible by the number of training ranks")
    metrics = args.output / "metrics.jsonl"
    # Tracking choices never alter the run, so they stay out of the resume comparison.
    config = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if not name.startswith("lwm_")
        and name
        not in {
            "rollout_env",
            "output",
            "resume",
            "steps",
            "save_every",
            "export",
            "appworld_timeout",
            "swanlab",
            "swanlab_project",
            "swanlab_name",
            "swanlab_mode",
        }
    }
    config["world_size"] = runtime.size
    resume_step, updates = 0, 0
    if args.resume:
        meta = json.loads((args.resume / "state.json").read_text())
        resume_step, updates = meta["step"], meta["updates"]
        if {k: v for k, v in meta["config"].items() if k != "task_ids"} != config or resume_step >= args.steps:
            raise ValueError("Resume with the original settings and a larger total --steps")
        if args.resume != max(args.output.glob("checkpoint-*")):
            raise ValueError("Resume from the latest complete checkpoint in --output")
    elif runtime.rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)

    runtime.barrier()
    torch.manual_seed(args.seed + runtime.rank)
    rng = random.Random(args.seed)
    root = prepare_root(args.output, args.appworld_data, runtime.rank)
    with Worker(args.appworld_python, root, args.output, runtime.rank, args.appworld_timeout) as worker:
        tasks = worker.request("tasks", split=args.split, difficulty=args.difficulty)[: args.task_limit]
        if not tasks:
            raise ValueError("No AppWorld tasks matched the requested split and difficulty")
        config["task_ids"] = tasks
        if args.resume and meta["config"]["task_ids"] != tasks:
            raise ValueError("AppWorld split changed since checkpoint")
        if not args.resume and runtime.rank == 0:
            (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        policy = Policy(args, runtime)
        # AppWorld experiments remain unique across retries of the same training step.
        attempt = uuid.uuid4().hex
        tracker = Tracker(args, config, enabled=runtime.rank == 0)
        try:
            if args.evaluate:
                evaluate(args, worker, policy, tasks, metrics, attempt, tracker)
                return
            optimizer = torch.optim.AdamW(
                [p for p in policy.model.parameters() if p.requires_grad],
                lr=args.lr,
                foreach=False,
            )
            if args.resume:
                restore(args.resume, policy, optimizer, rng, updates)
                if runtime.rank == 0 and metrics.exists():
                    rows = metrics.read_text().split("\n")[:-1]
                    temporary = metrics.with_suffix(".resume")
                    temporary.write_text("".join(row + "\n" for row in rows if json.loads(row)["step"] <= resume_step))
                    temporary.replace(metrics)
            local_size = args.group_size // runtime.size

            for step in range(resume_step + 1, args.steps + 1):
                task = rng.choice(tasks)
                episodes = [
                    collect(worker, policy, task, f"{attempt}/step-{step}-sample-{index}", args.seed, args)
                    for index in range(local_size)
                ]
                gathered = runtime.gather(
                    [
                        {
                            **ep.stats(),
                            "reward": ep.reward(args.shaping),
                        }
                        for ep in episodes
                    ]
                )
                all_stats = [entry for rank in gathered for entry in rank]
                advantages = group_advantages([entry["reward"] for entry in all_stats])
                epoch_records = []
                if any(advantages):
                    old = policy.means(episodes)
                    begin = runtime.rank * local_size
                    local_adv = advantages[begin : begin + local_size]
                    for _ in range(args.epochs):
                        records = policy.update(episodes, old, local_adv, optimizer)
                        all_records = [entry for rank in runtime.gather(records) for entry in rank]
                        epoch_records.append(
                            {
                                "loss": sum(loss for loss, _ in all_records) / len(all_records),
                                "min_ratio": min(ratio for _, ratio in all_records),
                                "max_ratio": max(ratio for _, ratio in all_records),
                            }
                        )
                        updates += 1
                if runtime.rank == 0:
                    row = {
                        "step": step,
                        "task": task,
                        "updates": updates,
                        "episodes": all_stats,
                        "epochs": epoch_records,
                    }
                    log(metrics, row)
                    tracker.step(row)
                if step % args.save_every == 0 or step == args.steps:
                    checkpoint(args.output, step, updates, config, policy, optimizer, rng)
            if args.export:
                export(args.output / "hf-final", policy)
        finally:
            tracker.close("success" if sys.exc_info()[0] is None else "crashed")


def log(metrics, row):
    line = json.dumps(row)
    with metrics.open("a") as stream:
        print(line, file=stream)
    print(line, flush=True)


def evaluate(args, worker, policy, tasks, metrics, attempt, tracker):
    successes = 0
    for index, task in enumerate(tasks):
        episode = collect(worker, policy, task, f"{attempt}/eval-{index}", args.seed, args)
        successes += episode.score["success"]
        row = {"task": task, **episode.stats()}
        log(metrics, row)
        tracker.evaluation(index, row)
    summary = {"tasks": len(tasks), "pass@1": successes / len(tasks)}
    tracker.summary({"eval/pass@1": summary["pass@1"]})
    print(json.dumps(summary), flush=True)


def main():
    cli = parser()
    args = cli.parse_args()
    validate(cli, args)
    from .policy import Distributed

    runtime = Distributed()
    try:
        run(args, runtime)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
