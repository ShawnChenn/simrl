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

"""Write a verl parquet whose rows are AppWorld tasks rather than text prompts.

The real prompt is built inside the agent loop from the environment's own task description, so
each row only has to carry the task id and route the sample to the AppWorld loop. The `prompt`
column still has to exist and be chat-shaped for RLHFDataset's filtering and bookkeeping.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from realenv_rl.paths import APPWORLD_DATA, APPWORLD_DIR, APPWORLD_PYTHON

LISTER = """
import json
import appworld_compat  # noqa: F401
from appworld.task import load_task_ids
print(json.dumps(load_task_ids({split!r}, difficulty={difficulty!r})))
"""


def list_tasks(python: Path, split: str, difficulty, data: Path) -> list[str]:
    """Ask the pinned AppWorld venv for its task ids; the trainer env cannot import appworld."""
    code = LISTER.format(split=split, difficulty=difficulty)
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "data").symlink_to(data.resolve(), target_is_directory=True)
        done = subprocess.run(
            [str(python.absolute()), "-c", code],
            capture_output=True,
            text=True,
            cwd=tmp,
            env={"APPWORLD_ROOT": tmp, "PYTHONPATH": str(APPWORLD_DIR), "PATH": "/usr/bin:/bin"},
        )
    if done.returncode != 0:
        raise RuntimeError(f"Listing AppWorld tasks failed:\n{done.stderr[-2000:]}")
    import json

    return json.loads(done.stdout.strip().splitlines()[-1])


def task_rows(tasks, split, seed):
    return [
        {
            "data_source": "appworld",
            # Placeholder: the agent loop replaces this with the environment's own
            # instruction. Kept chat-shaped so RLHFDataset can tokenize and length-filter it.
            "prompt": [{"role": "user", "content": f"AppWorld task {task}"}],
            "agent_name": "appworld_agent",
            "ability": "agent",
            "reward_model": {"style": "model", "ground_truth": ""},
            "extra_info": {"task_id": task, "index": index, "seed": seed, "split": split},
        }
        for index, task in enumerate(tasks)
    ]


def write_pass_at_one(args):
    frames = []
    seen = set()

    def add(frame, label):
        ids = [info["task_id"] for info in frame["extra_info"]]
        if not ids or len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Expected nonempty, disjoint evaluation splits with unique task IDs in {label}")
        seen.update(ids)
        frames.append(frame.assign(data_source=f"appworld_{label}"))

    # The existing builder names its validation file test.parquet.
    add(pd.read_parquet(args.out / "train.parquet"), "train")
    add(pd.read_parquet(args.out / "test.parquet"), "val")
    test_splits = ("test_normal", "test_challenge") if args.pass_at_one == "both" else (args.pass_at_one,)
    rows = []
    for split in test_splits:
        tasks = list_tasks(args.appworld_python, split, args.difficulty, args.appworld_data.resolve())
        rows.extend(task_rows(tasks, split, args.seed))
    add(pd.DataFrame(rows), "test")

    path = args.out / f"pass_at_one_{args.pass_at_one}.parquet"
    with TemporaryDirectory(dir=args.out) as tmp:
        staged = Path(tmp) / path.name
        pd.concat(frames, ignore_index=True).to_parquet(staged, index=False)
        staged.replace(path)
    print(f"Pass@1 train/val/test task counts: {[len(frame) for frame in frames]} -> {path}", file=sys.stderr)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="Directory for train.parquet / test.parquet")
    cli.add_argument("--appworld-python", type=Path, default=APPWORLD_PYTHON)
    cli.add_argument("--appworld-data", type=Path, default=APPWORLD_DATA)
    cli.add_argument("--difficulty", type=int, choices=[1, 2, 3])
    cli.add_argument("--val-split", default="dev", choices=["dev", "test_normal", "test_challenge"])
    cli.add_argument("--val-limit", type=int, default=32, help="Keep validation cheap; 0 uses all")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--pass-at-one",
        choices=["test_normal", "test_challenge", "both"],
        help="Build evaluation data from the existing training and validation files plus this test split",
    )
    args = cli.parse_args()
    if args.pass_at_one:
        write_pass_at_one(args)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        for split, name in (("train", "train.parquet"), (args.val_split, "test.parquet")):
            tasks = list_tasks(args.appworld_python, split, args.difficulty, args.appworld_data.resolve())
            if split != "train" and args.val_limit:
                tasks = tasks[: args.val_limit]
            if not tasks:
                raise SystemExit(f"No AppWorld tasks for split={split} difficulty={args.difficulty}")
            rows = task_rows(tasks, split, args.seed)
            path = Path(tmp) / name
            pd.DataFrame(rows).to_parquet(path)
            print(f"{split:>14}: {len(rows):>4} tasks -> {args.out / name}", file=sys.stderr)
        for path in Path(tmp).iterdir():
            path.replace(args.out / path.name)


if __name__ == "__main__":
    main()
